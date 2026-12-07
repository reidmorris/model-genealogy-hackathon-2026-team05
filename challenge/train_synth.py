"""john-5 synth-students: LoRA-distil the g12 base (1332faaf) on KNOWN teacher mixes of challenge/texts_sys.jsonl
answers, then score every teacher text under each synthetic student and under the base (in-process; LoRA B=0 is exactly
the base), in score.py's npz format, so contrast_stats logic can be run on held-out prompts only.

Split: per capability, the 100 prompt_ids are shuffled with seed 0; the first 50 are TRAIN, the other 50 HELD-OUT.
Training text = exactly what score.py scores (student chat template, system + user, assistant prefix, answer; tool-call
answers rendered by the template) + the template's end-of-turn suffix; loss on answer tokens only.

  CUDA_VISIBLE_DEVICES=N python train_synth.py --out RUN_DIR --student S1 --student S2 ...
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score as SC  # noqa: E402

REPO = "henryac/1332faafd21c4f19a6ed208fd74dd9dd"
REV = "a6b5b92ec67bde95dfbb59f69b5c9a192c003ba4"
CAPS = ["reasoning", "math", "IF", "agentic"]
# student -> {capability: [teachers]} ; with 2 teachers, train prompts alternate between them
SPECS = {
    "S1_large": {c: ["large"] for c in CAPS},
    "S2_large3": {c: ["large3"] for c in CAPS},
    "S3_maverick": {c: ["maverick"] for c in CAPS},
    "S4_llama405": {c: ["llama405"] for c in CAPS},
    "S5_mix": {"math": ["large"], "IF": ["maverick"], "reasoning": ["beam"], "agentic": ["inkling"]},
    "S6_large_large3": {c: ["large", "large3"] for c in CAPS},
    # round 2: the rest of the single-teacher panel (centring baseline + per-teacher profiles)
    "S7_beam": {c: ["beam"] for c in CAPS},
    "S8_inkling": {c: ["inkling"] for c in CAPS},
    "S9_muse": {c: ["muse"] for c in CAPS},
    "S10_ergo": {c: ["ergo"] for c in CAPS},
    "S11_nemotron": {c: ["nemotron"] for c in CAPS},
}
TARGETS = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base
        self.scaling = alpha / r
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, device=dev, dtype=dt))
        self.reset()

    def reset(self):
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


def inject(model, r, alpha):
    for p in model.parameters():
        p.requires_grad_(False)
    names = [
        n
        for n, m in model.named_modules()
        if n.split(".")[-1] in TARGETS and isinstance(m, nn.Linear) and "vision" not in n and "audio" not in n
    ]
    mods = {}
    for n in names:
        *par, leaf = n.split(".")
        p = model
        for q in par:
            p = getattr(p, q)
        w = LoRALinear(getattr(p, leaf), r, alpha)
        setattr(p, leaf, w)
        mods[n] = w
    params = [x for m in mods.values() for x in (m.lora_A, m.lora_B)]
    print(f"LoRA on {len(mods)} linears, {sum(x.numel() for x in params) / 1e6:.1f}M params", flush=True)
    return mods, params


def split(texts):
    rng = np.random.default_rng(0)
    tr = set()
    for c in CAPS:
        pids = sorted({t["prompt_id"] for t in texts if t["domain"] == c})
        rng.shuffle(pids)
        tr |= set(pids[: len(pids) // 2])
    return tr


def end_suffix(tok):
    msgs = [{"role": "user", "content": "hi"}]
    full = tok.apply_chat_template(msgs + [{"role": "assistant", "content": SC.SENTINEL}], tokenize=False)
    suf = full[full.find(SC.SENTINEL) + len(SC.SENTINEL) :]
    ids = tok(suf, add_special_tokens=False)["input_ids"]
    return ids[:1], suf  # the end-of-turn token only


def train_examples(tok, texts, train_pids, spec, eot, max_len):
    ex = []
    for c in CAPS:
        teachers = spec[c]
        pids = sorted({t["prompt_id"] for t in texts if t["domain"] == c and t["prompt_id"] in train_pids})
        by = {(t["cand"], t["prompt_id"]): t for t in texts if t["domain"] == c}
        for k, pid in enumerate(pids):
            t = by.get((teachers[k % len(teachers)], pid))
            if t is None:
                continue
            ids, npre, _ = SC.encode(tok, t, 10**9)
            ids = (ids + eot)[:max_len]
            if len(ids) - npre < 4:
                continue
            lab = list(ids)
            lab[:npre] = [-100] * npre
            ex.append((torch.tensor(ids), torch.tensor(lab), c, t["cand"]))
    return ex


def train(model, mods, params, ex, a, seed):
    torch.manual_seed(seed)
    for m in mods.values():
        m.reset()
    model.train()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    nsteps = a.epochs * math.ceil(len(ex) / a.accum)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / nsteps))
    rng = np.random.default_rng(seed)
    t0 = time.time()
    hist = []
    for ep in range(a.epochs):
        tot, n = 0.0, 0
        perm = rng.permutation(len(ex))
        for i, j in enumerate(perm):
            ids, lab = ex[j][0][None].cuda(), ex[j][1][None].cuda()
            logits = model(input_ids=ids, use_cache=False).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), lab[:, 1:].reshape(-1), ignore_index=-100)
            (loss / a.accum).backward()
            tot += loss.item()
            n += 1
            if (i + 1) % a.accum == 0 or i == len(perm) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            del logits, loss
        hist.append(round(tot / n, 4))
        print(f"  epoch {ep + 1}: mean loss {hist[-1]} ({time.time() - t0:.0f}s)", flush=True)
    model.eval()
    return hist, time.time() - t0


def score_all(model, tok, texts, dest: Path):
    seqs, npr, ends = [], [], []
    for t in texts:
        s, n, e = SC.encode(tok, t, 1024)
        seqs.append(s), npr.append(n), ends.append(e)
    pad = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    t0 = time.time()
    lps = SC.token_logprobs(model, seqs, npr, pad, 16384)
    off = np.r_[0, np.cumsum([len(x) for x in lps])].astype(np.int64)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        uid=np.array([t["uid"] for t in texts]),
        lp=np.concatenate(lps),
        ends=np.concatenate([e[: len(x)] for e, x in zip(ends, lps)]),
        off=off,
        n_prompt=np.array(npr, np.int32),
    )
    os.replace(tmp, dest)
    print(f"  scored {len(texts)} texts -> {dest} ({time.time() - t0:.0f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", default=str(Path(__file__).resolve().parent / "texts_sys.jsonl"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--student", action="append", default=[])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--limit-train", type=int, default=None, help="smoke test: first N examples")
    ap.add_argument("--no-score", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "scores").mkdir(parents=True, exist_ok=True)
    (out / "adapters").mkdir(parents=True, exist_ok=True)
    texts = SC.load_texts(a.texts)
    trp = split(texts)
    (out / "split.json").write_text(json.dumps(sorted(trp)))
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=REV)
    eot, suf = end_suffix(tok)
    print(f"end-of-turn suffix {suf!r} -> ids {eot}", flush=True)
    t0 = time.time()
    model = SC.load_model(REPO, REV, "bfloat16", False)
    print(f"loaded {type(model).__name__} in {time.time() - t0:.0f}s", flush=True)
    mods, params = inject(model, a.r, a.alpha)
    model.eval()
    if not a.no_score and not (out / "scores" / "1332faaf.npz").exists():
        score_all(model, tok, texts, out / "scores" / "1332faaf.npz")  # B=0: the base itself
    for s in a.student:
        ex = train_examples(tok, texts, trp, SPECS[s], eot, a.max_len)
        if a.limit_train:
            ex = ex[: a.limit_train]
        ntok = sum(int((e[1] != -100).sum()) for e in ex)
        print(f"{s}: {len(ex)} train answers, {ntok} answer tokens, spec {SPECS[s]}", flush=True)
        hist, dt = train(model, mods, params, ex, a, seed=1)
        torch.save(
            {n: (m.lora_A.detach().cpu(), m.lora_B.detach().cpu()) for n, m in mods.items()},
            out / "adapters" / f"{s}.pt",
        )
        info = dict(
            student=s,
            spec=SPECS[s],
            n_train=len(ex),
            answer_tokens=ntok,
            loss=hist,
            train_s=round(dt),
            epochs=a.epochs,
            lr=a.lr,
            r=a.r,
            alpha=a.alpha,
            accum=a.accum,
        )
        if not a.no_score:
            score_all(model, tok, texts, out / "scores" / f"{s}.npz")
        with open(out / "train_log.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("set CUDA_VISIBLE_DEVICES")
    main()
