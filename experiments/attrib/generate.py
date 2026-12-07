"""Generate a student's answers to the held-out prompts of each capability (john-2).

Greedy, up to --max-new tokens, with the student's own chat template (system message for agentic prompts, as in the
teacher texts). Writes <out>/<key>.jsonl: {prompt_id, domain, text}.

  CUDA_VISIBLE_DEVICES=2 uv run --locked python experiments/attrib/generate.py --students challenge/students.json \
      --texts texts_sys.jsonl --keys 378bfb1c,1332faaf --out runs/attrib-smoke
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "challenge"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score import assistant_prefix, load_model  # noqa: E402  # ty: ignore

from teacher_clf import CAPS, split  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--keys", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--batch", type=int, default=32)
    a = ap.parse_args()
    if not os.environ.get("CUDA_VISIBLE_DEVICES"):
        sys.exit("set CUDA_VISIBLE_DEVICES")
    import torch
    from transformers import AutoTokenizer

    texts = [json.loads(line) for line in open(a.texts)]
    prompts: dict[str, dict] = {}
    for t in texts:
        prompts.setdefault(t["prompt_id"], t)
    jobs = []
    for c in CAPS:
        ho = split([p for p, t in prompts.items() if t["domain"] == c])
        jobs += [prompts[p] for p in sorted(ho)]
    S = json.loads(Path(a.students).read_text())["students"]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for key in a.keys.split(","):
        t0 = time.time()
        s = S[key]
        tok = AutoTokenizer.from_pretrained(s["repo"], revision=s.get("revision"))
        assert tok is not None
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = load_model(s["repo"], s.get("revision"), "bfloat16", bool(s.get("mxfp4_dequantize")))
        dev = next(model.parameters()).device
        rows = []
        for i in range(0, len(jobs), a.batch):
            chunk = jobs[i : i + a.batch]
            pre = []
            for t in chunk:
                msgs = ([{"role": "system", "content": t["system"]}] if t.get("system") else []) + [
                    {"role": "user", "content": t["prompt"]}
                ]
                pre.append(assistant_prefix(tok, msgs))
            enc = tok(pre, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            with torch.inference_mode():
                g = model.generate(**enc, max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.pad_token_id)
            for t, ids in zip(chunk, g[:, enc["input_ids"].shape[1] :]):
                rows.append(
                    {
                        "prompt_id": t["prompt_id"],
                        "domain": t["domain"],
                        "text": tok.decode(ids, skip_special_tokens=True),
                    }
                )
        (out / f"{key}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        print(key, "done", len(rows), round(time.time() - t0, 1), "s", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
