"""Which teachers does a student's token-embedding change point to? (john-3)

Distillation trains the student on a teacher's text, so the input-embedding and
unembedding rows of tokens the teacher uses a lot should move more than other
rows. For each student this script:

1. reads the embedding (and lm_head, if untied) of the student and its base
   straight from the safetensors files (numpy memmap, CPU only),
2. takes the per-token change size  log ||row_student - row_base||,
   centred on the family mean so changes every student shares cancel,
3. correlates that profile with each teacher's token log-frequency ratio
   (teacher vs. all teachers) in reid-1's teacher answers, tokenized with the
   family's own tokenizer.

High correlation = the student's weights moved on that teacher's tokens.

  uv run --no-project --with numpy --with tokenizers --with scipy python embed_teacher.py \
      --students-json students.json --texts texts_sys.jsonl --family g12 --out runs/embed-g12
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import struct
import time
from collections import Counter, defaultdict

import numpy as np

ORG = "/var/cache/genealogy-hackathon/hub"
HF = os.path.expanduser("~/hf-cache")
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
CAPS = ["reasoning", "math", "IF", "agentic"]


def model_dir(repo: str) -> str:
    if repo.startswith("/"):
        return repo.rstrip("/") + "/"
    org, name = repo.split("/")
    for root in (ORG, HF):
        snaps = sorted(glob.glob(f"{root}/models--{org}--{name}/snapshots/*/"))
        if snaps:
            return snaps[0]
    raise FileNotFoundError(repo)


def headers(d: str) -> dict[str, tuple[str, dict]]:
    out = {}
    for f in sorted(glob.glob(f"{d}*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        for k, v in hdr.items():
            if k != "__metadata__":
                out[k.replace("model.language_model.", "model.")] = (os.path.realpath(f), dict(v, _base=8 + n))
    return out


def load(entry: tuple[str, dict]) -> np.ndarray:
    f, v = entry
    a, b = v["data_offsets"]
    raw = np.memmap(f, dtype=np.uint8, mode="r", offset=v["_base"] + a, shape=(b - a,))
    if v["dtype"] == "BF16":
        x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    else:
        x = raw.view({"F32": np.float32, "F16": np.float16}[v["dtype"]]).astype(np.float32)
    return x.reshape(v["shape"])


def row_change(student: dict, base: dict | None, mats: list[str], base_mean: dict | None) -> np.ndarray:
    """log of the summed per-row change norm over the embedding matrices."""
    tot = None
    for m in mats:
        s = load(student[m])
        if base is not None:
            ref = load(base[m])
        else:
            assert base_mean is not None
            ref = base_mean[m]
        v = min(s.shape[0], ref.shape[0])
        d = np.sqrt(((s[:v] - ref[:v]) ** 2).sum(1))
        tot = d if tot is None else tot[:v] + d[:v]
    assert tot is not None
    return np.log(tot + 1e-8)


def teacher_profiles(texts_path: str, tok_path: str, vocab: int):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(tok_path)
    texts = [json.loads(line) for line in open(texts_path) if line.strip()]
    counts: dict[str, np.ndarray] = {}
    by_t: dict[str, list[str]] = defaultdict(list)
    for t in texts:
        body = ((t.get("reasoning") or "") + "\n" + (t.get("resp") or "")).strip()
        if body:
            by_t[t["cand"]].append(body)
    for cand, bodies in by_t.items():
        enc = tok.encode_batch(bodies, add_special_tokens=False)
        c = Counter()
        for e in enc:
            c.update(e.ids)
        arr = np.zeros(vocab)
        idx = np.array([i for i in c if i < vocab])
        arr[idx] = [c[i] for i in idx]
        counts[cand] = arr
    total = np.sum(np.stack(list(counts.values())), axis=0)
    p_all = (total + 1) / (total.sum() + vocab)
    prof = {t: np.log((counts[t] + 1) / (counts[t].sum() + vocab)) - np.log(p_all) for t in counts}
    return prof, total, tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students-json", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--family", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-count", type=int, default=20, help="tokens seen at least this often across teachers")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()

    sj = json.load(open(a.students_json))
    studs = {k: v for k, v in sj["students"].items() if v["family"] == a.family}
    base_key = next(iter(studs.values()))["base"]
    if base_key in sj["students"]:
        base_repo = sj["students"][base_key]["repo"]
    elif base_key and base_key in sj.get("references", {}):
        base_repo = sj["references"][base_key]["repo"]
    else:
        base_repo = None
    ids = [k for k in studs if k != base_key]
    hd = {k: headers(model_dir(studs[k]["repo"])) for k in ids}
    base_dir = model_dir(base_repo) if base_repo else None
    base_h = headers(base_dir) if base_dir else None
    mats = [m for m in ("model.embed_tokens.weight", "lm_head.weight") if all(m in h for h in hd.values())]
    print(f"{a.family}: {len(ids)} students, base={base_key} ({base_dir}), matrices={mats}", flush=True)

    base_mean = None
    if base_h is None:  # no base: use the family mean as the reference
        base_mean = {m: np.mean([load(hd[k][m]) for k in ids], axis=0) for m in mats}

    X = np.stack([row_change(hd[k], base_h, mats, base_mean) for k in ids])
    vocab = X.shape[1]
    print(f"row changes done ({time.time() - t0:.0f}s), vocab {vocab}", flush=True)
    raw_mean = X.mean(1)
    Xc = X - X.mean(0)  # remove what every student in the family shares

    tok_path = (base_dir or model_dir(studs[ids[0]]["repo"])) + "tokenizer.json"
    if not os.path.exists(tok_path):
        tok_path = model_dir(studs[ids[0]]["repo"]) + "tokenizer.json"
    prof, total, tok = teacher_profiles(a.texts, tok_path, vocab)
    mask = total[:vocab] >= a.min_count
    print(
        f"teacher profiles done ({time.time() - t0:.0f}s), {mask.sum()} tokens with count >= {a.min_count}", flush=True
    )

    teachers = [t for t in TEACHERS if t in prof]
    P = np.stack([prof[t][:vocab][mask] for t in teachers])
    P = P - P.mean(1, keepdims=True)
    Z = Xc[:, mask]
    Z = Z - Z.mean(1, keepdims=True)
    corr = (Z @ P.T) / np.outer(np.linalg.norm(Z, axis=1), np.linalg.norm(P, axis=1))

    np.savez(f"{a.out}/embed_{a.family}.npz", ids=np.array(ids), X=X, mask=mask, corr=corr, teachers=np.array(teachers))
    res: dict[str, dict] = {}
    print("\nstudent  rawlog  " + " ".join(f"{t[:7]:>7}" for t in teachers) + "   true teachers (public)")
    for i, k in enumerate(ids):
        lab = studs[k].get("labels") or {}
        true = sorted({t for c in lab.values() for t, x in c.items() if x}) if studs[k]["split"] == "public" else []
        print(
            f"{k[:6]}  {raw_mean[i]:6.2f}  "
            + " ".join(f"{corr[i, j]:7.3f}" for j in range(len(teachers)))
            + (f"   {true}" if studs[k]["split"] == "public" else "")
        )
        top = np.argsort(-Xc[i] * mask)[:25]
        res[k] = {
            "corr": dict(zip(teachers, corr[i].round(4).tolist())),
            "split": studs[k]["split"],
            "true": true,
            "top_tokens": [tok.id_to_token(int(j)) for j in top],
        }
    json.dump(res, open(f"{a.out}/embed_{a.family}.json", "w"), indent=1, ensure_ascii=False)
    for k in ids[:6]:
        print(k[:6], list(res[k]["top_tokens"])[:15])
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
