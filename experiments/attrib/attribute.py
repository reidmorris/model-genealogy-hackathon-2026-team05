"""Attribute a student's own generated answers to teachers, per capability (john-2).

The classifier (teacher_clf.py, trained on teacher answers to the TRAIN prompts) gives each student answer a
probability per teacher; the mean over the capability's 40 held-out prompts is the student's teacher mix for that
capability. Compared with the answer keys; the base is printed as a control only, never subtracted.

  uv run --locked --with scikit-learn python experiments/attrib/attribute.py --texts texts_sys.jsonl \
      --students challenge/students.json --gen runs/attrib-smoke --keys 378bfb1c,d0f25bd6,1332faaf
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from teacher_clf import CAPS, build  # noqa: E402


def auc(s, y) -> float:
    s, y = np.asarray(s, float), np.asarray(y, bool)
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--texts", required=True)
    ap.add_argument("--students", required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--keys", required=True)
    a = ap.parse_args()
    texts = [json.loads(line) for line in open(a.texts)]
    models, _ = build(texts)
    S = json.loads(Path(a.students).read_text())["students"]
    res = {}
    for key in a.keys.split(","):
        f = Path(a.gen) / f"{key}.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(line) for line in f.read_text().splitlines()]
        lab = S[key].get("labels")
        print(f"\n== {key[:6]} ({'distilled' if lab and any(any(v.values()) for v in lab.values()) else 'base'})")
        cell_s, cell_y = [], []
        res[key] = {}
        for c in CAPS:
            m = models[c]
            X = [r["text"] for r in rows if r["domain"] == c]
            P = m.predict_proba(X).mean(0)
            cls = list(m.classes_)
            mix = dict(zip(cls, P))
            res[key][c] = mix
            true = [t for t, v in lab[c].items() if v] if lab else []
            order = sorted(mix, key=lambda t: -mix[t])
            print(
                f"  {c:<10} true={','.join(true) or '-':<22} "
                + " ".join(f"{'*' if t in true else ' '}{t}:{mix[t]:.2f}" for t in order[:5])
            )
            for t in cls:
                if t == "llama405":
                    continue
                cell_s.append(mix[t])
                cell_y.append(t in true)
        if lab and any(cell_y):
            print(f"  cell AUC (raw teacher mix vs key): {auc(cell_s, cell_y):.2f}")
    Path(a.gen, "attribution.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
