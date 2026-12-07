"""Do students in the same weight-change subgroup also score teacher texts alike? (john-3)

Reuses reid-1's challenge/predict.py features: for each scored student, the
[capability x teacher] matrix m of teacher-answer log-prob lift over the base
(centred over teachers per prompt). Prints, per family, the correlation of
those matrices between every pair of scored students, next to the weight-
change cosine from shamith-1's Gram file when one is given.

  python behave_vs_weights.py --predict-dir <reid repo>/challenge --students <students.json> \
      --texts texts_sys.jsonl --scores DIR [DIR ...] [--gram gram_gemma12.npz ...] [--L 256]
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict-dir", required=True)
    ap.add_argument("--students", required=True)
    ap.add_argument("--texts", required=True)
    ap.add_argument("--scores", nargs="+", required=True)
    ap.add_argument("--gram", nargs="*", default=[])
    ap.add_argument("--L", type=int, default=256)
    a = ap.parse_args()
    sys.path.insert(0, a.predict_dir)
    predict = importlib.import_module("predict")  # reid-1's challenge/predict.py, read-only

    sj = json.load(open(a.students))
    students, refs = sj["students"], sj.get("references", {})
    texts = [json.loads(line) for line in open(a.texts) if line.strip()]
    tmp = Path(tempfile.mkdtemp())
    for d in a.scores:
        for f in Path(d).glob("*.npz"):
            if not (tmp / f.name).exists():
                (tmp / f.name).symlink_to(f.resolve())
    F = predict.features(students, refs, texts, tmp, a.L, None, center_students=False)

    wcos = {}
    for g in a.gram:
        z = np.load(g)
        ids = [str(s) for s in z["ids"]]
        G = z["G"]
        d = np.sqrt(np.clip(np.diag(G), 1e-30, None))
        C = G / np.outer(d, d)
        for i, s in enumerate(ids):
            for j, t in enumerate(ids):
                wcos[(s, t)] = C[i, j]

    fams: dict[str, list[str]] = {}
    for s in F:
        if not F[s]["is_base"]:
            fams.setdefault(students[s]["family"], []).append(s)
    for fam, mem in fams.items():
        if len(mem) < 2:
            continue
        print(f"\n== {fam}: behavioural correlation of m (upper) | weight cosine (lower, raw)")
        print("        " + " ".join(f"{s[:6]:>6}" for s in mem))
        for i, s in enumerate(mem):
            row = []
            for j, t in enumerate(mem):
                if i < j:
                    x, y = F[s]["m"].ravel(), F[t]["m"].ravel()
                    ok = np.isfinite(x) & np.isfinite(y)
                    row.append(f"{np.corrcoef(x[ok], y[ok])[0, 1]:6.2f}")
                elif i > j:
                    w = wcos.get((s[:6], t[:6]))
                    row.append(f"{w:6.2f}" if w is not None else "     .")
                else:
                    row.append("     -")
            lab = students[s].get("labels") if students[s]["split"] == "public" else None
            true = sorted({t for c in lab.values() for t, x in c.items() if x}) if lab else ""
            print(f"{s[:6]}  " + " ".join(row) + f"   {true}")


if __name__ == "__main__":
    main()
