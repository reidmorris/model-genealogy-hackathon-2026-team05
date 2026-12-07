"""john-5 proposal 3 (docs/lit-review-plan.md): decompose a student's per-text D (clip stat of lp_student - lp_base) on
HELD-OUT prompts as a non-negative mix of the synthetic single-teacher students' per-text D, per capability:
    D_s[texts of cap c] ~= sum_t w_t * D_{S_t}[same texts]   (NNLS, no intercept)
Report the weights, top-1 vs the known labels, for the synthetic mixtures (S5, S6) and the real labelled g12 students.

  python nnls_synth.py --run RUN_DIR
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import nnls  # ty: ignore[import-not-found]

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contrast_stats as CS  # noqa: E402
from train_synth import SPECS  # noqa: E402

CAPS, TEACHERS, STATS = CS.CAPS, CS.TEACHERS, CS.STATS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stat", default="clip")
    ap.add_argument("--center", action="store_true", help="centre every D within each prompt (teacher contrast only)")
    ap.add_argument("--texts", default=str(Path(__file__).resolve().parent / "texts_sys.jsonl"))
    ap.add_argument("--students-json", default=str(Path(__file__).resolve().parent / "students.json"))
    ap.add_argument("--real-scores", default=str(Path.home() / "agents/john-4/runs/contrast-stats/ans-scores"))
    a = ap.parse_args()
    run = Path(a.run)
    sc = run / "scores"
    texts = [json.loads(x) for x in Path(a.texts).read_text().splitlines() if x.strip()]
    trp = set(json.loads((run / "split.json").read_text()))
    sub = [t for t in texts if t["prompt_id"] not in trp]
    uids = [t["uid"] for t in sub]
    cap = np.array([t["domain"] for t in sub])
    k = STATS.index(a.stat)
    groups = {}
    for i, t in enumerate(sub):
        groups.setdefault(t["prompt_id"], []).append(i)

    def cen(v):
        if not a.center:
            return v
        v = v.copy()
        for g in groups.values():
            v[g] = v[g] - np.nanmean(v[g])
        return v

    single = {}
    for s, spec in SPECS.items():
        ts = {x for v in spec.values() for x in v}
        if len(ts) == 1 and (sc / f"{s}.npz").exists():
            single[ts.pop()] = cen(CS.per_text(sc / f"{s}.npz", sc / "1332faaf.npz", uids)[:, k])
    panel = [t for t in TEACHERS if t in single]
    print("panel:", panel)
    targets = {
        s: (sc / f"{s}.npz", sc / "1332faaf.npz", {c: set(v) for c, v in SPECS[s].items()})
        for s in SPECS
        if (sc / f"{s}.npz").exists()
    }
    S = json.loads(Path(a.students_json).read_text())["students"]
    rs = Path(a.real_scores)
    for key in ("378bfb1c", "d0f25bd6"):
        lab = {c: {t for t, v in S[key]["labels"][c].items() if v} for c in CAPS}
        targets["real:" + key] = (rs / f"{key}.npz", rs / "1332faaf.npz", lab)
    out = {}
    for name, (fs, fb, lab) in targets.items():
        d = cen(CS.per_text(fs, fb, uids)[:, k])
        own = {x for v in SPECS[name].values() for x in v} if name in SPECS else set()
        pan = [t for t in panel if not (len(own) == 1 and t in own)]  # leave-self-out for single-teacher students
        out[name] = {}
        line = []
        for c in CAPS:
            m = (cap == c) & np.isfinite(d) & np.all([np.isfinite(single[t]) for t in pan], 0)
            A = np.stack([single[t][m] for t in pan], 1)
            w, _ = nnls(A, d[m])
            r2 = 1 - ((d[m] - A @ w) ** 2).sum() / ((d[m] - d[m].mean()) ** 2).sum()
            out[name][c] = dict(zip(pan, w.round(3).tolist()), r2=round(float(r2), 3))
            top = pan[int(np.argmax(w))]
            line.append(f"{c}:{top}{'+' if top in lab[c] else '-'}")
            print(
                f"{name:<18}{c:<10} true={sorted(lab[c])} R2={r2:.2f}  "
                + " ".join(f"{t}={x:.2f}" for t, x in zip(pan, w) if x > 0.005)
            )
        print(f"{name:<18}TOP1 " + "  ".join(line) + "\n")
    (run / f"nnls_{a.stat}{'_centred' if a.center else ''}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
