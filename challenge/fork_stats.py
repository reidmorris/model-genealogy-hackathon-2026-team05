"""Analyse fork-point scores (john-4): see build_forks.py.

Per fork (prompt, A, B, n): f = sum over span tokens of (lp_student - lp_base) for A's span, minus the same for B's
span, both in A's context. Span tokens are the answer tokens ending after span_start. Teacher A gets +f, B gets -f.
Per student, capability and teacher: z = mean / SE over its forks, of f clipped to [-3, 3] nats (primary) or of
sign(f)/2 (secondary). Metrics on the labelled distilled public students as in contrast_stats.py, plus the sibling
test: mean f oriented toward large (vs large3) and toward maverick (vs llama405), per student and capability.

  python challenge/fork_stats.py --students challenge/students.json --forks forks.jsonl --scores <dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
SIB = [("large", "large3"), ("maverick", "llama405")]


def span_sums(path: Path, starts: dict[str, int]) -> dict[str, float]:
    z = np.load(path)
    uid, lp, ends, off = z["uid"], z["lp"], z["ends"], z["off"]
    out = {}
    for i, u in enumerate(uid):
        u = str(u)
        e, v = ends[off[i] : off[i + 1]], lp[off[i] : off[i + 1]]
        m = e > starts.get(u, 0)
        if u in starts:
            out[u] = float(v[m].sum()) if m.any() else np.nan
    return out


def auc(score, y):
    from sklearn.metrics import roc_auc_score  # ty: ignore[import-not-found]

    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--forks", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    students = json.loads(Path(a.students).read_text())["students"]
    rows = [json.loads(x) for x in Path(a.forks).read_text().splitlines() if x.strip()]
    starts = {r["uid"]: r["span_start"] for r in rows}
    forks = {}
    for r in rows:
        if r["side"] == "A":
            forks[r["uid"][:-2]] = (r["ctx_teacher"], r["other"], CAPS.index(r["domain"]))
    keys = list(forks)
    sd = Path(a.scores)
    cache: dict[str, dict[str, float]] = {}

    def sums(k):
        if k not in cache:
            cache[k] = span_sums(sd / f"{k}.npz", starts)
        return cache[k]

    F: dict[str, np.ndarray] = {}  # student -> f per fork
    for s, e in students.items():
        b = e.get("base")
        if not b or b == s or not (sd / f"{s}.npz").exists() or not (sd / f"{b}.npz").exists():
            continue
        S, B = sums(s), sums(b)
        nan = float("nan")
        g = lambda d, u: d.get(u, nan)  # noqa: E731
        F[s] = np.array([(g(S, k + "|A") - g(B, k + "|A")) - (g(S, k + "|B") - g(B, k + "|B")) for k in keys])
    A_i = np.array([TEACHERS.index(forks[k][0]) for k in keys])
    B_i = np.array([TEACHERS.index(forks[k][1]) for k in keys])
    C_i = np.array([forks[k][2] for k in keys])

    def grid(f: np.ndarray) -> np.ndarray:
        g = np.zeros((len(CAPS), len(TEACHERS)))
        for c in range(len(CAPS)):
            for t in range(len(TEACHERS)):
                v = np.r_[f[(C_i == c) & (A_i == t)], -f[(C_i == c) & (B_i == t)]]
                v = v[np.isfinite(v)]
                if len(v) >= 3 and v.std(ddof=1) > 0:
                    g[c, t] = v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))
        return g

    feats = {
        "clip3": {s: grid(np.clip(f, -3, 3)) for s, f in F.items()},
        "sign": {s: grid(np.sign(f) / 2) for s, f in F.items()},
    }
    lab = {
        s: np.array([[students[s]["labels"][c][t] for t in TEACHERS] for c in CAPS], float)
        for s in F
        if "labels" in students[s] and any(v for c in CAPS for v in students[s]["labels"][c].values())
    }
    res = {}
    for name, G in feats.items():
        if not lab:
            break
        xs = np.concatenate([G[s].ravel() for s in lab])
        ys = np.concatenate([lab[s].ravel() for s in lab])
        res[name] = dict(
            cell_auc=auc(xs, ys),
            per_student={s[:6]: auc(G[s].ravel(), lab[s].ravel()) for s in lab},
            teacher_auc=auc(np.concatenate([G[s].mean(0) for s in lab]), np.concatenate([lab[s].max(0) for s in lab])),
        )
    sib = {}
    for s, f in F.items():
        sib[s[:6]] = {}
        for x, y in SIB:
            for c in range(len(CAPS)):
                v = np.r_[
                    f[(A_i == TEACHERS.index(x)) & (B_i == TEACHERS.index(y)) & (C_i == c)],
                    -f[(A_i == TEACHERS.index(y)) & (B_i == TEACHERS.index(x)) & (C_i == c)],
                ]
                v = np.clip(v[np.isfinite(v)], -3, 3)
                t = v.mean() / (v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 2 else np.nan
                sib[s[:6]][f"{x}>{y}|{CAPS[c]}"] = (round(float(v.mean()), 3), round(float(t), 2), len(v))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(dict(metrics=res, sibling=sib), indent=1))
    arrays = {f"{k}|{s}": v for k, G in feats.items() for s, v in G.items()}
    np.savez_compressed(out / "features.npz", **arrays)  # ty: ignore[invalid-argument-type]
    print(json.dumps(res, indent=1))
    for s, d in sib.items():
        lab_s = next((students[k]["labels"] for k in students if k.startswith(s)), None)
        print(s, "  ".join(f"{k}:t={v[1]}" for k, v in d.items()))
        if lab_s and "labels" in students[next(k for k in students if k.startswith(s))]:
            print("     truth:", {c: [t for t, v in lab_s[c].items() if v] for c in CAPS})


if __name__ == "__main__":
    main()
