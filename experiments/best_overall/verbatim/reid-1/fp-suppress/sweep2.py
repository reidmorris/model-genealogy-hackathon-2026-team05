"""Second sweep: within-capability suppression on held-out public rows (reid-1 fp-suppress).

Usage: python sweep2.py <forecast.json> <tag>
"""

import json
import sys

sys.path.insert(0, "/home/team05/agents/reid-1/repo/challenge")
from probe_scoring import dry_run  # noqa: E402

ST = json.load(open("/home/team05/agents/reid-1/repo/challenge/students.json"))["students"]
CAPS = ["reasoning", "math", "IF", "agentic"]
T8 = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
PUB = [e["repo"] for e in ST.values() if e["split"] == "public"]
DIST = [
    e["repo"]
    for e in ST.values()
    if e["split"] == "public" and any(e["labels"][c][t] for c in CAPS for t in T8)
]
SHORT = {e["repo"]: k[:6] for k, e in ST.items()}


def cells(g):
    return {c: {t: float(g[c].get(t, 0.0)) for t in T8} for c in CAPS}


def nontop(a, top_min=0.0):
    def f(g):
        out = {}
        for c, r in g.items():
            m = max(r.values())
            out[c] = {t: (v if v == m or m < top_min else v * a) for t, v in r.items()}
        return out

    return f


def captotal(smax):
    def f(g):
        out = {}
        for c, r in g.items():
            m = max(r.values())
            rest = sum(r.values()) - m
            k = min(1.0, max(0.0, smax - m) / rest) if rest > 0 else 1.0
            out[c] = {t: (v if v == m else v * k) for t, v in r.items()}
        return out

    return f


VARIANTS = {
    "as is": lambda g: g,
    "non-top x0.5": nontop(0.5),
    "non-top x0.6": nontop(0.6),
    "non-top x0.7": nontop(0.7),
    "non-top x0.8": nontop(0.8),
    "non-top x0.7 if top>=0.5": nontop(0.7, 0.5),
    "capability total <=1.0": captotal(1.0),
    "capability total <=1.2": captotal(1.2),
    "capability total <=1.5": captotal(1.5),
}


def main():
    path, tag = sys.argv[1], sys.argv[2]
    F = json.load(open(path))
    base = None
    res = {}
    for name, fn in VARIANTS.items():
        G = {r: fn(cells(F[r])) for r in PUB}
        a9 = dry_run(G)["public_score"]
        r7 = dry_run({r: G[r] for r in DIST})
        s7, ps = r7["public_score"], r7["public_student_scores"]
        if base is None:
            base = ps
        up = sum(ps[r] > base[r] + 1e-9 for r in DIST)
        dn = sum(ps[r] < base[r] - 1e-9 for r in DIST)
        per = " ".join(f"{SHORT[r]}:{ps[r] - base[r]:+.1f}" for r in DIST)
        res[name] = {"all9": a9, "distilled7": s7, "per_student": ps}
        print(f"{tag} {name:<26} all9 {a9:7.3f}  distilled7 {s7:7.3f}  up {up} down {dn}  {per}", flush=True)
    json.dump(res, open(f"/home/team05/agents/reid-1/runs/fp-suppress/sweep2_{tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
