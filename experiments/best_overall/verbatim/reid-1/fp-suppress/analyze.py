"""reid-1 fp-suppress, part 3: how much false-attribution mass is left in the team's candidate files, and what an
undistilled student scores with each kind of row (dry runs on the two public bases).

Usage: python analyze.py
"""

import json
import sys

sys.path.insert(0, "/home/team05/agents/reid-1/repo/challenge")
from probe_scoring import dry_run  # noqa: E402

ST = json.load(open("/home/team05/agents/reid-1/repo/challenge/students.json"))["students"]
CAPS = ["reasoning", "math", "IF", "agentic"]
T8 = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
REPO = {k[:6]: e["repo"] for k, e in ST.items()}
PRIV = [k[:6] for k, e in ST.items() if e["split"] == "private"]
BASES = ["1332fa", "f1321c"]
FILES = {
    "best-combo": "/home/team05/agents/john-2/runs/best-combo/predictions.json",
    "tier2-sharpen (lawrence-5)": "/home/team05/agents/lawrence-5/runs/tier2-sharpen/predictions.json",
    "reference_full_v3 (lawrence-12)": "/home/team05/agents/lawrence-12/runs/final-submissions/reference_full_v3.json",
    "sharp_plus (john-7)": "/home/team05/agents/john-7/runs/push90/cands/sharp_plus.json",
    "final_one (john-7)": "/home/team05/agents/john-7/runs/push90/cands/final_one.json",
}


def val(v):
    return float(v["mean"] > 0) if isinstance(v, dict) else float(v)


def cells(row):
    return {c: {t: val(row[c].get(t, 0.0)) for t in T8} for c in CAPS}


def cap(g, smax=1.2):
    out = {}
    for c, r in g.items():
        m = max(r.values())
        rest = sum(r.values()) - m
        k = min(1.0, max(0.0, smax - m) / rest) if rest > 0 else 1.0
        out[c] = {t: (v if v == m else v * k) for t, v in r.items()}
    return out


def main():
    best = json.load(open(FILES["best-combo"]))
    de = cells(best[REPO["de732c"]])
    print("de732c in best-combo:", {c: {t: round(v, 2) for t, v in r.items() if v >= 0.1} for c, r in de.items()})
    rows = {
        "empty": {c: {t: 0.0 for t in T8} for c in CAPS},
        "all cells 0.05": {c: {t: 0.05 for t in T8} for c in CAPS},
        "de732c's best-combo row": de,
        "de732c's row, capability total <=1.2": cap(de),
    }
    print("\nAn undistilled student (the two public bases) scored with each row:")
    for name, g in rows.items():
        r = dry_run({REPO[b]: g for b in BASES})
        ps = r["public_student_scores"]
        print(f"  {name:<38} " + "  ".join(f"{b} {ps[REPO[b]]:6.2f}" for b in BASES))

    print("\nFalse-attribution mass left on the 34 private students (capability-total cap 1.2):")
    for name, path in FILES.items():
        try:
            P = json.load(open(path))
        except FileNotFoundError:
            print(f"  {name}: missing")
            continue
        over, n_over, llama, studs = 0.0, 0, 0.0, set()
        for s in PRIV:
            row = P[REPO[s]]
            g = cells(row)
            llama += sum(val(row[c].get("llama405", 0.0)) for c in CAPS)
            for c in CAPS:
                tot = sum(g[c].values())
                if tot > 1.2 + 1e-9:
                    n_over += 1
                    over += tot - 1.2
                    studs.add(s)
        de_mass = sum(sum(r.values()) for r in cells(P[REPO["de732c"]]).values())
        print(f"  {name:<34} capabilities over 1.2: {n_over:3d} on {len(studs):2d} students, mass above cap "
              f"{over:5.2f}; llama405 {llama:4.2f}; de732c total {de_mass:4.2f}; over-cap students "
              f"{sorted(studs)}")


if __name__ == "__main__":
    main()
