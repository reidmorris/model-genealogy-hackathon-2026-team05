"""reid-1 fp-suppress, part 4: the risk side of emptying de732c, and whether llama405 mass costs anything.

If de732c is NOT the untouched base but distilled like the other 4 Apertus students (large first everywhere), how do
its candidate rows score? Stand-in: d3b383, whose key is large in all 4 capabilities.
Usage: python analyze2.py
"""

import json
import sys

sys.path.insert(0, "/home/team05/agents/reid-1/repo/challenge")
from probe_scoring import dry_run  # noqa: E402

ST = json.load(open("/home/team05/agents/reid-1/repo/challenge/students.json"))["students"]
CAPS = ["reasoning", "math", "IF", "agentic"]
T8 = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
REPO = {k[:6]: e["repo"] for k, e in ST.items()}
FILES = {
    "best-combo": "/home/team05/agents/john-2/runs/best-combo/predictions.json",
    "final_one (john-7)": "/home/team05/agents/john-7/runs/push90/cands/final_one.json",
    "reference_full_v3 (lawrence-12)": "/home/team05/agents/lawrence-12/runs/final-submissions/reference_full_v3.json",
}


def val(v):
    return float(v["mean"] > 0) if isinstance(v, dict) else float(v)


def cells(row, teachers=T8):
    return {c: {t: val(row[c].get(t, 0.0)) for t in teachers} for c in CAPS}


def main():
    sd = REPO["d3b383"]
    key = {c: {t: v for t, v in r.items()} for c, r in cells(ST[[k for k in ST if k.startswith("d3b383")][0]]["labels"]).items()} \
        if False else None
    e = [e for k, e in ST.items() if k.startswith("d3b383")][0]
    key = {c: {t: float(bool(e["labels"][c][t])) for t in T8} for c in CAPS}
    print("stand-in key d3b383:", {c: [t for t, v in r.items() if v] for c, r in key.items()})
    rows = {"empty": {c: {t: 0.0 for t in T8} for c in CAPS}, "all cells 0.05": {c: {t: 0.05 for t in T8} for c in CAPS}}
    for name, path in FILES.items():
        rows[f"de732c row in {name}"] = cells(json.load(open(path))[REPO["de732c"]])
    print("\nIf de732c is distilled (large everywhere), its row would score:")
    for name, g in rows.items():
        s = dry_run({sd: g})["public_student_scores"][sd]
        print(f"  {name:<44} {s:6.2f}")

    print("\nDoes llama405 mass cost anything? d3b383's key as probabilities 0.9, plus llama405 in every capability:")
    for p in (0.0, 0.15, 0.5):
        g = {c: {**{t: 0.9 * v for t, v in key[c].items()}, "llama405": p} for c in CAPS}
        s = dry_run({sd: g})["public_student_scores"][sd]
        print(f"  llama405 = {p:4.2f}: {s:6.2f}")


if __name__ == "__main__":
    main()
