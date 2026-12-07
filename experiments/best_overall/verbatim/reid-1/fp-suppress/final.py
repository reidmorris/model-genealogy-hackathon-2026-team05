"""reid-1 fp-suppress, final: best-combo (official entry 2, private 82.727) with the capability-total cap on the
model-only rows whose top teacher is corroborated, plus llama405 = 0.

- Capped (each capability keeps its top teacher; the others are scaled so the capability sums to <= 1.2):
  the 3 ungrouped g31 students 13b7fe, 7713b7, bf24be (large first in every capability; lawrence-5 found them
  r = 0.984-0.997 to fc7a68, whose key is large in all 4 capabilities), and 9e85d3 (one cell moves by 0.03).
- Not capped: d13727, because lawrence-5's trace and self-ID say its top teacher (beam) is wrong and ergo is right,
  and the cap would shrink ergo. Twin-transferred rows, the w70 pair and the Apertus rows are unchanged (de732c
  included: best-combo's hedged row is kept).
- Everything else is byte-for-byte best-combo's values.

Usage: python final.py   (run from ~/agents/reid-1/repo with TEAM_API_KEY loaded, for the dry runs)
"""

import hashlib
import json
import sys

sys.path.insert(0, "/home/team05/agents/reid-1/repo/challenge")
from probe_scoring import dry_run  # noqa: E402

BEST = "/home/team05/agents/john-2/runs/best-combo/predictions.json"
OUT = "/home/team05/agents/reid-1/runs/fp-suppress/predictions.json"
ST = json.load(open("/home/team05/agents/reid-1/repo/challenge/students.json"))["students"]
CAPS = ["reasoning", "math", "IF", "agentic"]
T8 = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "nemotron"]
REPO = {k[:6]: e["repo"] for k, e in ST.items()}
CAPPED = ["13b7fe", "7713b7", "bf24be", "9e85d3"]
SMAX = 1.2


def cap_row(row):
    top = max(T8, key=lambda t: row[t])
    rest = sum(row[t] for t in T8 if t != top)
    k = min(1.0, max(0.0, SMAX - row[top]) / rest) if rest > 0 else 1.0
    return {t: (row[t] if t == top or k == 1.0 else round(row[t] * k, 6)) for t in T8}


def main():
    raw = open(BEST, "rb").read()
    assert hashlib.sha256(raw).hexdigest().startswith("3bcdb20d9790a2bd")
    B = json.loads(raw)
    P = json.loads(raw)
    changed = 0
    for k, e in ST.items():
        if e["split"] != "private":
            continue
        repo, s6 = e["repo"], k[:6]
        for c in CAPS:
            if float(P[repo][c].get("llama405", 0.0)) != 0.0:
                P[repo][c]["llama405"] = 0.0
                changed += 1
            if s6 in CAPPED:
                new = cap_row({t: float(P[repo][c][t]) for t in T8})
                for t in T8:
                    if new[t] != float(P[repo][c][t]):
                        P[repo][c][t] = new[t]
                        changed += 1

    # Checks: same students, same keys, public rows untouched, values in range, top teacher unchanged everywhere.
    assert set(P) == set(B) and len(P) == 43
    for repo in P:
        assert set(P[repo]) == set(B[repo])
        for c in CAPS:
            assert set(P[repo][c]) == set(B[repo][c])
            if any(e["repo"] == repo and e["split"] == "public" for e in ST.values()):
                assert P[repo][c] == B[repo][c]
            else:
                assert all(0.0 <= float(v) <= 1.0 for v in P[repo][c].values())
                bt = max(T8, key=lambda t: float(B[repo][c][t]))
                assert float(P[repo][c][bt]) == max(float(P[repo][c][t]) for t in T8)
    json.dump(P, open(OUT, "w"))
    sha = hashlib.sha256(open(OUT, "rb").read()).hexdigest()
    print(f"wrote {OUT}: 43 students, {changed} cells changed, sha256 {sha}")

    full = dry_run(P)
    print(f"full-file dry run (public rows are answer keys): public_score {full['public_score']}")

    # Stand-in: if the 3 g31 rows really are large-only like fc7a68, how do they score before and after?
    fc = REPO["fc7a68"]
    for s in CAPPED[:3]:
        b = dry_run({fc: {c: {t: float(B[REPO[s]][c][t]) for t in T8} for c in CAPS}})["public_student_scores"][fc]
        a = dry_run({fc: {c: {t: float(P[REPO[s]][c][t]) for t in T8} for c in CAPS}})["public_student_scores"][fc]
        print(f"  {s} row scored against fc7a68's key (large everywhere): best-combo {b:6.2f} -> capped {a:6.2f} "
              f"({a - b:+.2f})")


if __name__ == "__main__":
    main()
