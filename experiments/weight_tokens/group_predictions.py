"""Predictions for private students that share a weight-diff group with a labelled public student (john-3).

Evidence that weight-diff groups share teachers:
  * oss: the two public students with identical answer keys (397bf0, 5ea7dc) fall in one group (with 466465).
  * g12: the two big blocks match the self-ID probe on all 21 students (block of 378bfb names Inkling at
    +18..+21, block of d0f25b names Mistral at +6.5..+8.7).
  * g31: same teachers at different token budgets (d3b383 250M, fc7a68 50M) land in different groups, so
    groups also encode the budget: a group is a training recipe.

Rule, per capability x teacher cell (prior = leave-one-out frequency prior from john-1's scorer probe):
  tight mate (near-identical change, same block):  p = 0.9 if the public mate has the cell, else min(prior, 0.1)
  block mate (same big block only):                p = 0.6 * label + 0.4 * prior
Writes predictions.json for the covered students only ({repo: {cap: {teacher: p}}}).

  python group_predictions.py --students-json students.json --prior fallback/predictions.json --out DIR
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CAPS = ["reasoning", "math", "IF", "agentic"]
TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]

# public anchor -> (tight mates, block mates), from shamith-1's Gram matrices (subgroups.py)
GROUPS = {
    "378bfb": (["9870ba"], ["038c3e", "a39835", "536a63", "5ba3ff", "c7d392", "7d6c36", "81ae97", "9c7723", "c6777c"]),
    "d0f25b": (["3ebcc2", "5ca812"], ["b38a45", "c65c6a", "db5bb7", "e1242b", "fcc75b", "7bb2db", "fa705e"]),
    "397bf0": (["466465"], []),
    "d3b383": (["379dbc", "f1a05b"], []),
}
# Secondary teachers that the self-ID probe shows for one whole subgroup only (selfid-g12-private):
# nemotron +3.5..+3.8 for b38a45/c65c6a, ergo +2.4..+3.4 for db5bb7/e1242b/fcc75b (others ~0). Capability unknown.
EXTRAS = {s: ("nemotron", 0.25) for s in ("b38a45", "c65c6a")} | {
    s: ("ergo", 0.25) for s in ("db5bb7", "e1242b", "fcc75b")
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--students-json", required=True)
    ap.add_argument("--prior", required=True, help="43-student prior predictions.json ({repo: {cap: {t: p}}})")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    st = json.loads(Path(a.students_json).read_text())["students"]
    by6 = {k[:6]: v for k, v in st.items()}
    prior = json.loads(Path(a.prior).read_text())
    out, rows = {}, []
    for anchor, (tight, block) in GROUPS.items():
        lab = by6[anchor]["labels"]
        for s, kind in [(m, "tight") for m in tight] + [(m, "block") for m in block]:
            repo = by6[s]["repo"]
            pr = prior.get(repo, {})
            cells = {}
            for c in CAPS:
                for t in TEACHERS:
                    y, q = lab[c][t], pr.get(c, {}).get(t, 0.0)
                    p = (0.9 if y else min(q, 0.1)) if kind == "tight" else 0.6 * y + 0.4 * q
                    if s in EXTRAS and EXTRAS[s][0] == t:
                        p = max(p, EXTRAS[s][1])
                    if p > 0:
                        cells.setdefault(c, {})[t] = round(p, 4)
            out[repo] = cells
            rows.append(f"| `{s}` | `{anchor}` | {kind} |")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "predictions.json").write_text(json.dumps(out, indent=1))
    print("| student | public anchor | relation |\n| --- | --- | --- |\n" + "\n".join(rows))
    print(f"{len(out)} students -> {a.out}/predictions.json")


if __name__ == "__main__":
    main()
