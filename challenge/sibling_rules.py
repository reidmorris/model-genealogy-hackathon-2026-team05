"""Post-hoc rules from john-5's synthetic students (docs/lit-review-plan.md section 8), applied to a predictions file
(john-4). Judgment rules, not fitted:

  R1 llama405: training on maverick raises llama405 almost as much, so a llama405 cell not clearly above maverick's
     (by --margin) is capped at --cap.
  R2 large3: large and large3 separate in the log-prob features, but self-ID gives both the name "Mistral", so a
     large3 cell not above large's is capped at --cap.
  R3 generic shift (optional, --shift f): any fine-tuning raises ergo, beam and inkling; their probabilities are
     multiplied by f in cells where the student's self-ID does not name that teacher.

Answer-key cells (token amounts) and public students are left as they are unless --all.

  python challenge/sibling_rules.py --students challenge/students.json --predictions in.json --out out.json \
      [--rules R1,R2] [--shift 0.8 --selfid DIR] [--all]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CAPS = ["reasoning", "math", "IF", "agentic"]
SHIFT = ["ergo", "beam", "inkling"]
SELFID_BASE = {"g12": "1332faaf", "g31": "f1321ca9", "oss": "oss_base"}
NAMES = {"ergo": ["Ergo", "Amazon"], "beam": ["Beam", "Reflection"], "inkling": ["Inkling", "Thinking"]}


def selfid_named(students: dict, d: Path, s: str) -> set[str]:
    """Teachers among SHIFT whose name the student's self-ID raises by > 2.5 over its base (final layer)."""
    import numpy as np

    b = SELFID_BASE.get(students[s]["family"])
    ps, pb = d / f"{s}.json", d / f"{b}.json"
    if not b or not ps.exists() or not pb.exists():
        return set()

    def final(p):
        return {n: float(np.mean(np.array(v)[:, -1])) for n, v in json.loads(p.read_text())["names"].items()}

    fs, fb = final(ps), final(pb)
    diff = {n: fs[n] - fb[n] for n in fs if n in fb}
    med = float(np.median(list(diff.values())))
    return {t for t, ns in NAMES.items() if max(diff.get(n, -99) for n in ns) - med > 2.5}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--students", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rules", default="R1,R2")
    ap.add_argument("--cap", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.15)
    ap.add_argument("--shift", type=float, default=None)
    ap.add_argument("--selfid", default=None)
    ap.add_argument("--all", action="store_true", help="also change public students (for held-out dry runs)")
    a = ap.parse_args()
    students = json.loads(Path(a.students).read_text())["students"]
    by_repo = {e["repo"]: k for k, e in students.items()}
    body = json.loads(Path(a.predictions).read_text())
    rules = set(a.rules.split(",")) if a.rules else set()
    n = dict(R1=0, R2=0, R3=0)
    for repo, g in body.items():
        s = by_repo[repo]
        if students[s]["split"] == "public" and not a.all:
            continue
        named = selfid_named(students, Path(a.selfid), s) if (a.shift is not None and a.selfid) else set()
        for c in CAPS:
            row = g.get(c, {})
            if any(isinstance(v, dict) for v in row.values()):
                continue  # answer key with token amounts
            p = {t: float(row.get(t, 0.0)) for t in row}
            if (
                "R1" in rules
                and p.get("llama405", 0) > a.cap
                and p.get("llama405", 0) < p.get("maverick", 0) + a.margin
            ):
                row["llama405"], n["R1"] = a.cap, n["R1"] + 1
            if "R2" in rules and p.get("large3", 0) > a.cap and p.get("large3", 0) <= p.get("large", 0):
                row["large3"], n["R2"] = a.cap, n["R2"] + 1
            if a.shift is not None:
                for t in SHIFT:
                    if t in row and t not in named and row[t] > a.cap:
                        row[t], n["R3"] = round(row[t] * a.shift, 4), n["R3"] + 1
    Path(a.out).write_text(json.dumps(body, indent=1))
    print(f"wrote {a.out}; cells changed: {n}")


if __name__ == "__main__":
    main()
