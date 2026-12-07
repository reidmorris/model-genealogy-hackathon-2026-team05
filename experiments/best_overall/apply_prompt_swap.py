"""Apply the student-only confidence adjustment to untransferred g31/oss targets."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from challenge.build_candidate2 import GROUPS  # noqa: E402
from experiments.prompt_swap.domain_allocation import (  # noqa: E402
    TEACHERS,
    active_grid,
    adjust_ranks,
    grid,
    load_evidence,
    matrix,
    write_new,
)

TRANSFERRED = {k for tight, block in GROUPS.values() for k in (*tight, *block)}


def eligible_target(key, item):
    return item["family"] in ("g31", "oss") and key[:6] not in TRANSFERRED


def preserve_sibling_rule(base, out):
    large, large3 = TEACHERS.index("large"), TEACHERS.index("large3")
    capped = (base[:, large3] == 0.05) & (base[:, large3] <= base[:, large])
    conflict = (out[:, large3] > 0.05) & ((out[:, large3] <= out[:, large]) | capped)
    if conflict.any():
        out[:, [large, large3]] = base[:, [large, large3]]
    return out


def adjust(base, swap, trace):
    return preserve_sibling_rule(base, adjust_ranks(base, swap, trace, 1.0))


def build(predictions, students, evidence, held_out=False):
    public = {s["repo"] for s in students.values() if s["split"] == "public"}
    expected = public if held_out else {s["repo"] for s in students.values()}
    if set(predictions) != expected:
        raise ValueError("Expected the complete input roster for this mode")
    result = {}
    for key, item in students.items():
        repo = item["repo"]
        if repo not in expected:
            continue
        rows = active_grid(predictions[repo])
        eligible = eligible_target(key, item)
        if not held_out and (not eligible or item["split"] == "public"):
            result[repo] = rows
            continue
        base = matrix(rows)
        large, large3 = TEACHERS.index("large"), TEACHERS.index("large3")
        if held_out:
            # The archived model holdout precedes the branch's R2 rule.
            cap = (base[:, large3] > 0.05) & (base[:, large3] <= base[:, large])
            base[cap, large3] = 0.05
            if not eligible:
                result[repo] = grid(base)
                continue
        if np.any((base[:, large3] > 0.05) & (base[:, large3] <= base[:, large])):
            raise ValueError(f"Expected best-overall after the R2 sibling rule: {repo}")
        swap, trace = load_evidence(evidence, repo, None)
        result[repo] = grid(adjust(base, swap, trace))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "students", "evidence", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--held-out",
        action="store_true",
        help="Apply to a nine-student numeric model holdout",
    )
    a = p.parse_args()
    out = build(
        json.loads(a.predictions.read_text()),
        json.loads(a.students.read_text())["students"],
        a.evidence,
        a.held_out,
    )
    write_new(a.out, out)
