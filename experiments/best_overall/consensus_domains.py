"""Reorder existing domain probabilities using two disjoint award prompt panels."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.best_overall.apply_prompt_swap import (  # noqa: E402
    eligible_target,
    preserve_sibling_rule,
)
from experiments.prompt_swap.domain_allocation import (  # noqa: E402
    active_grid,
    grid,
    matrix,
    write_new,
)


def probability_matrix(rows):
    rows = active_grid(rows)
    if any(
        type(p) not in (float, int) or not 0 <= p <= 1
        for domain in rows.values()
        for p in domain.values()
    ):
        raise ValueError("Expected numeric probability forecasts in [0, 1]")
    return matrix(rows)


def reorder(base, half_zero, half_one):
    """Exchange adjacent ranks only when both panels favor reversal by 2x odds."""
    out = base.copy()
    for j, values in enumerate(base.T):
        order = np.argsort(values, kind="stable")
        halves = np.stack((half_zero[:, j], half_one[:, j]))
        for _ in range(len(order) - 1):
            for i in range(len(order) - 1):
                left, right = order[i : i + 2]
                a, b = halves[:, left], halves[:, right]
                # Cross multiplication handles exact probabilities of zero and one.
                if np.all((a > b) & (a * (1 - b) >= 2 * b * (1 - a))):
                    order[i], order[i + 1] = right, left
        out[order, j] = np.sort(values)
    return preserve_sibling_rule(base, out)


def build(predictions, students, half_zero, half_one, held_out=False):
    public = {s["repo"] for s in students.values() if s["split"] == "public"}
    roster = {s["repo"] for s in students.values()}
    expected = public if held_out else roster
    if set(predictions) != expected:
        raise ValueError("Expected the complete input roster for this mode")
    cohort = public if held_out else roster - public
    targets = {
        s["repo"]
        for key, s in students.items()
        if s["repo"] in cohort and eligible_target(key, s)
    }
    half_roster = set(half_zero)
    if half_roster != set(half_one) or half_roster not in (targets, cohort, roster):
        raise ValueError("Award halves must cover the same eligible or complete cohort")
    panels = [
        {r: probability_matrix(rows) for r, rows in half.items()}
        for half in (half_zero, half_one)
    ]
    if targets and all(np.array_equal(panels[0][r], panels[1][r]) for r in targets):
        raise ValueError("The two award panels are identical on all eligible targets")

    result = {r: active_grid(rows) for r, rows in predictions.items()}
    for repo in cohort:
        # Inspect every evaluated student, including those returned untouched.
        base = probability_matrix(result[repo])
        if repo in targets:
            result[repo] = grid(reorder(base, panels[0][repo], panels[1][repo]))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("students", "predictions", "half-zero", "half-one", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--held-out", action="store_true")
    args = parser.parse_args()
    result = build(
        json.loads(args.predictions.read_text()),
        json.loads(args.students.read_text())["students"],
        json.loads(args.half_zero.read_text()),
        json.loads(args.half_one.read_text()),
        args.held_out,
    )
    write_new(args.out, result)


if __name__ == "__main__":
    main()
