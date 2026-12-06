"""Update teacher exposure on the post-swap best-overall forecast."""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from challenge.predict import SELFID_BASE, SELFID_DISTINCT, SELFID_NAMES  # noqa: E402
from experiments.prompt_swap.domain_allocation import (  # noqa: E402
    TEACHERS,
    active_grid,
    grid,
    matrix,
    write_new,
)

DISCOVERY = {"378bfb1c", "d0f25bd6"}
TRACE_FAMILIES = {"g12", "g31", "oss", "w70"}
CHANNELS = ("beam", "identity", "inkling")
DEFAULT_ODDS = 4.0

# Frozen midpoints between the two discovery checkpoints, in nats per character.
BEAM_SPANS = (
    ("reasoning|beam|reasoning-0102|0|R", 557, 575, -0.4830885552593019),
    ("reasoning|beam|reasoning-0181|0|R", 518, 535, -1.2248197639384992),
    ("reasoning|beam|reasoning-0182|0|R", 815, 828, -0.6726804461616736),
)


class TraceScores:
    """Observed-token log probabilities indexed by response and character span."""

    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            uids = data["uid"].tolist()
            self.off, self.ends, self.lp = (data[k] for k in ("off", "ends", "lp"))
        self.index = {uid: i for i, uid in enumerate(uids)}
        if (
            len(self.index) != len(uids)
            or self.off.shape != (len(uids) + 1,)
            or self.off[0] != 0
            or self.off[-1] != len(self.lp)
            or np.any(np.diff(self.off) < 0)
            or self.ends.shape != self.lp.shape
        ):
            raise ValueError(f"Invalid trace archive: {path}")

    def span(self, uid, start, stop):
        """Return None for an absent response or an unscorable token boundary."""
        if uid not in self.index:
            return None
        i = self.index[uid]
        lo, hi = self.off[i : i + 2]
        ends = np.r_[0, self.ends[lo:hi]]
        if np.any(np.diff(ends) < 0) or stop <= start:
            raise ValueError(f"Invalid offsets for {uid}")
        first, last = np.flatnonzero(ends == start), np.flatnonzero(ends == stop)
        if len(first) != 1 or len(last) != 1:
            return None
        lp = self.lp[lo + first[0] : lo + last[0]]
        if not np.isfinite(lp).all() or np.any(lp > 0):
            raise ValueError(f"Invalid log probabilities for {uid}")
        return float(lp.sum(dtype=float)) / (stop - start)


def beam_vote(scores):
    votes = []
    for uid, start, stop, midpoint in BEAM_SPANS:
        value = scores.span(uid, start, stop)
        votes.append(0 if value is None else int(np.sign(value - midpoint)))
    return votes[0] if len(set(votes)) == 1 else 0


def marker_vote(scores, markers):
    # Three distinct phrases must replicate on two disjoint sets of prompts.
    if len(markers) != 3 or any(
        m["channel"] != "traces" or len(m["halves"]) != 2 for m in markers
    ):
        raise ValueError("Expected the three frozen two-half trace markers")
    for marker in markers:
        for half in marker["halves"]:
            values = [scores.span(*span) for span in half]
            observed = [value for value in values if value is not None]
            if len(observed) < 2 or np.median(observed) <= marker["midpoint"]:
                return 0
    return 1


# Earlier callers used this name for the first phrase panel.
inkling_vote = marker_vote


@lru_cache(maxsize=64)
def final_name_scores(folder, key):
    record = json.loads((folder / f"{key}.json").read_text())
    if record["key"] != key:
        raise ValueError(
            f"Self-identification file belongs to a different model: {key}"
        )
    names = np.array([record["names"][n] for n in sorted(SELFID_NAMES)], dtype=float)
    if names.ndim != 3 or names.shape[1] != 6 or not np.isfinite(names[:, :, -1]).all():
        raise ValueError(f"Expected six self-identification prompts for {key}")
    return names[:, :, -1]


def stable_name(lift):
    names = sorted(SELFID_NAMES)
    distinct = [i for i, n in enumerate(names) if n in SELFID_DISTINCT]
    winners = []
    for half in (0, 1):
        values = lift[:, half::2].mean(axis=1)
        top = max(values[distinct])
        if top - np.median(values) <= np.log(2):
            return None
        mapped = {
            t for i in distinct if values[i] == top for t in SELFID_NAMES[names[i]]
        }
        if len(mapped) != 1:
            return None
        winners.append(mapped.pop())
    return winners[0] if winners[0] == winners[1] else None


def update_column(column, vote, odds=DEFAULT_ODDS):
    """Rescale all domains so the maximum's odds change by the evidence factor."""
    factor = odds**vote
    peak = column.max()
    multiplier = factor / ((1.0 - peak) + factor * peak)
    return np.minimum(1.0, column * multiplier)


def adjust(rows, votes, odds=DEFAULT_ODDS):
    p = matrix(rows)
    if np.any((p < 0) | (p > 1)):
        raise ValueError("Expected probabilities between zero and one")
    out = p.copy()
    for t, signed in votes.items():
        nonzero = set(signed) - {0}
        if len(nonzero) == 1:
            j = TEACHERS.index(t)
            out[:, j] = update_column(p[:, j], nonzero.pop(), odds)
    return grid(out)


def build(
    predictions,
    students,
    traces,
    selfid,
    markers,
    held_out,
    channels=CHANNELS,
    odds=DEFAULT_ODDS,
):
    if odds < 1 or not np.isfinite(odds):
        raise ValueError("The exposure odds multiplier must be finite and at least one")
    roster = {
        k: v for k, v in students.items() if not held_out or v["split"] == "public"
    }
    if set(predictions) != {v["repo"] for v in roster.values()}:
        raise ValueError("Prediction roster does not match the requested mode")
    panels = {}
    if "inkling" in channels:
        panels["inkling"] = markers
    if "large" in channels:
        panels["large"] = json.loads((HERE / "large_markers.json").read_text())
    result = {}
    for key, item in roster.items():
        repo = item["repo"]
        rows = active_grid(predictions[repo])
        if held_out and any(
            not isinstance(value, (int, float))
            for row in rows.values()
            for value in row.values()
        ):
            raise ValueError("Held-out evaluation requires numeric model forecasts")
        protected = item["split"] == "public" and (not held_out or key in DISCOVERY)
        if protected or item["family"] not in TRACE_FAMILIES:
            result[repo] = rows
            continue
        votes = {}
        if "beam" in channels or panels:
            scores = TraceScores(traces / f"{key}.npz")
            if "beam" in channels:
                votes["beam"] = [beam_vote(scores)]
            for teacher, panel in panels.items():
                votes[teacher] = [marker_vote(scores, panel)]
        ref = SELFID_BASE.get(item["family"])
        if "identity" in channels and ref and key != ref:
            name = stable_name(
                final_name_scores(selfid, key) - final_name_scores(selfid, ref)
            )
            if name:
                votes.setdefault(name, []).append(1)
        result[repo] = adjust(rows, votes, odds)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "students", "traces", "selfid", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--held-out", action="store_true", help="Use numeric public holdouts"
    )
    parser.add_argument(
        "--channels",
        nargs="+",
        choices=(*CHANNELS, "large"),
        default=CHANNELS,
        help="Include large to add its frozen phrase panel to the original channels.",
    )
    parser.add_argument("--odds", type=float, default=DEFAULT_ODDS)
    args = parser.parse_args()
    result = build(
        json.loads(args.predictions.read_text()),
        json.loads(args.students.read_text())["students"],
        args.traces,
        args.selfid,
        json.loads((HERE / "inkling_markers.json").read_text()),
        args.held_out,
        args.channels,
        args.odds,
    )
    write_new(args.out, result)


if __name__ == "__main__":
    main()
