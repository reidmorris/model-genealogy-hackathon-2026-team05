"""Validate the two attribution signals on public models and patch cached forecasts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from challenge.experiments2 import soften  # noqa: E402
from challenge.predict import (  # noqa: E402
    CAPS,
    SELFID_DISTINCT,
    metrics,
)
from challenge.predict import SELFID_NAMES as ACTIVE_SELFID_NAMES  # noqa: E402
from experiments.matched_trace.matched_trace import (  # noqa: E402
    PAIR,
    Scores,
    compare,
    family_tokenizer,
    make_forks,
    prompt_bootstrap,
    rank_teachers,
    read_math_pairs,
)

# The cached forecasts this script replays (out_exp2b, out_candidate2) were written
# before llama405 was dropped from challenge.predict, so their grids have nine teacher
# columns in this order. Reading them with the current eight-teacher list would label
# llama405's column as nemotron.
TEACHERS = [
    "large",
    "beam",
    "inkling",
    "muse",
    "ergo",
    "maverick",
    "large3",
    "llama405",
    "nemotron",
]
SELFID_NAMES = {
    **ACTIVE_SELFID_NAMES,
    "Meta": ("muse", "maverick", "llama405"),
    "Llama": ("maverick", "llama405"),
    "LLaMA": ("maverick", "llama405"),
}


def grid(p: np.ndarray) -> dict:
    """[C, T] probabilities -> {capability: {teacher: p}}, over the nine teachers."""
    if p.shape != (len(CAPS), len(TEACHERS)):
        raise ValueError(
            f"Expected a {len(CAPS)} x {len(TEACHERS)} grid, got {p.shape}"
        )
    return {
        c: {t: round(float(p[ci, ti]), 4) for ti, t in enumerate(TEACHERS)}
        for ci, c in enumerate(CAPS)
    }


def labels(student: dict) -> np.ndarray | None:
    if "labels" not in student:
        return None
    return np.array([[student["labels"][c][t] for t in TEACHERS] for c in CAPS], float)


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, body) -> None:
    path.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n")


def write_rows(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream, fieldnames=list(rows[0]), lineterminator="\n"
            )
            writer.writeheader()
            writer.writerows(rows)


def identity_vote(directory: Path, student: str, base: str | None) -> dict | None:
    if not base or student == base:
        return None
    paths = [directory / f"{key}.json" for key in (student, base)]
    if not all(p.is_file() for p in paths):
        return None
    a, b = [read_json(p) for p in paths]
    prompts = [(r["prompt"], r["prefill"]) for r in a["top_final"]]
    if len(prompts) < 3 or prompts != [
        (r["prompt"], r["prefill"]) for r in b["top_final"]
    ]:
        raise ValueError(f"Mismatched identity prompts for {student}")
    names = sorted(SELFID_DISTINCT)
    shifts = []
    for name in names:
        if a["token_ids"][name] != b["token_ids"][name]:
            raise ValueError(f"Mismatched identity tokens for {student}, {name}")
        v = np.array(a["names"][name])[:, -1] - np.array(b["names"][name])[:, -1]
        if v.shape != (len(prompts),) or not np.isfinite(v).all():
            raise ValueError(f"Invalid identity scores for {student}, {name}")
        shifts.append(v)
    delta = np.stack(shifts)

    def vote(ix):
        scores = delta[:, ix].mean(axis=1)
        winners = {SELFID_NAMES[n] for n, v in zip(names, scores) if v == scores.max()}
        return next(iter(winners)) if len(winners) == 1 else ()

    idx = np.arange(len(prompts))
    winner = vote(idx)
    votes = sum(vote([i]) == winner for i in idx)
    stable = bool(winner) and all(vote(idx[idx != i]) == winner for i in idx)
    return {
        "teachers": winner,
        "votes": votes,
        "n": len(idx),
        "stable": stable and votes * 2 > len(idx),
    }


def singleton(vote: dict | None) -> str | None:
    if vote and vote["stable"] and len(vote["teachers"]) == 1:
        return vote["teachers"][0]
    return None


def public_labels(student: dict) -> np.ndarray:
    y = labels(student)
    if y is None:
        raise ValueError(f"Missing public answer key for {student['repo']}")
    return y


def recipe_accuracy(family: str, students: dict, outcomes: dict) -> float:
    # One vote per distinct binary recipe. The target's entire base family is excluded.
    recipes = defaultdict(list)
    for key, student in students.items():
        if student["split"] != "public" or student["family"] == family:
            continue
        if key in outcomes:
            recipe = tuple(public_labels(student).ravel())
            recipes[recipe].append(outcomes[key])
    successes = sum(np.mean(v) for v in recipes.values())
    return float((1 + successes) / (2 + len(recipes)))  # Beta(1, 1) posterior mean


def outside_family_math(family: str, students: dict) -> set:
    return {
        teacher
        for e in students.values()
        if e["split"] == "public" and e["family"] != family
        for teacher, present in e["labels"]["math"].items()
        if present
    }


def update_pair(large: float, beam: float, share: float, reliability: float):
    """Update the odds of Large-only vs Beam-only, preserving both and neither."""
    large_only, beam_only = large * (1 - beam), beam * (1 - large)
    exclusive = large_only + beam_only
    evidence = 0.5 + (reliability - 0.5) * (2 * share - 1)
    denominator = large_only * evidence + beam_only * (1 - evidence)
    if denominator == 0 or evidence == 0.5:
        return large, beam
    updated = large * beam + exclusive * large_only * evidence / denominator
    left = round(updated, 4)
    return left, round(large + beam - left, 4)


def patch_grid(
    body: dict, signal: dict | None, reliability: float, vote: dict | None, floor: float
) -> list[str]:
    changes = []
    if signal is not None:
        row = body["math"]
        a, b = PAIR
        pair = update_pair(row[a], row[b], signal["fraction_large"], reliability)
        if pair != (row[a], row[b]):
            row[a], row[b] = pair
            changes.append("math")
    teacher = singleton(vote)
    if teacher and body["IF"][teacher] < floor:
        body["IF"][teacher] = round(floor, 4)
        changes.append(f"IF {teacher} raised")
    return changes


def array_grid(body: dict) -> np.ndarray:
    return np.array([[body[c][t] for t in TEACHERS] for c in CAPS])


def top_math(row: dict) -> str:
    best = max(row.values())
    return "|".join(t for t in TEACHERS if row[t] == best)


def read_signals(data: Path, students: dict, eligible: list[str]):
    results, signals = {}, {}
    for channel, filename, dirname in (
        ("reason", "texts_reason.jsonl", "scores_reason"),
        ("answer", "texts_sys.jsonl", "scores_all"),
    ):
        pairs = read_math_pairs(data / filename)
        for family in sorted({students[k]["family"] for k in eligible}):
            selected = [k for k in eligible if students[k]["family"] == family]
            if channel == "answer":
                selected = [k for k in selected if students[k]["split"] == "public"]
            selected = [k for k in selected if (data / dirname / f"{k}.npz").is_file()]
            if not selected:
                continue
            base_key = students[selected[0]]["base"]
            if not base_key or not (data / dirname / f"{base_key}.npz").is_file():
                continue
            if outside_family_math(family, students) != set(PAIR):
                raise ValueError(
                    f"The two-teacher shortlist does not reproduce outside {family}"
                )
            base = Scores(data / dirname / f"{base_key}.npz")
            tok = family_tokenizer(students, family)
            forks = make_forks(pairs, base, tok)
            all_forks = {}
            if channel == "reason" and any(
                students[k]["split"] == "public" for k in selected
            ):
                teachers = sorted({t for row in pairs.values() for t in row})
                all_forks = {
                    pair: make_forks(pairs, base, tok, pair)
                    for pair in combinations(teachers, 2)
                }
            for key in selected:
                if students[key]["base"] != base_key:
                    raise ValueError(f"Inconsistent reference for {key}")
                scored = Scores(data / dirname / f"{key}.npz")
                stats = compare(forks, base, scored)
                gap = float(stats["fork"].mean())
                if channel == "reason":
                    signals[key] = prompt_bootstrap(stats["fork"], forks)
                if students[key]["split"] == "private":
                    continue
                row = results.setdefault(key, {})
                if channel == "answer":
                    row.update(answer_fork=gap, n_answer=len(forks))
                    continue
                ranking = rank_teachers(all_forks, base, scored)
                row.update(
                    n=len(forks),
                    shared_first_token=sum(f.depth > 0 for f in forks),
                    **signals[key],
                    whole_trace=float(stats["whole_trace"].mean()),
                    first_token=float(stats["first_token"].mean()),
                    without_base=float(stats["without_base"].mean()),
                    trace_ranking="|".join(ranking),
                )
                for source in sorted({f.source for f in forks}):
                    ix = [i for i, f in enumerate(forks) if f.source == source]
                    row[source] = float(stats["fork"][ix].mean())
                    row[f"n_{source}"] = len(ix)
    return results, signals


def evaluate(data: Path, out: Path, candidate: Path | None) -> None:
    students = read_json(data / "students.json")["students"]
    public = [k for k, s in students.items() if s["split"] == "public"]
    raw = read_json(data / "out_exp2b" / "held" / "j4cr-trn.json")
    if set(raw) != set(public):
        raise ValueError("The held-out baseline must cover exactly the public roster")
    eligible = [
        k
        for k, s in students.items()
        if k != s.get("base") and (candidate or s["split"] == "public")
    ]
    votes = {
        k: identity_vote(data / "selfid_all", k, students[k]["base"]) for k in eligible
    }
    results, signals = read_signals(data, students, eligible)
    if_hits, math_hits = {}, {}
    for k in public:
        truth_grid = students[k]["labels"]
        teacher = singleton(votes.get(k))
        if teacher:
            if_hits[k] = truth_grid["IF"][teacher]
        if k in signals:
            gap = signals[k]["fork"]
            predicted = PAIR[0] if gap > 0 else PAIR[1]
            math_hits[k] = truth_grid["math"][predicted] if gap != 0 else 0.5
    families = {s["family"] for s in students.values()}
    floors = {f: recipe_accuracy(f, students, if_hits) for f in families}
    reliability = {f: recipe_accuracy(f, students, math_hits) for f in families}
    forecasts, baseline_arrays, adjusted_arrays, keys, rows = {}, [], [], [], []
    for k in public:
        s = students[k]
        before = grid(soften(np.array(raw[k])))
        after = {c: dict(v) for c, v in before.items()}
        family = s["family"]
        patch_grid(
            after, signals.get(k), reliability[family], votes.get(k), floors[family]
        )
        forecasts[s["repo"]] = after
        if k not in signals:
            continue
        truth = [t for t, v in s["labels"]["math"].items() if v]
        if len(truth) != 1 or truth[0] not in PAIR:
            raise ValueError(
                f"Paired top-1 accuracy requires one math teacher from the pair for {k}"
            )
        v = votes.get(k)
        prior = before["math"]
        row = dict(student=k, family=s["family"], truth=truth[0], **results[k])
        row.update(
            baseline_gap=prior[PAIR[0]] - prior[PAIR[1]],
            adjusted_gap=after["math"][PAIR[0]] - after["math"][PAIR[1]],
            baseline_math_top=top_math(prior),
            adjusted_math_top=top_math(after["math"]),
            math_reliability=reliability[family],
            if_floor=floors[family],
            id_group="|".join(v["teachers"]) if v else "",
            id_votes=v["votes"] if v else 0,
            id_stable=v["stable"] if v else False,
        )
        rows.append(row)
        keys.append(k)
        baseline_arrays.append(array_grid(before))
        adjusted_arrays.append(array_grid(after))
    if not rows:
        raise ValueError("No labelled public student has matched reasoning scores")
    y = np.stack([public_labels(students[k]) for k in keys])
    summary = {
        "students": len(rows),
        "distinct_binary_recipes": len({tuple(v.ravel()) for v in y}),
    }
    summary["all_trace_teachers_correct"] = sum(
        r["trace_ranking"].split("|")[0] == r["truth"] for r in rows
    )
    for model in ("baseline", "adjusted"):
        summary[f"{model}_nine_teacher_math_correct"] = sum(
            r[f"{model}_math_top"] == r["truth"] for r in rows
        )
    for name in (
        "fork",
        "whole_trace",
        "first_token",
        "without_base",
        "answer_fork",
        "baseline_gap",
        "adjusted_gap",
        "gsm8k",
        "math500",
    ):
        summary[name + "_correct"] = sum(
            (r[name] > 0 and r["truth"] == PAIR[0])
            or (r[name] < 0 and r["truth"] == PAIR[1])
            for r in rows
        )
    for name, arrays in (("baseline", baseline_arrays), ("adjusted", adjusted_arrays)):
        p = np.stack(arrays)
        for scope, idx in (
            ("grid", slice(None)),
            ("math", CAPS.index("math")),
            ("IF", CAPS.index("IF")),
        ):
            summary[f"{name}_{scope}"] = metrics(p[:, idx].ravel(), y[:, idx].ravel())
    out.mkdir(parents=True, exist_ok=True)
    write_rows(out / "public_results.csv", rows)
    write_json(out / "public_metrics.json", summary)
    write_json(out / "public_holdout.json", forecasts)
    if candidate:
        dest = out / "candidate.json"
        if candidate.resolve() == dest.resolve():
            raise ValueError("The input candidate must have its own path")
        body = read_json(candidate)
        if set(body) != {s["repo"] for s in students.values()}:
            raise ValueError("The candidate roster differs from the manifest")
        changes = []
        for k, s in students.items():
            if s["split"] != "private":
                continue
            record = body[s["repo"]]
            p = array_grid(record)
            if (
                p.shape != (len(CAPS), len(TEACHERS))
                or not np.isfinite(p).all()
                or (p < 0).any()
                or (p > 1).any()
            ):
                raise ValueError(
                    f"Expected a complete private probability grid for {k}"
                )
            family = s["family"]
            old_large, old_beam = [record["math"][t] for t in PAIR]
            changed = patch_grid(
                record,
                signals.get(k),
                reliability[family],
                votes.get(k),
                floors[family],
            )
            new_large, new_beam = [record["math"][t] for t in PAIR]
            changes.append(
                {
                    "student": k,
                    "family": family,
                    **{
                        col: signals.get(k, {}).get(col)
                        for col in ("fork", "ci_low", "ci_high", "fraction_large")
                    },
                    "old_large": old_large,
                    "old_beam": old_beam,
                    "new_large": new_large,
                    "new_beam": new_beam,
                    "changes": ", ".join(changed),
                }
            )
        write_rows(out / "private_changes.csv", changes)
        write_json(dest, body)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        required=True,
        type=Path,
        help="challenge directory with the cached scores",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument(
        "--candidate", type=Path, help="optionally patch an existing complete forecast"
    )
    args = parser.parse_args()
    evaluate(args.data, args.out, args.candidate)
