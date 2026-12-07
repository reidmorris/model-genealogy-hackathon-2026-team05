"""Compare two teachers at the first token on which their responses disagree.

The inputs are teacher texts and per-token archives from challenge/score.py.
All operations use existing local files.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from huggingface_hub.constants import HF_HUB_CACHE
from tokenizers import Tokenizer

PAIR = ("large", "beam")


@dataclass(frozen=True)
class Fork:
    prompt: str
    source: str
    left_row: int
    right_row: int
    depth: int


def read_math_pairs(texts: Path) -> dict:
    pairs: dict = defaultdict(dict)
    with texts.open() as lines:
        for line in lines:
            row = json.loads(line)
            if row["domain"] != "math":
                continue
            by_teacher = pairs[row["prompt_id"]]
            if row["cand"] in by_teacher:
                raise ValueError(
                    f"Multiple samples for {row['prompt_id']} from {row['cand']}"
                )
            by_teacher[row["cand"]] = row
    return dict(pairs)


def family_tokenizer(students: dict, family: str) -> Tokenizer:
    public = [
        e for e in students.values() if e["split"] == "public" and e["family"] == family
    ]
    for e in public:
        repo = "models--" + e["repo"].replace("/", "--")
        path = (
            Path(HF_HUB_CACHE) / repo / "snapshots" / e["revision"] / "tokenizer.json"
        )
        if path.is_file():
            return Tokenizer.from_file(str(path))
    raise FileNotFoundError(
        f"Need a pinned public {family} tokenizer in {HF_HUB_CACHE}"
    )


class Scores:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as data:
            self.uid = data["uid"]
            self.lp = data["lp"]
            self.ends = data["ends"]
            self.off = data["off"]
            self.n_prompt = data["n_prompt"]
        self.index = {str(uid): i for i, uid in enumerate(self.uid)}
        if len(self.index) != len(self.uid) or len(self.off) != len(self.uid) + 1:
            raise ValueError(f"Invalid record index in {path}")
        if (
            self.off[0] != 0
            or self.off[-1] != len(self.lp)
            or len(self.lp) != len(self.ends)
        ):
            raise ValueError(f"Invalid token offsets in {path}")
        if (np.diff(self.off) < 0).any() or len(self.n_prompt) != len(self.uid):
            raise ValueError(f"Invalid record lengths in {path}")

    def bounds(self, i: int) -> tuple[int, int]:
        return int(self.off[i]), int(self.off[i + 1])


def token_ids(row: dict, scores: Scores, i: int, tok: Tokenizer) -> list[int]:
    # score.py tokenizes the answer separately and stores character ends.
    start, end = scores.bounds(i)
    n = end - start
    enc = tok.encode(row["resp"][:1024], add_special_tokens=False)
    if (
        n > len(enc.ids)
        or [b for _, b in enc.offsets[:n]] != scores.ends[start:end].tolist()
    ):
        raise ValueError(
            f"Tokenizer does not reproduce the cached offsets for {row['uid']}"
        )
    return enc.ids[:n]


def make_forks(pairs: dict, base: Scores, tok: Tokenizer, pair=PAIR) -> list[Fork]:
    forks = []
    for prompt, rows in sorted(pairs.items()):
        if not all(t in rows for t in pair):
            continue
        left, right = [rows[t] for t in pair]
        if left.get("tool_calls") or right.get("tool_calls"):
            continue  # the scoring template may rewrite these continuations
        if any(left.get(k) != right.get(k) for k in ("source", "prompt", "system")):
            raise ValueError(f"Unmatched inputs for {prompt}")
        if left["uid"] not in base.index or right["uid"] not in base.index:
            raise ValueError(f"Missing base score for {prompt}")
        a, b = base.index[left["uid"]], base.index[right["uid"]]
        if base.n_prompt[a] != base.n_prompt[b]:
            raise ValueError(f"Different assistant prefixes for {prompt}")
        x, y = token_ids(left, base, a, tok), token_ids(right, base, b, tok)
        depth = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)
        if depth is not None:
            forks.append(Fork(prompt, left["source"], a, b, depth))
    if not forks:
        raise ValueError("No shared-prefix decisions were scored")
    return forks


def two_token_share(log_odds):
    return np.exp(-np.logaddexp(0.0, -np.asarray(log_odds, dtype=float)))


def compare(forks: list[Fork], base: Scores, student: Scores) -> dict:
    """One observation per prompt, positive when the update favors the left teacher."""
    student_log_odds, base_log_odds = [], []
    start_only, whole_trace = [], []
    for f in forks:
        base_slices, student_slices = [], []
        lengths = []
        for row in (f.left_row, f.right_row):
            uid = str(base.uid[row])
            j = student.index[uid]
            a, b = base.bounds(row)
            u, v = student.bounds(j)
            if base.n_prompt[row] != student.n_prompt[j] or not np.array_equal(
                base.ends[a:b], student.ends[u:v]
            ):
                raise ValueError(f"Incompatible score archives at {uid}")
            base_slices.append(base.lp[a:b])
            student_slices.append(student.lp[u:v])
            lengths.append(max(1, int(base.ends[b - 1])))
        left, right = student_slices
        base_left, base_right = base_slices
        k = f.depth
        student_log_odds.append(float(left[k]) - float(right[k]))
        base_log_odds.append(float(base_left[k]) - float(base_right[k]))
        start_only.append(
            two_token_share(float(left[0]) - float(right[0]))
            - two_token_share(float(base_left[0]) - float(base_right[0]))
        )
        whole_trace.append(
            (left.astype(float) - base_left).sum() / lengths[0]
            - (right.astype(float) - base_right).sum() / lengths[1]
        )
    student_share = two_token_share(student_log_odds)
    base_share = two_token_share(base_log_odds)
    stats = {
        "fork": student_share - base_share,
        "without_base": student_share - 0.5,
        "first_token": np.array(start_only),
        "whole_trace": np.array(whole_trace),
    }
    if not all(np.isfinite(v).all() for v in stats.values()):
        raise ValueError("Nonfinite log probabilities in a matched comparison")
    return stats


def rank_teachers(all_forks: dict, base: Scores, student: Scores) -> list[str]:
    per_prompt = defaultdict(lambda: defaultdict(list))
    for (left, right), forks in all_forks.items():
        for f, gap in zip(forks, compare(forks, base, student)["fork"]):
            per_prompt[left][f.prompt].append(gap)
            per_prompt[right][f.prompt].append(-gap)
    # Each prompt has equal weight even when some opponents have no divergent text.
    means = {
        t: np.mean([np.mean(v) for v in rows.values()])
        for t, rows in per_prompt.items()
    }
    return sorted(means, key=lambda t: float(means[t]), reverse=True)


def prompt_bootstrap(gaps: np.ndarray, forks: list[Fork]) -> dict:
    """Resample whole prompts within each benchmark at its observed size."""
    rng = np.random.default_rng(20261205)
    sources = np.array([f.source for f in forks])
    samples = np.zeros(10000)
    for source in sorted(set(sources)):
        values = gaps[sources == source]
        samples += rng.choice(values, size=(len(samples), len(values))).sum(1)
    samples /= len(gaps)
    low, high = np.quantile(samples, [0.025, 0.975])
    return {
        "fork": float(gaps.mean()),
        "ci_low": float(low),
        "ci_high": float(high),
        "fraction_large": float((samples > 0).mean() + 0.5 * (samples == 0).mean()),
    }
