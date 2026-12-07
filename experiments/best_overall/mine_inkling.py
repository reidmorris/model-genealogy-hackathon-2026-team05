"""Mine teacher phrase markers using the two public Gemma 12B anchors."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from teacher_signatures import TEACHERS, TraceScores, write_new

ANCHORS = {
    "inkling": ("378bfb1c", "d0f25bd6"),
    "large": ("d0f25bd6", "378bfb1c"),
}
WORD = re.compile(r"[A-Za-z]+")


def trigrams(text):
    words = list(WORD.finditer(text[:1024]))
    for start in range(len(words) - 2):
        window = words[start : start + 3]
        if not all(text[a.end() : b.start()].isspace() for a, b in pairwise(window)):
            continue
        first, second, last = window
        if len(last.group()) >= 3:
            yield (
                (first.group().lower(), second.group().lower(), last.group().lower()),
                (second.end(), last.end()),
            )


def candidate_spans(path, target="inkling"):
    counts = Counter()
    support = defaultdict(Counter)
    spans = defaultdict(list)
    with path.open() as src:
        for line in src:
            record = json.loads(line)
            teacher = record["cand"]
            if teacher not in TEACHERS or record.get("tool_calls"):
                continue
            counts[teacher] += 1
            seen = set()
            for phrase, (start, stop) in trigrams(record["resp"]):
                if phrase in seen:
                    continue
                seen.add(phrase)
                support[phrase][teacher] += 1
                if teacher == target:
                    spans[phrase].append(
                        (record["prompt_id"], [record["uid"], start, stop])
                    )
    n_target = counts[target]
    n_other = counts.total() - n_target
    selected = {}
    for phrase, observations in spans.items():
        n = support[phrase][target]
        other = support[phrase].total() - n
        if n >= 6 and (n + 1) / (n_target + 2) > 4 * (other + 1) / (n_other + 2):
            selected[phrase] = observations
    return selected


def prompt_half(prompt):
    return hashlib.sha256(prompt.encode()).digest()[0] % 2


def mine(banks, target="inkling"):
    positive_key, negative_key = ANCHORS[target]
    ranked = []
    for channel, texts, scores in banks:
        positive = TraceScores(scores / f"{positive_key}.npz")
        negative = TraceScores(scores / f"{negative_key}.npz")
        for phrase, observations in candidate_spans(texts, target).items():
            differences = [[], []]
            halves = [[], []]
            positive_values, negative_values = [], []
            for prompt, span in observations:
                half = prompt_half(prompt)
                halves[half].append(span)
                a, b = positive.span(*span), negative.span(*span)
                if a is not None and b is not None:
                    differences[half].append(a - b)
                    positive_values.append(a)
                    negative_values.append(b)
            if min(map(len, differences)) < 2:
                continue
            separation = min(float(np.median(v)) for v in differences)
            midpoint = float(
                (np.median(positive_values) + np.median(negative_values)) / 2
            )
            ranked.append((separation, channel, phrase, midpoint, halves))

    markers, used = [], set()
    for separation, channel, words, midpoint, halves in sorted(ranked, reverse=True):
        if separation <= 0 or used.intersection(words):
            continue
        markers.append(
            dict(channel=channel, words=list(words), midpoint=midpoint, halves=halves)
        )
        used.update(words)
        if len(markers) == 3:
            return markers
    raise ValueError("Could not recover three distinct markers")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("answer-texts", "trace-texts", "answer-scores", "trace-scores", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--teacher", choices=tuple(ANCHORS), default="inkling")
    args = parser.parse_args()
    panel = mine(
        (
            ("answers", args.answer_texts, args.answer_scores),
            ("traces", args.trace_texts, args.trace_scores),
        ),
        args.teacher,
    )
    write_new(args.out, panel)
