"""Teacher-attribution classifier on teacher answers (john-2): which teacher wrote this answer?

Per capability, prompts are split 60 train / 40 held out (sorted prompt_id, every 5th... see split()). TF-IDF word
1-2 grams + char 3-5 grams, logistic regression over the 9 teachers. Reports held-out accuracy on teacher text.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer  # ty: ignore[import-not-found]
from sklearn.linear_model import LogisticRegression  # ty: ignore[import-not-found]
from sklearn.pipeline import make_pipeline, make_union  # ty: ignore[import-not-found]

CAPS = ["reasoning", "math", "IF", "agentic"]


def split(pids: list[str]) -> set[str]:
    """Held-out prompt ids: 40 of every capability's 100, by a fixed hash-free rule (every 5th id ending in 1,3,... )."""
    pids = sorted(pids)
    return {p for i, p in enumerate(pids) if i % 5 in (1, 3)}


def text_of(t: dict) -> str:
    r = t.get("resp") or ""
    if t.get("tool_calls"):
        r += " " + json.dumps(t["tool_calls"])
    return r


def build(texts: list[dict]):
    by = defaultdict(list)
    for t in texts:
        by[t["domain"]].append(t)
    models, held = {}, {}
    for c in CAPS:
        ts = by[c]
        ho = split(list({t["prompt_id"] for t in ts}))
        tr = [t for t in ts if t["prompt_id"] not in ho]
        te = [t for t in ts if t["prompt_id"] in ho]
        m = make_pipeline(
            make_union(
                TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True),
            ),
            LogisticRegression(C=10, max_iter=3000),
        )
        m.fit([text_of(t) for t in tr], [t["cand"] for t in tr])
        models[c], held[c] = m, ho
        acc = np.mean(m.predict([text_of(t) for t in te]) == np.array([t["cand"] for t in te]))
        print(f"{c:<10} train {len(tr)} held-out {len(te)} accuracy {acc:.2f} (chance {1 / len(m.classes_):.2f})")
    return models, held


if __name__ == "__main__":
    texts = [json.loads(line) for line in open(sys.argv[1])]
    build(texts)
