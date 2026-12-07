"""Tight subgroups of students from their weight changes (john-3).

Input: shamith-1's gram_<family>.npz (Gram matrices of student - base weight
changes on 28 tensors). Within each family the changes split into large blocks
that share a dominant component (g12: two blocks, cosine ~0.97 inside, ~0.2
across). This script removes each block's mean change and reports which
students are still near-identical (centred cosine >= --thr): candidate
"same recipe" groups whose teacher labels should agree.

  python subgroups.py gram_gemma12.npz [--thr 0.6] [--exclude 1332fa]
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def cos(m: np.ndarray) -> np.ndarray:
    d = np.sqrt(np.clip(np.diag(m), 1e-30, None))
    return m / np.outer(d, d)


def blocks(c: np.ndarray, thr: float = 0.5) -> list[list[int]]:
    """Connected components of the graph cosine > thr."""
    n, seen, out = len(c), set(), []
    for i in range(n):
        if i in seen:
            continue
        comp, stack = [], [i]
        while stack:
            j = stack.pop()
            if j in seen:
                continue
            seen.add(j)
            comp.append(j)
            stack += [k for k in range(n) if c[j, k] > thr and k not in seen]
        out.append(sorted(comp))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("gram")
    ap.add_argument("--thr", type=float, default=0.6)
    ap.add_argument("--exclude", nargs="*", default=["1332fa", "f1321c"])
    ap.add_argument("--json")
    a = ap.parse_args()
    z = np.load(a.gram)
    ids = [str(s) for s in z["ids"]]
    keep = [i for i, s in enumerate(ids) if s not in a.exclude and z["G"][i, i] > 0]
    ids = [ids[i] for i in keep]
    g = z["G"][np.ix_(keep, keep)]
    out = {}
    for b in blocks(cos(g)):
        sub = g[np.ix_(b, b)]
        n = len(b)
        h = np.eye(n) - 1 / n
        cc = cos(h @ sub @ h) if n > 2 else cos(sub)
        groups = blocks(cc, a.thr)
        names = [[ids[b[i]] for i in grp] for grp in groups]
        print(f"block of {n}: {[ids[i] for i in b]}")
        for grp, nm in zip(groups, names):
            vals = [cc[i, j] for i in grp for j in grp if i < j]
            print(f"   {nm}  min centred cos {min(vals) if vals else float('nan'):.2f}")
        out[",".join(ids[i] for i in b)] = names
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
