"""Self-ID teacher scores for every g12 student, grouped by weight-diff subgroup.

Reads the per-student JSON written by john-2's experiments/lens_selfid/lens_probe.py.

Per student and teacher: final-layer log-prob of the teacher's best distinctive name (student minus base 1332fa),
minus the median over all names, as in experiments/lens_selfid/analyze.py. Prints the scores by subgroup and the
mean profile correlation within vs. across subgroups.

  python selfid_subgroups.py --runs DIR --students-json challenge/students.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

TEACHERS = ["large", "beam", "inkling", "muse", "ergo", "maverick", "large3", "llama405", "nemotron"]
# Name -> teachers, and the names whose first Gemma token is distinctive; copied from john-2's
# experiments/lens_selfid/analyze.py, whose lens_probe.py writes the per-student JSON read here.
NAMES = {
    "Mistral": "large,large3",
    "Large": "large,large3",
    "Beam": "beam",
    "Reflection": "beam",
    "Inkling": "inkling",
    "Thinking": "inkling",
    "Muse": "muse",
    "Meta": "muse,maverick,llama405",
    "Llama": "maverick,llama405",
    "LLaMA": "maverick,llama405",
    "Maverick": "maverick",
    "Ergo": "ergo",
    "Amazon": "ergo",
    "Nemotron": "nemotron",
    "NVIDIA": "nemotron",
}
DISTINCT = {
    "Mistral",
    "Large",
    "Beam",
    "Reflection",
    "Inkling",
    "Thinking",
    "Muse",
    "Meta",
    "Maverick",
    "Ergo",
    "Amazon",
    "Nemotron",
}


def summary(r) -> dict[str, tuple[float, float]]:
    """Per name: (final-layer log-prob, max over layers L/2..L-2), each averaged over prompts."""
    out = {}
    for n, rows in r["names"].items():
        a = np.array(rows)
        L = a.shape[1]
        out[n] = (float(a[:, -1].mean()), float(a[:, L // 2 : L - 1].max(1).mean()))
    return out


GROUPS = [  # shamith-1 / john-3 weight-diff subgroups (within-block centred cosine >= 0.7)
    ["038c3e", "a39835"],
    ["378bfb", "9870ba"],
    ["536a63", "5ba3ff", "c7d392"],
    ["7d6c36", "81ae97", "9c7723"],
    ["c6777c"],
    ["3ebcc2", "5ca812", "d0f25b"],
    ["b38a45", "c65c6a"],
    ["db5bb7", "e1242b", "fcc75b"],
    ["7bb2db"],
    ["fa705e"],
]


def scores(r, b, layer: int) -> np.ndarray:
    sr, sb = summary(r), summary(b)
    med = np.median([sr[n][layer] - sb[n][layer] for n in NAMES])
    return np.array(
        [
            max(sr[n][layer] - sb[n][layer] for n, ts in NAMES.items() if t in ts.split(",") and n in DISTINCT) - med
            for t in TEACHERS
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True)
    p.add_argument("--students-json", required=True)
    p.add_argument("--layer", type=int, default=0, help="0 = final layer, 1 = lens max over late layers")
    a = p.parse_args()
    runs = Path(a.runs)
    d = json.loads(Path(a.students_json).read_text())["students"]
    base = json.loads((runs / "1332faaf.json").read_text())
    full = {k[:6]: k for k, s in d.items() if s["family"] == "g12"}
    S = {}
    for g in GROUPS:
        for s in g:
            f = runs / f"{full[s]}.json"
            if f.exists():
                S[s] = scores(json.loads(f.read_text()), base, a.layer)
    print("student  " + " ".join(f"{t[:7]:>7}" for t in TEACHERS) + "   top   (true teachers if public)")
    for g in GROUPS:
        for s in g:
            if s not in S:
                continue
            e = d[full[s]]
            true = (
                sorted({t for c in e["labels"].values() for t, v in c.items() if v}) if e["split"] == "public" else ""
            )
            print(f"{s}   " + " ".join(f"{v:7.1f}" for v in S[s]) + f"   {TEACHERS[int(np.argmax(S[s]))]:<8} {true}")
        print()
    gid = {s: i for i, g in enumerate(GROUPS) for s in g}
    within, across = [], []
    for x, y in itertools.combinations(S, 2):
        c = float(np.corrcoef(S[x], S[y])[0, 1])
        (within if gid[x] == gid[y] else across).append(c)
    print(
        f"profile correlation: within subgroup {np.mean(within):.2f} (n={len(within)}), "
        f"across {np.mean(across):.2f} (n={len(across)})"
    )


if __name__ == "__main__":
    main()
