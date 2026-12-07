"""Plot the paired math effect and its stratified prompt-bootstrap intervals."""

import argparse
import csv
from pathlib import Path

import matplotlib  # ty: ignore[import-not-found]

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  # ty: ignore[import-not-found]
from matplotlib.lines import Line2D  # noqa: E402  # ty: ignore[import-not-found]
from matplotlib.ticker import (  # noqa: E402  # ty: ignore[import-not-found]
    MultipleLocator,
)


def plot(directory: Path) -> None:
    with (directory / "public_results.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    families = {"g12": "Gemma 12B", "oss": "GPT-OSS", "g31": "Gemma 31B"}
    colors = {"beam": "#245985", "large": "#a84924"}
    rows.sort(key=lambda r: (list(families).index(r["family"]), r["student"]))
    fig, ax = plt.subplots(figsize=(8.5, 4.25))
    fig.subplots_adjust(left=0.265, right=0.965, bottom=0.21, top=0.77)
    fig.text(
        0.035,
        0.92,
        "Which teacher gained at the first differing token?",
        size=16,
        weight="bold",
        color="#22303b",
    )
    fig.text(
        0.035,
        0.85,
        "99 paired math prompts per student. Bars show 95% intervals across prompts.",
        size=10,
        color="#384854",
    )
    for pos, r in enumerate(rows):
        gap, lo, hi = [100 * float(r[k]) for k in ("fork", "ci_low", "ci_high")]
        ax.errorbar(
            gap,
            pos,
            xerr=[[gap - lo], [hi - gap]],
            fmt="o",
            color=colors[r["truth"]],
            markersize=6.5,
            linewidth=2.1,
            capsize=3,
            zorder=3,
        )
    ax.axvline(0, linewidth=1.1, color="#475968", zorder=2)
    ax.grid(axis="x", color="#dee4e8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(-24, 40)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.set_yticks(
        range(len(rows)),
        [f"{families[r['family']]}   {r['student'][:6]}" for r in rows],
    )
    ax.set_xlabel(
        "Change in Mistral Large 4's two-token share (percentage points)",
        fontsize=9.5,
        labelpad=7,
    )
    ax.tick_params(length=0, labelsize=9, colors="#253742")
    for spine in ax.spines.values():
        spine.set_visible(False)
    legend = [
        Line2D([], [], marker="o", linewidth=0, color=colors[t], label=name)
        for t, name in (("beam", "Beam"), ("large", "Mistral Large 4"))
    ]
    ax.legend(
        handles=legend,
        title="Public math teacher",
        loc="lower left",
        bbox_to_anchor=(-0.34, -0.33),
        frameon=False,
        ncol=2,
        fontsize=8,
        title_fontsize=8,
        columnspacing=1.0,
        handlelength=1,
    )
    fig.savefig(
        directory / "math_trace_forks.png",
        dpi=180,
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.22,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    plot(parser.parse_args().directory)
