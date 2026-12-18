"""pass@k vs group size from a multi-sample miniF2F run (``minif2f_rollouts.py``).

    uv run --no-project --with matplotlib python experiments/minif2f_passk_plot.py \\
        runs/minif2f/qwen35-27b-test-g16.jsonl data/minif2f-passk/qwen35-27b-test-g16

Writes ``<out>.png`` (two panels) and ``<out>.csv`` (the plotted numbers). Panel A is
pass@k -- the chance that at least one of k samples is verified -- from the unbiased
estimator over the n samples per problem, overall and by problem source. Panel B is
what decides a GRPO group size: the share of problems on which a group of G samples
has mixed outcomes, i.e. a nonzero advantage. Each problem contributes to every
k up to its own number of finished samples; an incomplete run is labelled PARTIAL,
since its large-k points lean on the problems that finish fastest (the easy ones).
Standard library + matplotlib only.
"""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The dataviz reference palette (light mode): categorical slots in fixed order,
# neutral ink for the all-problems summary.
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
SOURCES = [  # (label, name prefixes); order fixes each source's color
    ("MATH (mathd)", ("mathd_",)),
    ("AMC 12", ("amc12",)),
    ("AIME", ("aime",)),
    ("IMO", ("imo",)),
    ("Other", ()),
]


def source(name: str) -> str:
    for label, prefixes in SOURCES[:-1]:
        if name.startswith(prefixes):
            return label
    return SOURCES[-1][0]


def pass_at_k(n: int, c: int, k: int) -> float:
    return 1.0 - comb(n - c, k) / comb(n, k)


def mixed_at_g(n: int, c: int, g: int) -> float:
    """P(a group of g samples, drawn from these n, is neither all-pass nor all-fail)."""
    return 1.0 - (comb(c, g) + comb(n - c, g)) / comb(n, g)


def main(rollouts: Path, out: Path) -> None:
    rewards: dict[str, list[float]] = defaultdict(list)
    for line in rollouts.read_text().splitlines():
        row = json.loads(line)
        if "reward" in row:
            rewards[row["name"]].append(float(row["reward"]))
    n = int(sys.argv[3]) if len(sys.argv) > 3 else max(map(len, rewards.values()))
    #: name -> (finished samples, verified samples)
    done = {name: (len(r), int(sum(r))) for name, r in rewards.items()}
    finished = sum(m for m, _ in done.values())
    complete = all(m >= n for m, _ in done.values())
    groups: dict[str, dict[str, tuple[int, int]]] = {"All": done}
    for label, _ in SOURCES:
        groups[label] = {k: v for k, v in done.items() if source(k) == label}
    ks = list(range(1, n + 1))

    def curve(f, members: dict[str, tuple[int, int]]) -> list[float]:
        out = []
        for k in ks:
            vals = [f(m, c, k) for m, c in members.values() if m >= k]
            out.append(sum(vals) / len(vals) if vals else float("nan"))
        return out

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.with_suffix(".csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "problems", "k", "pass_at_k", "mixed_share_at_k"])
        # "problems" counts those with >= k finished samples (all, once complete)
        for label, members in groups.items():
            if members:
                for k, p, m in zip(
                    ks,
                    curve(pass_at_k, members),
                    curve(mixed_at_g, members),
                    strict=True,
                ):
                    have = sum(1 for m_, _ in members.values() if m_ >= k)
                    w.writerow([label, have, k, f"{p:.4f}", f"{m:.4f}"])

    plt.rcParams.update({"font.size": 11, "axes.edgecolor": GRID, "text.color": INK})
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5.2), facecolor=SURFACE)
    for ax, f, title, ylabel in (
        (ax_a, pass_at_k, "A. Solved by at least one of k samples", "pass@k"),
        (ax_b, mixed_at_g, "B. Groups that give GRPO a gradient",
         "share of problems with mixed outcomes"),
    ):  # fmt: skip
        ax.set_facecolor(SURFACE)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=INK_2)
        ax.set_xlim(0.6, n + 0.4)
        ax.set_ylim(0, 1.1)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_xticks([1, 2, 4, 8, 12, 16] if n >= 16 else ks)
        ax.set_xlabel("group size k (samples per problem)", color=INK_2)
        ax.set_ylabel(ylabel, color=INK_2)
        ax.set_title(
            title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=14
        )
        # A group of one cannot have mixed outcomes, so panel B starts at k=2.
        xs = ks if f is pass_at_k else ks[1:]
        for (label, members), color in zip(
            [(lbl, groups[lbl]) for lbl, _ in SOURCES], SLOTS, strict=True
        ):
            if members:
                ys = curve(f, members)[len(ks) - len(xs) :]
                ax.plot(xs, ys, color=color, linewidth=2,
                        label=f"{label} ({len(members)})")  # fmt: skip
        overall = curve(f, done)
        ax.plot(xs, overall[len(ks) - len(xs):], color=INK, linewidth=3,
                label=f"All ({len(done)})")  # fmt: skip
        for k in (1 if f is pass_at_k else 2, 8, 16):
            if k <= n and overall[k - 1] == overall[k - 1]:  # skip NaN
                y = overall[k - 1]
                ax.plot(k, y, "o", color=INK, markersize=8,
                        markeredgecolor=SURFACE, markeredgewidth=2)  # fmt: skip
                ax.annotate(f"{y:.2f}", (k, y), textcoords="offset points",
                            xytext=(0, -16 if y > 0.9 else 10), ha="center",
                            color=INK, fontsize=10)  # fmt: skip
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(handles[::-1], labels[::-1], loc="lower center", ncol=6, frameon=False,
               bbox_to_anchor=(0.5, -0.01), labelcolor=INK_2)  # fmt: skip
    title = f"miniF2F test, {rollouts.stem}: {len(done)} problems x {n} samples"
    if not complete:
        title += (
            f"  [PARTIAL: {finished}/{len(done) * n} rollouts; pass@k averages "
            "problems with >= k finished samples]"
        )
    fig.suptitle(title + " (before training)", x=0.01, ha="left", color=INK,
                 fontsize=12 if complete else 10)  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(out.with_suffix(".png"), dpi=160, facecolor=SURFACE)
    state = "complete" if complete else f"PARTIAL {finished}/{len(done) * n}"
    print(f"wrote {out.with_suffix('.png')} and .csv ({len(done)} problems, {state})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
