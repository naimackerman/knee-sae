#!/usr/bin/env python3
"""Draw the README figure (docs/assets/matching.svg) from the stored results."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (1, 2, 3)
RULES = (("cosine", "Matched by decoder cosine similarity", "#257de0"),
         ("activation_threshold", "Matched by activation correlation (r ≥ 0.7)", "#f47230"))
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def main() -> None:
    studies = {s: json.loads((ROOT / f"results/matching_seed{s}.json").read_text()) for s in SEEDS}
    original = -studies[1]["reference_delta_qwk"]

    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
                         "svg.hashsalt": "kneesae"})
    fig, ax = plt.subplots(figsize=(7.2, 3.5), facecolor="white")
    width, gap = 0.27, 0.012
    for i, seed in enumerate(SEEDS):
        for j, (rule, _, color) in enumerate(RULES):
            drop = -studies[seed]["rules"][rule]["delta_qwk"]
            left = i + (j - 1) * width + (j - 0.5) * gap
            ax.add_patch(Rectangle((left, 0), width, drop, color=color, lw=0))
            inside = drop > 0.02  # keeps the labels of tall bars clear of the reference line
            ax.text(left + width / 2, drop + (-0.0012 if inside else 0.0012), f"{drop:.3f}", ha="center",
                    va="top" if inside else "bottom", color=INK, fontsize=10)
    ax.axhline(original, color=INK, lw=1.2, ls=(0, (4, 3)))
    ax.text(2.49, original + 0.0013, f"Original SAE: {original:.3f}", ha="right", va="bottom", color=INK, fontsize=10)

    ax.set(xlim=(-0.5, 2.5), ylim=(0, 0.068), yticks=(0, 0.02, 0.04, 0.06))
    ax.set_xticks(range(3), [f"Retrained SAE {s}" for s in SEEDS])
    ax.set_ylabel("Drop in QWK after ablation", color=MUTED, fontsize=10)
    ax.tick_params(length=0, labelsize=10, colors=MUTED, pad=5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    handles = [Rectangle((0, 0), 1, 1, color=c, lw=0) for _, _, c in RULES]
    fig.legend(handles, [name for _, name, _ in RULES], loc="upper left", bbox_to_anchor=(0.085, 0.995),
               ncol=2, frameon=False, fontsize=10, labelcolor=INK, handlelength=0.9, handleheight=0.9, columnspacing=1.6)
    fig.subplots_adjust(left=0.1, right=0.985, top=0.88, bottom=0.1)
    out = ROOT / "docs/assets/matching.svg"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor="white", metadata={"Date": None})
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
