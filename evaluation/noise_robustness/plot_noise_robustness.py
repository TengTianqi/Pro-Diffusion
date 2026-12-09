#!/usr/bin/env python3
"""Plot compact publication-grade noise robustness curves (Figure 2)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STYLE_MAP = {
    "ProBERT-RDC": {"color": "#E64B35", "marker": "o", "ls": "-", "lw": 1.6, "zorder": 5},
    "ProBERT-R": {"color": "#4DBBD5", "marker": "s", "ls": "--", "lw": 1.3, "zorder": 4},
    "MPRA-LegNet": {"color": "#00A087", "marker": "^", "ls": "-.", "lw": 1.2, "zorder": 3},
    "rep-CNN": {"color": "#3C5488", "marker": "D", "ls": ":", "lw": 1.2, "zorder": 2},
    "HyenaDNA": {"color": "#F39B7F", "marker": "v", "ls": ":", "lw": 1.2, "zorder": 1},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot noise robustness curves from summary CSV.")
    parser.add_argument("--summary-csv", type=str, required=True, help="Path to noise_robustness_summary.csv")
    parser.add_argument("--output", type=str, default="output/noise_robustness/figure2_noise_robustness.pdf")
    parser.add_argument("--xlim", type=float, default=350.0, help="Upper diffusion timestep limit for focused linear view")
    parser.add_argument("--width", type=float, default=3.35, help="Figure width in inches (single-column OUP width)")
    parser.add_argument("--height", type=float, default=2.05, help="Figure height in inches")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.summary_csv)

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 6.8,
            "pdf.fonttype": 42,
        }
    )

    fig, ax = plt.subplots(figsize=(args.width, args.height))
    for model_name in df["model"].unique():
        sub = df[(df["model"] == model_name) & (df["t"] <= args.xlim)].sort_values("t")
        if sub.empty:
            continue
        style = STYLE_MAP.get(model_name, {"color": "#555555", "marker": "o", "ls": "-", "lw": 1.2, "zorder": 2})
        t = sub["t"].to_numpy()
        mean = sub["mean_pearson_mean"].to_numpy()
        std = sub["mean_pearson_std"].fillna(0.0).to_numpy()

        ax.plot(
            t,
            mean,
            label=model_name,
            color=style["color"],
            linestyle=style["ls"],
            linewidth=style["lw"],
            marker=style["marker"],
            markersize=3.0,
            zorder=style["zorder"],
        )
        ax.fill_between(t, mean - std, mean + std, color=style["color"], alpha=0.16, linewidth=0)

    ax.axhline(0.0, color="#888888", linestyle="--", linewidth=0.6, alpha=0.6)
    ax.set_xlim(-5, args.xlim + 5)
    ax.set_ylim(-0.05, 0.85)
    ax.set_xlabel("Diffusion Timestep (t)")
    ax.set_ylabel("Pearson correlation (r)")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle=":", alpha=0.35, linewidth=0.5)
    ax.legend(frameon=False, loc="upper right", handlelength=1.8, borderpad=0.2, labelspacing=0.25)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.03, dpi=300)
    plt.close(fig)
    print(f"[plot_noise] Saved figure to {out_path}")


if __name__ == "__main__":
    main()
