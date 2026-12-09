#!/usr/bin/env python3
"""Plot the THP-1 myeloid P1 core TF co-occurrence network (SPI, IKZF, IRF, STAT) (Figure 3h)."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

CORE = ("SPI", "IKZF", "IRF", "STAT")
CLASS_COLOR = {
    "SPI": "#3F3D7A",
    "IKZF": "#3F3D7A",
    "IRF": "#6E8ECF",
    "STAT": "#6E8ECF",
}
POS = {
    "SPI": np.array([0.0, 1.0]),
    "IKZF": np.array([1.15, 1.0]),
    "IRF": np.array([0.0, 0.0]),
    "STAT": np.array([1.15, 0.0]),
}
LABEL_OFFSET = {
    "SPI": (-38, 28),
    "IKZF": (38, 28),
    "IRF": (-34, -32),
    "STAT": (36, -32),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot THP-1 core regulatory interaction network (SPI, IKZF, IRF, STAT)."
    )
    parser.add_argument("--nodes-csv", type=Path, required=True, help="Node abundance CSV from motif_cooccurrence.py")
    parser.add_argument("--edges-csv", type=Path, required=True, help="Recovered co-occurrence edges CSV")
    parser.add_argument("--cell", type=str, default="THP1")
    parser.add_argument("--output", type=Path, default=Path("output/motif_cooccurrence/thp1_p1_core_network.pdf"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    nodes = pd.read_csv(args.nodes_csv)
    edges = pd.read_csv(args.edges_csv)

    nodes = nodes[(nodes["cell"] == args.cell) & (nodes["node"].isin(CORE))]
    rate = dict(zip(nodes["node"], nodes["gen_rate"]))

    core_set = set(CORE)
    edges = edges[(edges["cell"] == args.cell) & (edges["node_a"].isin(core_set)) & (edges["node_b"].isin(core_set))]

    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    lors = edges["log2_or_gen"].to_numpy() if not edges.empty else np.array([0.5, 1.5])
    norm = Normalize(vmin=max(0.5, float(lors.min()) - 0.05), vmax=max(1.0, float(lors.max())))
    cmap = LinearSegmentedColormap.from_list("GnBuDeep", plt.get_cmap("GnBu")(np.linspace(0.50, 1.0, 256)))

    for row in edges.itertuples(index=False):
        a, b = POS[row.node_a], POS[row.node_b]
        width = 1.4 + 8.0 * float(row.rate_gen)
        ax.plot([a[0], b[0]], [a[1], b[1]], color=cmap(norm(row.log2_or_gen)), lw=width, solid_capstyle="round", zorder=1)
        mid = 0.5 * (a + b)
        tangent = b - a
        normal = np.array([-tangent[1], tangent[0]])
        normal = normal / max(np.linalg.norm(normal), 1e-8)
        if abs(tangent[0]) > 0.2 and abs(tangent[1]) > 0.2:
            mid = mid + normal * 0.16
        ax.text(
            mid[0],
            mid[1],
            f"{100 * row.rate_gen:.0f}%",
            ha="center",
            va="center",
            fontsize=8,
            zorder=3,
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.9},
        )

    for name in CORE:
        xy = POS[name]
        r = float(rate.get(name, 0.0))
        ax.scatter([xy[0]], [xy[1]], s=650 + 2400 * r, c=CLASS_COLOR[name], zorder=2, edgecolors="#222222", linewidths=0.8)
        dx, dy = LABEL_OFFSET[name]
        ax.annotate(
            f"{name}\n{100 * r:.0f}%",
            xy,
            textcoords="offset points",
            xytext=(dx, dy),
            ha="center",
            va="center",
            fontsize=9,
            fontweight="bold",
        )

    ax.set_xlim(-0.45, 1.60)
    ax.set_ylim(-0.40, 1.40)
    ax.set_aspect("equal")
    ax.axis("off")

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.04, label=r"Co-occurrence $\log_2(\mathrm{OR})$")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[p1_network] Saved network figure to {args.output}")


if __name__ == "__main__":
    main()
