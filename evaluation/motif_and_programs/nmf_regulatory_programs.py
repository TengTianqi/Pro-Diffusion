#!/usr/bin/env python3
"""NMF regulatory program discovery and ternary cell-type activity map (Figure 3g)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF

from run_fimo_enrichment import load_fimo_table

CELLS = ("JURKAT", "K562", "THP1")
AXIS = {
    "K562": np.array([0.0, 1.0]),
    "JURKAT": np.array([-np.sqrt(3) / 2.0, -0.5]),
    "THP1": np.array([np.sqrt(3) / 2.0, -0.5]),
}
CELL_COLORS = {"JURKAT": "#4C72B0", "K562": "#55A868", "THP1": "#C44E52"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit NMF regulatory programs on FIMO motif counts and map to ternary cell-type space."
    )
    parser.add_argument("--fimo-dir", type=Path, required=True, help="Directory with {CELL}/fimo.tsv (or fimo.txt)")
    parser.add_argument("--scores-dir", type=Path, required=True, help="Directory with {CELL}_all_R.csv predicted activities")
    parser.add_argument("--n-programs", type=int, default=6, help="Number of NMF regulatory programs")
    parser.add_argument("--top-motifs", type=int, default=25, help="Top variable motifs retained for NMF")
    parser.add_argument("--output-dir", type=Path, default=Path("output/nmf_programs"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    act_rows = []
    for cell in CELLS:
        fimo_path = args.fimo_dir / cell / "fimo.tsv"
        if not fimo_path.is_file():
            fimo_path = args.fimo_dir / cell / "fimo.txt"
        fimo = load_fimo_table(fimo_path)
        score_df = pd.read_csv(args.scores_dir / f"{cell}_all_R.csv")
        seq_ids = [f"gen{i}" for i in range(len(score_df))]

        piv = fimo.groupby(["sequence_name", "motif_id"]).size().unstack(fill_value=0)
        piv = piv.reindex(seq_ids, fill_value=0)
        piv.index = [f"{cell}|{s}" for s in seq_ids]
        frames.append(piv)

        act_rows.append(score_df[[f"R_{c}" for c in CELLS]].to_numpy(dtype=float))

    count_df = pd.concat(frames, axis=0).fillna(0.0)
    top_cols = count_df.sum(axis=0).sort_values(ascending=False).head(args.top_motifs).index.tolist()
    X = count_df[top_cols].to_numpy(dtype=float)
    activity = np.vstack(act_rows)

    nmf = NMF(n_components=args.n_programs, init="nndsvdar", random_state=0, max_iter=1000, solver="cd")
    W = nmf.fit_transform(X)
    H = nmf.components_
    W_norm = W / np.maximum(W.sum(axis=1, keepdims=True), 1e-8)

    program_rows = []
    coords = []
    for k in range(args.n_programs):
        w = W_norm[:, k]
        mean_act = (w[:, None] * activity).sum(axis=0) / max(w.sum(), 1e-8)
        xy = sum(mean_act[i] * AXIS[c] for i, c in enumerate(CELLS))
        coords.append(xy)
        top_idx = np.argsort(H[k])[::-1][:5]
        program_rows.append(
            {
                "program": f"P{k + 1}",
                "mean_JURKAT": float(mean_act[0]),
                "mean_K562": float(mean_act[1]),
                "mean_THP1": float(mean_act[2]),
                "top_motifs": ", ".join(top_cols[j] for j in top_idx),
            }
        )

    prog_df = pd.DataFrame(program_rows)
    prog_df.to_csv(args.output_dir / "nmf_programs_summary.csv", index=False)
    pd.DataFrame(H, index=[f"P{k + 1}" for k in range(args.n_programs)], columns=top_cols).to_csv(
        args.output_dir / "nmf_motif_loadings.csv"
    )

    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for c in CELLS:
        v = AXIS[c] * 2.2
        ax.plot([0, v[0]], [0, v[1]], color=CELL_COLORS[c], lw=1.2, alpha=0.6)
        ax.text(v[0] * 1.08, v[1] * 1.08, c, ha="center", va="center", fontsize=9, color=CELL_COLORS[c], fontweight="bold")
    for k, xy in enumerate(coords):
        ax.scatter(xy[0], xy[1], s=140, color="#333333", zorder=4)
        ax.text(xy[0] + 0.08, xy[1] + 0.08, f"P{k + 1}", fontsize=8.5, fontweight="bold")
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(args.output_dir / "nmf_program_map.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)

    (args.output_dir / "nmf_metadata.json").write_text(
        json.dumps({"n_programs": args.n_programs, "reconstruction_err": float(nmf.reconstruction_err_)}, indent=2),
        encoding="utf-8",
    )
    print(f"[nmf_programs] Saved NMF program map and summary to {args.output_dir}")


if __name__ == "__main__":
    main()
