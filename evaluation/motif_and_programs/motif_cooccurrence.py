#!/usr/bin/env python3
"""TF-family cis-motif co-occurrence analysis and pair heatmap plotting (Figure 3f & Appendix 7)."""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Dict, Set

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import fisher_exact

from run_fimo_enrichment import bh_adjust, load_fimo_table

FAMILIES: Dict[str, Set[str]] = {
    "ETS": {
        "ETS1", "ETS2", "ETV1", "ETV2", "ETV3", "ETV4", "ETV5", "ETV6", "ETV7",
        "ELK1", "ELK3", "ELK4", "FLI1", "ERG", "FEV", "ELF1", "ELF2", "ELF3",
        "ELF4", "ELF5", "SPDEF", "ERF", "GABPA", "EHF",
    },
    "SPI": {"SPI1", "SPIB", "SPIC"},
    "IRF": {f"IRF{i}" for i in range(1, 10)},
    "STAT": {f"STAT{i}" for i in range(1, 7)},
    "EPROTEIN": {"TCF3", "TCF4", "TCF12"},
    "TCF": {"TCF7", "TCF7L1", "TCF7L2", "LEF1"},
    "HES": {
        "HES1", "HES2", "HES3", "HES4", "HES5", "HES6", "HES7",
        "HEY1", "HEY2", "HEYL", "BHLHE40", "BHLHE41",
    },
    "GATA": {f"GATA{i}" for i in range(1, 7)},
    "KLF": {f"KLF{i}" for i in range(1, 18)},
    "AP1": {
        "FOS", "FOSB", "FOSL1", "FOSL2", "JUN", "JUNB", "JUND",
        "BATF", "BATF3", "MAF", "MAFA", "MAFB", "MAFF", "MAFG", "MAFK",
        "NFE2", "NFE2L1", "NFE2L2", "BACH1", "BACH2",
    },
    "NFKB": {"NFKB1", "NFKB2", "REL", "RELA", "RELB"},
    "CEBP": {"CEBPA", "CEBPB", "CEBPD", "CEBPE", "CEBPG"},
    "IKZF": {"IKZF1", "IKZF2", "IKZF3"},
    "RUNX": {"RUNX1", "RUNX2", "RUNX3"},
    "PLAG": {"PLAG1", "PLAGL1", "PLAGL2"},
}
SYMBOL_TO_FAMILY = {sym: fam for fam, syms in FAMILIES.items() for sym in syms}

COOC_CMAP = LinearSegmentedColormap.from_list(
    "cooc_purple_red",
    [
        (0.00, "#2A1238"),
        (0.22, "#6A2158"),
        (0.46, "#E23B3B"),
        (0.62, "#F8C4A8"),
        (1.00, "#FFF6F0"),
    ],
)


def map_motif_to_families(motif_label: str) -> Set[str]:
    short = str(motif_label).split(".")[-1]
    out: Set[str] = set()
    for part in short.upper().split("::"):
        fam = SYMBOL_TO_FAMILY.get(part)
        if fam:
            out.add(fam)
    return out


def build_family_presence(fimo_df: pd.DataFrame, seq_names: list[str]) -> pd.DataFrame:
    name_col = "motif_alt_id" if "motif_alt_id" in fimo_df.columns else "motif_id"
    families = sorted(FAMILIES.keys())
    idx = {s: i for i, s in enumerate(seq_names)}
    mat = np.zeros((len(seq_names), len(families)), dtype=np.int8)
    fam_idx = {f: j for j, f in enumerate(families)}

    for label, seq in zip(fimo_df[name_col], fimo_df["sequence_name"]):
        row = idx.get(str(seq))
        if row is None:
            continue
        for fam in map_motif_to_families(label):
            mat[row, fam_idx[fam]] = 1
    return pd.DataFrame(mat, index=seq_names, columns=families)


def compute_cooccurrence_edges(presence: pd.DataFrame, cell: str, q_cut: float = 0.05) -> pd.DataFrame:
    n = len(presence)
    rows = []
    for a, b in combinations(presence.columns, 2):
        va = presence[a].to_numpy()
        vb = presence[b].to_numpy()
        both = int(((va == 1) & (vb == 1)).sum())
        a_only = int(((va == 1) & (vb == 0)).sum())
        b_only = int(((va == 0) & (vb == 1)).sum())
        neither = int(((va == 0) & (vb == 0)).sum())
        odds, pval = fisher_exact([[both, a_only], [b_only, neither]], alternative="greater")
        rows.append(
            {
                "cell": cell,
                "node_a": a,
                "node_b": b,
                "rate_gen": both / max(n, 1),
                "odds_ratio_gen": float(odds),
                "log2_or_gen": float(np.log2(max(odds, 1e-6))),
                "p_value": float(pval),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        df["q_value"] = bh_adjust(df["p_value"].to_numpy())
        df["significant"] = df["q_value"] < q_cut
    return df


def plot_cooccurrence_heatmap(presence_gen: pd.DataFrame, presence_nat: pd.DataFrame, out_pdf: Path, title: str) -> None:
    fams = list(presence_gen.columns)
    k = len(fams)
    gen_mat = (presence_gen.to_numpy().T @ presence_gen.to_numpy()) / max(len(presence_gen), 1)
    nat_mat = (presence_nat.to_numpy().T @ presence_nat.to_numpy()) / max(len(presence_nat), 1)

    combined = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(k):
            combined[i, j] = nat_mat[i, j] if i < j else (gen_mat[i, j] if i > j else np.nan)

    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    im = ax.imshow(combined, cmap=COOC_CMAP, vmin=0.0, vmax=max(0.5, float(np.nanmax(combined))))
    ax.set_xticks(range(k))
    ax.set_yticks(range(k))
    ax.set_xticklabels(fams, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(fams, fontsize=8)
    ax.set_title(f"{title} (lower: generated, upper: natural)", fontsize=9.5)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Co-occurrence rate")
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute TF-family co-occurrence networks and motif-pair heatmaps from FIMO results."
    )
    parser.add_argument("--cell", type=str, required=True, help="Target cell name (e.g., JURKAT, K562, THP1)")
    parser.add_argument("--gen-fimo", type=Path, required=True, help="FIMO output table for generated sequences")
    parser.add_argument("--nat-fimo", type=Path, required=True, help="FIMO output table for natural promoters")
    parser.add_argument("--gen-n", type=int, default=2000, help="Total generated sequences scanned")
    parser.add_argument("--nat-n", type=int, default=12335, help="Total natural sequences scanned")
    parser.add_argument("--output-dir", type=Path, default=Path("output/motif_cooccurrence"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gen_fimo = load_fimo_table(args.gen_fimo)
    nat_fimo = load_fimo_table(args.nat_fimo)
    gen_seqs = sorted(gen_fimo["sequence_name"].unique().tolist())
    if len(gen_seqs) < args.gen_n:
        gen_seqs.extend([f"_empty_gen_{i}" for i in range(args.gen_n - len(gen_seqs))])
    nat_seqs = sorted(nat_fimo["sequence_name"].unique().tolist())
    if len(nat_seqs) < args.nat_n:
        nat_seqs.extend([f"_empty_nat_{i}" for i in range(args.nat_n - len(nat_seqs))])

    gen_pres = build_family_presence(gen_fimo, gen_seqs)
    nat_pres = build_family_presence(nat_fimo, nat_seqs)

    nodes = pd.DataFrame(
        {
            "cell": args.cell,
            "node": gen_pres.columns,
            "gen_rate": gen_pres.mean(axis=0).to_numpy(),
            "nat_rate": nat_pres.mean(axis=0).to_numpy(),
        }
    )
    edges = compute_cooccurrence_edges(gen_pres, args.cell)

    nodes.to_csv(args.output_dir / f"nodes_{args.cell}.csv", index=False)
    edges.to_csv(args.output_dir / f"edges_{args.cell}.csv", index=False)
    edges[edges["significant"]].to_csv(args.output_dir / f"recovered_edges_{args.cell}.csv", index=False)

    plot_cooccurrence_heatmap(
        gen_pres,
        nat_pres,
        args.output_dir / f"motif_pair_heatmap_{args.cell}.pdf",
        title=args.cell,
    )
    print(f"[cooccurrence] Saved nodes, edges, and heatmap for {args.cell} to {args.output_dir}")


if __name__ == "__main__":
    main()
