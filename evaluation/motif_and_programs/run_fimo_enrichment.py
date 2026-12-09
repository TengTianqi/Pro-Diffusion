#!/usr/bin/env python3
"""FIMO motif scanning, Fisher/BH enrichment, and 250 bp length-normalized density check (Figure 3e & Appendix 7)."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact


def bh_adjust(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return np.array([], dtype=float)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out


def csv_to_fasta(csv_path: Path, fasta_path: Path, prefix: str = "seq") -> Dict[str, int]:
    df = pd.read_csv(csv_path)
    seqs = df["sequence"].astype(str).str.upper().tolist()
    fasta_path.parent.mkdir(parents=True, exist_ok=True)
    lengths: Dict[str, int] = {}
    with fasta_path.open("w", encoding="utf-8") as fh:
        for i, seq in enumerate(seqs):
            name = f"{prefix}{i}"
            lengths[name] = len(seq)
            fh.write(f">{name}\n{seq}\n")
    return lengths


def run_fimo(meme_file: Path, fasta_path: Path, out_dir: Path, thresh: float = 1e-4) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ["fimo", "--oc", str(out_dir), "--thresh", str(thresh), str(meme_file), str(fasta_path)]
    subprocess.run(cmd, check=True)
    for name in ("fimo.tsv", "fimo.txt"):
        cand = out_dir / name
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"FIMO completed but neither fimo.tsv nor fimo.txt was found in {out_dir}")


def load_fimo_table(fimo_path: Path) -> pd.DataFrame:
    df = pd.read_csv(fimo_path, sep="\t", comment="#")
    df.columns = [c.lstrip("#").strip() for c in df.columns]
    rename = {
        "motif_id": "motif_id",
        "pattern name": "motif_id",
        "motif_alt_id": "motif_alt_id",
        "sequence_name": "sequence_name",
        "sequence name": "sequence_name",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    df = df[df["motif_id"].notna() & df["sequence_name"].notna()].copy()
    df["motif_id"] = df["motif_id"].astype(str)
    df["sequence_name"] = df["sequence_name"].astype(str)
    return df


def summarize_fimo_density(
    fimo_df: pd.DataFrame,
    seq_lengths: Dict[str, int],
    ref_len_bp: float = 250.0,
) -> Tuple[pd.DataFrame, dict]:
    """Compute per-motif occupancy, raw hits/seq, and length-normalized hits per ``ref_len_bp`` bp."""
    n_seq = len(seq_lengths)
    mean_len = float(np.mean(list(seq_lengths.values())))
    total_bp = float(sum(seq_lengths.values()))
    total_hits = int(len(fimo_df))

    seq_counts = fimo_df.groupby("motif_id")["sequence_name"].nunique().rename("n_seqs_with_hit")
    hit_counts = fimo_df.groupby("motif_id").size().rename("n_hits")
    per_motif = pd.concat([seq_counts, hit_counts], axis=1).reset_index()
    per_motif["proportion"] = per_motif["n_seqs_with_hit"] / max(n_seq, 1)
    per_motif["mean_hits_per_seq"] = per_motif["n_hits"] / max(n_seq, 1)
    per_motif["hits_per_250bp"] = per_motif["n_hits"] / max(total_bp / ref_len_bp, 1e-8)

    overall = {
        "n_sequences": n_seq,
        "mean_length_bp": mean_len,
        "total_hits": total_hits,
        "raw_hits_per_seq": total_hits / max(n_seq, 1),
        "hits_per_250bp": total_hits / max(total_bp / ref_len_bp, 1e-8),
    }
    return per_motif, overall


def compare_enrichment(
    gen_stats: pd.DataFrame,
    bg_stats: pd.DataFrame,
    n_gen: int,
    n_bg: int,
) -> pd.DataFrame:
    merged = pd.merge(
        gen_stats,
        bg_stats[["motif_id", "n_seqs_with_hit", "proportion", "hits_per_250bp"]],
        on="motif_id",
        how="outer",
        suffixes=("_gen", "_bg"),
    ).fillna(0)

    pvals = []
    odds = []
    for row in merged.itertuples(index=False):
        a = int(row.n_seqs_with_hit_gen)
        b = max(n_gen - a, 0)
        c = int(row.n_seqs_with_hit_bg)
        d = max(n_bg - c, 0)
        od, p = fisher_exact([[a, b], [c, d]], alternative="greater")
        odds.append(float(od))
        pvals.append(float(p))

    merged["odds_ratio"] = odds
    merged["p_value"] = pvals
    merged["q_value"] = bh_adjust(np.array(pvals))
    merged["rate_diff"] = merged["proportion_gen"] - merged["proportion_bg"]
    merged["density_ratio_250bp"] = merged["hits_per_250bp_gen"] / np.maximum(merged["hits_per_250bp_bg"], 1e-8)
    merged["significant"] = (merged["q_value"] < 0.05) & (merged["rate_diff"] >= 0.05)
    return merged.sort_values(["rate_diff", "q_value"], ascending=[False, True])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FIMO motif enrichment and 250 bp length-normalized density analysis."
    )
    parser.add_argument("--gen-csv", type=Path, required=True, help="Generated sequences CSV (with 'sequence' column)")
    parser.add_argument("--bg-csv", type=Path, required=True, help="Natural background sequences CSV")
    parser.add_argument("--meme-file", type=Path, default=None, help="JASPAR 2022 MEME file (required unless --gen-fimo/--bg-fimo supplied)")
    parser.add_argument("--gen-fimo", type=Path, default=None, help="Precomputed FIMO TSV/TXT for generated sequences")
    parser.add_argument("--bg-fimo", type=Path, default=None, help="Precomputed FIMO TSV/TXT for background sequences")
    parser.add_argument("--thresh", type=float, default=1e-4)
    parser.add_argument("--ref-len-bp", type=float, default=250.0, help="Reference length for density normalization")
    parser.add_argument("--output-dir", type=Path, default=Path("output/motif_enrichment"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    gen_lens = csv_to_fasta(args.gen_csv, args.output_dir / "generated.fa", prefix="gen")
    bg_lens = csv_to_fasta(args.bg_csv, args.output_dir / "background.fa", prefix="bg")

    if args.gen_fimo is None:
        if args.meme_file is None:
            raise ValueError("Provide either --gen-fimo or --meme-file to run FIMO.")
        gen_fimo_path = run_fimo(args.meme_file, args.output_dir / "generated.fa", args.output_dir / "fimo_gen", args.thresh)
    else:
        gen_fimo_path = args.gen_fimo

    if args.bg_fimo is None:
        if args.meme_file is None:
            raise ValueError("Provide either --bg-fimo or --meme-file to run FIMO.")
        bg_fimo_path = run_fimo(args.meme_file, args.output_dir / "background.fa", args.output_dir / "fimo_bg", args.thresh)
    else:
        bg_fimo_path = args.bg_fimo

    gen_stats, gen_overall = summarize_fimo_density(load_fimo_table(gen_fimo_path), gen_lens, ref_len_bp=args.ref_len_bp)
    bg_stats, bg_overall = summarize_fimo_density(load_fimo_table(bg_fimo_path), bg_lens, ref_len_bp=args.ref_len_bp)

    enriched = compare_enrichment(gen_stats, bg_stats, len(gen_lens), len(bg_lens))
    enriched.to_csv(args.output_dir / "motif_enrichment_and_250bp_density.csv", index=False)

    summary = {
        "generated": gen_overall,
        "background": bg_overall,
        "length_normalized_fold_enrichment": gen_overall["hits_per_250bp"] / max(bg_overall["hits_per_250bp"], 1e-8),
        "n_significant_motifs": int(enriched["significant"].sum()),
    }
    (args.output_dir / "length_normalized_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
