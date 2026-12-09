#!/usr/bin/env python3
"""Compute normalized Hamming sequence novelty and internal diversity (Table 2 & Appendix 6).

Metrics per cell type:
  1. Avg. Norm. Ham. Dist.*  — mean over generated sequences of
       min_{train} Hamming(gen[:L_eff], train[:L_eff]) / valid_ACGT_sites
     where L_eff = min(len(gen), train_len).
  2. Avg. Norm. Ham. Dist.   — mean pairwise normalized Hamming distance among generated
     sequences aligned on min(len(x), len(y)) prefix positions (uniform sampling without
     replacement up to --max-pairs, default 500,000, seed=0).

Supports both Reddy (250 bp; JURKAT, K562, THP1) and Agarwal (200 bp; HepG2, K562, WTC11).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

BASE_TO_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}


def sanitize_sequence(seq: str) -> str:
    return "".join(ch if ch in "ACGT" else "N" for ch in str(seq).upper())


def load_sequences(csv_path: Path, max_n: int | None = None) -> List[str]:
    df = pd.read_csv(csv_path)
    col = "sequence" if "sequence" in df.columns else [c for c in df.columns if "seq" in c.lower()][0]
    seqs = [sanitize_sequence(s) for s in df[col].tolist()]
    return seqs[:max_n] if max_n is not None else seqs


def encode_matrix(seqs: List[str], length: int) -> np.ndarray:
    arr = np.full((len(seqs), length), 255, dtype=np.uint8)
    for i, s in enumerate(seqs):
        lim = min(len(s), length)
        for j in range(lim):
            code = BASE_TO_CODE.get(s[j])
            if code is not None:
                arr[i, j] = code
    return arr


def closest_train_distance(gen_seqs: List[str], train_mat: np.ndarray, batch_size: int = 128) -> tuple[float, float]:
    train_len = train_mat.shape[1]
    train_valid = train_mat != 255
    mins = np.empty(len(gen_seqs), dtype=np.float64)

    for start in range(0, len(gen_seqs), batch_size):
        chunk = gen_seqs[start : start + batch_size]
        g_mat = encode_matrix(chunk, train_len)
        for idx, g_row in enumerate(g_mat):
            g_valid = g_row != 255
            both_valid = train_valid & g_valid[None, :]
            denom = both_valid.sum(axis=1)
            mismatches = ((train_mat != g_row[None, :]) & both_valid).sum(axis=1)
            dists = np.where(denom > 0, mismatches / np.maximum(denom, 1), 1.0)
            mins[start + idx] = float(dists.min())

    return float(mins.mean()), float(mins.std(ddof=0))


def pairwise_internal_distance(gen_seqs: List[str], max_pairs: int = 500_000, seed: int = 0) -> tuple[float, float]:
    n = len(gen_seqs)
    if n < 2:
        return 0.0, 0.0

    max_len = max(len(s) for s in gen_seqs)
    mat = encode_matrix(gen_seqs, max_len)
    lengths = np.array([len(s) for s in gen_seqs], dtype=np.int32)
    total_pairs = n * (n - 1) // 2

    rng = np.random.default_rng(seed)
    if total_pairs <= max_pairs:
        idx_i, idx_j = np.triu_indices(n, k=1)
    else:
        idx_i = rng.integers(0, n, size=max_pairs)
        idx_j = rng.integers(0, n - 1, size=max_pairs)
        idx_j = np.where(idx_j >= idx_i, idx_j + 1, idx_j)

    dists = np.empty(len(idx_i), dtype=np.float64)
    chunk = 20_000
    for start in range(0, len(idx_i), chunk):
        i_s = idx_i[start : start + chunk]
        j_s = idx_j[start : start + chunk]
        a = mat[i_s]
        b = mat[j_s]
        min_l = np.minimum(lengths[i_s], lengths[j_s])[:, None]
        pos = np.arange(max_len)[None, :]
        valid = (pos < min_l) & (a != 255) & (b != 255)
        denom = valid.sum(axis=1)
        mismatches = ((a != b) & valid).sum(axis=1)
        dists[start : start + chunk] = np.where(denom > 0, mismatches / np.maximum(denom, 1), 1.0)

    return float(dists.mean()), float(dists.std(ddof=0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute normalized Hamming novelty (vs train) and pairwise internal diversity."
    )
    parser.add_argument("--train-csv", type=Path, required=True, help="Natural training set CSV")
    parser.add_argument(
        "--method-dirs",
        type=str,
        nargs="+",
        required=True,
        help="One or more METHOD=PATH entries containing {CELL}_all.csv files",
    )
    parser.add_argument("--cells", type=str, nargs="+", default=["JURKAT", "K562", "THP1"])
    parser.add_argument("--train-len", type=int, default=250, help="250 for Reddy, 200 for Agarwal")
    parser.add_argument("--max-n", type=int, default=2000, help="Sequences per cell to evaluate")
    parser.add_argument("--max-pairs", type=int, default=500_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-json", type=Path, default=Path("output/sequence_diversity/diversity_summary.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_seqs = load_sequences(args.train_csv, max_n=None)
    train_mat = encode_matrix(train_seqs, args.train_len)
    print(f"[diversity] Loaded {len(train_seqs)} natural training sequences (train_len={args.train_len} bp)")

    results: Dict[str, Dict[str, dict]] = {}
    for item in args.method_dirs:
        if "=" not in item:
            raise ValueError(f"Expected METHOD=PATH, got: {item}")
        method, dir_str = item.split("=", 1)
        root = Path(dir_str)
        results[method] = {}
        for cell in args.cells:
            csv_path = root / f"{cell}_all.csv"
            if not csv_path.exists():
                csv_path = root / f"{cell}_all_R.csv"
            gen_seqs = load_sequences(csv_path, max_n=args.max_n)
            ct_mean, ct_std = closest_train_distance(gen_seqs, train_mat)
            pw_mean, pw_std = pairwise_internal_distance(gen_seqs, max_pairs=args.max_pairs, seed=args.seed)
            results[method][cell] = {
                "n": len(gen_seqs),
                "closest_train_mean": ct_mean,
                "closest_train_std": ct_std,
                "pairwise_mean": pw_mean,
                "pairwise_std": pw_std,
            }
            print(
                f"  {method:15s} | {cell:6s} | closest_train={ct_mean:.4f}±{ct_std:.4f} | "
                f"pairwise={pw_mean:.4f}±{pw_std:.4f}"
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[diversity] Saved summary to {args.output_json}")


if __name__ == "__main__":
    main()
