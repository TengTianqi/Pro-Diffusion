#!/usr/bin/env python3
"""Prepare 10-fold TSV files for independent 90-member MPRA-LegNet nested CV training."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build 10-fold TSV splits per cell type for 90-member MPRA-LegNet training."
    )
    parser.add_argument("--train-csv", type=str, required=True, help="Training split CSV")
    parser.add_argument("--val-csv", type=str, default=None, help="Optional validation CSV merged into 10-fold CV pool")
    parser.add_argument("--cells", type=str, nargs="+", default=["JURKAT", "K562", "THP1"])
    parser.add_argument("--output-dir", type=str, required=True, help="Directory to write <CELL>.tsv files")
    parser.add_argument("--n-folds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=777)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frames = [pd.read_csv(args.train_csv)]
    if args.val_csv:
        frames.append(pd.read_csv(args.val_csv))
    df = pd.concat(frames, ignore_index=True)

    rng = np.random.default_rng(args.seed)
    folds = (rng.permutation(len(df)) % args.n_folds) + 1

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for cell in args.cells:
        if cell not in df.columns:
            raise ValueError(f"Column '{cell}' not found in dataset columns: {list(df.columns)}")
        out = pd.DataFrame(
            {
                "seq": df["sequence"].astype(str),
                "mean_value": df[cell].astype(np.float32),
                "fold": folds,
            }
        )
        out_path = out_dir / f"{cell}.tsv"
        out.to_csv(out_path, sep="\t", index=False)
        print(f"[prepare_folds] Saved {out_path} (n={len(out)}, folds=1..{args.n_folds})")


if __name__ == "__main__":
    main()
