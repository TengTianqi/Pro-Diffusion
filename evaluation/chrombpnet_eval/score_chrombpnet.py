#!/usr/bin/env python3
"""Score generated promoters with cell-specific ChromBPNet nobias models (Figure 3c-d & Appendix 5).

Variable-length promoter sequences are center-embedded into 2114 bp windows (N-padded or
embedded into random hg38 background windows when --hg38-fasta is provided).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.chrombpnet_loader import (
    CELLS,
    DEFAULT_MODEL_DIR,
    INPUT_LEN,
    GenomeReference,
    embed_sequence_in_template,
    load_cell_models,
    predict_logcounts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score generated promoter CSVs ({CELL}_all.csv) with cell-specific ChromBPNet models."
    )
    parser.add_argument("--input-dir", type=Path, required=True, help="Directory containing {CELL}_all.csv files")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory to save {CELL}_chrombpnet.csv")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODEL_DIR, help="Directory with {CELL}/chrombpnet_nobias.h5")
    parser.add_argument("--cells", type=str, nargs="+", default=CELLS)
    parser.add_argument("--hg38-fasta", type=Path, default=None, help="Optional hg38 FASTA to embed sequences in random 2114 bp windows")
    parser.add_argument("--chrom-sizes", type=Path, default=None, help="Optional hg38 chrom.sizes file")
    parser.add_argument("--max-samples", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=str, default=None, help="CUDA_VISIBLE_DEVICES index")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    models = load_cell_models(args.models_dir, cells=args.cells)
    genome = GenomeReference(args.hg38_fasta, args.chrom_sizes) if args.hg38_fasta else None
    rng = np.random.default_rng(args.seed)

    summary = {}
    for target in args.cells:
        src = args.input_dir / f"{target}_all.csv"
        df = pd.read_csv(src).head(args.max_samples).copy()
        seqs = df["sequence"].astype(str).tolist()
        if genome is not None:
            templates = genome.sample_random_windows(len(seqs), width=INPUT_LEN, rng=rng)
            windows = [embed_sequence_in_template(t, s, target_len=INPUT_LEN) for t, s in zip(templates, seqs)]
            already_padded = True
        else:
            windows = seqs
            already_padded = False

        logcounts = np.zeros((len(seqs), len(args.cells)), dtype=np.float64)
        for j, cell in enumerate(args.cells):
            logcounts[:, j] = predict_logcounts(
                models[cell], windows, batch_size=args.batch_size, already_padded=already_padded
            )
            df[f"logcount_{cell}"] = logcounts[:, j]
            df[f"ATAC_{cell}"] = np.expm1(logcounts[:, j])

        tidx = args.cells.index(target)
        others = [j for j in range(len(args.cells)) if j != tidx]
        df["logcount_DE"] = logcounts[:, tidx] - logcounts[:, others].max(axis=1)
        df["seq_len"] = [len(s) for s in seqs]

        out_csv = args.output_dir / f"{target}_chrombpnet.csv"
        df.to_csv(out_csv, index=False)
        summary[target] = {
            "n": len(df),
            "logcount_target_mean": float(logcounts[:, tidx].mean()),
            "logcount_de_mean": float(df["logcount_DE"].mean()),
        }
        print(f"[chrombpnet] Saved {out_csv} | target_logcount={summary[target]['logcount_target_mean']:.4f}")

    (args.output_dir / "summary_chrombpnet.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
