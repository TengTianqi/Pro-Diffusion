#!/usr/bin/env python3
"""Cross-model quantile normalization for ChromBPNet log-count accessibility scores (Figure 3c-d & Appendix 5)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.chrombpnet_loader import (
    CELLS,
    cross_model_quantile_normalize,
    rank_percentile_per_column,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Apply cross-model quantile normalization across ChromBPNet cell models."
    )
    parser.add_argument(
        "--scored-dirs",
        type=str,
        nargs="+",
        required=True,
        help="List of METHOD=PATH entries pointing to directories with {CELL}_chrombpnet.csv",
    )
    parser.add_argument("--cells", type=str, nargs="+", default=CELLS)
    parser.add_argument("--bg-cache", type=Path, default=None, help="Optional .npy (N_bg, C) random hg38 logcounts")
    parser.add_argument("--output-dir", type=Path, default=Path("output/chrombpnet_qn"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    cells = list(args.cells)

    blocks: List[Tuple[str, str, pd.DataFrame]] = []
    for item in args.scored_dirs:
        if "=" not in item:
            raise ValueError(f"Expected METHOD=PATH format, got: {item}")
        method, path_str = item.split("=", 1)
        root = Path(path_str)
        for cell in cells:
            df = pd.read_csv(root / f"{cell}_chrombpnet.csv")
            blocks.append((method, cell, df))

    mats = [df[[f"logcount_{c}" for c in cells]].to_numpy(dtype=np.float64) for _, _, df in blocks]
    sizes = [m.shape[0] for m in mats]
    if args.bg_cache and args.bg_cache.exists():
        bg = np.load(args.bg_cache)
        mats.append(bg)
        sizes.append(bg.shape[0])

    pooled = np.vstack(mats)
    qn = cross_model_quantile_normalize(pooled)
    pct = rank_percentile_per_column(qn)

    summary: Dict[str, Dict[str, dict]] = {}
    cursor = 0
    for (method, cell, df), n in zip(blocks, sizes[: len(blocks)]):
        sub_qn = qn[cursor : cursor + n]
        sub_pct = pct[cursor : cursor + n]
        cursor += n

        out_df = df.copy()
        for j, c in enumerate(cells):
            out_df[f"logqn_{c}"] = sub_qn[:, j]
            out_df[f"logqn_pct_{c}"] = sub_pct[:, j]

        tidx = cells.index(cell)
        others = [j for j in range(len(cells)) if j != tidx]
        de_qn = sub_qn[:, tidx] - sub_qn[:, others].max(axis=1)
        out_df["logqn_DE"] = de_qn

        out_path = args.output_dir / method / f"{cell}_chrombpnet_qn.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)

        summary.setdefault(method, {})[cell] = {
            "n": int(n),
            "target_logqn_mean": float(sub_qn[:, tidx].mean()),
            "target_logqn_median": float(np.median(sub_qn[:, tidx])),
            "de_logqn_mean": float(de_qn.mean()),
            "frac_target_max": float(np.mean(de_qn > 0.0)),
        }

    (args.output_dir / "summary_log_qn.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
