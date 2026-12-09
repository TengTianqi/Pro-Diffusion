#!/usr/bin/env python3
"""Score promoter sequences using the independent 90-member MPRA-LegNet ensemble (Figure 3b/4 & Appendix 4)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from legnet_model import build_legnet
from train_legnet90 import PaperLegNetDataset, predict_loader


@torch.no_grad()
def ensemble_predict_one_cell(
    sequences: List[str],
    cell: str,
    device: torch.device,
    root: Path,
    batch_size: int = 512,
    seq_len: int = 250,
) -> tuple[np.ndarray, int]:
    ds_df = pd.DataFrame({"seq": sequences, "mean_value": np.zeros(len(sequences), dtype=np.float32)})
    loader = DataLoader(
        PaperLegNetDataset(ds_df, training=False, seq_len=seq_len),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    cell_root = root / cell
    preds_sum = np.zeros(len(sequences), dtype=np.float64)
    n_models = 0
    for val_fold in range(1, 11):
        for test_fold in range(1, 11):
            if val_fold == test_fold:
                continue
            ckpt_path = cell_root / f"model_{val_fold}_{test_fold}" / "best_model.pt"
            if not ckpt_path.is_file():
                continue
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            model = build_legnet(int(ckpt.get("stem_ks", 11)), int(ckpt.get("ef_ks", 9))).to(device)
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
            preds_sum += predict_loader(model, loader, device)
            n_models += 1
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if n_models == 0:
        raise FileNotFoundError(f"No MPRA-LegNet checkpoints found under {cell_root}")
    return preds_sum / n_models, n_models


def dual_specificity_fraction(preds: np.ndarray, target_idx: int, tau: float) -> float:
    """Fraction of sequences satisfying both DE > tau and max_other closer to min_other than target."""
    others = [i for i in range(preds.shape[1]) if i != target_idx]
    target = preds[:, target_idx]
    max_other = preds[:, others].max(axis=1)
    min_other = preds[:, others].min(axis=1)
    crit1 = (target - max_other) > tau
    crit2 = (max_other - min_other) < (target - max_other)
    return float(np.mean(crit1 & crit2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score a CSV of DNA sequences with the 90-member MPRA-LegNet ensemble."
    )
    parser.add_argument("--input", type=Path, required=True, help="Input CSV with a 'sequence' column")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path")
    parser.add_argument("--target", type=str, required=True, help="Target cell name")
    parser.add_argument("--cells", type=str, default="JURKAT,K562,THP1", help="Comma-separated readout cells")
    parser.add_argument("--models-root", type=Path, required=True, help="Root dir containing <CELL>/model_i_j/best_model.pt")
    parser.add_argument("--seq-len", type=int, default=250, help="250 for Reddy, 200 for Agarwal")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    cells = [c.strip() for c in args.cells.split(",") if c.strip()]
    if args.target not in cells:
        raise ValueError(f"Target '{args.target}' must be in cells {cells}")

    df = pd.read_csv(args.input)
    seqs = df["sequence"].astype(str).tolist()
    cols = []
    n_models_map = {}
    for cell in cells:
        pred, n_models = ensemble_predict_one_cell(
            seqs, cell, device, args.models_root, batch_size=args.batch_size, seq_len=args.seq_len
        )
        cols.append(pred)
        n_models_map[cell] = n_models

    pred_mat = np.stack(cols, axis=1)
    ti = cells.index(args.target)
    others = [i for i in range(len(cells)) if i != ti]
    de = pred_mat[:, ti] - pred_mat[:, others].max(axis=1)

    out = pd.DataFrame({"sequence": seqs})
    for j, c in enumerate(cells):
        out[f"R_{c}"] = pred_mat[:, j]
    out["R_DE_score"] = de
    out["target_celltype"] = args.target

    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    stats = {
        "target": args.target,
        "n_sequences": len(seqs),
        "n_models_per_cell": n_models_map,
        "target_mean": float(pred_mat[:, ti].mean()),
        "target_std": float(pred_mat[:, ti].std()),
        "de_mean": float(de.mean()),
        "de_std": float(de.std()),
        "dual_spec_tau0.0": dual_specificity_fraction(pred_mat, ti, 0.0),
        "dual_spec_tau0.5": dual_specificity_fraction(pred_mat, ti, 0.5),
        "dual_spec_tau1.0": dual_specificity_fraction(pred_mat, ti, 1.0),
    }
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
