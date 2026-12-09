#!/usr/bin/env python3
"""Train independent 90-member nested-CV MPRA-LegNet evaluator for one cell type (Figure 3b/4 & Appendix 4)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from legnet_model import build_legnet, reverse_complement

CODES = {"A": 0, "G": 1, "C": 2, "T": 3, "N": 4}
FORWARD_SIDE = "GGCCCGCTCTAGACCTGCAGG"
REVERSE_SIDE = "CACTAGAGGGTATATAATGGAAGCTCGACTTCCAGCTTGGCAATCCGGTACTGT"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seq_to_tensor(seq: str, length: int = 250) -> torch.Tensor:
    """Center-crop or center-N-pad variable-length DNA sequences to fixed ``length`` and one-hot encode."""
    s = str(seq).upper()
    if len(s) > length:
        start = (len(s) - length) // 2
        s = s[start : start + length]
    elif len(s) < length:
        pad = length - len(s)
        left = pad // 2
        s = "N" * left + s + "N" * (pad - left)
    idx = [CODES.get(ch, 4) for ch in s]
    code = F.one_hot(torch.tensor(idx, dtype=torch.long), num_classes=5).float()
    code[code[:, 4] == 1] = 0.25
    return code[:, :4].transpose(0, 1)


class PaperLegNetDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        training: bool = False,
        reverse_augment: bool = True,
        use_shift: bool = True,
        seq_len: int = 250,
    ):
        self.seqs = df["seq"].astype(str).tolist()
        self.y = df["mean_value"].astype(np.float32).values
        self.training = training
        self.reverse_augment = reverse_augment and training
        self.use_shift = use_shift and training
        self.seq_len = seq_len

    def __len__(self) -> int:
        return len(self.seqs)

    def _shift_seq(self, seq: str) -> str:
        if not self.use_shift:
            return seq
        shift = random.randint(0, len(FORWARD_SIDE))
        if shift > 0:
            seq = seq[shift:] + REVERSE_SIDE[:shift]
        return seq

    def __getitem__(self, idx: int):
        seq = self._shift_seq(self.seqs[idx])
        if self.reverse_augment and random.random() < 0.5:
            seq = reverse_complement(seq)
        return seq_to_tensor(seq, length=self.seq_len), torch.tensor(self.y[idx], dtype=torch.float32)


@torch.no_grad()
def predict_loader(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    preds = []
    for x, _ in loader:
        preds.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_one_fold(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    *,
    device: torch.device,
    seq_len: int,
    epochs: int,
    batch_size: int,
    max_lr: float,
    weight_decay: float,
    stem_ks: int,
    ef_ks: int,
    seed: int,
) -> tuple[dict, float]:
    set_seed(seed)
    train_loader = DataLoader(
        PaperLegNetDataset(train_df, training=True, seq_len=seq_len),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    val_loader = DataLoader(
        PaperLegNetDataset(val_df, training=False, seq_len=seq_len),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    model = build_legnet(stem_ks=stem_ks, ef_ks=ef_ks).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=max_lr / 25.0, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lr,
        epochs=epochs,
        steps_per_epoch=max(len(train_loader), 1),
        pct_start=0.3,
        cycle_momentum=False,
    )
    criterion = nn.MSELoss()

    best_r = -2.0
    best_state = None
    val_y = val_df["mean_value"].to_numpy(dtype=np.float32)

    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            scheduler.step()

        preds = predict_loader(model, val_loader, device)
        r = float(stats.pearsonr(val_y, preds)[0])
        if r > best_r:
            best_r = r
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    return best_state, best_r


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train 90-member nested 10-fold CV MPRA-LegNet evaluator for a single cell type."
    )
    parser.add_argument("--cell", type=str, required=True, help="Cell name (e.g., JURKAT, K562, THP1, HepG2, WTC11)")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory containing <CELL>.tsv from prepare_folds.py")
    parser.add_argument("--output-dir", type=str, required=True, help="Root checkpoint directory for the 90-model ensemble")
    parser.add_argument("--seq-len", type=int, default=250, help="Target sequence length (250 for Reddy, 200 for Agarwal)")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--stem-ks", type=int, default=11)
    parser.add_argument("--ef-ks", type=int, default=9)
    parser.add_argument("--seed", type=int, default=777)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    df = pd.read_csv(Path(args.data_dir) / f"{args.cell}.tsv", sep="\t")
    cell_out = Path(args.output_dir) / args.cell
    cell_out.mkdir(parents=True, exist_ok=True)

    summary = []
    for val_fold in range(1, 11):
        for test_fold in range(1, 11):
            if val_fold == test_fold:
                continue
            train_df = df[(df["fold"] != val_fold) & (df["fold"] != test_fold)].reset_index(drop=True)
            val_df = df[df["fold"] == val_fold].reset_index(drop=True)
            fold_seed = args.seed + val_fold * 100 + test_fold

            best_state, best_r = train_one_fold(
                train_df,
                val_df,
                device=device,
                seq_len=args.seq_len,
                epochs=args.epochs,
                batch_size=args.batch_size,
                max_lr=args.max_lr,
                weight_decay=args.weight_decay,
                stem_ks=args.stem_ks,
                ef_ks=args.ef_ks,
                seed=fold_seed,
            )
            fold_dir = cell_out / f"model_{val_fold}_{test_fold}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "stem_ks": args.stem_ks,
                    "ef_ks": args.ef_ks,
                    "val_pearson": best_r,
                    "val_fold": val_fold,
                    "test_fold": test_fold,
                },
                fold_dir / "best_model.pt",
            )
            summary.append({"val_fold": val_fold, "test_fold": test_fold, "val_pearson": best_r})
            print(f"[{args.cell}] model_{val_fold}_{test_fold} | val_r={best_r:.4f}", flush=True)

    (cell_out / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{args.cell}] Completed {len(summary)}/90 models under {cell_out}")


if __name__ == "__main__":
    main()
