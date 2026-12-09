#!/usr/bin/env python3
"""Train the Pro-Diffusion latent-space Transformer denoiser (DLMTransformerDenoiser)."""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.diffusion_lm.checkpoint import build_dlm_model, save_dlm_checkpoint, save_run_metadata
from models.diffusion_lm.config import DLMConfig
from training.dlm_dataset import DLMSequenceDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> DLMConfig:
    parser = argparse.ArgumentParser(
        description="Train Pro-Diffusion continuous latent Gaussian diffusion denoiser."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config (e.g., configs/reddy_dlm.yaml)")
    parser.add_argument("--train-data", type=str, default=None, help="Training CSV with a 'sequence' column")
    parser.add_argument("--val-data", type=str, default=None, help="Validation CSV with a 'sequence' column")
    parser.add_argument("--dnabert-path", type=str, default=None, help="Local directory or HF id for DNABERT-2-117M")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save checkpoints and metadata")
    parser.add_argument("--batch-size", type=int, default=None, help="Effective global batch size")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--denoiser-lr", type=float, default=None)
    parser.add_argument("--timesteps", type=int, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--min-epochs", type=int, default=None)
    parser.add_argument("--patience-epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=None, help="CUDA device index (default: cuda:0 if available)")
    args = parser.parse_args()

    cfg = DLMConfig.from_yaml(args.config) if args.config else DLMConfig()
    overrides = {
        "train_data": args.train_data,
        "val_data": args.val_data,
        "dnabert_path": args.dnabert_path,
        "output_dir": args.output_dir,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "denoiser_lr": args.denoiser_lr,
        "timesteps": args.timesteps,
        "max_seq_len": args.max_seq_len,
        "max_epochs": args.max_epochs,
        "min_epochs": args.min_epochs,
        "patience_epochs": args.patience_epochs,
        "seed": args.seed,
    }
    for key, val in overrides.items():
        if val is not None:
            setattr(cfg, key, val)

    if args.gpu is not None:
        cfg.device = f"cuda:{args.gpu}"
    elif not torch.cuda.is_available():
        cfg.device = "cpu"
    return cfg


@torch.no_grad()
def evaluate_mse(model, loader: DataLoader, device: torch.device) -> float:
    model.denoiser.eval()
    total_loss = 0.0
    total_count = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        x0 = model.embed_input_ids(input_ids)
        b = x0.shape[0]
        t = torch.randint(0, model.diffusion.timesteps, (b,), device=device, dtype=torch.long)
        mse, _ = model.diffusion.compute_mse_loss(model.denoiser, x0, t)
        total_loss += float(mse.item()) * b
        total_count += b
    model.denoiser.train()
    return total_loss / max(total_count, 1)


def main() -> None:
    cfg = parse_args()
    set_seed(cfg.seed)
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    os.makedirs(cfg.output_dir, exist_ok=True)
    save_run_metadata(cfg.output_dir, cfg)

    train_ds = DLMSequenceDataset(cfg.train_data, cfg.dnabert_path, cfg.max_seq_len)
    val_ds = DLMSequenceDataset(cfg.val_data, cfg.dnabert_path, cfg.max_seq_len)

    accum_steps = max(1, cfg.gradient_accumulation_steps)
    micro_batch = max(1, cfg.batch_size // accum_steps)
    train_loader = DataLoader(train_ds, batch_size=micro_batch, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=micro_batch, shuffle=False, num_workers=2)

    model, _, denoiser, _ = build_dlm_model(cfg, device)
    trainable = [p for p in denoiser.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=cfg.denoiser_lr, weight_decay=cfg.weight_decay)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    trainable_params = sum(p.numel() for p in trainable) / 1e6
    print(f"[train_dlm] Device={device} | Total={total_params:.2f}M | Trainable={trainable_params:.2f}M")

    best_val = math.inf
    epochs_without_improve = 0
    global_step = 0

    for epoch in range(1, cfg.max_epochs + 1):
        denoiser.train()
        optimizer.zero_grad()
        running_loss = 0.0
        micro_count = 0

        for step_idx, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.max_epochs}", leave=False), start=1):
            input_ids = batch["input_ids"].to(device)
            loss, _ = model.forward_train(input_ids)
            (loss / accum_steps).backward()
            running_loss += float(loss.item())
            micro_count += 1

            if step_idx % accum_steps == 0 or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip)
                if global_step < cfg.warmup_steps:
                    lr = cfg.denoiser_lr * float(global_step + 1) / max(cfg.warmup_steps, 1)
                    for pg in optimizer.param_groups:
                        pg["lr"] = lr
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1

        train_mse = running_loss / max(micro_count, 1)
        val_mse = evaluate_mse(model, val_loader, device)
        print(f"[Epoch {epoch:03d}] step={global_step} train_mse={train_mse:.5f} val_mse={val_mse:.5f}", flush=True)

        if val_mse < best_val - cfg.early_stop_min_delta:
            best_val = val_mse
            epochs_without_improve = 0
            save_dlm_checkpoint(
                os.path.join(cfg.output_dir, "best_model.pt"),
                model,
                cfg,
                step=global_step,
                epoch=epoch,
                val_metrics={"val_mse": val_mse},
            )
        else:
            epochs_without_improve += 1

        if epoch >= cfg.min_epochs and epochs_without_improve >= cfg.patience_epochs:
            print(f"[train_dlm] Early stopping at epoch {epoch} (best val_mse={best_val:.5f})")
            break

    save_dlm_checkpoint(
        os.path.join(cfg.output_dir, "final_model.pt"),
        model,
        cfg,
        step=global_step,
        epoch=epoch,
        val_metrics={"best_val_mse": best_val},
    )
    print(f"[train_dlm] Saved final checkpoint to {os.path.join(cfg.output_dir, 'final_model.pt')}")


if __name__ == "__main__":
    main()
