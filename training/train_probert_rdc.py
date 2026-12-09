#!/usr/bin/env python3
"""Train ProBERT-RDC (noise-aware contrastive predictor) or ProBERT-R (clean validator)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import transformers
import yaml
from scipy.stats import pearsonr
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.contrastive_classifier import DenoisingContrastiveTrainer, create_contrastive_classifier
from models.diffusion_lm.external_embedding import ExternalWordEmbedding
from models.dnabert_safe_load import patch_dnabert_from_pretrained
from training.dlm_dataset import PrecomputedEmbeddingDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_parser(default_mode: str = "diffusion") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train ProBERT-RDC (noise-aware contrastive predictor) or ProBERT-R (clean validator)."
    )
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config (e.g., configs/reddy_rdc.yaml)")
    parser.add_argument("--train-data", type=str, default=None)
    parser.add_argument("--val-data", type=str, default=None)
    parser.add_argument("--test-data", type=str, default=None)
    parser.add_argument("--task-names", type=str, nargs="+", default=None)
    parser.add_argument("--dnabert-path", type=str, default=None)
    parser.add_argument("--dlm-checkpoint", type=str, default=None, help="DLM checkpoint providing frozen word embeddings")
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--augmentation-mode", type=str, default=None, choices=["diffusion", "clean_only"])
    parser.add_argument("--contrastive-mode", type=str, default=None, choices=["reconstruction", "combined", "intensity", "denoising"])
    parser.add_argument("--lambda-contrastive", type=float, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--diffusion-timesteps", type=int, default=None)
    parser.add_argument("--num-noisy-samples", type=int, default=None)
    parser.add_argument("--timestep-strategy", type=str, default=None, choices=["uniform", "importance", "early_focus"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.set_defaults(_default_mode=default_mode)
    return parser


def resolve_config(args: argparse.Namespace) -> dict:
    cfg = {
        "train_data": "data/reddy/train.csv",
        "val_data": "data/reddy/val.csv",
        "test_data": "data/reddy/test.csv",
        "task_names": ["JURKAT", "K562", "THP1"],
        "dnabert_path": "pretrained/DNABERT-2-117M",
        "dlm_checkpoint": None,
        "output_dir": "checkpoints/reddy/probert_rdc",
        "max_seq_len": 62,
        "hidden_dim": 768,
        "time_embed_dim": 256,
        "proj_dim": 256,
        "dropout": 0.1,
        "pooling_method": "cls",
        "freeze_embeddings": True,
        "augmentation_mode": args._default_mode,
        "contrastive_mode": "reconstruction",
        "lambda_contrastive": 0.0 if args._default_mode == "clean_only" else 1.0,
        "temperature": 0.07,
        "diffusion_timesteps": 2000,
        "beta_start": 0.0001,
        "beta_end": 0.02,
        "beta_schedule": "linear",
        "num_noisy_samples": 1 if args._default_mode == "clean_only" else 3,
        "timestep_strategy": "uniform",
        "batch_size": 256 if args._default_mode == "clean_only" else 32,
        "num_epochs": 100,
        "lr": 1e-4,
        "weight_decay": 0.01,
        "seed": 42,
    }
    if args.config:
        loaded = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        cfg.update(loaded)
    for key in [
        "train_data",
        "val_data",
        "test_data",
        "task_names",
        "dnabert_path",
        "dlm_checkpoint",
        "output_dir",
        "max_seq_len",
        "batch_size",
        "num_epochs",
        "lr",
        "weight_decay",
        "augmentation_mode",
        "contrastive_mode",
        "lambda_contrastive",
        "temperature",
        "diffusion_timesteps",
        "num_noisy_samples",
        "timestep_strategy",
        "seed",
    ]:
        val = getattr(args, key, None)
        if val is not None:
            cfg[key] = val
    return cfg


@torch.no_grad()
def evaluate_clean(model: torch.nn.Module, loader: DataLoader, device: torch.device, task_names: List[str]) -> Dict[str, float]:
    model.eval()
    preds_all, labels_all = [], []
    for batch in loader:
        embeds = batch["embeddings"].to(device)
        mask = batch["attention_mask"].to(device)
        t_zero = torch.zeros(embeds.size(0), dtype=torch.long, device=device)
        logits = model(inputs_embeds=embeds, timesteps=t_zero, attention_mask=mask)["logits"]
        preds_all.append(logits.cpu().numpy())
        labels_all.append(batch["labels"].numpy())
    preds = np.concatenate(preds_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)

    metrics: Dict[str, float] = {}
    corrs = []
    for i, name in enumerate(task_names):
        r = float(pearsonr(labels[:, i], preds[:, i])[0])
        metrics[f"{name}_pearson"] = r
        corrs.append(r)
    metrics["mean_pearson"] = float(np.mean(corrs))
    metrics["mse"] = float(np.mean((preds - labels) ** 2))
    model.train()
    return metrics


def run_training(cfg: dict, gpu: int = 0) -> None:
    patch_dnabert_from_pretrained()
    set_seed(int(cfg["seed"]))
    device = torch.device(f"cuda:{gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "hyperparameters.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    tokenizer = transformers.AutoTokenizer.from_pretrained(cfg["dnabert_path"], trust_remote_code=True)
    ext_embed = ExternalWordEmbedding(
        cfg["dnabert_path"],
        freeze=bool(cfg["freeze_embeddings"]),
        embedding_checkpoint=cfg.get("dlm_checkpoint"),
    ).to(device)

    train_ds = PrecomputedEmbeddingDataset(
        cfg["train_data"], tokenizer, ext_embed, cfg["task_names"], max_seq_len=int(cfg["max_seq_len"]), device=device
    )
    val_ds = PrecomputedEmbeddingDataset(
        cfg["val_data"], tokenizer, ext_embed, cfg["task_names"], max_seq_len=int(cfg["max_seq_len"]), device=device
    )
    train_loader = DataLoader(train_ds, batch_size=int(cfg["batch_size"]), shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=128, shuffle=False)

    model = create_contrastive_classifier(
        dnabert_path=cfg["dnabert_path"],
        num_tasks=len(cfg["task_names"]),
        hidden_dim=int(cfg["hidden_dim"]),
        time_embed_dim=int(cfg["time_embed_dim"]),
        proj_dim=int(cfg["proj_dim"]),
        dropout=float(cfg["dropout"]),
        pooling_method=str(cfg["pooling_method"]),
        diffusion_word_embeddings=ext_embed.embedding,
        freeze_embeddings=bool(cfg["freeze_embeddings"]),
    ).to(device)

    trainer = DenoisingContrastiveTrainer(
        model=model,
        diffusion_timesteps=int(cfg["diffusion_timesteps"]),
        beta_start=float(cfg["beta_start"]),
        beta_end=float(cfg["beta_end"]),
        beta_schedule=str(cfg["beta_schedule"]),
        temperature=float(cfg["temperature"]),
        lambda_contrastive=float(cfg["lambda_contrastive"]),
        contrastive_mode=str(cfg["contrastive_mode"]),
        augmentation_mode=str(cfg["augmentation_mode"]),
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable, lr=float(cfg["lr"]), weight_decay=float(cfg["weight_decay"]))
    scheduler = CosineAnnealingLR(optimizer, T_max=int(cfg["num_epochs"]))

    best_val_r = -1.0
    for epoch in range(1, int(cfg["num_epochs"]) + 1):
        model.train()
        total_loss_sum = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['num_epochs']}", leave=False):
            optimizer.zero_grad()
            out = trainer.training_step(
                clean_embeds=batch["embeddings"].to(device),
                labels=batch["labels"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                timestep_strategy=str(cfg["timestep_strategy"]),
                num_noisy_samples=int(cfg["num_noisy_samples"]),
            )
            out["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            total_loss_sum += float(out["total_loss"].item())

        scheduler.step()
        val_metrics = evaluate_clean(model, val_loader, device, cfg["task_names"])
        avg_loss = total_loss_sum / max(len(train_loader), 1)
        print(
            f"[Epoch {epoch:03d}] loss={avg_loss:.4f} | val_mean_r={val_metrics['mean_pearson']:.4f} "
            f"| val_mse={val_metrics['mse']:.4f}",
            flush=True,
        )

        if val_metrics["mean_pearson"] > best_val_r:
            best_val_r = val_metrics["mean_pearson"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "config": {
                        "num_tasks": len(cfg["task_names"]),
                        "task_names": cfg["task_names"],
                        "pooling_method": cfg["pooling_method"],
                        "hidden_dim": cfg["hidden_dim"],
                        "time_embed_dim": cfg["time_embed_dim"],
                        "proj_dim": cfg["proj_dim"],
                        "dropout": cfg["dropout"],
                    },
                    "val_metrics": val_metrics,
                },
                out_dir / "best_model.pt",
            )

    print(f"[train_probert] Done. Best validation mean Pearson r = {best_val_r:.4f} ({out_dir / 'best_model.pt'})")


def main() -> None:
    parser = build_parser(default_mode="diffusion")
    args = parser.parse_args()
    cfg = resolve_config(args)
    run_training(cfg, gpu=args.gpu)


if __name__ == "__main__":
    main()
