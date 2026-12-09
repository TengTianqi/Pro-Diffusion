#!/usr/bin/env python3
"""Generate de novo cell-type-specific promoter sequences with Pro-Diffusion."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from generation.guided_sampler import (
    ProDiffusionGuidedSampler,
    round_embeddings_knn,
    tokens_to_sequences,
)
from models.diffusion_lm.checkpoint import load_dlm_checkpoint
from models.dnabert_safe_load import patch_dnabert_from_pretrained
from models.probert_r_loader import load_probert_predictor


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predictor-guided de novo cell-type-specific promoter generation (Pro-Diffusion)."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to generation YAML config (e.g., configs/reddy_generation.yaml or configs/agarwal_generation.yaml)",
    )
    parser.add_argument(
        "--cell",
        type=str,
        default=None,
        help="Target cell name defined in config (e.g., JURKAT, K562, THP1, HepG2, WTC11)",
    )
    parser.add_argument("--dlm-checkpoint", type=str, default=None)
    parser.add_argument("--rdc-checkpoint", type=str, default=None)
    parser.add_argument("--dnabert-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--cell-names", type=str, nargs="+", default=None)
    parser.add_argument("--target-celltype", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--encourage-weight", type=float, default=None)
    parser.add_argument("--suppress-weight", type=float, default=None)
    parser.add_argument("--langevin-steps", type=int, default=None)
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument("--realism-coef", type=float, default=None)
    parser.add_argument("--logp-coef", type=float, default=None)
    parser.add_argument("--guidance-schedule", type=str, default=None, choices=["linear", "cosine", "constant", "sqrt"])
    parser.add_argument("--guidance-end-step", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def resolve_settings(args: argparse.Namespace) -> dict:
    cfg = {
        "cell_names": ["JURKAT", "K562", "THP1"],
        "dlm_checkpoint": "checkpoints/reddy/dlm_denoiser/final_model.pt",
        "rdc_checkpoint": "checkpoints/reddy/probert_rdc/best_model.pt",
        "dnabert_path": "pretrained/DNABERT-2-117M",
        "output_dir": "output/reddy_generated",
        "target_celltype": 0,
        "num_samples_per_cell": 2000,
        "batch_size": 128,
        "seq_len": 62,
        "rdc_diffusion_timesteps": 2000,
        "guidance_scale": 5.0,
        "encourage_weight": 1.0,
        "suppress_weight": 1.0,
        "langevin_steps": 5,
        "step_size": 0.05,
        "realism_coef": 0.1,
        "logp_coef": 0.001,
        "guidance_schedule": "linear",
        "guidance_end_step": 0,
    }
    if args.config:
        loaded = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        cell_cfgs = loaded.pop("cell_configs", {})
        cfg.update(loaded)
        if args.cell:
            if args.cell not in cell_cfgs:
                raise ValueError(f"Cell '{args.cell}' not in config cell_configs: {list(cell_cfgs.keys())}")
            cfg.update(cell_cfgs[args.cell])

    cli_map = {
        "dlm_checkpoint": args.dlm_checkpoint,
        "rdc_checkpoint": args.rdc_checkpoint,
        "dnabert_path": args.dnabert_path,
        "output_dir": args.output_dir,
        "cell_names": args.cell_names,
        "target_celltype": args.target_celltype,
        "num_samples_per_cell": args.num_samples,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "guidance_scale": args.guidance_scale,
        "encourage_weight": args.encourage_weight,
        "suppress_weight": args.suppress_weight,
        "langevin_steps": args.langevin_steps,
        "step_size": args.step_size,
        "realism_coef": args.realism_coef,
        "logp_coef": args.logp_coef,
        "guidance_schedule": args.guidance_schedule,
        "guidance_end_step": args.guidance_end_step,
    }
    for key, val in cli_map.items():
        if val is not None:
            cfg[key] = val
    return cfg


def main() -> None:
    args = parse_args()
    cfg = resolve_settings(args)
    patch_dnabert_from_pretrained()
    set_seed(args.seed)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    cell_names = list(cfg["cell_names"])
    target_idx = int(cfg["target_celltype"])
    target_name = cell_names[target_idx]
    num_samples = int(cfg["num_samples_per_cell"])
    batch_size = int(cfg["batch_size"])
    seq_len = int(cfg["seq_len"])

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[generate] Target={target_name} (idx={target_idx}) | N={num_samples} | B={batch_size} | device={device}")
    _, external_embed, denoiser, diffusion, _, _ = load_dlm_checkpoint(
        cfg["dlm_checkpoint"], device, dnabert_path=cfg["dnabert_path"]
    )
    classifier, tokenizer, _ = load_probert_predictor(
        cfg["rdc_checkpoint"], device, dnabert_path=cfg["dnabert_path"], with_tokenizer=True
    )

    sampler = ProDiffusionGuidedSampler(
        denoiser=denoiser,
        diffusion=diffusion,
        external_embed=external_embed,
        classifier=classifier,
        target_celltype=target_idx,
        cell_names=cell_names,
        guidance_scale=cfg["guidance_scale"],
        encourage_weight=cfg["encourage_weight"],
        suppress_weight=cfg["suppress_weight"],
        langevin_steps=cfg["langevin_steps"],
        step_size=cfg["step_size"],
        realism_coef=cfg["realism_coef"],
        logp_coef=cfg["logp_coef"],
        guidance_schedule=cfg["guidance_schedule"],
        guidance_end_step=cfg["guidance_end_step"],
        rdc_diffusion_timesteps=cfg["rdc_diffusion_timesteps"],
    )

    t0 = time.time()
    all_sequences: list[str] = []
    all_preds: list[np.ndarray] = []
    remaining = num_samples
    batch_num = 0
    while remaining > 0:
        cur_bs = min(batch_size, remaining)
        batch_num += 1
        x_gen, _ = sampler.sample_batch(cur_bs, seq_len=seq_len, progress=True)
        token_ids = round_embeddings_knn(x_gen, external_embed.weight.detach())
        seqs = tokens_to_sequences(token_ids, tokenizer)

        # Score decoded discrete sequences at t=0 with ProBERT-RDC for record-keeping
        enc = tokenizer(
            seqs,
            max_length=seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            t_zero = torch.zeros(cur_bs, dtype=torch.long, device=device)
            preds = classifier(
                input_ids=enc["input_ids"].to(device),
                timesteps=t_zero,
                attention_mask=enc["attention_mask"].to(device),
            )["logits"].cpu().numpy()

        all_sequences.extend(seqs)
        all_preds.append(preds)
        remaining -= cur_bs
        print(f"[generate] Completed {len(all_sequences)}/{num_samples} sequences (batch {batch_num})", flush=True)

    pred_mat = np.concatenate(all_preds, axis=0)
    other_idx = [j for j in range(len(cell_names)) if j != target_idx]
    de_scores = pred_mat[:, target_idx] - pred_mat[:, other_idx].max(axis=1)

    df = pd.DataFrame({"sequence": all_sequences})
    for j, name in enumerate(cell_names):
        df[name] = pred_mat[:, j]
    df["DE_score"] = de_scores
    df["target_celltype"] = target_name

    out_csv = out_dir / f"{target_name}_all.csv"
    df.to_csv(out_csv, index=False)

    elapsed = time.time() - t0
    manifest = {
        "target_cell": target_name,
        "num_samples": len(df),
        "seed": args.seed,
        "elapsed_seconds": round(elapsed, 2),
        "config": cfg,
    }
    (out_dir / f"{target_name}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[generate] Saved {out_csv} ({len(df)} sequences) in {elapsed/60:.2f} min.")


if __name__ == "__main__":
    main()
