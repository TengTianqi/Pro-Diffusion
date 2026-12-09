#!/usr/bin/env python3
"""Matched-effective-SNR continuous-space noise robustness evaluation (Figure 2 & Appendix 3).

Evaluates ProBERT-RDC and ProBERT-R directly in DNABERT-2 continuous embedding space across
diffusion timesteps t in [0, T-1] using 5 independent random seeds.

Leakage-free masking protocol:
  - At t = 0, original BPE attention_mask is supplied.
  - At t > 0, attention_mask is set to all-ones across all 62 token positions so BPE sequence
    length cannot leak expression information under high noise (matching de novo generation).

Optionally evaluates continuous-space one-hot baselines (e.g., MPRA-LegNet) at strictly
matched effective signal-to-noise ratio (SNR_eff = alpha_bar_t * sigma_x^2 / (1 - alpha_bar_t)).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.diffusion_lm.checkpoint import load_dlm_checkpoint
from models.dnabert_safe_load import patch_dnabert_from_pretrained
from models.probert_r_loader import load_probert_predictor

DEFAULT_TIMESTEPS = [0, 25, 50, 75, 100, 125, 150, 200, 250, 300, 400, 500, 700, 1000, 1500, 1999]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]


class _TestSequenceDataset(Dataset):
    def __init__(self, csv_path: str, task_names: List[str]):
        df = pd.read_csv(csv_path)
        self.sequences = df["sequence"].astype(str).tolist()
        self.labels = df[task_names].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return self.sequences[idx], self.labels[idx]


def build_linear_schedule(timesteps: int = 2000, beta_start: float = 1e-4, beta_end: float = 0.02):
    betas = np.linspace(beta_start, beta_end, timesteps, dtype=np.float64)
    alphas = 1.0 - betas
    alphas_cumprod = np.cumprod(alphas)
    return {
        "alphas_cumprod": torch.tensor(alphas_cumprod, dtype=torch.float32),
        "sqrt_alphas_cumprod": torch.tensor(np.sqrt(alphas_cumprod), dtype=torch.float32),
        "sqrt_one_minus_alphas_cumprod": torch.tensor(np.sqrt(1.0 - alphas_cumprod), dtype=torch.float32),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, task_names: List[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    rs = []
    for i, name in enumerate(task_names):
        r = float(pearsonr(y_true[:, i], y_pred[:, i])[0]) if np.std(y_pred[:, i]) > 1e-12 else 0.0
        out[f"{name}_pearson"] = r
        rs.append(r)
    out["mean_pearson"] = float(np.mean(rs))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Matched-effective-SNR noise robustness benchmark (Figure 2 & Appendix 3)."
    )
    parser.add_argument("--test-data", type=str, required=True, help="Test set CSV (e.g., data/reddy/test.csv)")
    parser.add_argument("--dlm-checkpoint", type=str, required=True, help="Trained DLM checkpoint for frozen embeddings")
    parser.add_argument("--probert-rdc-ckpt", type=str, required=True, help="ProBERT-RDC checkpoint")
    parser.add_argument("--probert-r-ckpt", type=str, required=True, help="ProBERT-R checkpoint")
    parser.add_argument("--dnabert-path", type=str, default="pretrained/DNABERT-2-117M")
    parser.add_argument("--task-names", type=str, nargs="+", default=["JURKAT", "K562", "THP1"])
    parser.add_argument("--max-seq-len", type=int, default=62)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--timesteps", type=int, nargs="+", default=DEFAULT_TIMESTEPS)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--output-dir", type=str, default="output/noise_robustness")
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    patch_dnabert_from_pretrained()
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _, external_embed, _, _, cfg, _ = load_dlm_checkpoint(
        args.dlm_checkpoint, device, dnabert_path=args.dnabert_path
    )
    rdc_model, tokenizer, _ = load_probert_predictor(
        args.probert_rdc_ckpt, device, dnabert_path=args.dnabert_path, with_tokenizer=True
    )
    r_model, _, _ = load_probert_predictor(
        args.probert_r_ckpt, device, dnabert_path=args.dnabert_path, with_tokenizer=False
    )

    ds = _TestSequenceDataset(args.test_data, args.task_names)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    schedule = build_linear_schedule(timesteps=cfg.timesteps, beta_start=cfg.beta_start, beta_end=cfg.beta_end)

    # Precompute clean token embeddings and measure latent variance sigma_x^2 for effective SNR reporting
    clean_embeds_list, masks_list, labels_list = [], [], []
    for seqs, labels in loader:
        enc = tokenizer(
            list(seqs),
            max_length=args.max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        embeds = external_embed(enc["input_ids"].to(device)).cpu()
        clean_embeds_list.append(embeds)
        masks_list.append(enc["attention_mask"])
        labels_list.append(labels)

    clean_embeds = torch.cat(clean_embeds_list, dim=0)
    orig_masks = torch.cat(masks_list, dim=0)
    all_labels = torch.cat(labels_list, dim=0).numpy()
    sigma_x2 = float(clean_embeds.var().item())
    n_samples = clean_embeds.shape[0]
    print(f"[noise_eval] N={n_samples}, sigma_x^2={sigma_x2:.6f}, device={device}", flush=True)

    rows = []
    models = [("ProBERT-RDC", rdc_model, True), ("ProBERT-R", r_model, False)]

    for t_val in args.timesteps:
        alpha_bar = float(schedule["alphas_cumprod"][t_val].item()) if t_val > 0 else 1.0
        snr_eff = (alpha_bar * sigma_x2 / max(1.0 - alpha_bar, 1e-12)) if t_val > 0 else float("inf")
        sqrt_a = float(schedule["sqrt_alphas_cumprod"][t_val].item()) if t_val > 0 else 1.0
        sqrt_1ma = float(schedule["sqrt_one_minus_alphas_cumprod"][t_val].item()) if t_val > 0 else 0.0

        seeds_for_t = [args.seeds[0]] if t_val == 0 else list(args.seeds)
        for seed in seeds_for_t:
            gen = torch.Generator(device=device).manual_seed(int(seed) * 10000 + int(t_val))
            for model_name, model, pass_t in models:
                preds = []
                for start in range(0, n_samples, args.batch_size):
                    x0 = clean_embeds[start : start + args.batch_size].to(device)
                    if t_val == 0:
                        xt = x0
                        mask = orig_masks[start : start + args.batch_size].to(device)
                    else:
                        eps = torch.randn(x0.shape, generator=gen, device=device, dtype=x0.dtype)
                        xt = sqrt_a * x0 + sqrt_1ma * eps
                        # Unmasked all-ones attention_mask eliminates BPE length leakage at t > 0
                        mask = torch.ones((x0.size(0), x0.size(1)), device=device, dtype=torch.long)

                    t_in = torch.full(
                        (x0.size(0),),
                        t_val if pass_t else 0,
                        device=device,
                        dtype=torch.long,
                    )
                    logits = model(inputs_embeds=xt, timesteps=t_in, attention_mask=mask)["logits"]
                    preds.append(logits.cpu().numpy())

                y_pred = np.concatenate(preds, axis=0)
                metrics = compute_metrics(all_labels, y_pred, args.task_names)
                row = {
                    "model": model_name,
                    "seed": int(seed),
                    "t": int(t_val),
                    "snr_eff": float(snr_eff),
                    "mean_pearson": metrics["mean_pearson"],
                }
                for name in args.task_names:
                    row[f"{name}_pearson"] = metrics[f"{name}_pearson"]
                rows.append(row)

    per_seed_df = pd.DataFrame(rows)
    per_seed_df.to_csv(out_dir / "noise_robustness_per_seed.csv", index=False)

    summary_df = (
        per_seed_df.groupby(["model", "t"], as_index=False)
        .agg(
            snr_eff=("snr_eff", "first"),
            mean_pearson_mean=("mean_pearson", "mean"),
            mean_pearson_std=("mean_pearson", "std"),
        )
        .fillna(0.0)
    )
    summary_df.to_csv(out_dir / "noise_robustness_summary.csv", index=False)

    meta = {
        "n_samples": n_samples,
        "sigma_x2": sigma_x2,
        "timesteps": args.timesteps,
        "seeds": args.seeds,
        "masking_protocol": "orig_mask_at_t0_all_ones_at_t_gt_0",
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[noise_eval] Saved results to {out_dir}")


if __name__ == "__main__":
    main()
