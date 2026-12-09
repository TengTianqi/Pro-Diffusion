"""Checkpoint serialization and loading for Pro-Diffusion latent diffusion models."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from .config import DLMConfig
from .diffusion_process import DLMGaussianDiffusion
from .external_embedding import ExternalWordEmbedding
from .transformer_denoiser import DLMTransformerDenoiser


class LatentDiffusionModel(nn.Module):
    """Wrapper bundling the Transformer denoiser, diffusion schedule, and frozen word embeddings."""

    def __init__(
        self,
        denoiser: DLMTransformerDenoiser,
        diffusion: DLMGaussianDiffusion,
        external_embed: ExternalWordEmbedding,
    ):
        super().__init__()
        self.denoiser = denoiser
        self.diffusion = diffusion
        self.external_embed = external_embed

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return self.external_embed(input_ids)

    def forward_train(
        self,
        input_ids: torch.Tensor,
        celltype: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = input_ids.device
        batch_size = input_ids.shape[0]
        x0 = self.embed_input_ids(input_ids)
        model_kwargs = {}
        if celltype is not None and self.denoiser.num_classes is not None:
            model_kwargs["y"] = celltype
        t = torch.randint(0, self.diffusion.timesteps, (batch_size,), device=device, dtype=torch.long)
        mse_loss, _ = self.diffusion.compute_mse_loss(self.denoiser, x0, t, model_kwargs=model_kwargs)
        return mse_loss, {"mse": float(mse_loss.detach().item())}


def build_dlm_model(cfg: DLMConfig, device: torch.device):
    """Instantiate denoiser, Gaussian diffusion schedule, and frozen external embedding table."""
    external_embed = ExternalWordEmbedding(
        cfg.dnabert_path,
        freeze=True,
        embedding_checkpoint=cfg.embedding_checkpoint,
    ).to(device)
    num_classes = cfg.num_celltypes if cfg.num_celltypes > 0 else None
    denoiser = DLMTransformerDenoiser(
        in_channels=cfg.in_channels,
        out_channels=cfg.out_channels,
        model_channels=cfg.model_channels,
        dropout=cfg.dropout,
        dnabert_config_path=cfg.dnabert_path,
        num_classes=num_classes,
        max_position_embeddings=max(cfg.max_seq_len + 8, 128),
    ).to(device)
    diffusion = DLMGaussianDiffusion(
        timesteps=cfg.timesteps,
        beta_start=cfg.beta_start,
        beta_end=cfg.beta_end,
        beta_schedule=cfg.beta_schedule,
        rescale_timesteps=cfg.rescale_timesteps,
        rescale_mse=cfg.rescale_mse,
        device=str(device),
    )
    model = LatentDiffusionModel(denoiser, diffusion, external_embed)
    return model, external_embed, denoiser, diffusion


def save_dlm_checkpoint(
    path: str,
    model: LatentDiffusionModel,
    cfg: DLMConfig,
    *,
    optimizer=None,
    step: int = 0,
    epoch: int = 0,
    val_metrics: Optional[Dict[str, Any]] = None,
    save_optimizer: bool = False,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "step": step,
        "epoch": epoch,
        "denoiser_state_dict": model.denoiser.state_dict(),
        "external_embed_state_dict": model.external_embed.state_dict(),
        "config": cfg.to_dict(),
        "val_metrics": val_metrics or {},
    }
    if save_optimizer and optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    tmp_path = f"{path}.tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def load_dlm_checkpoint(
    path: str,
    device: torch.device,
    *,
    dnabert_path: Optional[str] = None,
):
    """Load a trained Pro-Diffusion latent denoiser checkpoint."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw_cfg = ckpt.get("config", {})
    valid = {k: v for k, v in raw_cfg.items() if k in DLMConfig.__dataclass_fields__}
    cfg = DLMConfig(**valid)
    if dnabert_path is not None:
        cfg.dnabert_path = dnabert_path
    cfg.embedding_checkpoint = path
    cfg.device = str(device)

    model, external_embed, denoiser, diffusion = build_dlm_model(cfg, device)
    denoiser.load_state_dict(ckpt["denoiser_state_dict"], strict=True)
    if "external_embed_state_dict" in ckpt:
        external_embed.load_state_dict(ckpt["external_embed_state_dict"], strict=True)
    denoiser.eval()
    external_embed.eval()
    return model, external_embed, denoiser, diffusion, cfg, ckpt


def save_run_metadata(output_dir: str, cfg: DLMConfig, extra: Optional[Dict[str, Any]] = None) -> None:
    os.makedirs(output_dir, exist_ok=True)
    data = cfg.to_dict()
    if extra:
        data.update(extra)
    with open(os.path.join(output_dir, "hyperparameters.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
