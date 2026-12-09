"""Configuration dataclass for Pro-Diffusion latent diffusion training."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass
class DLMConfig:
    """Hyperparameters for latent-space Gaussian diffusion over DNABERT-2 embeddings."""

    # Relative default paths (override via YAML config or CLI arguments)
    dnabert_path: str = "pretrained/DNABERT-2-117M"
    embedding_checkpoint: Optional[str] = None
    train_data: str = "data/reddy/train.csv"
    val_data: str = "data/reddy/val.csv"
    output_dir: str = "checkpoints/reddy/dlm_denoiser"

    # Latent sequence space
    max_seq_len: int = 62
    vocab_size: int = 4096
    embedding_dim: int = 768
    pad_token_id: int = 3

    # DLMTransformerDenoiser architecture
    model_channels: int = 128
    in_channels: int = 768
    out_channels: int = 768
    dropout: float = 0.1
    num_celltypes: int = 0  # 0 = unconditional diffusion backbone

    # Linear Gaussian diffusion schedule
    timesteps: int = 2000
    beta_start: float = 0.0001
    beta_end: float = 0.02
    beta_schedule: str = "linear"
    rescale_timesteps: bool = True
    rescale_mse: bool = True

    # Optimization & early stopping
    batch_size: int = 1024
    gradient_accumulation_steps: int = 4
    denoiser_lr: float = 1e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    warmup_steps: int = 500
    max_steps: int = 50000
    max_epochs: int = 500
    min_epochs: int = 100
    patience_epochs: int = 20
    early_stop_min_delta: float = 1e-4
    log_interval: int = 50
    eval_interval: int = 200
    save_interval: int = 1000
    seed: int = 42
    device: str = "cuda"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DLMConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        valid_fields = cls.__dataclass_fields__.keys()
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        return cls(**filtered)
