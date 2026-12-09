"""Loader and batch inference helper for ProBERT-R and ProBERT-RDC checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import transformers

from models.contrastive_classifier import DenoisingContrastiveClassifier
from models.dnabert_safe_load import patch_dnabert_from_pretrained
from models.noise_aware_classifier import NoiseAwareClassifier

DEFAULT_DNABERT = "pretrained/DNABERT-2-117M"


def load_probert_predictor(
    checkpoint_path: Union[str, Path],
    device: torch.device,
    *,
    dnabert_path: Optional[Union[str, Path]] = None,
    with_tokenizer: bool = True,
) -> Tuple[NoiseAwareClassifier, Optional[transformers.PreTrainedTokenizerBase], dict]:
    """Load a trained ProBERT-R or ProBERT-RDC predictor for clean (t=0) or noisy inference."""
    patch_dnabert_from_pretrained()

    ckpt_path = Path(checkpoint_path)
    hp_path = ckpt_path.parent / "hyperparameters.json"
    hp = json.loads(hp_path.read_text(encoding="utf-8")) if hp_path.exists() else {}

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", {})
    pooling_method = cfg.get("pooling_method", hp.get("pooling_method", "cls"))
    num_tasks = int(cfg.get("num_tasks", hp.get("num_tasks", 3)))
    state_dict = ckpt.get("model_state_dict", ckpt)

    dnabert = str(dnabert_path or hp.get("dnabert_path", DEFAULT_DNABERT))

    full_model = DenoisingContrastiveClassifier(
        dnabert_path=dnabert,
        num_tasks=num_tasks,
        hidden_dim=int(cfg.get("hidden_dim", 768)),
        time_embed_dim=int(cfg.get("time_embed_dim", 256)),
        proj_dim=int(cfg.get("proj_dim", 256)),
        dropout=float(cfg.get("dropout", 0.1)),
        pooling_method=pooling_method,
        freeze_embeddings=False,
    )
    full_model.load_state_dict(state_dict, strict=False)
    classifier = full_model.classifier.to(device).eval()

    tokenizer = (
        transformers.AutoTokenizer.from_pretrained(dnabert, trust_remote_code=True)
        if with_tokenizer
        else None
    )
    return classifier, tokenizer, ckpt


@torch.no_grad()
def predict_sequences(
    classifier: NoiseAwareClassifier,
    tokenizer: transformers.PreTrainedTokenizerBase,
    sequences: Sequence[str],
    device: torch.device,
    *,
    max_seq_len: int = 62,
    batch_size: int = 128,
) -> np.ndarray:
    """Predict clean (t=0) multi-task expression values for DNA sequences."""
    classifier.eval()
    preds = []
    for start in range(0, len(sequences), batch_size):
        batch = list(sequences[start : start + batch_size])
        enc = tokenizer(
            batch,
            max_length=max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        t_zero = torch.zeros(input_ids.size(0), dtype=torch.long, device=device)
        out = classifier(input_ids=input_ids, timesteps=t_zero, attention_mask=attention_mask)
        preds.append(out["logits"].cpu().numpy())
    return np.concatenate(preds, axis=0) if preds else np.empty((0, classifier.num_tasks), dtype=np.float32)
