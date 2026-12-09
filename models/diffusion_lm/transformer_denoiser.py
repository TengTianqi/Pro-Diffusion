"""Transformer denoiser backbone (DLMTransformerDenoiser) for continuous DNA embeddings."""

from __future__ import annotations

import json
import os
from typing import Optional

import torch
import torch.nn as nn
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertEncoder

from .nn_utils import SiLU, linear, timestep_embedding


class DLMTransformerDenoiser(nn.Module):
    """12-layer BERT-base Transformer denoiser operating on [B, L, D] latent embeddings."""

    def __init__(
        self,
        in_channels: int = 768,
        out_channels: int = 768,
        model_channels: int = 128,
        dropout: float = 0.1,
        dnabert_config_path: Optional[str] = None,
        num_classes: Optional[int] = None,
        max_position_embeddings: int = 128,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.num_classes = num_classes

        raw: dict = {}
        if dnabert_config_path and os.path.isfile(os.path.join(dnabert_config_path, "config.json")):
            with open(os.path.join(dnabert_config_path, "config.json"), encoding="utf-8") as f:
                raw = json.load(f)

        config = BertConfig(
            hidden_size=int(raw.get("hidden_size", 768)),
            num_hidden_layers=int(raw.get("num_hidden_layers", 12)),
            num_attention_heads=int(raw.get("num_attention_heads", 12)),
            intermediate_size=int(raw.get("intermediate_size", 3072)),
            max_position_embeddings=max(int(raw.get("max_position_embeddings", 512)), max_position_embeddings),
            hidden_dropout_prob=dropout,
            attention_probs_dropout_prob=float(raw.get("attention_probs_dropout_prob", 0.0)),
            layer_norm_eps=float(raw.get("layer_norm_eps", 1e-12)),
            vocab_size=int(raw.get("vocab_size", 4096)),
        )
        if getattr(config, "_attn_implementation", None) is None:
            config._attn_implementation = "eager"

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            SiLU(),
            linear(time_embed_dim, config.hidden_size),
        )

        self.null_class_index: Optional[int] = None
        if num_classes is not None:
            self.null_class_index = num_classes
            self.label_emb = nn.Embedding(num_classes + 1, config.hidden_size)

        self.input_up_proj = nn.Sequential(
            nn.Linear(in_channels, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.input_transformers = BertEncoder(config)

        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1)),
            persistent=False,
        )
        self.position_embeddings = nn.Embedding(config.max_position_embeddings, config.hidden_size)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.output_down_proj = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, out_channels),
        )

    def forward(
        self,
        x: torch.Tensor,
        timesteps: torch.Tensor,
        y: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Predict Gaussian noise epsilon from noisy latent embeddings x_t of shape [B, L, D]."""
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        if self.num_classes is not None:
            if y is None:
                y = torch.full(
                    (x.shape[0],),
                    self.null_class_index,
                    device=x.device,
                    dtype=torch.long,
                )
            emb = emb + self.label_emb(y)

        emb_x = self.input_up_proj(x)
        seq_length = x.size(1)
        position_ids = self.position_ids[:, :seq_length]
        h = self.position_embeddings(position_ids) + emb_x + emb.unsqueeze(1).expand(-1, seq_length, -1)
        h = self.dropout(self.layer_norm(h))
        h = self.input_transformers(h).last_hidden_state
        out = self.output_down_proj(h)
        return out.type(x.dtype)
