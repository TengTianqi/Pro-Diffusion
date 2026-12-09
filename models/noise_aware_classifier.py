"""Noise-aware multi-task promoter expression predictor (backbone of ProBERT-RDC and ProBERT-R)."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

from models.dnabert_safe_load import patch_dnabert_from_pretrained


def timestep_embedding(timesteps: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
    """Sinusoidal diffusion timestep embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32, device=timesteps.device)
        / half
    )
    args = timesteps[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    return embedding


class NoiseAwareClassifier(nn.Module):
    """Time-conditioned DNABERT-2 multi-task promoter expression predictor.

    Prepends a learned sinusoidal timestep embedding token before the DNABERT-2 encoder,
    pools sequence features (default: original [CLS] token), and predicts expression across
    ``num_tasks`` cell types via parallel MLP regression heads.
    """

    def __init__(
        self,
        dnabert_path: str,
        num_tasks: int = 3,
        hidden_dim: int = 768,
        time_embed_dim: int = 256,
        dropout: float = 0.1,
        pooling_method: str = "cls",
        diffusion_word_embeddings: Optional[nn.Embedding] = None,
        freeze_embeddings: bool = True,
        **kwargs,
    ):
        super().__init__()
        patch_dnabert_from_pretrained()

        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim
        self.time_embed_dim = time_embed_dim
        self.pooling_method = pooling_method.lower()

        if self.pooling_method not in {"cls", "mean", "max"}:
            raise ValueError(f"Unsupported pooling_method: {pooling_method}")

        self.config = transformers.AutoConfig.from_pretrained(dnabert_path, trust_remote_code=True)
        self.config.add_pooling_layer = False
        self.bert = transformers.AutoModel.from_pretrained(
            dnabert_path,
            trust_remote_code=True,
            add_pooling_layer=False,
        )

        self.embeddings = self.bert.embeddings
        self.encoder = self.bert.encoder

        if diffusion_word_embeddings is not None:
            self.embeddings.word_embeddings = diffusion_word_embeddings
            if freeze_embeddings:
                self.embeddings.word_embeddings.weight.requires_grad = False

        self.embedding_dim = self.embeddings.word_embeddings.weight.shape[1]

        self.pooler = nn.Sequential(nn.Linear(self.config.hidden_size, self.config.hidden_size))
        self.time_embed = nn.Sequential(
            nn.Linear(time_embed_dim, time_embed_dim * 4),
            nn.SiLU(),
            nn.Linear(time_embed_dim * 4, hidden_dim),
        )
        self.up_proj = nn.Linear(hidden_dim, hidden_dim)
        self.time_cond_norm = nn.LayerNorm(hidden_dim)

        self.regression_head = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, 1),
                )
                for _ in range(num_tasks)
            ]
        )

    def get_word_embeddings(self) -> torch.Tensor:
        return self.embeddings.word_embeddings.weight

    def _forward_embeddings_and_encoder(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        token_type_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if input_ids is not None:
            batch_size, seq_len = input_ids.shape
            device = input_ids.device
        else:
            batch_size, seq_len, _ = inputs_embeds.shape
            device = inputs_embeds.device

        if attention_mask is None:
            attention_mask = torch.ones((batch_size, seq_len), device=device, dtype=torch.long)
        if token_type_ids is None:
            token_type_ids = torch.zeros((batch_size, seq_len), device=device, dtype=torch.long)

        if inputs_embeds is None:
            inputs_embeds = self.embeddings.word_embeddings(input_ids)

        if timesteps is not None:
            t_emb = timestep_embedding(timesteps, self.time_embed_dim)
            t_emb = self.up_proj(self.time_embed(t_emb)).unsqueeze(1)  # [B, 1, D]
            inputs_embeds = torch.cat([t_emb, inputs_embeds], dim=1)

            t_mask = torch.ones((batch_size, 1), device=device, dtype=attention_mask.dtype)
            attention_mask = torch.cat([t_mask, attention_mask], dim=1)

            t_type = torch.zeros((batch_size, 1), device=device, dtype=token_type_ids.dtype)
            token_type_ids = torch.cat([t_type, token_type_ids], dim=1)

        embedding_output = self.embeddings(
            input_ids=None,
            token_type_ids=token_type_ids,
            inputs_embeds=inputs_embeds,
        )
        encoder_outputs = self.encoder(
            embedding_output,
            attention_mask,
            output_all_encoded_layers=False,
            subset_mask=None,
        )
        sequence_output = encoder_outputs[-1] if isinstance(encoder_outputs, list) else encoder_outputs

        if self.pooling_method == "cls":
            cls_idx = 1 if timesteps is not None else 0
            pooled_output = sequence_output[:, cls_idx, :]
        elif self.pooling_method == "mean":
            seq_to_pool = sequence_output[:, 1:, :] if timesteps is not None else sequence_output
            mask_to_pool = attention_mask[:, 1:] if timesteps is not None else attention_mask
            mask_expanded = mask_to_pool.unsqueeze(-1).expand(seq_to_pool.size()).float()
            pooled_output = (seq_to_pool * mask_expanded).sum(dim=1) / mask_to_pool.sum(
                dim=1, keepdim=True
            ).clamp(min=1e-8)
        else:
            seq_to_pool = sequence_output[:, 1:, :] if timesteps is not None else sequence_output
            mask_to_pool = attention_mask[:, 1:] if timesteps is not None else attention_mask
            mask_expanded = mask_to_pool.unsqueeze(-1).expand(seq_to_pool.size()).float()
            masked_output = seq_to_pool.masked_fill((1 - mask_expanded).bool(), float("-inf"))
            pooled_output = masked_output.max(dim=1)[0]

        pooled_output = self.time_cond_norm(self.pooler(pooled_output))
        if timesteps is not None:
            sequence_output = sequence_output[:, 1:, :]

        return sequence_output, pooled_output

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        timesteps: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> Dict[str, torch.Tensor]:
        sequence_output, pooled_output = self._forward_embeddings_and_encoder(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            timesteps=timesteps,
            attention_mask=attention_mask,
        )
        logits = torch.cat([head(pooled_output) for head in self.regression_head], dim=1)
        loss = F.mse_loss(logits, labels, reduction="mean") if labels is not None else None
        return {
            "logits": logits,
            "loss": loss,
            "hidden_states": sequence_output,
            "pooled_output": pooled_output,
        }

    @torch.no_grad()
    def predict_expression(
        self,
        inputs_embeds: torch.Tensor,
        timesteps: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward(
            inputs_embeds=inputs_embeds,
            timesteps=timesteps,
            attention_mask=attention_mask,
        )["logits"]


def create_noise_aware_classifier(
    dnabert_path: str,
    num_tasks: int = 3,
    hidden_dim: int = 768,
    time_embed_dim: int = 256,
    dropout: float = 0.1,
    pooling_method: str = "cls",
    diffusion_word_embeddings: Optional[nn.Embedding] = None,
    freeze_embeddings: bool = True,
) -> NoiseAwareClassifier:
    return NoiseAwareClassifier(
        dnabert_path=dnabert_path,
        num_tasks=num_tasks,
        hidden_dim=hidden_dim,
        time_embed_dim=time_embed_dim,
        dropout=dropout,
        pooling_method=pooling_method,
        diffusion_word_embeddings=diffusion_word_embeddings,
        freeze_embeddings=freeze_embeddings,
    )
