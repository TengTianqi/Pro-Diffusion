"""Frozen DNABERT-2 BPE word embedding table shared across diffusion and predictor."""

from __future__ import annotations

import os
from typing import Optional

import torch
import torch.nn as nn
import transformers

from models.dnabert_safe_load import patch_dnabert_from_pretrained


def _load_word_weights_from_checkpoint(path: str) -> tuple[torch.Tensor, int, int, int]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if "external_embed_state_dict" in ckpt:
        sd = ckpt["external_embed_state_dict"]
        w = sd["embedding.weight"]
    elif "model_state_dict" in ckpt:
        sd = ckpt["model_state_dict"]
        w = sd.get("word_embedding.weight")
        if w is None:
            w = sd.get("embedding.weight")
    else:
        w = ckpt.get("word_embedding.weight")
    if w is None:
        raise KeyError(f"No word embedding weights found in checkpoint: {path}")
    pad = int(ckpt.get("config", {}).get("pad_token_id", 3))
    return w.detach().clone(), w.shape[0], w.shape[1], pad


class ExternalWordEmbedding(nn.Module):
    """Frozen token-to-embedding lookup table E(y) in R^{V x D}."""

    def __init__(
        self,
        dnabert_path: str,
        freeze: bool = True,
        embedding_checkpoint: Optional[str] = None,
    ):
        super().__init__()
        patch_dnabert_from_pretrained()

        if embedding_checkpoint and os.path.isfile(embedding_checkpoint):
            weights, vocab_size, embedding_dim, pad_token_id = _load_word_weights_from_checkpoint(
                embedding_checkpoint
            )
            print(f"[ExternalWordEmbedding] Loaded weights from {embedding_checkpoint}")
        else:
            tokenizer = transformers.AutoTokenizer.from_pretrained(
                dnabert_path, trust_remote_code=True
            )
            bert = transformers.AutoModel.from_pretrained(
                dnabert_path, trust_remote_code=True
            )
            vocab_size = bert.config.vocab_size
            embedding_dim = bert.config.hidden_size
            pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 3
            weights = bert.embeddings.word_embeddings.weight.detach().clone()
            del bert

        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.pad_token_id = pad_token_id
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.embedding.weight.data = weights

        if freeze:
            self.embedding.weight.requires_grad = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)

    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.forward(input_ids)

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight
