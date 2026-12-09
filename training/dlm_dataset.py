"""Datasets for latent diffusion training and ProBERT-RDC / ProBERT-R predictor training."""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import transformers


class DLMSequenceDataset(Dataset):
    """Tokenized DNA sequence dataset for latent Gaussian diffusion training."""

    def __init__(
        self,
        data_path: str,
        dnabert_path: str,
        max_seq_len: int = 62,
        celltype_column: Optional[str] = None,
    ):
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            dnabert_path, trust_remote_code=True
        )
        self.max_seq_len = max_seq_len
        df = pd.read_csv(data_path)
        self.sequences = df["sequence"].astype(str).tolist()
        self.celltypes = (
            df[celltype_column].tolist()
            if celltype_column and celltype_column in df.columns
            else None
        )

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        enc = self.tokenizer(
            self.sequences[idx],
            max_length=self.max_seq_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
        }
        if self.celltypes is not None:
            item["celltype"] = torch.tensor(self.celltypes[idx], dtype=torch.long)
        return item


class PrecomputedEmbeddingDataset(Dataset):
    """Dataset of precomputed frozen DNABERT-2 word embeddings and multi-task MPRA labels."""

    def __init__(
        self,
        data_path: str,
        tokenizer: transformers.PreTrainedTokenizerBase,
        word_embedder: torch.nn.Module,
        task_names: List[str],
        max_seq_len: int = 62,
        device: torch.device = torch.device("cpu"),
        precompute_batch_size: int = 128,
    ):
        df = pd.read_csv(data_path)
        self.sequences = df["sequence"].astype(str).tolist()
        missing = [c for c in task_names if c not in df.columns]
        if missing:
            raise ValueError(f"Missing label columns {missing} in {data_path}; available: {list(df.columns)}")
        self.labels = df[task_names].values.astype(np.float32)

        all_embeds = []
        all_masks = []
        word_embedder.eval()
        with torch.no_grad():
            for start in range(0, len(self.sequences), precompute_batch_size):
                batch_seqs = self.sequences[start : start + precompute_batch_size]
                enc = tokenizer(
                    batch_seqs,
                    max_length=max_seq_len,
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                input_ids = enc["input_ids"].to(device)
                embeds = word_embedder(input_ids).cpu()
                all_embeds.append(embeds)
                all_masks.append(enc["attention_mask"].cpu())

        self.embeddings = torch.cat(all_embeds, dim=0)
        self.attention_masks = torch.cat(all_masks, dim=0)

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, idx: int):
        return {
            "embeddings": self.embeddings[idx],
            "attention_mask": self.attention_masks[idx],
            "labels": torch.tensor(self.labels[idx], dtype=torch.float32),
        }
