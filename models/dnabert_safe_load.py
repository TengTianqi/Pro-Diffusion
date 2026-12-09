"""Safe DNABERT-2 loader and PyTorch-attention fallback helpers.

Prevents Triton FlashAttention incompatibilities and meta-device initialization
failures across PyTorch / Transformers versions while still loading pretrained
weights from ``pytorch_model.bin`` or ``model.safetensors``.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import torch


class _FlashAttnBlocker:
    """Import hook that blocks optional flash_attn_triton so DNABERT-2 falls back to PyTorch attention."""

    def find_module(self, fullname: str, path=None):
        if "flash_attn_triton" in fullname:
            return self
        return None

    def load_module(self, fullname: str):
        raise ImportError(f"{fullname} disabled; using PyTorch attention fallback")


def disable_flash_attn_triton() -> None:
    """Force DNABERT-2 to use standard PyTorch attention."""
    os.environ.setdefault("PROBERT_FORCE_PYTORCH_ATTN", "1")
    if not any(type(h).__name__ == "_FlashAttnBlocker" for h in sys.meta_path):
        sys.meta_path.insert(0, _FlashAttnBlocker())


def _load_checkpoint_state(path: str) -> dict:
    root = Path(path)
    bin_path = root / "pytorch_model.bin"
    if bin_path.exists():
        return torch.load(bin_path, map_location="cpu", weights_only=False)
    st_path = root / "model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file

        return load_file(str(st_path))
    raise FileNotFoundError(
        f"No pytorch_model.bin or model.safetensors found under local path: {path}"
    )


def load_dnabert_weights_into_model(model: Any, path: str) -> None:
    """Load DNABERT-2 weights into an AutoModel constructed via from_config."""
    state = _load_checkpoint_state(path)
    mapped = {(k[5:] if k.startswith("bert.") else k): v for k, v in state.items()}
    model.load_state_dict(mapped, strict=False)


def patch_dnabert_from_pretrained() -> None:
    """Monkey-patch AutoModel.from_pretrained for safe local DNABERT-2 loading."""
    import transformers
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    disable_flash_attn_triton()
    if getattr(AutoModel, "_dnabert_patched", False):
        return

    orig_from_pretrained = AutoModel.from_pretrained

    def _safe(path, *args, **kwargs):
        # If `path` is a local directory containing weights, build on CPU and load directly
        # to avoid accelerate/meta-device initialization issues in DNABERT-2 custom code.
        local_dir = Path(str(path))
        if not local_dir.is_dir():
            return orig_from_pretrained(path, *args, **kwargs)

        cfg = kwargs.get("config")
        if cfg is None:
            cfg = AutoConfig.from_pretrained(path, trust_remote_code=True)
        if not hasattr(cfg, "pad_token_id") or cfg.pad_token_id is None:
            tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            cfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        add_pooling = kwargs.pop("add_pooling_layer", True)
        kwargs.pop("device_map", None)
        kwargs.pop("low_cpu_mem_usage", None)

        model = AutoModel.from_config(cfg, trust_remote_code=True)
        load_dnabert_weights_into_model(model, str(local_dir))
        if add_pooling is False and hasattr(model, "pooler"):
            model.pooler = None
        return model

    transformers.AutoModel.from_pretrained = _safe  # type: ignore[method-assign]
    AutoModel.from_pretrained = _safe  # type: ignore[method-assign]
    AutoModel._dnabert_patched = True
    transformers.AutoModel._dnabert_patched = True
