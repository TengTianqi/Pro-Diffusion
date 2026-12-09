"""ChromBPNet bias-factored model loader, 2114 bp center-embedding, and quantile normalization."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

INPUT_LEN = 2114
OUTPUT_LEN = 1000
CELLS = ["JURKAT", "K562", "THP1"]

DEFAULT_MODEL_DIR = Path("pretrained/chrombpnet_models")
DEFAULT_HG38_FASTA = Path("data/reference/hg38.genome.fa")
DEFAULT_CHROM_SIZES = Path("data/reference/hg38.main.chrom.sizes")


def normalize_dna(seq: str) -> str:
    return seq.upper().replace("U", "T")


def center_pad_sequence(seq: str, target_len: int = INPUT_LEN) -> str:
    """Center-embed a variable-length promoter into a 2114 bp window padded with N."""
    seq = normalize_dna(seq)
    if len(seq) > target_len:
        start = (len(seq) - target_len) // 2
        return seq[start : start + target_len]
    pad_total = target_len - len(seq)
    left = pad_total // 2
    right = pad_total - left
    return ("N" * left) + seq + ("N" * right)


def embed_sequence_in_template(template: str, seq: str, target_len: int = INPUT_LEN) -> str:
    """Center-embed ``seq`` inside a 2114 bp genomic flank template."""
    seq = normalize_dna(seq)
    template = normalize_dna(template)
    if len(template) != target_len:
        raise ValueError(f"template must be {target_len} bp, got {len(template)}")
    if len(seq) > target_len:
        start = (len(seq) - target_len) // 2
        return seq[start : start + target_len]
    pad_total = target_len - len(seq)
    left = pad_total // 2
    return template[:left] + seq + template[left + len(seq) :]


class GenomeReference:
    """Wrapper over an indexed hg38 FASTA reference for random background window sampling."""

    def __init__(
        self,
        fasta_path: str | Path,
        chrom_sizes_path: str | Path | None = None,
    ) -> None:
        from pyfaidx import Fasta

        self.fasta_path = Path(fasta_path)
        self.chrom_sizes_path = Path(chrom_sizes_path) if chrom_sizes_path else None
        self._fasta = Fasta(str(self.fasta_path), as_raw=True, sequence_always_upper=True)
        self.chrom_sizes = self._load_chrom_sizes()

    def _load_chrom_sizes(self) -> dict[str, int]:
        if self.chrom_sizes_path is None:
            return {chrom: len(self._fasta[chrom]) for chrom in self._fasta.keys()}
        sizes: dict[str, int] = {}
        with open(self.chrom_sizes_path, encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                chrom, size = line.split()[:2]
                sizes[chrom] = int(size)
        return sizes

    def fetch_window(self, chrom: str, center: int, width: int = INPUT_LEN) -> str:
        half = width // 2
        start = center - half
        end = start + width
        if start < 0 or end > self.chrom_sizes[chrom]:
            raise ValueError(f"Window out of bounds for {chrom}:{center}")
        return str(self._fasta[chrom][start:end])

    def sample_random_windows(
        self,
        n: int,
        width: int = INPUT_LEN,
        rng: np.random.Generator | None = None,
    ) -> list[str]:
        rng = rng or np.random.default_rng()
        chroms = list(self.chrom_sizes.keys())
        weights = np.array([self.chrom_sizes[c] for c in chroms], dtype=np.float64)
        weights /= weights.sum()
        out: list[str] = []
        while len(out) < n:
            chrom = str(rng.choice(chroms, p=weights))
            chrom_len = self.chrom_sizes[chrom]
            if chrom_len <= width:
                continue
            center = int(rng.integers(width // 2, chrom_len - width // 2))
            out.append(self.fetch_window(chrom, center, width=width))
        return out


def cross_model_quantile_normalize(matrix: np.ndarray) -> np.ndarray:
    """Cross-model quantile normalization so all cell-type models share one empirical distribution.

    Args:
        matrix: Array of shape ``(n_samples, n_models)`` containing ChromBPNet log-count predictions.

    Returns:
        Quantile-normalized array of the same shape where each column matches the mean sorted quantiles.
    """
    x = np.asarray(matrix, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {x.shape}")
    _, k = x.shape
    order = np.argsort(x, axis=0)
    sorted_x = np.take_along_axis(x, order, axis=0)
    target = sorted_x.mean(axis=1)
    out = np.empty_like(x)
    for j in range(k):
        out[order[:, j], j] = target
    return out


def rank_percentile_per_column(matrix: np.ndarray) -> np.ndarray:
    """Map each column of ``matrix`` to empirical rank percentiles in [0, 1]."""
    x = np.asarray(matrix, dtype=np.float64)
    out = np.empty_like(x)
    n = x.shape[0]
    for j in range(x.shape[1]):
        order = np.argsort(x[:, j], kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(n, dtype=np.float64)
        out[:, j] = ranks / max(n - 1, 1)
    return out


def dna_to_one_hot(seqs: Sequence[str]) -> np.ndarray:
    """One-hot encode DNA sequences to (N, L, 4) in ACGT order (N/ambiguous -> 0)."""
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    n = len(seqs)
    length = len(seqs[0]) if n > 0 else INPUT_LEN
    arr = np.zeros((n, length, 4), dtype=np.float32)
    for i, seq in enumerate(seqs):
        for j, ch in enumerate(seq.upper()):
            idx = mapping.get(ch)
            if idx is not None:
                arr[i, j, idx] = 1.0
    return arr


def load_chrombpnet_nobias(model_path: str | Path):
    """Load a bias-factored ChromBPNet Keras model (.h5)."""
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    from tensorflow.keras.utils import get_custom_objects

    try:
        from chrombpnet.training.utils import losses

        custom_objects = {"tf": tf, "multinomial_nll": losses.multinomial_nll}
    except ImportError:
        custom_objects = {"tf": tf}
    get_custom_objects().update(custom_objects)
    return load_model(str(model_path), compile=False)


def predict_logcounts(
    model,
    seqs: Sequence[str],
    batch_size: int = 64,
    *,
    already_padded: bool = False,
) -> np.ndarray:
    """Predict ChromBPNet log-count chromatin accessibility for each sequence."""
    windows = list(seqs) if already_padded else [center_pad_sequence(s) for s in seqs]
    logcounts: list[float] = []
    for start in range(0, len(windows), batch_size):
        chunk = windows[start : start + batch_size]
        x = dna_to_one_hot(chunk)
        preds = model.predict(x, batch_size=len(chunk), verbose=0)
        if isinstance(preds, (list, tuple)) and len(preds) >= 2:
            logcounts.extend(np.asarray(preds[1]).reshape(-1).tolist())
        else:
            logcounts.extend(np.asarray(preds).reshape(-1).tolist())
    return np.asarray(logcounts, dtype=np.float64)


def resolve_cell_model(models_dir: Path, cell: str) -> Path:
    path = models_dir / cell / "chrombpnet_nobias.h5"
    if not path.exists():
        raise FileNotFoundError(f"Missing ChromBPNet model for {cell}: {path}")
    return path


def load_cell_models(models_dir: str | Path | None = None, cells: Sequence[str] = CELLS) -> dict[str, object]:
    root = Path(models_dir or DEFAULT_MODEL_DIR)
    return {cell: load_chrombpnet_nobias(resolve_cell_model(root, cell)) for cell in cells}


def score_sequences_logcounts(
    seqs: Iterable[str],
    models: dict[str, object],
    *,
    cells: Sequence[str] = CELLS,
    batch_size: int = 64,
    already_padded: bool = False,
) -> np.ndarray:
    """Return an (N, len(cells)) matrix of ChromBPNet log-count predictions."""
    seq_list = list(seqs)
    out = np.zeros((len(seq_list), len(cells)), dtype=np.float64)
    for j, cell in enumerate(cells):
        out[:, j] = predict_logcounts(
            models[cell], seq_list, batch_size=batch_size, already_padded=already_padded
        )
    return out
