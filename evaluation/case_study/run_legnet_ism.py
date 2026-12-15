#!/usr/bin/env python3
"""Independent 90-member MPRA-LegNet base-pair in silico mutagenesis (ISM) for case-study promoters."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from evaluation.legnet90.score_legnet90 import ensemble_predict_one_cell  # noqa: E402

CELLS = ["JURKAT", "K562", "THP1"]
BASES = ["A", "C", "G", "T"]


@torch.no_grad()
def score_sequences_legnet90(
    sequences: list[str],
    models_root: Path,
    device: torch.device,
    cells: list[str] | None = None,
    batch_size: int = 512,
    seq_len: int = 250,
) -> np.ndarray:
    """Return (N, C) matrix of 90-member MPRA-LegNet ensemble predictions."""
    cell_list = cells or CELLS
    preds = np.zeros((len(sequences), len(cell_list)), dtype=np.float64)
    for j, cell in enumerate(cell_list):
        col, n_mod = ensemble_predict_one_cell(
            sequences=sequences,
            cell=cell,
            device=device,
            root=models_root,
            batch_size=batch_size,
            seq_len=seq_len,
        )
        preds[:, j] = col
        print(f"  Scored {len(sequences)} sequences on {cell} ({n_mod} models)", flush=True)
    return preds


def build_ism_sequences(seq: str) -> tuple[list[str], list[tuple[int, str]]]:
    """Generate WT + all 3*L single-nucleotide substitutions."""
    muts = [seq]
    meta = [(-1, "WT")]
    for i, ch in enumerate(seq):
        for b in BASES:
            if b == ch:
                continue
            muts.append(seq[:i] + b + seq[i + 1 :])
            meta.append((i, b))
    return muts, meta


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run single-nucleotide ISM using the independent 90-member MPRA-LegNet ensemble."
    )
    p.add_argument("--candidates-json", type=Path, default=Path("output/case_study/top_candidates.json"))
    p.add_argument("--models-root", type=Path, default=Path("checkpoints/reddy/legnet90"))
    p.add_argument("--output-dir", type=Path, default=Path("output/case_study"))
    p.add_argument(
        "--select",
        type=str,
        nargs="+",
        default=["THP1:0", "JURKAT:0", "K562:1"],
        help="Candidate indices per cell in CELL:RANK format (default: THP1:0 JURKAT:0 K562:1)",
    )
    p.add_argument("--seq-len", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    top = json.loads(args.candidates_json.read_text(encoding="utf-8"))

    selected: list[tuple[str, dict]] = []
    for item in args.select:
        cell, idx_s = item.split(":", 1)
        cand = top[cell][int(idx_s)]
        selected.append((cell, cand))

    # Concatenate all ISM mutants into a single pass so all 270 checkpoints are loaded once.
    all_seqs: list[str] = []
    slices: list[tuple[str, dict, int, int, list[tuple[int, str]]]] = []
    for tag, cand in selected:
        muts, meta = build_ism_sequences(cand["sequence"])
        start = len(all_seqs)
        all_seqs.extend(muts)
        slices.append((tag, cand, start, len(all_seqs), meta))

    print(
        f"Running MPRA-LegNet ISM on {len(all_seqs)} total sequences ({len(selected)} candidates) on {device}...",
        flush=True,
    )
    preds = score_sequences_legnet90(
        all_seqs,
        models_root=args.models_root,
        device=device,
        cells=CELLS,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )

    summary = {}
    for tag, cand, s, e, meta in slices:
        sub = preds[s:e]
        wt = sub[0]
        cell = cand["cell"]
        ti = CELLS.index(cell)
        others = [k for k in range(len(CELLS)) if k != ti]
        wt_de = float(wt[ti] - wt[others].max())

        L = len(cand["sequence"])
        # Contribution[pos, cell] = WT_pred - mean(mut_pred) (>0: WT nucleotide activates expression)
        imp = np.zeros((L, len(CELLS)), dtype=np.float64)
        imp_de = np.zeros(L, dtype=np.float64)
        for pos in range(L):
            idxs = [idx for idx, (p, _) in enumerate(meta) if p == pos]
            mut_vals = sub[idxs]
            imp[pos] = wt - mut_vals.mean(axis=0)
            mut_des = mut_vals[:, ti] - mut_vals[:, others].max(axis=1)
            imp_de[pos] = wt_de - mut_des.mean()

        out_npz = args.output_dir / f"ism_{tag}_{cand['fasta_id']}.npz"
        np.savez(out_npz, wt=wt, imp=imp, imp_de=imp_de, sequence=cand["sequence"])

        win = 10
        w_scores = np.convolve(imp_de, np.ones(win) / win, mode="valid")
        top_wins = []
        used = np.zeros(L, dtype=bool)
        for start_0 in np.argsort(w_scores)[::-1]:
            if used[start_0 : start_0 + win].any():
                continue
            used[max(0, start_0 - 3) : min(L, start_0 + win + 3)] = True
            top_wins.append(
                {
                    "start_1b": int(start_0 + 1),
                    "stop_1b": int(start_0 + win),
                    "mean_de_imp": round(float(w_scores[start_0]), 4),
                    "sum_de_imp": round(float(imp_de[start_0 : start_0 + win].sum()), 4),
                    "mean_target_imp": round(float(imp[start_0 : start_0 + win, ti].mean()), 4),
                    "subseq": cand["sequence"][start_0 : start_0 + win],
                }
            )
            if len(top_wins) >= 6:
                break

        summary[tag] = {
            "cell": cell,
            "fasta_id": cand["fasta_id"],
            "seq_len": L,
            "min_train_hamming": cand["min_train_hamming"],
            "wt_legnet": {c: round(float(wt[k]), 4) for k, c in enumerate(CELLS)},
            "wt_legnet_DE": round(wt_de, 4),
            "top_ism_windows": top_wins,
        }
        print(f"\n=== ISM {tag} ({cand['fasta_id']}, len={L}, WT DE={wt_de:.3f}) ===")
        for w in top_wins:
            print(
                f"  pos {w['start_1b']:3d}-{w['stop_1b']:3d} | sum_DE_imp={w['sum_de_imp']:+.3f} "
                f"| mean_target_imp={w['mean_target_imp']:+.3f} | {w['subseq']}"
            )

    out_json = args.output_dir / "ism_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved ISM summary -> {out_json} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
