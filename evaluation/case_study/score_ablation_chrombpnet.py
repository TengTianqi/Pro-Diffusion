#!/usr/bin/env python3
"""Score the causal motif-ablation library and base-pair DNase profiles with ChromBPNet."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import softmax
from scipy.stats import mannwhitneyu

CELLS = ["JURKAT", "K562", "THP1"]
INPUT_LEN = 2114


def center_pad_sequence(seq: str, target_len: int = INPUT_LEN) -> str:
    seq = str(seq).upper().replace("U", "T")
    if len(seq) > target_len:
        start = (len(seq) - target_len) // 2
        return seq[start : start + target_len]
    pad_total = target_len - len(seq)
    left = pad_total // 2
    right = pad_total - left
    return ("N" * left) + seq + ("N" * right)


def dna_to_one_hot(seqs: list[str]) -> np.ndarray:
    mapping = {"A": 0, "C": 1, "G": 2, "T": 3}
    arr = np.zeros((len(seqs), len(seqs[0]), 4), dtype=np.float32)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s):
            idx = mapping.get(ch)
            if idx is not None:
                arr[i, j, idx] = 1.0
    return arr


def load_cell_models(model_paths: dict[str, Path]) -> dict[str, object]:
    """Lazily import TensorFlow and load bias-factored ChromBPNet .h5 models."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    from tensorflow.keras.models import load_model

    custom = {"tf": tf, "multinomial_nll": lambda y_true, y_pred: y_pred}
    return {
        cell: load_model(str(model_paths[cell]), compile=False, custom_objects=custom)
        for cell in CELLS
    }


def predict_counts_and_profiles(model, seqs: list[str], batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Return (logcounts [N], expected_profile_counts [N, 1000]) from a ChromBPNet nobias model."""
    windows = [center_pad_sequence(s, target_len=INPUT_LEN) for s in seqs]
    logcounts, profiles = [], []
    for start in range(0, len(windows), batch_size):
        chunk = windows[start : start + batch_size]
        x = dna_to_one_hot(chunk).astype(np.float32)
        preds = model.predict(x, batch_size=len(chunk), verbose=0)
        prof_logits = np.asarray(preds[0], dtype=np.float64)
        lc = np.asarray(preds[1], dtype=np.float64).reshape(-1)
        probs = softmax(prof_logits, axis=-1)
        expected_prof = probs * np.expm1(lc)[:, None]
        logcounts.append(lc)
        profiles.append(expected_prof)
    return np.concatenate(logcounts, axis=0), np.concatenate(profiles, axis=0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Score causal motif-ablation sequences and 1,000-bp DNase profiles using ChromBPNet."
    )
    p.add_argument("--ablation-csv", type=Path, default=Path("output/case_study/ablation_sequences.csv"))
    p.add_argument(
        "--models-dir",
        type=Path,
        default=Path("pretrained/chrombpnet_models"),
        help="Root directory containing {JURKAT,K562,THP1}/chrombpnet_nobias.h5",
    )
    p.add_argument("--jurkat-model", type=Path, default=None, help="Optional explicit path for JURKAT chrombpnet_nobias.h5")
    p.add_argument("--k562-model", type=Path, default=None, help="Optional explicit path for K562 chrombpnet_nobias.h5")
    p.add_argument("--thp1-model", type=Path, default=None, help="Optional explicit path for THP1 chrombpnet_nobias.h5")
    p.add_argument("--output-dir", type=Path, default=Path("output/case_study"))
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model_paths = {
        "JURKAT": args.jurkat_model or (args.models_dir / "JURKAT/chrombpnet_nobias.h5"),
        "K562": args.k562_model or (args.models_dir / "K562/chrombpnet_nobias.h5"),
        "THP1": args.thp1_model or (args.models_dir / "THP1/chrombpnet_nobias.h5"),
    }

    df = pd.read_csv(args.ablation_csv)
    seqs = df["sequence"].astype(str).tolist()
    print(f"[ChromBPNet] Loading models from {args.models_dir}...", flush=True)
    models = load_cell_models(model_paths)

    key_profiles = {}
    for cell in CELLS:
        lc, prof = predict_counts_and_profiles(models[cell], seqs, batch_size=args.batch_size)
        df[f"cbp_logcount_{cell}"] = lc
        print(f"  Scored {len(seqs)} sequences on ChromBPNet {cell}", flush=True)

        for target_cell in CELLS:
            sub_idx = df[df["cell"] == target_cell]
            if sub_idx.empty:
                continue
            for label, mask in [
                ("WT", sub_idx["condition"] == "WT"),
                ("Ctrl", sub_idx["condition"].str.startswith("Ctrl")),
                ("AllKO", sub_idx["condition"].str.startswith("ΔAll")),
            ]:
                idxs = sub_idx[mask].index.to_numpy()
                if len(idxs) > 0:
                    key_profiles[f"{target_cell}_{label}_model{cell}"] = prof[idxs].mean(axis=0)

    np.savez(args.output_dir / "chrombpnet_profiles.npz", **key_profiles)

    targets, max_others, des = [], [], []
    for row in df.itertuples(index=False):
        ti = CELLS.index(row.cell)
        vals = [getattr(row, f"cbp_logcount_{c}") for c in CELLS]
        targets.append(vals[ti])
        mo = max(vals[k] for k in range(len(CELLS)) if k != ti)
        max_others.append(mo)
        des.append(vals[ti] - mo)
    df["cbp_target"] = targets
    df["cbp_max_other"] = max_others
    df["cbp_DE"] = des
    out_csv = args.output_dir / "ablation_scored_chrombpnet.csv"
    df.to_csv(out_csv, index=False)

    summary = {}
    for cell in CELLS:
        sub_c = df[df["cell"] == cell]
        if sub_c.empty:
            continue
        wt_row = sub_c[sub_c["condition"] == "WT"].iloc[0]
        ctrl_tgt = sub_c[sub_c["condition"].str.startswith("Ctrl")]["cbp_target"].to_numpy()
        ctrl_de = sub_c[sub_c["condition"].str.startswith("Ctrl")]["cbp_DE"].to_numpy()
        rows = []
        print(f"\n=== ChromBPNet Causal Ablation: {cell} ({wt_row.fasta_id}) ===")
        for cond, grp in sub_c.groupby("condition", sort=False):
            tgt_arr = grp["cbp_target"].to_numpy()
            mo_arr = grp["cbp_max_other"].to_numpy()
            de_arr = grp["cbp_DE"].to_numpy()
            p_tgt = (
                float(mannwhitneyu(tgt_arr, ctrl_tgt, alternative="less").pvalue)
                if cond != "WT" and not cond.startswith("Ctrl")
                else np.nan
            )
            p_de = (
                float(mannwhitneyu(de_arr, ctrl_de, alternative="less").pvalue)
                if cond != "WT" and not cond.startswith("Ctrl")
                else np.nan
            )
            rec = {
                "condition": cond,
                "n": int(len(grp)),
                "target_mean": round(float(tgt_arr.mean()), 4),
                "target_std": round(float(tgt_arr.std()), 4),
                "max_other_mean": round(float(mo_arr.mean()), 4),
                "DE_mean": round(float(de_arr.mean()), 4),
                "DE_std": round(float(de_arr.std()), 4),
                "delta_target": round(float(tgt_arr.mean() - wt_row["cbp_target"]), 4),
                "delta_DE": round(float(de_arr.mean() - wt_row["cbp_DE"]), 4),
                "p_tgt_vs_ctrl": None if np.isnan(p_tgt) else float(p_tgt),
                "p_de_vs_ctrl": None if np.isnan(p_de) else float(p_de),
            }
            rows.append(rec)
            p_str = f"p_tgt={p_tgt:.2e}" if not np.isnan(p_tgt) else "—"
            print(
                f"  {cond:30s} | Tgt_lc={rec['target_mean']:.3f}±{rec['target_std']:.3f} "
                f"(Δ={rec['delta_target']:+.3f}) | Off_lc={rec['max_other_mean']:.3f} "
                f"| DE={rec['DE_mean']:.3f} (ΔDE={rec['delta_DE']:+.3f}, {p_str})"
            )
        summary[cell] = rows

    out_json = args.output_dir / "ablation_summary_chrombpnet.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ChromBPNet] Saved {out_csv} & {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
