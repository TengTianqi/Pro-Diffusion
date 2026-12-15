#!/usr/bin/env python3
"""Score the causal motif-ablation library with the independent 90-member MPRA-LegNet ensemble."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import mannwhitneyu

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from evaluation.case_study.run_legnet_ism import CELLS, score_sequences_legnet90  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Score causal motif-ablation sequences using the independent 90-member MPRA-LegNet."
    )
    p.add_argument("--ablation-csv", type=Path, default=Path("output/case_study/ablation_sequences.csv"))
    p.add_argument("--models-root", type=Path, default=Path("checkpoints/reddy/legnet90"))
    p.add_argument("--output-dir", type=Path, default=Path("output/case_study"))
    p.add_argument("--seq-len", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--gpu", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    t0 = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv(args.ablation_csv)
    seqs = df["sequence"].astype(str).tolist()
    print(f"[LegNet-90] Scoring {len(seqs)} ablation sequences on {device}...", flush=True)

    preds = score_sequences_legnet90(
        seqs,
        models_root=args.models_root,
        device=device,
        cells=CELLS,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
    )
    for j, c in enumerate(CELLS):
        df[f"legnet_{c}"] = preds[:, j]

    targets, max_others, des = [], [], []
    for row in df.itertuples(index=False):
        ti = CELLS.index(row.cell)
        vals = [getattr(row, f"legnet_{c}") for c in CELLS]
        t_val = vals[ti]
        mo_val = max(vals[k] for k in range(len(CELLS)) if k != ti)
        targets.append(t_val)
        max_others.append(mo_val)
        des.append(t_val - mo_val)

    df["legnet_target"] = targets
    df["legnet_max_other"] = max_others
    df["legnet_DE"] = des
    out_csv = args.output_dir / "ablation_scored_legnet90.csv"
    df.to_csv(out_csv, index=False)

    summary = {}
    for cell in CELLS:
        sub_c = df[df["cell"] == cell]
        if sub_c.empty:
            continue
        wt_row = sub_c[sub_c["condition"] == "WT"].iloc[0]
        ctrl_de = sub_c[sub_c["condition"].str.startswith("Ctrl")]["legnet_DE"].to_numpy()
        rows = []
        print(f"\n=== MPRA-LegNet Causal Ablation: {cell} ({wt_row.fasta_id}) ===")
        for cond, grp in sub_c.groupby("condition", sort=False):
            de_arr = grp["legnet_DE"].to_numpy()
            tgt_arr = grp["legnet_target"].to_numpy()
            mo_arr = grp["legnet_max_other"].to_numpy()
            if cond != "WT" and not cond.startswith("Ctrl"):
                pval = float(mannwhitneyu(de_arr, ctrl_de, alternative="less").pvalue)
            else:
                pval = np.nan
            rec = {
                "condition": cond,
                "n": int(len(grp)),
                "target_mean": round(float(tgt_arr.mean()), 4),
                "target_std": round(float(tgt_arr.std()), 4),
                "max_other_mean": round(float(mo_arr.mean()), 4),
                "max_other_std": round(float(mo_arr.std()), 4),
                "DE_mean": round(float(de_arr.mean()), 4),
                "DE_std": round(float(de_arr.std()), 4),
                "delta_target": round(float(tgt_arr.mean() - wt_row["legnet_target"]), 4),
                "delta_DE": round(float(de_arr.mean() - wt_row["legnet_DE"]), 4),
                "pct_DE_drop": round(
                    100.0 * float(wt_row["legnet_DE"] - de_arr.mean()) / max(float(wt_row["legnet_DE"]), 1e-8), 2
                ),
                "p_vs_ctrl": None if np.isnan(pval) else float(pval),
            }
            rows.append(rec)
            p_str = f"p={pval:.2e}" if not np.isnan(pval) else "—"
            print(
                f"  {cond:30s} | Tgt={rec['target_mean']:.3f}±{rec['target_std']:.3f} "
                f"| Off={rec['max_other_mean']:.3f} | DE={rec['DE_mean']:.3f}±{rec['DE_std']:.3f} "
                f"(ΔDE={rec['delta_DE']:+.3f}, -{rec['pct_DE_drop']:.1f}%, {p_str})"
            )
        summary[cell] = rows

    out_json = args.output_dir / "ablation_summary_legnet90.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[LegNet-90] Saved {out_csv} & {out_json} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
