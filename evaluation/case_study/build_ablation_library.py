#!/usr/bin/env python3
"""Build deterministic causal motif-ablation and motif-free negative-control libraries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def find_motif_free_window(
    fimo_path: Path,
    fid: str,
    seq_len: int,
    width: int = 15,
    pval_thresh: float = 1e-4,
) -> tuple[int, int]:
    """Return 1-based [start, stop] interior window with zero FIMO hits (p <= pval_thresh)."""
    fimo = pd.read_csv(fimo_path, sep="\t")
    fimo.columns = [c.lstrip("#").strip() for c in fimo.columns]
    seq_col = "sequence name" if "sequence name" in fimo.columns else "sequence_name"
    sub = fimo[(fimo[seq_col] == fid) & (fimo["p-value"] <= pval_thresh)]
    covered = np.zeros(seq_len + 1, dtype=bool)
    for r in sub.itertuples(index=False):
        covered[max(1, int(r.start)) : min(seq_len, int(r.stop)) + 1] = True

    best = None
    for s in range(25, seq_len - 25 - width + 1):
        cnt = int(covered[s : s + width].sum())
        if cnt == 0:
            return (s, s + width - 1)
        if best is None or cnt < best[0]:
            best = (cnt, s, s + width - 1)
    assert best is not None
    return (best[1], best[2])


def mutate_windows(seq: str, windows_1b: list[tuple[int, int]], rng: np.random.Generator) -> str:
    """Replace each 1-based inclusive window with random nucleotides differing from WT."""
    chars = list(seq)
    for s, e in windows_1b:
        for idx in range(s - 1, e):
            wt_ch = chars[idx]
            choices = [b for b in "ACGT" if b != wt_ch]
            chars[idx] = choices[int(rng.integers(0, 3))]
    return "".join(chars)


def _resolve_fimo(fimo_dir: Path, cell: str) -> Path:
    for pat in (f"{cell}/fimo.txt", f"*{cell}*/fimo.txt", f"{cell}/fimo.tsv", f"*{cell}*/fimo.tsv"):
        matches = sorted(fimo_dir.glob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not find FIMO table for {cell} under {fimo_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build deterministic motif-ablation and matched negative-control mutant sequences."
    )
    p.add_argument("--candidates-json", type=Path, default=Path("output/case_study/top_candidates.json"))
    p.add_argument("--fimo-dir", type=Path, required=True, help="Root directory containing per-cell FIMO tables")
    p.add_argument("--output-dir", type=Path, default=Path("output/case_study"))
    p.add_argument("--thp1-replicates", type=int, default=50)
    p.add_argument("--other-replicates", type=int, default=30)
    p.add_argument("--ctrl-width", type=int, default=15)
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    top = json.loads(args.candidates_json.read_text(encoding="utf-8"))

    thp1 = top["THP1"][0]
    jurkat = top["JURKAT"][0]
    k562 = top["K562"][1] if len(top["K562"]) > 1 else top["K562"][0]

    ctrl_t = find_motif_free_window(_resolve_fimo(args.fimo_dir, "THP1"), thp1["fasta_id"], thp1["seq_len"], args.ctrl_width)
    ctrl_j = find_motif_free_window(_resolve_fimo(args.fimo_dir, "JURKAT"), jurkat["fasta_id"], jurkat["seq_len"], args.ctrl_width)
    ctrl_k = find_motif_free_window(_resolve_fimo(args.fimo_dir, "K562"), k562["fasta_id"], k562["seq_len"], args.ctrl_width)
    print(f"Negative controls (1-based): THP1={ctrl_t}, JURKAT={ctrl_j}, K562={ctrl_k}")

    designs = {
        "THP1": {
            "cand": thp1,
            "n_rep": args.thp1_replicates,
            "conditions": [
                ("WT", []),
                ("Ctrl (non-motif 15bp)", [ctrl_t]),
                ("ΔIKZF1/ETS #1 (53-67)", [(53, 67)]),
                ("ΔIKZF1 #2 (78-89)", [(78, 89)]),
                ("ΔSpi1/PU.1 (157-173)", [(157, 173)]),
                ("ΔIRF3/STAT2–IKZF1 (185-199)", [(185, 199)]),
                ("Δ(Spi1 + IRF3/STAT2)", [(157, 173), (185, 199)]),
                ("Δ(IKZF1 #1 + IRF3/STAT2)", [(53, 67), (185, 199)]),
                ("ΔAll 4 P1 motifs", [(53, 67), (78, 89), (157, 173), (185, 199)]),
            ],
        },
        "JURKAT": {
            "cand": jurkat,
            "n_rep": args.other_replicates,
            "conditions": [
                ("WT", []),
                ("Ctrl (non-motif 15bp)", [ctrl_j]),
                ("ΔHES1/6 (64-83)", [(64, 83)]),
                ("ΔBCL11B/RUNX1 (93-106)", [(93, 106)]),
                ("ΔNF-Y/STAT (156-168)", [(156, 168)]),
                ("ΔIRF/TCF12 (169-190)", [(169, 190)]),
                ("ΔAll 4 lineage motifs", [(64, 83), (93, 106), (156, 168), (169, 190)]),
            ],
        },
        "K562": {
            "cand": k562,
            "n_rep": args.other_replicates,
            "conditions": [
                ("WT", []),
                ("Ctrl (non-motif 15bp)", [ctrl_k]),
                ("ΔETS/SPDEF (160-178)", [(160, 178)]),
                ("ΔGATA (193-202)", [(193, 202)]),
                ("ΔSP1/ZNF (204-215)", [(204, 215)]),
                ("Δ(ETS + GATA)", [(160, 178), (193, 202)]),
                ("ΔAll 3 erythroid motifs", [(160, 178), (193, 202), (204, 215)]),
            ],
        },
    }

    rng = np.random.default_rng(args.seed)
    rows = []
    for cell, spec in designs.items():
        seq = spec["cand"]["sequence"]
        fid = spec["cand"]["fasta_id"]
        n_rep = spec["n_rep"]
        for cond_name, wins in spec["conditions"]:
            if not wins:
                rows.append(
                    {
                        "cell": cell,
                        "fasta_id": fid,
                        "condition": cond_name,
                        "replicate": 0,
                        "windows": "",
                        "sequence": seq,
                    }
                )
            else:
                for rep in range(n_rep):
                    rows.append(
                        {
                            "cell": cell,
                            "fasta_id": fid,
                            "condition": cond_name,
                            "replicate": rep,
                            "windows": ";".join(f"{a}-{b}" for a, b in wins),
                            "sequence": mutate_windows(seq, wins, rng),
                        }
                    )

    out_csv = args.output_dir / "ablation_sequences.csv"
    pd.DataFrame(rows).to_csv(out_csv, index=False)

    out_json = args.output_dir / "ablation_design.json"
    out_json.write_text(
        json.dumps(
            {
                c: {
                    "fasta_id": s["cand"]["fasta_id"],
                    "seq_len": s["cand"]["seq_len"],
                    "min_train_hamming": s["cand"]["min_train_hamming"],
                    "sequence": s["cand"]["sequence"],
                    "ctrl_window": {"THP1": ctrl_t, "JURKAT": ctrl_j, "K562": ctrl_k}[c],
                    "conditions": [{"name": n, "windows": w} for n, w in s["conditions"]],
                }
                for c, s in designs.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Generated {len(rows)} ablation/control sequences -> {out_csv}")


if __name__ == "__main__":
    main()
