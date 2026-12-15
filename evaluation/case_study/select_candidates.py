#!/usr/bin/env python3
"""Select novel, triple-validated (MPRA-LegNet + ProBERT-R + ChromBPNet) candidate promoters per lineage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

CELLS = ["JURKAT", "K562", "THP1"]
BASE_TO_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}

CORE_FAMILIES = {
    "JURKAT": {
        "EPROTEIN": {"TCF3", "TCF4", "TCF12"},
        "HES": {"HES1", "HES2", "HES5", "HEY1", "HEY2", "BHLHE40", "BHLHE41"},
        "TCF_LEF": {"TCF7", "TCF7L1", "TCF7L2", "LEF1"},
        "RUNX": {"RUNX1", "RUNX2", "RUNX3"},
        "ETS": {"ETS1", "ETS2", "FLI1", "ERG", "ELF1", "GABPA"},
    },
    "K562": {
        "GATA": {"GATA1", "GATA2", "GATA3", "GATA4", "GATA6", "TAL1::GATA1"},
        "MAZ_ZNF": {"MAZ", "PATZ1", "VEZF1", "KLF1", "KLF4", "KLF5", "SP1", "SP2", "ZNF148"},
        "PLAG": {"PLAG1", "PLAGL1", "PLAGL2"},
        "ETS": {"ETS1", "ETS2", "ETV6", "FLI1", "ELK1", "ELK4", "GABPA", "ERG"},
        "AP1_NFE2": {"NFE2", "NFE2L2", "JUN", "FOS", "BACH1", "MAFK", "MAFG"},
    },
    "THP1": {
        "SPI": {"SPI1", "SPIB", "SPIC"},
        "IKZF": {"IKZF1", "IKZF2", "IKZF3"},
        "IRF": {"IRF1", "IRF2", "IRF3", "IRF4", "IRF5", "IRF7", "IRF8", "IRF9"},
        "STAT": {"STAT1", "STAT2", "STAT1::STAT2", "STAT3", "STAT4", "STAT5A", "STAT5B", "STAT6"},
        "CEBP": {"CEBPA", "CEBPB", "CEBPD", "CEBPE"},
        "NFKB": {"NFKB1", "NFKB2", "REL", "RELA", "RELB"},
    },
}


def load_motif_names(motif_map_csv: Path | None, meme_file: Path | None) -> dict[str, str]:
    """Build motif_id -> TF symbol lookup from either a Fisher summary CSV or a MEME file."""
    out: dict[str, str] = {}
    if motif_map_csv is not None and motif_map_csv.is_file():
        df = pd.read_csv(motif_map_csv)
        for row in df.itertuples(index=False):
            sym = str(row.motif_name).split(".")[-1]
            out[str(row.motif_id)] = sym
        return out
    if meme_file is not None and meme_file.is_file():
        for line in meme_file.read_text(encoding="utf-8").splitlines():
            if line.startswith("MOTIF "):
                parts = line.split()
                if len(parts) >= 3:
                    mid = parts[1].replace(".", "_")
                    sym = parts[2].split(".")[-1]
                    out[parts[1]] = sym
                    out[mid] = sym
    return out


def encode_mat(seqs: list[str], length: int = 250) -> np.ndarray:
    arr = np.full((len(seqs), length), 255, dtype=np.uint8)
    for i, s in enumerate(seqs):
        for j, ch in enumerate(s[:length].upper()):
            c = BASE_TO_CODE.get(ch)
            if c is not None:
                arr[i, j] = c
    return arr


def min_hamming_to_train(seq: str, train_mat: np.ndarray) -> float:
    row = encode_mat([seq], train_mat.shape[1])[0]
    valid = (train_mat != 255) & (row[None, :] != 255)
    denom = valid.sum(axis=1)
    mism = ((train_mat != row[None, :]) & valid).sum(axis=1)
    dists = np.where(denom > 0, mism / np.maximum(denom, 1), 1.0)
    return float(dists.min())


def load_fasta_order(fa_path: Path) -> list[tuple[str, str]]:
    out = []
    name, seqs = None, []
    for line in fa_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                out.append((name, "".join(seqs).upper()))
            name = line[1:].split()[0]
            seqs = []
        else:
            seqs.append(line)
    if name is not None:
        out.append((name, "".join(seqs).upper()))
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Screen novel, triple-validated (MPRA-LegNet + ProBERT-R + ChromBPNet) case-study candidates."
    )
    p.add_argument("--legnet-dir", type=Path, required=True, help="Dir containing {CELL}_all_R.csv scored by MPRA-LegNet")
    p.add_argument("--probert-dir", type=Path, required=True, help="Dir containing {CELL}_all_R.csv scored by ProBERT-R")
    p.add_argument("--chrombpnet-dir", type=Path, required=True, help="Dir containing {CELL}_chrombpnet.csv (or {CELL}_all_level1_logqn.csv)")
    p.add_argument("--fimo-dir", type=Path, required=True, help="Root dir containing {CELL}/fimo.txt (or gen_{CELL}*/fimo.txt)")
    p.add_argument("--fasta-dir", type=Path, required=True, help="Dir containing {CELL}.fa (or gen_{CELL}*.fa) matching FIMO sequence IDs")
    p.add_argument("--train-csv", type=Path, default=Path("data/reddy/train.csv"), help="Natural training promoters CSV for novelty filter")
    p.add_argument("--motif-map-csv", type=Path, default=None, help="Optional CSV with motif_id and motif_name columns")
    p.add_argument("--meme-file", type=Path, default=None, help="Optional JASPAR MEME file for motif_id -> TF symbol mapping")
    p.add_argument("--train-len", type=int, default=250)
    p.add_argument("--min-len", type=int, default=230)
    p.add_argument("--max-len", type=int, default=270)
    p.add_argument("--min-hamming", type=float, default=0.50)
    p.add_argument("--min-cbp-de", type=float, default=0.15)
    p.add_argument("--min-probert-de", type=float, default=0.50)
    p.add_argument("--fimo-pval", type=float, default=1e-4)
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--output-json", type=Path, default=Path("output/case_study/top_candidates.json"))
    return p.parse_args()


def _resolve_cell_file(root: Path, candidates: list[str]) -> Path:
    for pat in candidates:
        matches = sorted(root.glob(pat))
        if matches:
            return matches[0]
    raise FileNotFoundError(f"Could not locate any of {candidates} under {root}")


def main() -> None:
    args = parse_args()
    motif_names = load_motif_names(args.motif_map_csv, args.meme_file)
    train_df = pd.read_csv(args.train_csv)
    train_mat = encode_mat(train_df["sequence"].astype(str).tolist(), args.train_len)
    print(f"Loaded {len(train_df)} natural training promoters for novelty screening.", flush=True)

    all_top = {}
    for cell in CELLS:
        leg = pd.read_csv(_resolve_cell_file(args.legnet_dir, [f"{cell}_all_R.csv", f"{cell}_legnet90.csv", f"{cell}*.csv"]))
        pr = pd.read_csv(_resolve_cell_file(args.probert_dir, [f"{cell}_all_R.csv", f"{cell}*.csv"]))
        cbp = pd.read_csv(_resolve_cell_file(args.chrombpnet_dir, [f"{cell}_all_level1_logqn.csv", f"{cell}_chrombpnet.csv", f"{cell}*.csv"]))
        fa_path = _resolve_cell_file(args.fasta_dir, [f"{cell}.fa", f"{cell}.fasta", f"*{cell}*.fa"])
        fimo_path = _resolve_cell_file(args.fimo_dir, [f"{cell}/fimo.txt", f"*{cell}*/fimo.txt", f"{cell}/fimo.tsv", f"*{cell}*/fimo.tsv"])

        fasta_items = load_fasta_order(fa_path)
        seq_to_fid = {seq: fid for fid, seq in fasta_items}
        pr_map = {
            str(r.sequence).upper(): (float(r.R_JURKAT), float(r.R_K562), float(r.R_THP1), float(r.R_DE_score))
            for r in pr.itertuples(index=False)
        }

        cbp_map = {}
        for r in cbp.itertuples(index=False):
            s = str(getattr(r, "sequence")).upper()
            vals = {}
            for c in CELLS:
                for pref in ("logqn_", "qn_", "logcount_", "cbp_logcount_"):
                    if hasattr(r, f"{pref}{c}"):
                        vals[c] = float(getattr(r, f"{pref}{c}"))
                        break
            others = [vals[x] for x in CELLS if x != cell]
            vals["DE"] = vals[cell] - max(others)
            cbp_map[s] = vals

        fimo = pd.read_csv(fimo_path, sep="\t")
        fimo.columns = [c.lstrip("#").strip() for c in fimo.columns]
        pat_col = "pattern name" if "pattern name" in fimo.columns else "motif_id"
        seq_col = "sequence name" if "sequence name" in fimo.columns else "sequence_name"
        match_col = "matched sequence" if "matched sequence" in fimo.columns else "matched_sequence"
        fimo = fimo[fimo["p-value"] <= args.fimo_pval].copy()
        fimo["symbol"] = fimo[pat_col].map(lambda x: motif_names.get(str(x), str(x)))

        sym2fam = {sym.upper(): fam for fam, syms in CORE_FAMILIES[cell].items() for sym in syms}

        leg["seq_u"] = leg["sequence"].astype(str).str.upper()
        leg["seq_len"] = leg["seq_u"].str.len()
        cand = (
            leg[(leg["seq_len"] >= args.min_len) & (leg["seq_len"] <= args.max_len)]
            .sort_values("R_DE_score", ascending=False)
            .head(120)
        )

        scored_cands = []
        for row in cand.itertuples(index=False):
            seq = row.seq_u
            fid = seq_to_fid.get(seq)
            if fid is None or seq not in cbp_map or seq not in pr_map:
                continue
            cbp_v = cbp_map[seq]
            pr_v = pr_map[seq]
            if cbp_v["DE"] <= args.min_cbp_de or pr_v[3] <= args.min_probert_de:
                continue
            hits = fimo[fimo[seq_col] == fid].copy()
            hits["fam"] = hits["symbol"].str.upper().map(sym2fam)
            core_hits = hits[hits["fam"].notna()].sort_values("p-value")
            n_fams = int(core_hits["fam"].nunique())
            if n_fams < 2:
                continue
            ham = min_hamming_to_train(seq, train_mat)
            if ham < args.min_hamming:
                continue

            best_by_fam = []
            for fam, grp in core_hits.groupby("fam"):
                top = grp.iloc[0]
                best_by_fam.append(
                    {
                        "family": fam,
                        "motif_id": str(top[pat_col]),
                        "symbol": str(top["symbol"]),
                        "start": int(top["start"]),
                        "stop": int(top["stop"]),
                        "strand": str(top["strand"]),
                        "pval": float(top["p-value"]),
                        "matched": str(top[match_col]),
                        "n_hits_in_fam": int(len(grp)),
                    }
                )
            scored_cands.append(
                {
                    "cell": cell,
                    "fasta_id": fid,
                    "sequence": seq,
                    "seq_len": len(seq),
                    "min_train_hamming": round(ham, 4),
                    "legnet_JURKAT": round(float(row.R_JURKAT), 4),
                    "legnet_K562": round(float(row.R_K562), 4),
                    "legnet_THP1": round(float(row.R_THP1), 4),
                    "legnet_DE": round(float(row.R_DE_score), 4),
                    "probert_DE": round(pr_v[3], 4),
                    "cbp_target": round(cbp_v[cell], 4),
                    "cbp_DE": round(cbp_v["DE"], 4),
                    "n_core_families": n_fams,
                    "core_families": sorted(core_hits["fam"].unique().tolist()),
                    "best_hits": sorted(best_by_fam, key=lambda d: d["start"]),
                }
            )

        scored_cands.sort(key=lambda d: (d["n_core_families"] >= 3, d["legnet_DE"] + 0.5 * d["cbp_DE"]), reverse=True)
        all_top[cell] = scored_cands[: args.top_k]
        print(f"\n=== {cell}: {len(scored_cands)} qualifying candidates ===", flush=True)
        for idx, c in enumerate(scored_cands[:5]):
            fams_str = ", ".join(
                f"{h['family']}:{h['symbol']}({h['start']}-{h['stop']},p={h['pval']:.1e})" for h in c["best_hits"]
            )
            print(
                f"  [{idx}] {c['fasta_id']} len={c['seq_len']} ham={c['min_train_hamming']:.3f} | "
                f"LegNet DE={c['legnet_DE']:.2f} | ProBERT DE={c['probert_DE']:.2f} | "
                f"CBP DE={c['cbp_DE']:.2f} | {fams_str}"
            )

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(all_top, indent=2), encoding="utf-8")
    print(f"\nSaved top candidates -> {args.output_json}")


if __name__ == "__main__":
    main()
