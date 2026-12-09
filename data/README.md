# Data Preparation Guide

Raw MPRA datasets, reference genomes, motif databases, and large generated sequence files are **not** bundled in this repository. Please obtain them from their official public sources and place them in the directory layout below.

## Expected Directory Layout

```text
data/
├── reddy/
│   ├── train.csv          # 12,335 human promoter sequences (250 bp): sequence,JURKAT,K562,THP1
│   ├── val.csv            # Validation split: sequence,JURKAT,K562,THP1
│   └── test.csv           # 3,353 test promoter sequences (250 bp): sequence,JURKAT,K562,THP1
├── agarwal/
│   ├── train.csv          # 45,581 CRE sequences (200 bp, 8:1:1 split): sequence,HepG2,K562,WTC11
│   ├── val.csv            # 5,698 validation sequences: sequence,HepG2,K562,WTC11
│   └── test.csv           # 5,698 test sequences: sequence,HepG2,K562,WTC11
├── jaspar/
│   └── JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt   # 841 vertebrate PWMs
└── reference/
    ├── hg38.genome.fa           # Optional, only needed for ChromBPNet background calibration
    └── hg38.main.chrom.sizes    # Optional, only needed for ChromBPNet background calibration
```

## Public Data Sources

1. **Reddy et al. (2024) Hematopoietic Promoter MPRA Dataset (250 bp)**
   - **Source**: Reddy et al., *"Designing cell-type-specific promoter sequences using conservative model-based optimization"*, NeurIPS 2024 (official release / GitHub repository).
   - **Cell types**: `JURKAT` (T-lymphocyte), `K562` (erythroleukemia), `THP1` (monocyte).
   - **Format**: CSV with columns `sequence,JURKAT,K562,THP1` (see `example_format/reddy_mpra_example.csv`).

2. **Agarwal et al. (2025) Human Cis-Regulatory Element lentiMPRA Dataset (200 bp)**
   - **Source**: Agarwal et al., *"Massively parallel characterization of transcriptional regulatory elements"*, Nature 2025 (ENCODE / Zenodo release).
   - **Cell types**: `HepG2` (hepatocellular carcinoma), `K562` (erythroleukemia), `WTC11` (induced pluripotent stem cells).
   - **Split**: Jointly measured sequences across all three cell types partitioned with an 8:1:1 train/validation/test split (45,581 / 5,698 / 5,698).
   - **Format**: CSV with columns `sequence,HepG2,K562,WTC11` (see `example_format/agarwal_mpra_example.csv`).

3. **JASPAR 2022 Core Vertebrates Non-Redundant Motifs (841 PWMs)**
   - **Source**: [JASPAR 2022](https://jaspar.elixir.no/) MEME-format motif file (`JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt`), scanned with MEME Suite `fimo` (`--thresh 1e-4`).

4. **ENCODE DNase-seq & ChromBPNet Models (Chromatin Accessibility Evaluation)**
   - **Accessions**: Jurkat (`ENCSR000EOS`), K562 (`ENCSR000EOT`), THP-1 (`ENCSR896ADX`).
   - **Models**: Place cell-specific ChromBPNet bias-factored (`nobias`) models under `pretrained/chrombpnet_models/{JURKAT,K562,THP1}/` (or pass `--models-dir` to `evaluation/chrombpnet_eval/score_chrombpnet.py`).

5. **Pretrained DNABERT-2 Backbone**
   - Download `zhihan1996/DNABERT-2-117M` from Hugging Face into `pretrained/DNABERT-2-117M/` (or pass `--dnabert-path zhihan1996/DNABERT-2-117M`).

## Example Files

`data/example_format/` contains 5-row synthetic example CSVs illustrating the exact headers expected by training, generation, and evaluation scripts:
- `reddy_mpra_example.csv`
- `agarwal_mpra_example.csv`
- `generated_promoters_example.csv`
