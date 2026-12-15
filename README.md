# Pro-Diffusion

**Pro-Diffusion: Predictor-Guided Diffusion for De Novo Cell-Type-Specific Promoter Design**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-green.svg)](https://www.python.org/)
[![PyTorch 2.9](https://img.shields.io/badge/PyTorch-2.9%2Bcu128-orange.svg)](https://pytorch.org/)

Pro-Diffusion is a continuous latent-space diffusion framework for *de novo* design of cell-type-specific human promoters and cis-regulatory elements (CREs). It couples four core components:

1. **DNABERT-2 Continuous Latent Diffusion (`DLMTransformerDenoiser`)**: Trains a 12-layer Transformer denoiser (`91.42M` total / `88.27M` trainable parameters) under a 2,000-step linear variance schedule ($\beta \in [10^{-4}, 0.02]$) over frozen DNABERT-2 BPE embeddings (`62` tokens $\times$ `768` dimensions).
2. **Noise-Aware Contrastive Predictor (`ProBERT-RDC`)**: Extends DNABERT-2 with sinusoidal diffusion timestep conditioning, expression-aware cross-contrastive learning, and dual-path cosine reconstruction (`121.27M` training / `120.49M` inference parameters) so guidance gradients remain reliable across noisy latent states.
3. **Explicit Off-Target Suppression Guidance**: Performs 5-step Adagrad Langevin refinement per reverse diffusion step ($\eta = 0.05$) maximizing differential expression ($w_{\text{enc}}\,\hat{y}_{\text{target}} - w_{\text{sup}}\,\max_{j \neq \text{target}} \hat{y}_j$) under diffusion prior regularization ($\lambda_p$).
4. **Manifold Consistency Constraint & $k$-NN Decoding**: Anchors guided latent states to the frozen DNABERT-2 vocabulary embedding manifold via $\mathcal{L}_{\text{con}}$ ($\lambda_c = 0.1$) and decodes discrete BPE sequences at $t=0$ by exact Euclidean nearest-neighbor projection.

---

## Repository Structure

```text
Pro-Diffusion/
├── configs/                  # Paper-final YAML configs for Reddy (250 bp) and Agarwal (200 bp)
├── models/                   # DLMTransformerDenoiser, ProBERT-RDC, ProBERT-R, ChromBPNet loader
├── training/                 # Latent diffusion, ProBERT-RDC, and ProBERT-R training entrypoints
├── generation/               # Predictor-guided Langevin reverse diffusion sampler
├── evaluation/
│   ├── noise_robustness/     # Matched-effective-SNR noise robustness benchmark (Fig. 2, App. 3)
│   ├── legnet90/             # Independent 90-member MPRA-LegNet CV evaluator (Fig. 3b/4, App. 4)
│   ├── chrombpnet_eval/      # ChromBPNet chromatin accessibility & quantile alignment (Fig. 3c-d, App. 5)
│   ├── sequence_diversity/   # Normalized Hamming novelty & pairwise diversity (Table 2, App. 6)
│   ├── motif_and_programs/   # FIMO enrichment, 250 bp density check, co-occurrence, NMF, P1 network (Fig. 3e-h, App. 7)
│   └── case_study/           # Base-pair ISM, causal motif ablation, ChromBPNet DNase profiles & figure (Case Study, App. 8)
├── scripts/                  # End-to-end runnable shell pipelines
└── data/                     # Public dataset instructions & 5-row format templates
```

---

## Environment Setup

Pro-Diffusion was developed and verified in the following environment:

- **Python**: `3.10.9`
- **PyTorch**: `2.9.1+cu128` (**CUDA 12.8**)
- **Transformers**: `4.57.3`
- **Hardware**: Single NVIDIA RTX 4090 (24 GB VRAM) is sufficient for all training and generation runs.

Install core dependencies:

```bash
conda create -n pro_diffusion python=3.10 -y
conda activate pro_diffusion
pip install -r requirements.txt
```

> **Note on DNABERT-2 Attention**: Set `export PROBERT_FORCE_PYTORCH_ATTN=1` (also enabled automatically in `models/dnabert_safe_load.py`) to run DNABERT-2 with standard PyTorch attention without requiring Triton FlashAttention.

### Optional External Tools

- **Pretrained DNABERT-2**: Download `zhihan1996/DNABERT-2-117M` from Hugging Face into `pretrained/DNABERT-2-117M/` (or pass `--dnabert-path zhihan1996/DNABERT-2-117M`).
- **MEME Suite (`fimo`)**: Required only for `evaluation/motif_and_programs/run_fimo_enrichment.py` when scanning raw FASTA files (`conda install -c bioconda meme`).
- **ChromBPNet / TensorFlow**: Required only for `evaluation/chrombpnet_eval/score_chrombpnet.py` (`pip install pyfaidx tensorflow` + official `chrombpnet` package).

---

## Data Preparation

See [`data/README.md`](data/README.md) and [`data/example_format/`](data/example_format/) for full schema details. Place public datasets under `data/`:

| Resource | Description | Expected Local Path |
| :--- | :--- | :--- |
| **Reddy et al. (2024)** | Human hematopoietic promoter MPRA (`JURKAT`, `K562`, `THP1`; 250 bp; 12,335 train / 3,353 test) | `data/reddy/{train,val,test}.csv` |
| **Agarwal et al. (2025)** | Human CRE lentiMPRA (`HepG2`, `K562`, `WTC11`; 200 bp; 8:1:1 split: 45,581 / 5,698 / 5,698) | `data/agarwal/{train,val,test}.csv` |
| **JASPAR 2022 Core Vertebrates** | 841 non-redundant vertebrate PWMs in MEME format | `data/jaspar/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt` |
| **ENCODE DNase-seq (ChromBPNet)** | Jurkat (`ENCSR000EOS`), K562 (`ENCSR000EOT`), THP-1 (`ENCSR896ADX`) bias-factored models | `pretrained/chrombpnet_models/{JURKAT,K562,THP1}/chrombpnet_nobias.h5` |

---

## Quick Start: Reproducing Paper Results

All commands below assume execution from the repository root with `export PROBERT_FORCE_PYTORCH_ATTN=1`. Switch `reddy_*.yaml` to `agarwal_*.yaml` (and `JURKAT/K562/THP1` to `HepG2/K562/WTC11`) to reproduce the Agarwal benchmark.

### Step 1: Train the Latent Diffusion Denoiser

```bash
python training/train_dlm.py --config configs/reddy_dlm.yaml --gpu 0
```

### Step 2: Train `ProBERT-RDC` and Independent `ProBERT-R` Validator

```bash
# Noise-aware contrastive predictor (ProBERT-RDC)
python training/train_probert_rdc.py --config configs/reddy_rdc.yaml --gpu 0

# Independent clean-sequence validator (ProBERT-R)
python training/train_probert_r.py \
    --train-data data/reddy/train.csv \
    --val-data data/reddy/val.csv \
    --test-data data/reddy/test.csv \
    --task-names JURKAT K562 THP1 \
    --dnabert-path pretrained/DNABERT-2-117M \
    --dlm-checkpoint checkpoints/reddy/dlm_denoiser/final_model.pt \
    --output-dir checkpoints/reddy/probert_r \
    --gpu 0
```

### Step 3: Predictor-Guided Cell-Type-Specific Promoter Generation

Runs cleanly on a **single 24 GB NVIDIA RTX 4090** (`batch_size=128`, peak VRAM **~15.7 GB**, ~8.7 h for 2,000 sequences; ~2.2 h across 4 GPUs; use `--batch-size 80` for ~10.3 GB peak VRAM):

```bash
for CELL in JURKAT K562 THP1; do
    python generation/generate_promoters.py \
        --config configs/reddy_generation.yaml \
        --cell "${CELL}" \
        --gpu 0
done
```

### Step 4: Evaluation & Regulatory Grammar Analysis

```bash
# 4a. Noise robustness benchmark (Figure 2 & Appendix 3)
python evaluation/noise_robustness/evaluate_noise_robustness.py \
    --test-data data/reddy/test.csv \
    --dlm-checkpoint checkpoints/reddy/dlm_denoiser/final_model.pt \
    --probert-rdc-ckpt checkpoints/reddy/probert_rdc/best_model.pt \
    --probert-r-ckpt checkpoints/reddy/probert_r/best_model.pt \
    --output-dir output/noise_robustness --gpu 0

python evaluation/noise_robustness/plot_noise_robustness.py \
    --summary-csv output/noise_robustness/noise_robustness_summary.csv \
    --output output/noise_robustness/figure2_noise_robustness.pdf

# 4b. Independent 90-member MPRA-LegNet evaluation (Figure 3b/4 & Appendix 4)
python evaluation/legnet90/prepare_folds.py \
    --train-csv data/reddy/train.csv --val-csv data/reddy/val.csv \
    --cells JURKAT K562 THP1 --output-dir data/reddy_legnet_folds

python evaluation/legnet90/train_legnet90.py \
    --cell JURKAT --data-dir data/reddy_legnet_folds \
    --output-dir checkpoints/reddy/legnet90 --seq-len 250 --gpu 0

python evaluation/legnet90/score_legnet90.py \
    --input output/reddy_generated/JURKAT_all.csv \
    --output output/legnet90_scores/JURKAT_legnet90.csv \
    --target JURKAT --cells JURKAT,K562,THP1 \
    --models-root checkpoints/reddy/legnet90 --seq-len 250 --gpu 0

# 4c. ChromBPNet chromatin accessibility & cross-model quantile normalization (Figure 3c-d & Appendix 5)
python evaluation/chrombpnet_eval/score_chrombpnet.py \
    --input-dir output/reddy_generated \
    --output-dir output/chrombpnet_raw/Pro-Diffusion \
    --models-dir pretrained/chrombpnet_models --gpu 0

python evaluation/chrombpnet_eval/quantile_normalize_chrombpnet.py \
    --scored-dirs Pro-Diffusion=output/chrombpnet_raw/Pro-Diffusion \
    --output-dir output/chrombpnet_qn

# 4d. Sequence novelty & internal diversity (Table 2 & Appendix 6)
python evaluation/sequence_diversity/compute_sequence_diversity.py \
    --train-csv data/reddy/train.csv \
    --method-dirs Pro-Diffusion=output/reddy_generated \
    --cells JURKAT K562 THP1 --train-len 250 \
    --output-json output/sequence_diversity/reddy_diversity.json

# 4e. FIMO motif enrichment, 250 bp length-normalized density, co-occurrence, NMF & P1 network (Figure 3e-h & Appendix 7)
python evaluation/motif_and_programs/run_fimo_enrichment.py \
    --gen-csv output/reddy_generated/THP1_all.csv \
    --bg-csv data/reddy/train.csv \
    --meme-file data/jaspar/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt \
    --output-dir output/motif_enrichment/THP1

# 4f. Base-pair causal case study: candidate screening, MPRA-LegNet ISM, motif ablation & ChromBPNet DNase profiles (Case Study & Appendix 8)
python evaluation/case_study/select_candidates.py \
    --legnet-dir output/legnet90_scores \
    --probert-dir output/probert_r_scores \
    --chrombpnet-dir output/chrombpnet_qn \
    --fimo-dir output/motif_enrichment \
    --fasta-dir output/motif_enrichment \
    --train-csv data/reddy/train.csv \
    --meme-file data/jaspar/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt \
    --output-json output/case_study/top_candidates.json

python evaluation/case_study/run_legnet_ism.py \
    --candidates-json output/case_study/top_candidates.json \
    --models-root checkpoints/reddy/legnet90 \
    --output-dir output/case_study --gpu 0

python evaluation/case_study/build_ablation_library.py \
    --candidates-json output/case_study/top_candidates.json \
    --fimo-dir output/motif_enrichment \
    --output-dir output/case_study

python evaluation/case_study/score_ablation_legnet90.py \
    --ablation-csv output/case_study/ablation_sequences.csv \
    --models-root checkpoints/reddy/legnet90 \
    --output-dir output/case_study --gpu 0

python evaluation/case_study/score_ablation_chrombpnet.py \
    --ablation-csv output/case_study/ablation_sequences.csv \
    --models-dir pretrained/chrombpnet_models \
    --output-dir output/case_study --gpu 0

python evaluation/case_study/plot_case_study.py \
    --input-dir output/case_study \
    --output-dir output/case_study
```

Convenience end-to-end shell pipelines are also provided in [`scripts/run_reddy_pipeline.sh`](scripts/run_reddy_pipeline.sh), [`scripts/run_agarwal_pipeline.sh`](scripts/run_agarwal_pipeline.sh), and [`scripts/run_evaluations.sh`](scripts/run_evaluations.sh).

---

## Pretrained Checkpoints & Generated Sequences

Pretrained model weights (latent diffusion denoisers, `ProBERT-RDC`, `ProBERT-R`, and 90-member `MPRA-LegNet` ensembles) and the full set of paper-evaluated generated promoter sequences (Reddy and Agarwal benchmarks) will be released on **Zenodo** (and mirrored on **Hugging Face**) upon publication.

---

## Citation

If you find Pro-Diffusion useful in your research, please cite:

```bibtex
@article{teng2026prodiffusion,
  title   = {Pro-Diffusion: Predictor-Guided Diffusion for De Novo Cell-Type-Specific Promoter Design},
  author  = {Teng, Tianqi and Liu, Juan},
  journal = {Bioinformatics},
  year    = {2026},
  note    = {Under review}
}
```

## License

This project is released under the [MIT License](LICENSE) (Copyright (c) 2026 Tianqi Teng, Juan Liu). The standalone `MPRA-LegNet` evaluation architecture in `evaluation/legnet90/legnet_model.py` is adapted from Penzar et al. (*Bioinformatics*, 2023).
