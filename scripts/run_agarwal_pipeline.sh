#!/usr/bin/env bash
# End-to-end Pro-Diffusion pipeline on the Agarwal et al. (2025) 200 bp lentiMPRA dataset (8:1:1 split).
# Usage: bash scripts/run_agarwal_pipeline.sh [GPU_ID]
set -euo pipefail

GPU="${1:-0}"
export PROBERT_FORCE_PYTORCH_ATTN=1

echo "[Step 1/4] Training latent diffusion denoiser (DLMTransformerDenoiser)..."
python training/train_dlm.py \
    --config configs/agarwal_dlm.yaml \
    --gpu "${GPU}"

echo "[Step 2/4] Training ProBERT-RDC (noise-aware contrastive predictor)..."
python training/train_probert_rdc.py \
    --config configs/agarwal_rdc.yaml \
    --gpu "${GPU}"

echo "[Step 3/4] Training ProBERT-R (independent clean-sequence validator)..."
python training/train_probert_r.py \
    --train-data data/agarwal/train.csv \
    --val-data data/agarwal/val.csv \
    --test-data data/agarwal/test.csv \
    --task-names HepG2 K562 WTC11 \
    --dnabert-path pretrained/DNABERT-2-117M \
    --dlm-checkpoint checkpoints/agarwal/dlm_denoiser/final_model.pt \
    --output-dir checkpoints/agarwal/probert_r \
    --gpu "${GPU}"

echo "[Step 4/4] Generating 2,000 de novo CREs per cell type (HepG2, K562, WTC11)..."
for CELL in HepG2 K562 WTC11; do
    python generation/generate_promoters.py \
        --config configs/agarwal_generation.yaml \
        --cell "${CELL}" \
        --gpu "${GPU}"
done

echo "Agarwal pipeline completed. Generated files saved under output/agarwal_generated/."
