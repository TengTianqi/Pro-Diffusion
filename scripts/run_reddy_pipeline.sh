#!/usr/bin/env bash
# End-to-end Pro-Diffusion pipeline on the Reddy et al. (2024) 250 bp MPRA dataset.
# Usage: bash scripts/run_reddy_pipeline.sh [GPU_ID]
set -euo pipefail

GPU="${1:-0}"
export PROBERT_FORCE_PYTORCH_ATTN=1

echo "[Step 1/4] Training latent diffusion denoiser (DLMTransformerDenoiser)..."
python training/train_dlm.py \
    --config configs/reddy_dlm.yaml \
    --gpu "${GPU}"

echo "[Step 2/4] Training ProBERT-RDC (noise-aware contrastive predictor)..."
python training/train_probert_rdc.py \
    --config configs/reddy_rdc.yaml \
    --gpu "${GPU}"

echo "[Step 3/4] Training ProBERT-R (independent clean-sequence validator)..."
python training/train_probert_r.py \
    --train-data data/reddy/train.csv \
    --val-data data/reddy/val.csv \
    --test-data data/reddy/test.csv \
    --task-names JURKAT K562 THP1 \
    --dnabert-path pretrained/DNABERT-2-117M \
    --dlm-checkpoint checkpoints/reddy/dlm_denoiser/final_model.pt \
    --output-dir checkpoints/reddy/probert_r \
    --gpu "${GPU}"

echo "[Step 4/4] Generating 2,000 de novo promoters per cell type (JURKAT, K562, THP1)..."
for CELL in JURKAT K562 THP1; do
    python generation/generate_promoters.py \
        --config configs/reddy_generation.yaml \
        --cell "${CELL}" \
        --gpu "${GPU}"
done

echo "Reddy pipeline completed. Generated files saved under output/reddy_generated/."
