#!/usr/bin/env bash
# Run the five evaluation suites on Reddy generated promoters (adjust paths for Agarwal).
# Usage: bash scripts/run_evaluations.sh [GPU_ID]
set -euo pipefail

GPU="${1:-0}"
export PROBERT_FORCE_PYTORCH_ATTN=1

echo "[Eval 1/5] Matched-SNR noise robustness (Figure 2 & Appendix 3)..."
python evaluation/noise_robustness/evaluate_noise_robustness.py \
    --test-data data/reddy/test.csv \
    --dlm-checkpoint checkpoints/reddy/dlm_denoiser/final_model.pt \
    --probert-rdc-ckpt checkpoints/reddy/probert_rdc/best_model.pt \
    --probert-r-ckpt checkpoints/reddy/probert_r/best_model.pt \
    --output-dir output/noise_robustness \
    --gpu "${GPU}"

python evaluation/noise_robustness/plot_noise_robustness.py \
    --summary-csv output/noise_robustness/noise_robustness_summary.csv \
    --output output/noise_robustness/figure2_noise_robustness.pdf

echo "[Eval 2/5] Independent 90-member MPRA-LegNet scoring (Figure 3b & Appendix 4)..."
for CELL in JURKAT K562 THP1; do
    python evaluation/legnet90/score_legnet90.py \
        --input "output/reddy_generated/${CELL}_all.csv" \
        --output "output/legnet90_scores/${CELL}_legnet90.csv" \
        --target "${CELL}" \
        --cells JURKAT,K562,THP1 \
        --models-root checkpoints/reddy/legnet90 \
        --seq-len 250 \
        --gpu "${GPU}"
done

echo "[Eval 3/5] ChromBPNet chromatin accessibility & cross-model quantile normalization (Figure 3c-d & Appendix 5)..."
python evaluation/chrombpnet_eval/score_chrombpnet.py \
    --input-dir output/reddy_generated \
    --output-dir output/chrombpnet_raw/Pro-Diffusion \
    --models-dir pretrained/chrombpnet_models \
    --gpu "${GPU}"

python evaluation/chrombpnet_eval/quantile_normalize_chrombpnet.py \
    --scored-dirs Pro-Diffusion=output/chrombpnet_raw/Pro-Diffusion \
    --output-dir output/chrombpnet_qn

echo "[Eval 4/5] Sequence novelty & internal diversity (Table 2 & Appendix 6)..."
python evaluation/sequence_diversity/compute_sequence_diversity.py \
    --train-csv data/reddy/train.csv \
    --method-dirs Pro-Diffusion=output/reddy_generated \
    --cells JURKAT K562 THP1 \
    --train-len 250 \
    --output-json output/sequence_diversity/reddy_diversity.json

echo "[Eval 5/5] FIMO motif enrichment & 250 bp length-normalized density (Figure 3e-h & Appendix 7)..."
for CELL in JURKAT K562 THP1; do
    python evaluation/motif_and_programs/run_fimo_enrichment.py \
        --gen-csv "output/reddy_generated/${CELL}_all.csv" \
        --bg-csv data/reddy/train.csv \
        --meme-file data/jaspar/JASPAR2022_CORE_vertebrates_non-redundant_pfms_meme.txt \
        --output-dir "output/motif_enrichment/${CELL}"
done

echo "All evaluation suites completed."
