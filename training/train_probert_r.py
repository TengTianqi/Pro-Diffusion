#!/usr/bin/env python3
"""Train the independent clean-sequence promoter expression validator ProBERT-R."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train_probert_rdc import build_parser, resolve_config, run_training


def main() -> None:
    parser = build_parser(default_mode="clean_only")
    parser.description = (
        "Train ProBERT-R (independent clean-sequence expression validator: "
        "augmentation_mode=clean_only, lambda_contrastive=0.0)."
    )
    args = parser.parse_args()
    cfg = resolve_config(args)
    cfg["augmentation_mode"] = "clean_only"
    cfg["lambda_contrastive"] = 0.0
    cfg["num_noisy_samples"] = 1
    if args.output_dir is None and args.config is None:
        cfg["output_dir"] = "checkpoints/reddy/probert_r"
    run_training(cfg, gpu=args.gpu)


if __name__ == "__main__":
    main()
