#!/usr/bin/env bash
# nnU-Net v2 baseline of TN3: k = 10, 3 runs, 100 epochs. Run it yourself in tmux, after labelling:
#   tmux new -s nnunet 'bash scripts/train_nnunet_tn3.sh 2>&1 | tee ~/lung-vfm-storage/nnunet_tn3.log'
# nnU-Net takes no seed option: the 3 runs differ by its own random initialisation and sampling.
set -euo pipefail
cd "$(dirname "$0")/.."
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$HOME/.venvs/lung-vfm-agents}"
DATA_DIR="${DATA_DIR:-$HOME/datasets}"
STORAGE_DIR="${STORAGE_DIR:-$HOME/lung-vfm-storage}"
export nnUNet_raw="$DATA_DIR/nnunet/nnUNet_raw"
export nnUNet_preprocessed="$DATA_DIR/nnunet/nnUNet_preprocessed"

uv sync --extra train
uv run python scripts/tn3_to_nnunet.py
uv run nnUNetv2_plan_and_preprocess -d 501 -c 3d_fullres --verify_dataset_integrity
for seed in 0 1 2; do
  export nnUNet_results="$DATA_DIR/nnunet/results_seed$seed"
  uv run nnUNetv2_train 501 3d_fullres all -tr nnUNetTrainer_100epochs
  uv run nnUNetv2_predict -d 501 -c 3d_fullres -f all -tr nnUNetTrainer_100epochs \
    -i "$nnUNet_raw/Dataset501_OSICFibrosis/imagesTs" \
    -o "$STORAGE_DIR/tn3/pred/nnunet/k10_seed$seed"
done
