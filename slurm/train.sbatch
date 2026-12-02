#!/usr/bin/env bash
#SBATCH --job-name=knee-train
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/train-%j.log
set -euo pipefail
source "${PROJECT_ROOT:?}/slurm/env.sh"
config="${1:?Pass 2d or 3d_fullres}"
fold="${2:?Pass fold 0 to 4}"
[[ "$config" == 2d || "$config" == 3d_fullres ]]
[[ "$fold" =~ ^[0-4]$ ]]
test -f "$nnUNet_raw/Dataset601_KneeCartilage/READY.json"
test -f "$nnUNet_preprocessed/Dataset601_KneeCartilage/splits_final.json"
nvidia-smi
result="$nnUNet_results/Dataset601_KneeCartilage/nnUNetTrainer__nnUNetPlans__${config}/fold_${fold}"
if [[ -f "$result/checkpoint_final.pth" ]]; then
    echo 'Training checkpoint complete; ensure final validation is exported.'
    nnUNetv2_train 601 "$config" "$fold" --val --npz
    python scripts/evaluate_fold.py --config "$config" --fold "$fold"
    exit 0
fi
args=()
if [[ -f "$result/checkpoint_latest.pth" ]]; then args+=(--c); fi
# Standard trainer/default budget; retain validation probability outputs.
nnUNetv2_train 601 "$config" "$fold" --npz "${args[@]}"
python scripts/evaluate_fold.py --config "$config" --fold "$fold"
