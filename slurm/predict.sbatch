#!/usr/bin/env bash
#SBATCH --job-name=knee-test
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/predict-%j.log
set -euo pipefail
source "${PROJECT_ROOT:?}/slurm/env.sh"
config="${1:?Pass 2d or 3d_fullres}"
[[ "$config" == 2d || "$config" == 3d_fullres ]]
# Create this record only after validation decisions have been frozen.
test -f reports/experiment_frozen.md
test -f "$nnUNet_results/Dataset601_KneeCartilage/nnUNetTrainer__nnUNetPlans__${config}/fold_0/checkpoint_final.pth"
start=$SECONDS
nnUNetv2_predict -i "$nnUNet_raw/Dataset601_KneeCartilage/imagesTs" \
    -o "predictions/test_fold0/$config" -d 601 -c "$config" -f 0 -chk checkpoint_final.pth
echo "inference_wall_seconds=$((SECONDS-start))" > "reports/inference-time-${config}.txt"
python scripts/evaluate.py --predictions "predictions/test_fold0/$config" \
    --references "$nnUNet_raw/Dataset601_KneeCartilage/labelsTs" --output "reports/test_fold0/$config"
