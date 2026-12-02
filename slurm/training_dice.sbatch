#!/usr/bin/env bash
#SBATCH --job-name=knee-trdice
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/training-dice-%j.log
set -euo pipefail
source "${PROJECT_ROOT:?Source slurm/site.env before submission}/slurm/env.sh"
config="${1:?Pass 2d or 3d_fullres}"
[[ "$config" == 2d || "$config" == 3d_fullres ]]
exec 9>"$PROJECT_ROOT/logs/training-dice-${config}.lock"
flock -n 9 || { echo "A training-Dice job for $config is already running"; exit 1; }
# Inference and original-space Dice only. Does not retrain or change checkpoints.
python scripts/training_dice.py --root "$PROJECT_ROOT" --config "$config"
