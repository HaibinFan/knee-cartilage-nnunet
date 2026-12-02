#!/usr/bin/env bash
#SBATCH --job-name=knee-preprocess
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/preprocess-%j.log
set -euo pipefail
source "${PROJECT_ROOT:?}/slurm/env.sh"
python scripts/metadata.py --source "$KNEE_SOURCE"
if [[ ! -f "$nnUNet_raw/Dataset601_KneeCartilage/READY.json" ]]; then
    python scripts/prepare.py --source "$KNEE_SOURCE"
fi
nnUNetv2_plan_and_preprocess -d 601 -c 2d 3d_fullres -np 4 4 --verify_dataset_integrity
python -m pip freeze > reports/environment-hpg.txt
