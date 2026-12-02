#!/usr/bin/env bash
set -euo pipefail
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the project directory}"
: "${KNEE_ENV_BIN:?Set KNEE_ENV_BIN to the dedicated environment bin directory}"
export PATH="$KNEE_ENV_BIN:$PATH"
export PYTHONNOUSERSITE=1
cd "$PROJECT_ROOT"
export nnUNet_raw="$PROJECT_ROOT/nnUNet_raw"
export nnUNet_preprocessed="$PROJECT_ROOT/nnUNet_preprocessed"
export nnUNet_results="$PROJECT_ROOT/nnUNet_results"
export KNEE_SOURCE="${KNEE_SOURCE:-$PROJECT_ROOT/data/source}"
export MPLCONFIGDIR="$PROJECT_ROOT/logs/matplotlib"
export nnUNet_n_proc_DA=4
export OMP_NUM_THREADS=1
mkdir -p logs "$MPLCONFIGDIR"
