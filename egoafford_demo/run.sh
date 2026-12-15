#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export HF_HOME="$root/cache/hf" HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$root/.venv/bin:$CUDA_HOME/bin:$PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
exec "$root/.venv/bin/python" -u "$root/egoafford_demo/run.py" "$@"
