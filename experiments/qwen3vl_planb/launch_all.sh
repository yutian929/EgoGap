#!/usr/bin/env bash
set -euo pipefail
cd /mnt/cpfs/zbl-cpfs-new/USERS/thunderzhang/EgoGap
mkdir -p logs/qwen3vl_planb
PY=cache/qwen3vl_vllm/env/bin/python
export VLLM_WORKER_MULTIPROC_METHOD=spawn

CUDA_VISIBLE_DEVICES=0 $PY experiments/qwen3vl_planb/run_planb.py   --mode redbox --frames 48 144 282 --nframes 16 --batch-size 160   --out redbox_nf16_im640 > logs/qwen3vl_planb/redbox.log 2>&1 &
P0=$!

CUDA_VISIBLE_DEVICES=1 $PY experiments/qwen3vl_planb/run_planb.py   --mode fixed_grid --frames 48 144 282 --nframes 16 --batch-size 160   --out fixed_grid_nf16_im640 > logs/qwen3vl_planb/fixed_grid.log 2>&1 &
P1=$!

CUDA_VISIBLE_DEVICES=2 $PY experiments/qwen3vl_planb/run_planb.py   --mode image_only --frames 48 144 282 --batch-size 160   --out image_only_im640 > logs/qwen3vl_planb/image_only.log 2>&1 &
P2=$!

CUDA_VISIBLE_DEVICES=3 $PY experiments/qwen3vl_planb/run_planb.py   --mode redbox --frames 241 246 --nframes 42 --batch-size 160   --out redbox_sep_nf42_im640 > logs/qwen3vl_planb/sep_nf42.log 2>&1 &
P3=$!

echo "Launched PIDs: $P0 $P1 $P2 $P3"
wait $P0 $P1 $P2 $P3
echo "ALL_4_DONE"
