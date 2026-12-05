#!/usr/bin/env bash
# Phase 2c: Kathbath (second test set) — reference, raw-input, and fixed TensorRT FP16 engine. GPU 0 only.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HUB_OFFLINE=1
PY=${PY:-python}
K="$PY src/eval_acc.py --dataset kathbath"
$K --name kb_B_pt32_nopad_norm       --backend pt  --precision fp32 --pad 0 --norm real
$K --name kb_C_pt32_nopad_raw        --backend pt  --precision fp32 --pad 0 --norm none
$K --name kb_K_trt16_dyn_bucket_norm --backend trt --model models/dyn_fp16.engine --bucket 16000 --norm real --mask 1
echo "PHASE2C DONE"
