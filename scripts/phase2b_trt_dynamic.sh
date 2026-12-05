#!/usr/bin/env bash
# Phase 2b: dynamic-shape TensorRT evaluations with length bucketing (GPU 0 only, no downloads).
# Every distinct input shape costs ~3.3 s of TensorRT reconfiguration, so clips are zero-padded to the next
# full second (16,000 samples) with an attention mask and each bucket gets its own execution context.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HUB_OFFLINE=1
PY=${PY:-python}
M=models
B=16000

E="$PY src/eval_acc.py --dataset cv11"
# Is bucketed padding + mask lossless? (PyTorch reference, compare with B)
$E --name cv11_B2_pt32_bucket_norm_mask   --backend pt  --precision fp32 --bucket $B --norm real --mask 1
$E --name cv11_J_trt32_dyn_bucket_norm    --backend trt --model $M/dyn_fp32.engine --bucket $B --norm real --mask 1
$E --name cv11_K_trt16_dyn_bucket_norm    --backend trt --model $M/dyn_fp16.engine --bucket $B --norm real --mask 1
$E --name cv11_K2_trt16_dyn_pad_norm_mask --backend trt --model $M/dyn_fp16.engine --pad 170000 --norm real --mask 1
# Second test set
K="$PY src/eval_acc.py --dataset kathbath"
$K --name kb_B_pt32_nopad_norm       --backend pt  --precision fp32 --pad 0 --norm real
$K --name kb_C_pt32_nopad_raw        --backend pt  --precision fp32 --pad 0 --norm none
$K --name kb_K_trt16_dyn_bucket_norm --backend trt --model $M/dyn_fp16.engine --bucket $B --norm real --mask 1
echo "PHASE2B DONE"
