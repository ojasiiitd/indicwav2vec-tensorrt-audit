#!/usr/bin/env bash
# Phase 1: data + PyTorch / pipeline accuracy ablation on GPU 0 only.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
PY=${PY:-python}
mkdir -p logs

[ -f data/cv11_16k.pkl ] || $PY src/prepare_data.py --dataset cv11
[ -f data/kathbath_16k.pkl ] || $PY src/prepare_data.py --dataset kathbath

E="$PY src/eval_acc.py --dataset cv11"
P=170000
# A: reproduce the original base-model number (HF pipeline, FP16, pre-padded to 170k, batch 64)
$E --name cv11_A_pipeline_fp16_pad   --backend pipeline --precision fp16 --pad $P --bs 64
# Reference: FP32, no padding, proper normalization
$E --name cv11_B_pt32_nopad_norm     --backend pt --precision fp32 --pad 0  --norm real
# Single-factor changes from the reference
$E --name cv11_C_pt32_nopad_raw      --backend pt --precision fp32 --pad 0  --norm none
$E --name cv11_D_pt32_pad_normfull   --backend pt --precision fp32 --pad $P --norm full
$E --name cv11_D2_pt32_pad_norm_mask --backend pt --precision fp32 --pad $P --norm real --mask 1
$E --name cv11_D3_pt32_pad_norm      --backend pt --precision fp32 --pad $P --norm real
$E --name cv11_F_pt16_nopad_norm     --backend pt --precision fp16 --pad 0  --norm real
# What the original TensorRT engine was fed: padded raw audio
$E --name cv11_E_pt32_pad_raw        --backend pt --precision fp32 --pad $P --norm none
$E --name cv11_E2_pt16_pad_raw       --backend pt --precision fp16 --pad $P --norm none
echo "PHASE1 DONE"
