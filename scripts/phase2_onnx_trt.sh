#!/usr/bin/env bash
# Phase 2: ONNX Runtime + TensorRT accuracy, GPU 0 only.
# Generates ~6 GB of model files under models/ (2 ONNX x 1.26 GB, 3-4 engines x 0.6-1.3 GB). Downloads nothing.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HUB_OFFLINE=1
PY=${PY:-python}
# ONNX Runtime's CUDA provider needs cuDNN 9 / cuBLAS from the pip "nvidia-*" wheels that PyTorch installed.
NV=$($PY -c "import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))")/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}
M=models
mkdir -p $M/legacy logs

# --- Replicate the original pipeline: static 1x170000 ONNX from the Feb 2025 submission zip
[ -f $M/legacy/model_final_V1.onnx ] || unzip -j -o legacy/Ai4B_Submission_Final.zip \
    "Submission/Models/model_final_V1.onnx" -d $M/legacy
[ -f $M/legacy_static_fp16.engine ] || $PY src/build_engine.py --onnx $M/legacy/model_final_V1.onnx \
    --out $M/legacy_static_fp16.engine --precision fp16 --opt-level 5

E="$PY src/eval_acc.py --dataset cv11"
P=170000
$E --name cv11_G_ort32_legacy_pad_raw   --backend ort --model $M/legacy/model_final_V1.onnx --pad $P --norm none
$E --name cv11_H_trt16_legacy_pad_raw   --backend trt --model $M/legacy_static_fp16.engine  --pad $P --norm none
$E --name cv11_H2_trt16_legacy_pad_normfull --backend trt --model $M/legacy_static_fp16.engine --pad $P --norm full

# --- Fixed pipeline: dynamic shapes + attention_mask
[ -f $M/w2v_dyn_mask.onnx ] || $PY src/export_onnx.py --out $M/w2v_dyn_mask.onnx --dynamic 1 --mask 1
SH="--min 1x8000 --opt 8x100000 --max 32x320000"  # Kathbath clips reach 300,559 samples
[ -f $M/dyn_fp32.engine ] || $PY src/build_engine.py --onnx $M/w2v_dyn_mask.onnx --out $M/dyn_fp32.engine --precision fp32 $SH
[ -f $M/dyn_fp16.engine ] || $PY src/build_engine.py --onnx $M/w2v_dyn_mask.onnx --out $M/dyn_fp16.engine --precision fp16 $SH

$E --name cv11_I_ort32_dyn_nopad_norm   --backend ort --model $M/w2v_dyn_mask.onnx --pad 0 --norm real --mask 1
$E --name cv11_J_trt32_dyn_nopad_norm   --backend trt --model $M/dyn_fp32.engine   --pad 0 --norm real --mask 1
$E --name cv11_K_trt16_dyn_nopad_norm   --backend trt --model $M/dyn_fp16.engine   --pad 0 --norm real --mask 1
$E --name cv11_K2_trt16_dyn_pad_norm_mask --backend trt --model $M/dyn_fp16.engine --pad $P --norm real --mask 1
# Second test set for the final configuration and the reference
$PY src/eval_acc.py --dataset kathbath --name kb_B_pt32_nopad_norm --backend pt --precision fp32 --pad 0 --norm real
$PY src/eval_acc.py --dataset kathbath --name kb_K_trt16_dyn_nopad_norm --backend trt --model $M/dyn_fp16.engine --pad 0 --norm real --mask 1
echo "PHASE2 DONE"
