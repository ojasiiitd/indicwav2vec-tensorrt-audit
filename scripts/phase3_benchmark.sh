#!/usr/bin/env bash
# Phase 3: speed benchmarks on GPU 0 (must be otherwise idle). One process per backend so memory
# readings are clean. No downloads, no new model files.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} HF_HUB_OFFLINE=1
PY=${PY:-python}
NV=$($PY -c "import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))")/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}
nvidia-smi --query-gpu=index,name,clocks.max.sm,power.limit,driver_version --format=csv -i 0

for b in trt16 trt32 ort32 pt32; do $PY src/benchmark.py --part switch --backends $b; done
for b in pt32 pt16 ort32 trt32 trt16 trt16_legacy; do $PY src/benchmark.py --part grid --backends $b; done
for b in pt32 pt16 ort32 trt32 trt16; do $PY src/benchmark.py --part e2e --backends $b; done
echo "PHASE3 DONE"
