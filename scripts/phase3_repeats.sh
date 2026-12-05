#!/usr/bin/env bash
# Phase 3 repeats: grid + e2e benchmarks 3 times on GPU $GPU (default 0), only while it is free of other users' processes.
# Before every benchmark step it waits until that GPU has had no foreign compute process for 5 minutes, and it records
# GPU clocks/temperature/power every second in logs/gpu${GPU}_clocks.csv. No downloads, no new model files.
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${GPU:-0}
FORCE=${FORCE:-0}   # FORCE=1: skip the idle wait (results are NOT clean; tagged shared_rN so make_tables.py ignores them)
TAG=r; [ "$FORCE" = 1 ] && TAG=shared_r
export CUDA_VISIBLE_DEVICES=$GPU HF_HUB_OFFLINE=1
PY=${PY:-python}
NV=$($PY -c "import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))")/nvidia
export LD_LIBRARY_PATH=$(ls -d $NV/*/lib | tr '\n' ':')${LD_LIBRARY_PATH:-}
GPU_UUID=$(nvidia-smi -i $GPU --query-gpu=uuid --format=csv,noheader)

foreign_on_gpu() {  # compute processes on the GPU other than our benchmark (other users AND our own other jobs)
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$GPU_UUID" | \
    while IFS=, read -r _ pid; do ps -o args= -p $pid 2>/dev/null | grep -q "src/benchmark.py" || echo "$pid"; done | wc -l
}

wait_idle() {
  [ "$FORCE" = 1 ] && { echo "$(date +%T) FORCE=1: not waiting ($(foreign_on_gpu) foreign processes on GPU $GPU)"; return; }
  local quiet=0
  while [ $quiet -lt 300 ]; do
    if [ "$(foreign_on_gpu)" -eq 0 ]; then quiet=$((quiet + 30)); else
      [ $quiet -gt 0 ] || echo "$(date +%T) waiting: other users' processes on GPU $GPU"; quiet=0; fi
    sleep 30
  done
}

nvidia-smi -i $GPU --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,clocks_throttle_reasons.active \
    --format=csv -l 1 > logs/gpu${GPU}_clocks.csv &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

for r in 1 2 3; do
  echo "=== REPEAT $r $(date +%T)"
  for b in pt32 pt16 ort32 trt32 trt16 trt16_legacy; do
    wait_idle; echo "$(date +%T) grid $b r$r"; $PY src/benchmark.py --part grid --backends $b --tag $TAG$r
  done
  for b in pt32 pt16 ort32 trt32 trt16; do
    wait_idle; echo "$(date +%T) e2e $b r$r"; $PY src/benchmark.py --part e2e --backends $b --tag $TAG$r
  done
done
echo "PHASE3 REPEATS DONE"
