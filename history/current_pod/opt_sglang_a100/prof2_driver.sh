#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_PROFILE_WITH_STACK=false
export SGLANG_PROFILE_RECORD_SHAPES=true
echo "=== A cold start $(date -u +%H:%M:%S) ==="
export SGLANG_TORCH_PROFILER_DIR=/tmp/sgl_prof_A
mkdir -p /tmp/sgl_prof_A
TAG=k2profA ALG=none EXTRA="--enable-metrics --enable-mfu-metrics" bash k2_restart.sh
python prof.py k2profA decode1
python prof.py k2profA decode16
python prof.py k2profA prefill8k
echo "=== B cold start $(date -u +%H:%M:%S) ==="
export SGLANG_TORCH_PROFILER_DIR=/tmp/sgl_prof_B
mkdir -p /tmp/sgl_prof_B
TAG=k2profB ALG=none EXTRA="--enable-metrics --enable-mfu-metrics" bash k2_restart.sh
python prof.py k2profB decode1
echo "=== kernel diff A vs B (decode1) ==="
A=$(ls -t /tmp/sgl_prof_A/*.trace.json.gz | head -1)
B=$(ls -t /tmp/sgl_prof_B/*.trace.json.gz | head -1)
echo "A=$A"; echo "B=$B"
python kdiff.py "$A" "$B"
echo "=== DONE $(date -u +%H:%M:%S) ==="
