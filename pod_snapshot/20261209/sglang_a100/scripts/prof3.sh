#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_TORCH_PROFILER_DIR=/tmp/sgl_prof_B
export SGLANG_PROFILE_WITH_STACK=false
export SGLANG_PROFILE_RECORD_SHAPES=true
mkdir -p /tmp/sgl_prof_B /tmp/sgl_prof_C
echo "=== B profiles $(date -u +%H:%M:%S) ==="
python prof.py pB1 decode1
python prof.py pB16 decode16
python prof.py pB8k prefill8k
echo "=== C cold start $(date -u +%H:%M:%S) ==="
export SGLANG_TORCH_PROFILER_DIR=/tmp/sgl_prof_C
TAG=k2profC ALG=none EXTRA="--enable-metrics --enable-mfu-metrics" bash k2_restart.sh
python prof.py pC1 decode1
echo "=== kernel diff B1 vs C1 ==="
A=$(ls -t /tmp/sgl_prof_B/*.trace.json.gz | head -1)
B=$(ls -t /tmp/sgl_prof_C/*.trace.json.gz | head -1)
python kdiff.py "$A" "$B"
echo "=== DONE $(date -u +%H:%M:%S) ==="
