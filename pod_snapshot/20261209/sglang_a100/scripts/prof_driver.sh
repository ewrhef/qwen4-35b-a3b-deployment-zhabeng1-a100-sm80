#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_TORCH_PROFILER_DIR=/tmp/sgl_prof
export SGLANG_PROFILE_WITH_STACK=false
export SGLANG_PROFILE_RECORD_SHAPES=true
mkdir -p /tmp/sgl_prof
echo "=== PROF restart $(date -u +%H:%M:%S) ==="
TAG=k2prof ALG=none EXTRA="--enable-metrics --enable-mfu-metrics" bash k2_restart.sh
for m in decode1 decode16 prefill8k; do
  echo "--- prof $m ---"
  python prof.py k2prof $m
done
echo "=== DONE $(date -u +%H:%M:%S) ==="
