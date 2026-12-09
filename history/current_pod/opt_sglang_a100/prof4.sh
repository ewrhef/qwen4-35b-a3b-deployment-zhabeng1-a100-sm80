#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_PROFILE_WITH_STACK=false
export SGLANG_PROFILE_RECORD_SHAPES=true
export SGLANG_ADMIN_API_KEY=profkey123
export SGLANG_TORCH_PROFILER_DIR=/tmp/sgl_prof_D
mkdir -p /tmp/sgl_prof_D
echo "=== D cold start $(date -u +%H:%M:%S) ==="
TAG=k2profD ALG=none EXTRA="--enable-metrics --enable-mfu-metrics --admin-api-key profkey123" bash k2_restart.sh
python prof.py pD1 decode1
python prof.py pD16 decode16
python prof.py pD8k prefill8k
echo "=== DONE $(date -u +%H:%M:%S) ==="
