#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
cd /opt/sglang_a100
export SGLANG_PROFILE_WITH_STACK=false
export SGLANG_PROFILE_RECORD_SHAPES=true
export SGLANG_ADMIN_API_KEY=profkey123
export SGLANG_TORCH_PROFILER_DIR=/tmp/sgl_prof_E
mkdir -p /tmp/sgl_prof_E
MODEL=/opt/models/qwen4-int8-loop2-d8 TAG=d8p ALG=none EXTRA="--enable-metrics --admin-api-key profkey123" bash k2r.sh
python prof.py pE1 decode1
python prof.py pE8k prefill8k
echo "=== DONE $(date -u +%H:%M:%S) ==="
