#!/bin/bash
set -u
cd /opt
LOG=/data/logs/sglang_det.log
setsid env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  SGLANG_QWEN4_LOOPUS_CKPT=/opt/sglang-loopus/adapter/loopus_adapter.pt \
  CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8 \
  SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_OPT_USE_TILELANG_INDEXER=0 \
  SGLANG_QWEN4_LOOP_K=3 \
  /opt/sglang-venv/bin/python -m sglang.launch_server \
    --model-path /opt/models/qwen4-int8-loop3 --trust-remote-code \
    --host 0.0.0.0 --port 30000 \
    --context-length 1048576 --mem-fraction-static 0.95 \
    --kv-cache-dtype fp8_e5m2 \
    --no-ple-offload-embedding --disable-shared-experts-fusion \
    --disable-prefill-cuda-graph --enable-multimodal \
    --model-loader-extra-config '{"enable_multithread_load": false}' \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    --enable-deterministic-inference \
  > "$LOG" 2>&1 < /dev/null &
echo "launched pgid=$!"
