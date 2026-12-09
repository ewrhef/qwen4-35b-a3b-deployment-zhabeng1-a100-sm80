#!/bin/bash
cd /opt
while true; do
  if ! pgrep -f 'sglang.launch_server.*nanbeige' >/dev/null; then
    PATH=/opt/venv-sglang/bin:$PATH CUDA_HOME=/usr/local/cuda-13 \
    /opt/venv-sglang/bin/python -m sglang.launch_server \
      --model-path /opt/models/nanbeige/nvfp4 \
      --quantization compressed-tensors \
      --served-model-name Nanbeige4.3-33B \
      --host 127.0.0.1 --port 8000 \
      --context-length 393216 \
      --kv-cache-dtype fp8_e4m3 \
      --mem-fraction-static 0.90 \
      --max-running-requests 4 \
      --chunked-prefill-size 8192 \
      --max-prefill-tokens 8192 \
      --attention-backend flashinfer \
      --page-size 64 \
      --reasoning-parser qwen3 \
      --tool-call-parser qwen3_coder \
      --speculative-algorithm DFLASH \
      --speculative-draft-model-path /opt/models/nanbeige/dflash2 \
      --speculative-draft-model-quantization unquant \
      --speculative-num-draft-tokens 8 \
      --speculative-dflash-block-size 8 \
      --cuda-graph-max-bs-decode 8 \
      --num-continuous-decode-steps 4
      --disable-prefill-cuda-graph \
      --watchdog-timeout 1800 \
      >> /data/logs/nanbeige.log 2>&1
  fi
  sleep 2
done
