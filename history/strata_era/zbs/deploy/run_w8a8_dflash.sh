#!/bin/bash
# [LEGACY-OK] 这是 INT8/W8A8 旧档（141 tok/s），保留作回滚用，**不是生产配置**。
# 生产配置以 restore/kit/deploy.env 为准（INT4 + DFlash b12 = 212.5 tok/s）。
# 照本文件起服务 = 回到 141 tok/s 且 qapi 参数错误。见 restore/kit/RUNBOOK.md
cd /opt
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BS=${BS:-1}
MEMFRAC=${MEMFRAC:-0.93}
MAMBASLOTS=${MAMBASLOTS:-320}
MAMBASTRAT=${MAMBASTRAT:-extra_buffer}
EXTRA=""
[ "${REPLAY:-0}" = "1" ] && EXTRA="$EXTRA --enable-linear-replayssm-spec"
[ "${MIXED:-1}" = "1" ] && EXTRA="$EXTRA --enable-mixed-chunk"
exec /opt/venv-sglang/bin/python -m sglang.launch_server \
  --model-path /opt/models/coder390/INT8/W8A8-512k \
  --quantization w8a8_int8 \
  --served-model-name skystar-67-helium \
  --host 0.0.0.0 --port 8000 \
  --chat-template /opt/models/coder390/INT8/W8A8/chat_template.jinja \
  --context-length 524288 \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static $MEMFRAC \
  --max-running-requests 128 \
  --chunked-prefill-size 32768 \
  --max-prefill-tokens 32768 \
  --attention-backend flashinfer \
  --mamba-backend flashinfer \
  --mamba-radix-cache-strategy $MAMBASTRAT \
  --mamba-ssm-dtype bfloat16 \
  --max-mamba-cache-size $MAMBASLOTS \
  --page-size 64 \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-multimodal \
  --disable-prefill-cuda-graph \
  --cuda-graph-max-bs-decode $BS \
  --watchdog-timeout 1200 \
  $EXTRA \
  --speculative-algorithm DFLASH \
  --speculative-draft-model-path /opt/models/coder390/dflash2/DFlash2-BF16 \
  --speculative-draft-model-quantization unquant \
  --speculative-num-draft-tokens 8 \
  --speculative-dflash-block-size 8
