#!/bin/bash
# 启动 SGLang（DFlash2 投机），带看护
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
source "$D/deploy.env"

if [ "$DRAFT_REQUIRES_BF16" = "1" ]; then
  DRAFT_PATH="$MODEL_ROOT/dflash2/DFlash2-BF16"; DRAFT_QUANT=unquant
else
  DRAFT_PATH="$MODEL_ROOT/$DRAFT_SRC";         DRAFT_QUANT=fp8
fi

cat > /data/scripts/supervise.sh <<EOF
#!/bin/bash
cd /opt
while true; do
  if ! pgrep -f "sglang.launch_server" >/dev/null; then
    PATH=/opt/venv-sglang/bin:\$PATH \
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    NUMEXPR_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \\
    /opt/venv-sglang/bin/python -m sglang.launch_server \\
      --model-path $MODEL_ROOT/$TIER-512k \\
      --quantization $( [ "${TIER}" = "INT8/W8A8" ] && echo w8a8_int8 || echo fp8 ) \\
      --served-model-name $SERVED_NAME \\
      --host 127.0.0.1 --port $PORT \\
      --chat-template $MODEL_ROOT/identity/chat_template.jinja \\
      --context-length $CTX \\
      --kv-cache-dtype fp8_e4m3 \\
      --mem-fraction-static $MEMFRAC \\
      --max-running-requests $MAX_RUNNING \\
      --chunked-prefill-size $CHUNK \\
      --max-prefill-tokens $CHUNK \\
      --attention-backend flashinfer \\
      --mamba-backend flashinfer \\
      --mamba-radix-cache-strategy extra_buffer \\
      --mamba-ssm-dtype bfloat16 \\
      --max-mamba-cache-size $MAMBA_SLOTS \\
      --page-size 64 \\
      --reasoning-parser auto \\
      --tool-call-parser auto \\
      --enable-multimodal \\
      --disable-prefill-cuda-graph \\
      --cuda-graph-max-bs-decode $MAX_RUNNING \\
      --watchdog-timeout 1200 \
      --num-continuous-decode-steps 4 \
      --enable-priority-scheduling \
      --disable-priority-preemption \
      --default-priority-value 0 \\
      --enable-mixed-chunk \\
      --speculative-algorithm DFLASH \\
      --speculative-draft-model-path $DRAFT_PATH \\
      --speculative-draft-model-quantization $DRAFT_QUANT \\
      --speculative-num-draft-tokens $DRAFT_N \\
      --speculative-dflash-block-size $DRAFT_BLOCK \\
      >> /data/logs/sglang.log 2>&1
    sleep 10
  else
    sleep 15
  fi
done
EOF
chmod +x /data/scripts/supervise.sh
setsid nohup /data/scripts/supervise.sh >/dev/null 2>&1 </dev/null &
echo "supervisor started; tail -f /data/logs/sglang.log"
