#!/bin/bash
# 按生产原样启动 SGLang（INT4 + DFlash b12）。
#   DRY_RUN=1 bash 40_launch.sh   -> 只打印参数，不启动
#   bash 40_launch.sh             -> 写 $SCRIPTS_DIR/run_engine.sh 并启动
set -uo pipefail
D=$(cd "$(dirname "$0")" && pwd)
. "$D/deploy.env"

PY="$VENV/bin/python"
ARR=(
  "$PY" -m sglang.launch_server
  --model-path "$MODEL_DIR"
  --quantization "$QUANTIZATION"
  --served-model-name "$SERVED_NAME"
  --host "$HOST" --port "$PORT"
  --chat-template "$MODEL_DIR/chat_template.jinja"
  --context-length "$CTX"
  --kv-cache-dtype "$KV_CACHE_DTYPE"
  --mem-fraction-static "$MEM_FRACTION"
  --max-running-requests "$MAX_RUNNING"
  --chunked-prefill-size "$PREFILL"
  --max-prefill-tokens "$PREFILL"
  --attention-backend flashinfer
  --mamba-backend flashinfer
  --mamba-radix-cache-strategy extra_buffer
  --mamba-ssm-dtype bfloat16
  --max-mamba-cache-size "$MAX_MAMBA_CACHE"
  --page-size "$PAGE_SIZE"
  --disable-prefill-cuda-graph
  --cuda-graph-max-bs-decode "$CUDA_GRAPH_BS"
  --enable-mixed-chunk
  --num-continuous-decode-steps "$CONT_DECODE"
  --reasoning-parser auto
  --tool-call-parser auto
  --watchdog-timeout "$WATCHDOG"
  --speculative-algorithm DFLASH
  --speculative-draft-model-path "$DRAFT_PATH"
  --speculative-draft-model-quantization "$DRAFT_QUANT"
  --speculative-num-draft-tokens "$DRAFT_N"
  --speculative-dflash-block-size "$DRAFT_BLOCK"
)

if [ "${DRY_RUN:-0}" = "1" ]; then printf '%s\n' "${ARR[@]}"; exit 0; fi

mkdir -p "$SCRIPTS_DIR" "$LOG_DIR" "$CACHE_DIR/torchinductor" "$CACHE_DIR/triton"
{ echo '#!/bin/bash'
  echo 'export CUDA_HOME='"$VENV"'/lib/python3.12/site-packages/nvidia/cu13'
  echo 'export PATH='"$VENV"'/bin:$CUDA_HOME/bin:$PATH'
  echo 'export TORCHINDUCTOR_CACHE_DIR='"$CACHE_DIR"'/torchinductor'
  echo 'export TRITON_CACHE_DIR='"$CACHE_DIR"'/triton'
  echo 'export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1'
  echo 'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4'
  echo 'export TOKENIZERS_PARALLELISM=false'
  printf 'exec'; printf ' %q' "${ARR[@]}"; printf '\n'
} > "$SCRIPTS_DIR/run_engine.sh"
chmod +x "$SCRIPTS_DIR/run_engine.sh"

echo "[launch] wrote $SCRIPTS_DIR/run_engine.sh"
pgrep -f 'sglang.launch_server' >/dev/null && { echo '[launch] engine already running, skip'; exit 0; }
setsid nohup bash "$SCRIPTS_DIR/run_engine.sh" >> "$LOG_DIR/sglang.log" 2>&1 < /dev/null &
echo "[launch] started; waiting for :$PORT (max 900s)"
for i in $(seq 1 180); do
  ss -lntH 2>/dev/null | grep -q ":$PORT " && { echo "[launch] READY after $((i*5))s"; exit 0; }
  grep -qE 'RuntimeError|CUDA error|Traceback' "$LOG_DIR/sglang.log" 2>/dev/null && { echo "[launch] FAILED, see $LOG_DIR/sglang.log"; exit 1; }
  sleep 5
done
echo '[launch] TIMEOUT waiting for engine'; exit 1
