#!/bin/bash
set -u
LOG=${LOG:-/data/logs/sglang_det.log}
PORT=${PORT:-30000}
MF=${MF:-0.95}
KV=${KV:-fp8_e5m2}
MAXBS=${MAXBS:-16}
EXTRA=${EXTRA:-}
# kill leftovers of previous launches (script cmdline is this file path, so no self-match)
for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM "$p" 2>/dev/null; done
for p in $(pgrep -f 'sglang::scheduler|sglang::detokenizer' 2>/dev/null); do kill -9 "$p" 2>/dev/null; done
sleep 3
cd /opt
setsid env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  SGLANG_QWEN4_LOOPUS_CKPT=/opt/sglang-loopus/adapter/loopus_adapter.pt \
  CUDA_HOME=/usr/local/cuda-12.8 \
  SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_OPT_USE_TILELANG_INDEXER=0 \
  SGLANG_QWEN4_LOOP_K=3 QSA_TOPK_TORCH=0 PATH=/opt/sglang-venv/bin:$PATH \
  /opt/sglang-venv/bin/python -m sglang.launch_server \
  --model-path /opt/models/qwen4-int8-loop3 --trust-remote-code --host 0.0.0.0 --port "$PORT" \
  --context-length 1048576 --mem-fraction-static "$MF" --kv-cache-dtype "$KV" \
  --no-ple-offload-embedding --disable-shared-experts-fusion --disable-prefill-cuda-graph --enable-multimodal \
  --cuda-graph-max-bs-decode "$MAXBS" \
  --model-loader-extra-config '{"enable_multithread_load": false}' \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  $EXTRA > "$LOG" 2>&1 < /dev/null &
echo "pgid=$!"
for i in $(seq 1 42); do
  sleep 10
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health")
  if [ "$h" = "200" ]; then echo "READY $((i*10))s"; break; fi
  if ! pgrep -f 'python -m sglang[.]launch_server' >/dev/null; then echo "DIED $((i*10))s"; break; fi
done
echo "health=$h"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat
grep oom_kill /sys/fs/cgroup/memory.events
tail -8 "$LOG"
