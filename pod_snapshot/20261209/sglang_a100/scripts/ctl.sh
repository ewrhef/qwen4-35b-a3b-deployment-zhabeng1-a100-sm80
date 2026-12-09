#!/bin/bash
# sglang control: stop | start | status   (pidfile based; never pattern-kills itself)
set -u
PIDF=/data/logs/sglang.pid
LOG=${LOG:-/data/logs/sglang_det.log}
PORT=${PORT:-30000}
MF=${MF:-0.95}
KV=${KV:-fp8_e5m2}
MAXBS=${MAXBS:-16}
EXTRA=${EXTRA:-}
MODEL=${MODEL:-/opt/models/qwen4-int8-loop3}

srv_pids() {
  for d in /proc/[0-9]*; do
    p=${d#/proc/}
    [ "$p" = "$$" ] && continue
    c=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null)
    case "$c" in
      *sglang.launch_server*) echo "$p" ;;
      sglang::scheduler*|sglang::detokenizer*) echo "$p" ;;
    esac
  done
}

do_stop() {
  local pids; pids=$(srv_pids | sort -u)
  if [ -n "$pids" ]; then
    echo "stopping: $pids"
    kill -TERM $pids 2>/dev/null
    sleep 4
    pids=$(srv_pids | sort -u)
    [ -n "$pids" ] && { echo "sigkill: $pids"; kill -9 $pids 2>/dev/null; sleep 2; }
  else
    echo "nothing to stop"
  fi
  rm -f "$PIDF"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
}

do_start() {
  do_stop >/dev/null 2>&1
  cd /opt
  setsid env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    SGLANG_QWEN4_LOOPUS_CKPT=/opt/sglang-loopus/adapter/loopus_adapter.pt \
    CUDA_HOME=/usr/local/cuda-12.8 \
    SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_OPT_USE_TILELANG_INDEXER=0 \
    SGLANG_QWEN4_LOOP_K=3 QSA_TOPK_TORCH=${QSA_TOPK_TORCH:-0} PATH=/opt/sglang-venv/bin:$PATH \
    /opt/sglang-venv/bin/python -m sglang.launch_server \
    --model-path "$MODEL" --trust-remote-code --host 0.0.0.0 --port "$PORT" \
    --context-length 1048576 --mem-fraction-static "$MF" --kv-cache-dtype "$KV" \
    --no-ple-offload-embedding --disable-shared-experts-fusion --disable-prefill-cuda-graph --enable-multimodal \
    --cuda-graph-max-bs-decode "$MAXBS" \
    --model-loader-extra-config '{"enable_multithread_load": false}' \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    $EXTRA > "$LOG" 2>&1 < /dev/null &
  echo $! > "$PIDF"
  echo "started pid=$(cat $PIDF) log=$LOG"
  for i in $(seq 1 45); do
    sleep 10
    h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" "http://127.0.0.1:$PORT/health")
    if [ "$h" = "200" ]; then echo "READY $((i*10))s"; break; fi
    if ! kill -0 "$(cat $PIDF)" 2>/dev/null; then echo "DIED $((i*10))s"; break; fi
  done
  echo "health=$h"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat
  grep oom_kill /sys/fs/cgroup/memory.events
  tail -4 "$LOG"
}

do_status() {
  echo "pidfile=$(cat $PIDF 2>/dev/null)"
  echo "srv_pids=$(srv_pids | sort -u | tr '\n' ' ')"
  curl -s -m 3 -o /dev/null -w "health=%{http_code}\n" "http://127.0.0.1:$PORT/health"
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
  awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat
}

case "${1:-status}" in
  stop) do_stop ;;
  start) do_start ;;
  status) do_status ;;
  *) echo "usage: $0 stop|start|status" ;;
esac
