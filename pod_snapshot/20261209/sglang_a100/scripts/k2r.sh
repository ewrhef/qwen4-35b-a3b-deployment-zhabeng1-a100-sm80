#!/bin/bash
set -u
ALG=${ALG:-none}; STEPS=${STEPS:-3}; DRAFT=${DRAFT:-4}; TOPK=${TOPK:-1}
MF=${MF:-0.95}; MAXBS=${MAXBS:-16}; KV=${KV:-fp8_e5m2}; TAG=${TAG:-run}
CTX=${CTX:-1048576}; CPP=${CPP:-8192}; MPT=${MPT:-16384}; MRR=${MRR:-}
EXTRA=${EXTRA:-}
LOG=/data/logs/sglang_${TAG}.log
for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM "$p" 2>/dev/null; done
sleep 3
for p in $(pgrep -f 'sglang::scheduler|sglang::detokenizer|sglang::subprocess'); do kill -9 "$p" 2>/dev/null; done
for i in $(seq 1 20); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' '); [ "$u" -lt 2000 ] && break; sleep 2; done
SPEC=""
if [ "$ALG" != "none" ]; then
  SPEC="--speculative-algorithm $ALG --speculative-num-steps $STEPS --speculative-eagle-topk $TOPK --speculative-num-draft-tokens $DRAFT"
fi
MRRARG=""; [ -n "$MRR" ] && MRRARG="--max-running-requests $MRR"
cd /opt
setsid env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  SGLANG_QWEN4_LOOPUS_CKPT=/opt/sglang-loopus/adapter/loopus_adapter.pt \
  CUDA_HOME=/usr/local/cuda-12.8 \
  SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_OPT_USE_TILELANG_INDEXER=0 \
  SGLANG_QWEN4_LOOP_K=2 PATH=/opt/sglang-venv/bin:$PATH \
  /opt/sglang-venv/bin/python -m sglang.launch_server \
    --model-path ${MODEL:-/opt/models/qwen4-int8-loop2} --trust-remote-code \
    --host 127.0.0.1 --port 30000 \
    --context-length "$CTX" --mem-fraction-static "$MF" --kv-cache-dtype "$KV" \
    --no-ple-offload-embedding --disable-shared-experts-fusion \
    --disable-prefill-cuda-graph --enable-multimodal \
    --cuda-graph-max-bs-decode "$MAXBS" \
    --chunked-prefill-size "$CPP" --max-prefill-tokens "$MPT" $MRRARG \
    --model-loader-extra-config '{"enable_multithread_load": false}' \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    $SPEC $EXTRA > "$LOG" 2>&1 < /dev/null &
echo "launched tag=$TAG alg=$ALG"
h=000
for i in $(seq 1 24); do
  sleep 5
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health)
  [ "$h" = "200" ] && { echo "READY $((i*5))s"; break; }
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || { echo "DIED $((i*5))s"; break; }
done
echo "health=$h"
nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat; grep oom_kill /sys/fs/cgroup/memory.events
grep -E "max_total_num_tokens|#tokens|Error|Traceback|AssertionError" "$LOG" | tail -8
