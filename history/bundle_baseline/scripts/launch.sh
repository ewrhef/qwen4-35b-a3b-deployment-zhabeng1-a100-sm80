#!/bin/bash
# Memory-safe SGLang 1.0.0 launch for Qwen4-35B-A3B-FP8 on A100-80G.
#
# Hard rules baked in (F.18.187 / F.18.199):
#   * single-threaded weight load (--model-loader-extra-config enable_multithread_load:false)
#   * mem_guard kills ONLY this launcher's process group if cgroup anon > ANON_LIMIT_GIB
#   * PLE stays in VRAM (--no-ple-offload-embedding) per user requirement
#   * --disable-shared-experts-fusion: required by the LoopUS merge. With fusion on, the
#     shared expert is folded into routed slot num_experts and the adapter's
#     mlp.shared_expert LoRA would have nowhere to merge (inspect_merge raises).
#
# Env knobs:
#   MODEL   default /opt/models/qwen4-sgl/fp8   (FP8 is required for the LoopUS merge)
#   CTX     1048576
#   MF      0.90     static memory fraction
#   KV      fp8_e4m3 pass KV=bf16 to fall back
#   PORT    30000
#   LOOP_K  3        pass LOOP_K=1 for the no-loop schedule (step-0 only) A/B
#   SPEC    0        1 -> NEXTN speculative decode (3 steps / 4 draft tokens)
#   ANON_LIMIT_GIB 7
#   EXTRA   extra argv
set -u
MODEL=${MODEL:-/opt/models/qwen4-sgl/fp8}
CTX=${CTX:-1048576}
MF=${MF:-0.90}
KV=${KV:-fp8_e4m3}
PORT=${PORT:-30000}
LOOP_K=${LOOP_K:-3}
SPEC=${SPEC:-0}
ANON_LIMIT_GIB=${ANON_LIMIT_GIB:-7}
EXTRA=${EXTRA:-}
CKPT=${CKPT:-/opt/sglang-loopus/adapter/loopus_adapter.pt}
# official FP8 ckpt has no tiktoken.model for its custom tokenizer; tokenizer-compat/ is the
# same vocab in standard HF BPE form
TOKENIZER_PATH=${TOKENIZER_PATH:-}

# runtime JITs (triton/flashinfer) shell out to `ninja`, which lives in the venv bin dir
export PATH=/opt/sglang-venv/bin:$PATH
HERE=$(cd "$(dirname "$0")" && pwd)
LOG=/data/logs/sglang_${PORT}.log
mkdir -p /data/logs

specextra=""
if [ "$SPEC" = "1" ]; then
  specextra="--speculative-algorithm NEXTN --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4"
fi

echo "model=$MODEL ctx=$CTX mf=$MF kv=$KV loop_k=$LOOP_K spec=$SPEC log=$LOG"
echo "anon_before=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat) oom_kill=$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events)"

cd /opt
setsid env \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  SGLANG_QWEN4_LOOPUS_CKPT="$CKPT" \
  CUDA_HOME=/usr/local/cuda-12.8 \
  CUDA_PATH=/usr/local/cuda-12.8 \
  SGLANG_OPT_USE_TILELANG_MHC_PRE=0 \
  SGLANG_OPT_USE_TILELANG_MHC_POST=0 \
  SGLANG_OPT_USE_TILELANG_INDEXER=0 \
  SGLANG_QWEN4_LOOP_K="$LOOP_K" \
  /opt/sglang-venv/bin/python -m sglang.launch_server \
    --model-path "$MODEL" \
    ${TOKENIZER_PATH:+--tokenizer-path "$TOKENIZER_PATH"} \
    --trust-remote-code \
    --host 0.0.0.0 --port "$PORT" \
    --context-length "$CTX" \
    --mem-fraction-static "$MF" \
    --kv-cache-dtype "$KV" \
    --no-ple-offload-embedding \
    --disable-shared-experts-fusion \
    --disable-prefill-cuda-graph \
    --enable-multimodal \
    --model-loader-extra-config '{"enable_multithread_load": false}' \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    $specextra $EXTRA \
  > "$LOG" 2>&1 < /dev/null &
PG=$!
echo "launcher pgid=$PG"
setsid bash "$HERE/mem_guard.sh" "$PG" "$ANON_LIMIT_GIB" >> /data/logs/mem_guard.log 2>&1 &
echo "mem_guard on: anon>${ANON_LIMIT_GIB}GiB -> TERM/KILL pgid $PG (sshd/cloudflared untouched)"
echo "watch: tail -f $LOG ; curl -s 127.0.0.1:${PORT}/health"
