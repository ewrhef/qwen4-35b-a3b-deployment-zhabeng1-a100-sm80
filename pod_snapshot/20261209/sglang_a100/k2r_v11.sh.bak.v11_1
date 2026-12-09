#!/bin/bash
set -u
ALG=${ALG:-none}; STEPS=${STEPS:-3}; DRAFT=${DRAFT:-4}; TOPK=${TOPK:-1}
MF=${MF:-0.96}; MAXBS=${MAXBS:-16}; KV=${KV:-fp8_e5m2}; TAG=${TAG:-v11_1}
CTX=${CTX:-1048576}; CPP=${CPP:-8192}; MPT=${MPT:-8192}; MRR=${MRR:-}
CGBS=${CGBS:-}; MIN_KV=${MIN_KV:-1048576}; REQUIRE_TEMPLATE=${REQUIRE_TEMPLATE:-1}
RADIX_CACHE=${RADIX_CACHE:-1}; REPLAYSSM=${REPLAYSSM:-1}
LIN_PREFILL_BACKEND=${LIN_PREFILL_BACKEND:-}
LIN_DECODE_BACKEND=${LIN_DECODE_BACKEND:-}
LIN_VERIFY_BACKEND=${LIN_VERIFY_BACKEND:-}
MAMBA_RADIX_STRATEGY=${MAMBA_RADIX_STRATEGY:-}
PROFILE_CUDA_GRAPH=${PROFILE_CUDA_GRAPH:-0}
EAGLE_POST_VERIFY_GRAPH=${EAGLE_POST_VERIFY_GRAPH:-0}
MTP_INDEX_SHARE=${MTP_INDEX_SHARE:-0}
ALLOW_WIDE_DRAFT=${ALLOW_WIDE_DRAFT:-0}
REASONING_PARSER=${REASONING_PARSER:-qwen3}
TOOL_CALL_PARSER=${TOOL_CALL_PARSER:-qwen3_coder}
EXTRA=${EXTRA:-}
LOG=/opt/logs/sglang_${TAG}.log
mkdir -p /opt/logs /data/humming_cache /data/control

export HUMMING_CACHE_DIR=${HUMMING_CACHE_DIR:-/data/humming_cache}
export MAX_JOBS=${MAX_JOBS:-2}
export HUMMING_MAX_COMPILE_WORKERS=${HUMMING_MAX_COMPILE_WORKERS:-2}

# Admin API key hygiene: read /data/.sglang_admin_key or generate random 32-hex key (never hardcoded)
if [ -z "${SGLANG_ADMIN_API_KEY:-}" ]; then
  if [ -s /data/.sglang_admin_key ]; then
    SGLANG_ADMIN_API_KEY=$(tr -d '\r\n' < /data/.sglang_admin_key)
  else
    SGLANG_ADMIN_API_KEY=$(head -c 16 /dev/urandom | od -An -tx1 | tr -d ' \n')
    printf '%s\n' "$SGLANG_ADMIN_API_KEY" > /data/.sglang_admin_key 2>/dev/null || true
    chmod 600 /data/.sglang_admin_key 2>/dev/null || true
  fi
fi
export SGLANG_ADMIN_API_KEY

# 0) Clean kill & assert 0 zombie GPU memory before boot
for p in $(pgrep -f 'python -m sglang[.]launch_server' 2>/dev/null || true); do kill -TERM "$p" 2>/dev/null || true; done
sleep 3
for p in $(pgrep -f 'sglang::|python -m sglang[.]launch_server' 2>/dev/null || true); do kill -9 "$p" 2>/dev/null || true; done
for i in $(seq 1 20); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
  [ "${u:-99999}" -lt 500 ] && break
  sleep 2
done
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
if [ "${u:-99999}" -ge 1000 ]; then
  echo "[ABORT] GPU zombie memory still ${u} MiB before launch!" >&2
  nvidia-smi >&2
  exit 1
fi
nvidia-smi -i 0 -lgc 1410,1410 2>/dev/null || true

# Verify real flash_attn before starting server
/opt/sglang-venv/bin/python - <<'PY' || exit 1
import flash_attn
f = getattr(flash_attn, "__file__", "") or ""
assert "shim" not in f, f"FAKE_SHIM_DETECTED: {f}"
assert hasattr(flash_attn, "flash_attn_varlen_func"), "MISSING flash_attn_varlen_func"
print(f"[PRECHECK] real flash_attn {getattr(flash_attn, '__version__', '?')} at {f}")
PY

SPEC=""
if [ "$ALG" != "none" ]; then
  REPLAY_ARG=""
  if [ "$REPLAYSSM" = "1" ]; then
    REPLAY_ARG="--enable-linear-replayssm-spec --linear-replayssm-cache-len 16"
  fi
  SPEC="--speculative-algorithm $ALG --speculative-num-steps $STEPS --speculative-eagle-topk $TOPK --speculative-num-draft-tokens $DRAFT $REPLAY_ARG --speculative-attention-mode decode"
fi
RADIX_ARG=""
if [ "$RADIX_CACHE" = "0" ]; then
  RADIX_ARG="--disable-radix-cache"
fi

# Safety guard: under bf16 GDN state + MTP, FlashInfer verify kernel can assert unless triton verify backend is set
if [ "$ALG" != "none" ] && { [ "$LIN_DECODE_BACKEND" = "flashinfer" ] || [ "$LIN_PREFILL_BACKEND" = "flashinfer" ]; } && [ -z "$LIN_VERIFY_BACKEND" ]; then
  LIN_VERIFY_BACKEND=triton
  echo "[WARN] Auto-setting --linear-attn-verify-backend triton to prevent bf16 Mamba state verify assertion under FlashInfer"
fi

FRONTIER_ARGS=""
[ -n "$LIN_PREFILL_BACKEND" ] && FRONTIER_ARGS="$FRONTIER_ARGS --linear-attn-prefill-backend $LIN_PREFILL_BACKEND"
[ -n "$LIN_DECODE_BACKEND" ] && FRONTIER_ARGS="$FRONTIER_ARGS --linear-attn-decode-backend $LIN_DECODE_BACKEND"
[ -n "$LIN_VERIFY_BACKEND" ] && FRONTIER_ARGS="$FRONTIER_ARGS --linear-attn-verify-backend $LIN_VERIFY_BACKEND"
[ -n "$MAMBA_RADIX_STRATEGY" ] && FRONTIER_ARGS="$FRONTIER_ARGS --mamba-radix-cache-strategy $MAMBA_RADIX_STRATEGY"
[ "$PROFILE_CUDA_GRAPH" = "1" ] && FRONTIER_ARGS="$FRONTIER_ARGS --enable-profile-cuda-graph"

OVERRIDE_ARGS=""
if [ "$ALG" != "none" ] && [ "$MTP_INDEX_SHARE" = "1" ]; then
  OVERRIDE_ARGS='--json-model-override-args {"index_share_for_mtp_iteration":true}'
fi

if [ "$EAGLE_POST_VERIFY_GRAPH" = "1" ]; then
  export SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH=1
fi
if [ "$ALLOW_WIDE_DRAFT" = "1" ]; then
  export QWEN4_QSA_ALLOW_WIDE_DRAFT=1
fi

MRRARG=""; [ -n "$MRR" ] && MRRARG="--max-running-requests $MRR"
CGBSARG=""; [ -n "$CGBS" ] && CGBSARG="--cuda-graph-bs-decode $CGBS"

cd /opt
setsid env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  SGLANG_QWEN4_LOOPUS_CKPT=/opt/sglang-loopus/adapter/loopus_adapter.pt \
  CUDA_HOME=/usr/local/cuda-12.8 \
  SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_OPT_USE_TILELANG_INDEXER=0 \
  SGLANG_QWEN4_LOOP_K=2 PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH \
  /opt/sglang-venv/bin/python -m sglang.launch_server \
    --model-path "${MODEL:-/opt/models/qwen4-int8-loop2}" --trust-remote-code \
    --host 127.0.0.1 --port 30000 \
    --context-length "$CTX" --mem-fraction-static "$MF" --kv-cache-dtype "$KV" \
    --no-ple-offload-embedding --disable-shared-experts-fusion \
    --disable-prefill-cuda-graph --enable-multimodal \
    --cuda-graph-max-bs-decode "$MAXBS" $CGBSARG \
    --chunked-prefill-size "$CPP" --max-prefill-tokens "$MPT" $MRRARG \
    --model-loader-extra-config '{"enable_multithread_load": false}' \
    --reasoning-parser "$REASONING_PARSER" --tool-call-parser "$TOOL_CALL_PARSER" \
    $RADIX_ARG $FRONTIER_ARGS $OVERRIDE_ARGS $SPEC $EXTRA > "$LOG" 2>&1 < /dev/null &
echo "[v11.1] launched tag=$TAG alg=$ALG steps=$STEPS draft=$DRAFT kv=$KV min_kv=$MIN_KV radix=$RADIX_CACHE replayssm=$REPLAYSSM humming=${QWEN4_MOE_HUMMING:-auto} post_verify_graph=$EAGLE_POST_VERIFY_GRAPH mtp_idx_share=$MTP_INDEX_SHARE wide_draft=$ALLOW_WIDE_DRAFT prof_cg=$PROFILE_CUDA_GRAPH parsers=$REASONING_PARSER/$TOOL_CALL_PARSER"

h=000
for i in $(seq 1 48); do
  sleep 5
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health)
  [ "$h" = "200" ] && { echo "READY $((i*5))s"; break; }
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || { echo "DIED $((i*5))s"; tail -35 "$LOG"; exit 1; }
done
echo "health=$h"
if [ "$h" != "200" ]; then
  echo "[ABORT] Server failed health check" >&2
  tail -35 "$LOG" >&2
  exit 1
fi

nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader
awk '/^anon /{print "anon_bytes="$2}' /sys/fs/cgroup/memory.stat 2>/dev/null || true
grep oom_kill /sys/fs/cgroup/memory.events 2>/dev/null || true
grep -F "[humming-v11]" "$LOG" | tail -n 10 || true

# =========================================================================
# V11.1 FAIL-FAST HARD BOOT CONTRACT
# =========================================================================
FAIL=0
grep -q "\[LoopUS\] installed: K=2" "$LOG" || { echo "[CONTRACT_FAIL] Missing [LoopUS] installed: K=2" >&2; FAIL=1; }
grep -q "\[fast_int8\] tier=3 quantized" "$LOG" || { echo "[CONTRACT_FAIL] Missing [fast_int8] tier=3 quantized" >&2; FAIL=1; }
if [ "$REQUIRE_TEMPLATE" = "1" ]; then
  grep -q "Using default HuggingFace chat template" "$LOG" || { echo "[CONTRACT_FAIL] Missing HuggingFace chat template" >&2; FAIL=1; }
fi
if [ "$ALG" != "none" ] && [ "${QWEN4_DRAFT_MOE_INT8:-1}" = "1" ]; then
  grep -q "\[fast_int8\] Draft contract verified" "$LOG" || { echo "[CONTRACT_FAIL] Draft MoE INT8 requested but contract line missing!" >&2; FAIL=1; }
fi
OOMK=$(awk '/^oom_kill /{print $2}' /sys/fs/cgroup/memory.events 2>/dev/null || echo 0)
if [ "${OOMK:-0}" != "0" ]; then
  echo "[CONTRACT_FAIL] cgroup oom_kill=$OOMK != 0" >&2
  FAIL=1
fi

/opt/sglang-venv/bin/python - "$LOG" "$MIN_KV" <<'PY' || FAIL=1
import re, sys
log_txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
min_kv = int(sys.argv[2])
m_w = re.search(r"Qwen4ExpForConditionalGeneration, quant=[^,]+, avail mem=[0-9.]+ GB, mem usage=([0-9.]+) GB", log_txt)
if not m_w:
    print("[CONTRACT_FAIL] Could not parse main model mem usage", file=sys.stderr)
    sys.exit(1)
mem_gb = float(m_w.group(1))
print(f"[CONTRACT] main_model_mem={mem_gb:.2f} GB (limit < 59.0 GB)")
if mem_gb >= 59.0:
    print(f"[CONTRACT_FAIL] Main model bloated ({mem_gb:.2f} GB >= 59 GB)", file=sys.stderr)
    sys.exit(1)
m_kv = re.findall(r"max_total_num_tokens=(\d+)", log_txt)
if not m_kv:
    print("[CONTRACT_FAIL] Could not parse max_total_num_tokens", file=sys.stderr)
    sys.exit(1)
kv_tok = int(m_kv[-1])
print(f"[CONTRACT] max_total_num_tokens={kv_tok} (min required {min_kv})")
if kv_tok < min_kv:
    print(f"[CONTRACT_FAIL] KV tokens {kv_tok} < {min_kv}", file=sys.stderr)
    sys.exit(1)
PY

if [ "$FAIL" != "0" ]; then
  echo "[ABORT] Hard boot contract failed! Inspect $LOG" >&2
  exit 1
fi
echo "[CONTRACT_ALL_PASS] V11.1 Ready!"
