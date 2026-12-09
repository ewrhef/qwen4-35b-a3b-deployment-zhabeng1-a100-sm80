#!/bin/bash
set -u
ALG=${ALG:-none}; STEPS=${STEPS:-3}; DRAFT=${DRAFT:-4}; TOPK=${TOPK:-1}
MF=${MF:-0.96}; MAXBS=${MAXBS:-16}; KV=${KV:-fp8_e5m2}; TAG=${TAG:-v10}
CTX=${CTX:-1048576}; CPP=${CPP:-8192}; MPT=${MPT:-8192}; MRR=${MRR:-}
CGBS=${CGBS:-}; MIN_KV=${MIN_KV:-1048576}; REQUIRE_TEMPLATE=${REQUIRE_TEMPLATE:-1}
EXTRA=${EXTRA:-}
LOG=/opt/logs/sglang_${TAG}.log
mkdir -p /opt/logs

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
import flash_attn, inspect
f = getattr(flash_attn, "__file__", "") or ""
assert "shim" not in f, f"FAKE_SHIM_DETECTED: {f}"
assert hasattr(flash_attn, "flash_attn_varlen_func"), "MISSING flash_attn_varlen_func"
print(f"[PRECHECK] real flash_attn {getattr(flash_attn, '__version__', '?')} at {f}")
PY

SPEC=""
if [ "$ALG" != "none" ]; then
  SPEC="--speculative-algorithm $ALG --speculative-num-steps $STEPS --speculative-eagle-topk $TOPK --speculative-num-draft-tokens $DRAFT --enable-linear-replayssm-spec --linear-replayssm-cache-len 16 --speculative-attention-mode decode"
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
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
    $SPEC $EXTRA > "$LOG" 2>&1 < /dev/null &
echo "launched tag=$TAG alg=$ALG kv=$KV min_kv=$MIN_KV"

h=000
for i in $(seq 1 36); do
  sleep 5
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health)
  [ "$h" = "200" ] && { echo "READY $((i*5))s"; break; }
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || { echo "DIED $((i*5))s"; tail -30 "$LOG"; exit 1; }
done
echo "health=$h"
if [ "$h" != "200" ]; then
  echo "[ABORT] Server failed health check" >&2
  tail -30 "$LOG" >&2
  exit 1
fi

nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader
awk '/^anon /{print "anon_bytes="$2}' /sys/fs/cgroup/memory.stat 2>/dev/null || true
grep oom_kill /sys/fs/cgroup/memory.events 2>/dev/null || true

# =========================================================================
# 5-SECOND FAIL-FAST HARD BOOT CONTRACT (NEVER BENCH A BROKEN SERVER!)
# =========================================================================
FAIL=0
grep -q "\[LoopUS\] installed: K=2" "$LOG" || { echo "[CONTRACT_FAIL] Missing [LoopUS] installed: K=2 (apply_loopus_port missing?)" >&2; FAIL=1; }
grep -q "\[fast_int8\] tier=3 quantized" "$LOG" || { echo "[CONTRACT_FAIL] Missing [fast_int8] tier=3 quantized" >&2; FAIL=1; }
if [ "$REQUIRE_TEMPLATE" = "1" ]; then
  grep -q "Using default HuggingFace chat template" "$LOG" || { echo "[CONTRACT_FAIL] Missing HuggingFace chat template (link chat_template.jinja!)" >&2; FAIL=1; }
fi

/opt/sglang-venv/bin/python - "$LOG" "$MIN_KV" <<'PY' || FAIL=1
import re, sys
log_txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
min_kv = int(sys.argv[2])
m_w = re.search(r"Qwen4ExpForConditionalGeneration, quant=w8a8_int8, avail mem=[0-9.]+ GB, mem usage=([0-9.]+) GB", log_txt)
if not m_w:
    print("[CONTRACT_FAIL] Could not parse main model mem usage", file=sys.stderr)
    sys.exit(1)
mem_gb = float(m_w.group(1))
print(f"[CONTRACT] main_model_mem={mem_gb:.2f} GB (limit < 59.0 GB)")
if mem_gb >= 59.0:
    print(f"[CONTRACT_FAIL] Main model bloated ({mem_gb:.2f} GB >= 59 GB) - LoopUS or fast_int8 inactive!", file=sys.stderr)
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
echo "[CONTRACT_ALL_PASS] Ready for benchmarks & quality gates!"
