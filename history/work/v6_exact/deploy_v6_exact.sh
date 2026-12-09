#!/bin/bash
set -euo pipefail

DATA=/data/v6_deploy
STAMP=$(date +%Y%m%d_%H%M%S)
BACK=$DATA/backup_$STAMP
ROOT=/opt/sglang-venv/lib/python3.11/site-packages
PATHS=(
  sglang/srt/layers/attention/qwen_sparse_attn_backend.py
  sglang/srt/models/qwen4_fast_int8.py
  sglang/kernels/ops/gemm/hc_mix.py
  sglang/srt/layers/hyperconnection.py
  sglang/srt/arg_groups/kv_cache_hook.py
  sglang/srt/layers/quantization/w8a8_int8.py
  flash_attn/__init__.py
)

echo "[1/8] backup -> $BACK"
mkdir -p "$BACK/root" "$BACK/opt" "$BACK/logs"
for rel in "${PATHS[@]}"; do
  if [ -e "$ROOT/$rel" ]; then
    mkdir -p "$BACK/root/$(dirname "$rel")"
    cp -a "$ROOT/$rel" "$BACK/root/$rel"
  fi
done
cp -a /opt/sglang_a100/k2r.sh "$BACK/opt/k2r.sh" 2>/dev/null || true
cp -a /opt/sglang_a100/serve_mtp_1m.sh "$BACK/opt/serve_mtp_1m.sh" 2>/dev/null || true
cp -a /opt/qwen4_sm80_ops_v6.so "$BACK/opt/qwen4_sm80_ops_v6.so.link" 2>/dev/null || true
cp -a /opt/qwen4_sm80_ops_v4.so "$BACK/opt/qwen4_sm80_ops_v4.so.link" 2>/dev/null || true
cp -a /data/logs/sglang_mtp1m.log "$BACK/logs/sglang_mtp1m.log.prev" 2>/dev/null || true

echo "[2/8] stop current SGLang (keep qapi)"
for p in $(pgrep -f 'python -m sglang[.]launch_server' 2>/dev/null || true); do kill -TERM "$p" 2>/dev/null || true; done
sleep 4
for p in $(pgrep -f 'sglang::scheduler|sglang::detokenizer|sglang::subprocess' 2>/dev/null || true); do kill -9 "$p" 2>/dev/null || true; done
for i in $(seq 1 30); do
  u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [ "${u:-99999}" -lt 1000 ] && break
  sleep 2
done
u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "gpu_used_mib=$u"
[ "${u:-99999}" -lt 1000 ] || { echo "[FAIL] GPU not empty"; exit 1; }

echo "[3/8] extract V6 delta"
tar -xzf "$DATA/DELTA_V6_FINAL_20261207.tar.gz" -C "$DATA"

echo "[3/8] install V6 kernel .so"
rm -f /opt/qwen4_sm80_ops_v6.so
install -m 755 "$DATA/DELTA_V6_FINAL_20261207/kernel/qwen4_sm80_ops_v6.so" /opt/qwen4_sm80_ops_v6.so
install -m 644 "$DATA/DELTA_V6_FINAL_20261207/kernel/qwen4_sm80_ops_v6.cu" /opt/sglang_a100/qwen4_sm80_ops_v6.cu
rm -f /opt/qwen4_sm80_ops_v4.so
install -m 755 "$DATA/qwen4_sm80_ops_v4.so" /opt/qwen4_sm80_ops_v4.so

echo "[4/8] install V6 python patches"
for rel in "${PATHS[@]}"; do
  case "$rel" in
    flash_attn/__init__.py) src="$DATA/DELTA_V6_FINAL_20261207/patches/flash_attn/__init__.py" ;;
    *) src="$DATA/DELTA_V6_FINAL_20261207/patches/$(basename "$rel")" ;;
  esac
  install -m 644 "$src" "$ROOT/$rel"
done

echo "[5/8] install exact V6 k2r + serve_mtp_1m"
install -m 755 "$DATA/k2r.sh" /opt/sglang_a100/k2r.sh
install -m 755 "$DATA/serve_mtp_1m.sh" /opt/sglang_a100/serve_mtp_1m.sh

echo "[6/8] checksums"
sha256sum /opt/qwen4_sm80_ops_v6.so /opt/qwen4_sm80_ops_v4.so /opt/sglang_a100/serve_mtp_1m.sh /opt/sglang_a100/k2r.sh

echo "[7/8] start exact V6 final"
cd /opt/sglang_a100
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export MOE_DP4A_M1=1
export MOE_DP4A_SO=/opt/qwen4_sm80_ops_v6.so
export QSA_DET_TOPK=1
export QSA_DET_TOPK_SO=/opt/qwen4_sm80_ops_v6.so
export QSA_TOPK_TORCH_MAX_ROWS=16384
export QSA_DECODE_TOPK_TORCH=1
export QWEN4_FAST_INT8_SO=/opt/qwen4_sm80_ops_v6.so
export QWEN4_HC_SO=/opt/qwen4_sm80_ops_v4.so
export QWEN4_HC_INT8_SO=/opt/qwen4_sm80_ops_v6.so
export QWEN4_OPS_SO=/opt/qwen4_sm80_ops_v6.so
export QWEN4_HC_INT8=0
export QWEN4_QSA_PAGED_PREFILL=1
export QWEN4_FAST_INT8_TIER=3
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
export SGLANG_ADMIN_API_KEY=${SGLANG_ADMIN_API_KEY:-profkey123}
export SGLANG_VLM_CACHE_SIZE_MB=64
export SGLANG_MM_FEATURE_CACHE_MB=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
setsid nohup bash /opt/sglang_a100/serve_mtp_1m.sh > /data/logs/v6_exact_boot.out 2>&1 < /dev/null &
echo "launcher_pid=$!"
sleep 2

echo "[8/8] wait for health"
h=000
for i in $(seq 1 60); do
  sleep 5
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health || true)
  [ "$h" = "200" ] && { echo "READY $((i*5))s"; break; }
  pgrep -f 'python -m sglang[.]launch_server' >/dev/null || { echo "DIED $((i*5))s"; break; }
done
echo "health=$h"
curl -s -m 5 http://127.0.0.1:30000/get_server_info > /data/logs/v6_exact_server_info.json || true
nvidia-smi --query-gpu=memory.used,power.draw --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat
grep oom_kill /sys/fs/cgroup/memory.events
grep -E "max_total_num_tokens|available_gpu_mem|#tokens|speculative_algorithm|max_mamba_cache_size|chunked_prefill_size|Error|Traceback|AssertionError|CUDA out of memory" /data/logs/sglang_mtp1m.log | tail -20 || true
[ "$h" = "200" ] || { echo "[FAIL] V6 did not become healthy"; exit 1; }
echo "[OK] V6 exact production is up"
