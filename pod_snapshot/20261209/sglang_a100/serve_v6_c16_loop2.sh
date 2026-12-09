#!/bin/bash
# V6 档 + loop2（强制 K=2）：CTX=800000 | DET 关 | radix 开 | MRR=16 | MAMBA=80(16req x 5 slots)
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=16384
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
export QWEN4_FAST_INT8_TIER=${TIER:-3}
export SGLANG_VLM_CACHE_SIZE_MB=64
export SGLANG_MM_FEATURE_CACHE_MB=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# ---- 强制 loop2：顶层也写一遍，避免任何路径漏注入 ----
export SGLANG_QWEN4_LOOP_K=2
export SGLANG_QWEN4_LOOPUS_CKPT=${SGLANG_QWEN4_LOOPUS_CKPT:-/opt/sglang-loopus/adapter/loopus_adapter.pt}
[ -f "$SGLANG_QWEN4_LOOPUS_CKPT" ] || { echo "[FATAL] loopus adapter missing: $SGLANG_QWEN4_LOOPUS_CKPT"; exit 4; }
cd /opt/sglang_a100
TAG=v6c16_r800k_m80
MODEL=/opt/models/qwen4-int8-loop2 TAG=$TAG ALG=NEXTN STEPS=3 TOPK=1 DRAFT=4 MRR=16 \
MF=0.96 CPP=4096 MPT=4096 CTX=800000 \
EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size ${MAMBA:-80} --max-total-tokens 800000 --enable-linear-replayssm-spec --linear-replayssm-cache-len 16 --speculative-attention-mode decode --enable-metrics --enable-mfu-metrics" bash k2r.sh
RC=$?
LOG=/data/logs/sglang_$TAG.log
# ---- 硬校验：loop2 必须真装进引擎，且并发没被 mamba 槽压下去 ----
grep -q "installed: K=2" "$LOG" || { echo "[FATAL] loop2 NOT installed (installed: K=2 missing)"; exit 3; }
grep -q "expanded 40 physical layers -> 56 virtual layers" "$LOG" || { echo "[FATAL] virtual-layer expansion missing"; exit 3; }
if grep -q "capped to" "$LOG"; then
  echo "[FATAL] concurrency capped: $(grep 'capped to' "$LOG" | tail -1)"; exit 3
fi
echo "[OK] loop2 installed, no concurrency cap"
grep -E "max_running_requests=|max_total_num_tokens" "$LOG" | tail -2
exit $RC
