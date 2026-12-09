#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
SO=${SO:-/opt/qwen4_sm80_ops_v11.so}
export MOE_DP4A_M1=${MOE_DP4A_M1:-1}
export MOE_DP4A_MAX_M=${MOE_DP4A_MAX_M:-8}
export MOE_DP4A_SO=$SO
export QSA_DET_TOPK=1
export QSA_DET_TOPK_SO=$SO
export QSA_TOPK_TORCH_MAX_ROWS=16384
export QSA_DECODE_TOPK_TORCH=1
export QWEN4_FAST_INT8_SO=$SO
export QWEN4_V5_SO=$SO
export QWEN4_HC_SO=$SO
export QWEN4_HC_V7_SO=$SO
export QWEN4_HC_INT8_SO=$SO
export QWEN4_OPS_SO=$SO
export QWEN4_HC_INT8=${QWEN4_HC_INT8:-${HC_INT8:-0}}
export QWEN4_HC_MODE=${QWEN4_HC_MODE:-${HC_MODE:-bf16}}
export QWEN4_HC_SMALLM=1
export QWEN4_HC_SMALLM_MAX_ROWS=${QWEN4_HC_SMALLM_MAX_ROWS:-${HC_MAX_ROWS:-64}}
export QWEN4_HC_COMBINE_FAST=1
export QWEN4_HC_COMBINE_NORM_FUSE=${QWEN4_HC_COMBINE_NORM_FUSE:-${HC_NORM_FUSE:-1}}
export QWEN4_HC_GATE_FUSE=${QWEN4_HC_GATE_FUSE:-${HC_GATE_FUSE:-0}}
export QWEN4_DRAFT_MOE_INT8=${QWEN4_DRAFT_MOE_INT8:-${DRAFT_MOE_INT8:-1}}
export QWEN4_MOE_HUMMING=${QWEN4_MOE_HUMMING:-${HUMMING:-w8a8}}
export QWEN4_MOE_HUMMING_MIN_M=${QWEN4_MOE_HUMMING_MIN_M:-${HUMMING_MIN_M:-65}}
export QWEN4_QSA_PAGED_PREFILL=1
export QWEN4_FP4_SCALE_MODE=${QWEN4_FP4_SCALE_MODE:-${FP4_SCALE_MODE:-1}}
export QWEN4_FAST_INT8_TIER=${QWEN4_FAST_INT8_TIER:-${TIER:-3}}
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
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
export SGLANG_TORCH_PROFILER_DIR=${SGLANG_TORCH_PROFILER_DIR:-/tmp/sgl_prof}
export SGLANG_PROFILE_WITH_STACK=${SGLANG_PROFILE_WITH_STACK:-false}
mkdir -p "$SGLANG_TORCH_PROFILER_DIR"
export SGLANG_VLM_CACHE_SIZE_MB=64
export SGLANG_MM_FEATURE_CACHE_MB=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Default: 1M context + MRR=32 high concurrency with sparse CUDA Graphs (zero extra VRAM!)
CTX=${CTX:-1048576}
MRR=${MRR:-32}
MAXBS=${MAXBS:-32}
MAMBA=${MAMBA:-40}
CGBS=${CGBS:-"1 2 3 4 6 8 12 16 24 32"}
KV_DTYPE=${KV_DTYPE:-fp4_e2m1}

cd /opt/sglang_a100
KV="$KV_DTYPE" MODEL=/opt/models/qwen4-int8-loop2 TAG=${TAG:-v10_peak_fp4} \
ALG=${ALG:-NEXTN} STEPS=${STEPS:-3} TOPK=1 DRAFT=${DRAFT:-4} MRR="$MRR" MAXBS="$MAXBS" CGBS="$CGBS" \
CTX="$CTX" MF=${MF:-0.96} CPP=${CPP:-16384} MPT=${MPT:-16384} MIN_KV=${MIN_KV:-1048576} \
EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size ${MAMBA} --max-total-tokens ${CTX} --disable-radix-cache --enable-metrics --enable-mfu-metrics" \
bash k2r_v10.sh
