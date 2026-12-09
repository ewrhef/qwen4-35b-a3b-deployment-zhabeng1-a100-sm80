#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
SO_DEF=/opt/qwen4_sm80_ops_v11.so
[ -f "$SO_DEF" ] || SO_DEF=/opt/qwen4_sm80_ops_v10.so
SO=${SO:-$SO_DEF}
export MOE_DP4A_M1=${MOE_DP4A_M1:-1}
export MOE_DP4A_MAX_M=${MOE_DP4A_MAX_M:-8}
export MOE_DP4A_SO=$SO
export QSA_DET_TOPK=${QSA_DET_TOPK:-1}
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
export QWEN4_DRAFT_MOE_INT8_STRICT=${QWEN4_DRAFT_MOE_INT8_STRICT:-1}
export QWEN4_QSA_PAGED_PREFILL=1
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
export PROFILE_CUDA_GRAPH=${PROFILE_CUDA_GRAPH:-0}
export EAGLE_POST_VERIFY_GRAPH=${EAGLE_POST_VERIFY_GRAPH:-0}
export MTP_INDEX_SHARE=${MTP_INDEX_SHARE:-0}
export ALLOW_WIDE_DRAFT=${ALLOW_WIDE_DRAFT:-0}
export REASONING_PARSER=${REASONING_PARSER:-qwen3}
export TOOL_CALL_PARSER=${TOOL_CALL_PARSER:-qwen3_coder}
export LIN_VERIFY_BACKEND=${LIN_VERIFY_BACKEND:-}
export SGLANG_TORCH_PROFILER_DIR=${SGLANG_TORCH_PROFILER_DIR:-/tmp/sgl_prof}
export SGLANG_PROFILE_WITH_STACK=${SGLANG_PROFILE_WITH_STACK:-false}
mkdir -p "$SGLANG_TORCH_PROFILER_DIR"
export SGLANG_VLM_CACHE_SIZE_MB=64
export SGLANG_MM_FEATURE_CACHE_MB=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HUMMING_CACHE_DIR=${HUMMING_CACHE_DIR:-/data/humming_cache}
export MAX_JOBS=${MAX_JOBS:-2}
# NOTE: On A100 (SM80), W4A8 and FP4 KV are VRAM expansion routes (C32 / 2M context),
# not guaranteed BS=1 decode speedups (see v6 report: W4A8 only cuts bytes ~15% on Loop K=2).
EXPANSION_MODE=${EXPANSION_MODE:-humming_w4}
export QWEN4_HUMMING_BATCH_INVARIANT=${QWEN4_HUMMING_BATCH_INVARIANT:-0}
export QWEN4_HUMMING_W4_GROUP_SIZE=${QWEN4_HUMMING_W4_GROUP_SIZE:-128}
export QWEN4_HUMMING_FREE_ORIG=${QWEN4_HUMMING_FREE_ORIG:-1}
export QWEN4_FP4_SCALE_MODE=${QWEN4_FP4_SCALE_MODE:-1}

if [ "$EXPANSION_MODE" = "humming_w4" ]; then
  export QWEN4_MOE_HUMMING=${QWEN4_MOE_HUMMING:-${HUMMING:-w4a8}}
  export QWEN4_MOE_HUMMING_MIN_M=1
  KV_DTYPE=${KV_DTYPE:-fp8_e5m2}
elif [ "$EXPANSION_MODE" = "fp4_kv" ]; then
  export QWEN4_MOE_HUMMING=${QWEN4_MOE_HUMMING:-${HUMMING:-auto}}
  export QWEN4_MOE_HUMMING_MIN_M=${QWEN4_MOE_HUMMING_MIN_M:-9}
  export QWEN4_SM80_FP4_FA2=${QWEN4_SM80_FP4_FA2:-1}
  KV_DTYPE=${KV_DTYPE:-fp4_e2m1}
else
  echo "[ABORT] Unknown EXPANSION_MODE=$EXPANSION_MODE (expected humming_w4 or fp4_kv)" >&2
  exit 1
fi

CTX=${CTX:-1048576}
MRR=${MRR:-32}
MAXBS=${MAXBS:-32}
MAMBA=${MAMBA:-40}
CGBS=${CGBS:-"1 2 3 4 6 8 12 16 24 32"}
RADIX_CACHE=${RADIX_CACHE:-1}

cd /opt/sglang_a100
KV="$KV_DTYPE" MODEL=${MODEL:-/opt/models/qwen4-int8-loop2} TAG=${TAG:-v11_peak_${EXPANSION_MODE}} ALG=${ALG:-NEXTN} STEPS=${STEPS:-3} TOPK=1 DRAFT=${DRAFT:-4} MRR="$MRR" MAXBS="$MAXBS" CGBS="$CGBS" CTX="$CTX" MF=${MF:-0.96} CPP=${CPP:-8192} MPT=${MPT:-16384} MIN_KV=${MIN_KV:-1048576} RADIX_CACHE="$RADIX_CACHE" EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size ${MAMBA} --max-total-tokens ${CTX} --enable-metrics --enable-mfu-metrics" bash k2r_v11.sh
