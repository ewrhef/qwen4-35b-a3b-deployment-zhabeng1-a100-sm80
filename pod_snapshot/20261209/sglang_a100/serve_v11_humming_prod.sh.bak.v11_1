#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
SO_DEF=/opt/qwen4_sm80_ops_v11.so
[ -f "$SO_DEF" ] || SO_DEF=/opt/qwen4_sm80_ops_v10.so
SO=${SO:-$SO_DEF}
# Tunable via env (run ab_c16_and_a1_v11.py to settle 8 vs 64 on Pod; Boot1b historically saw M<=64 C16 605->935)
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
export QWEN4_MOE_HUMMING=${QWEN4_MOE_HUMMING:-${HUMMING:-auto}}
export QWEN4_HUMMING_BATCH_INVARIANT=${QWEN4_HUMMING_BATCH_INVARIANT:-0}
export QWEN4_MOE_ROUTING_TABLE=${QWEN4_MOE_ROUTING_TABLE:-/data/control/v11_moe_routing.json}
export QWEN4_MOE_HUMMING_MIN_M=${QWEN4_MOE_HUMMING_MIN_M:-${HUMMING_MIN_M:-9}}

cd /opt/sglang_a100
KV=fp8_e5m2 MODEL=${MODEL:-/opt/models/qwen4-int8-loop2} TAG=${TAG:-v11_humming_prod} ALG=${ALG:-NEXTN} STEPS=${STEPS:-3} TOPK=1 DRAFT=${DRAFT:-4} MRR=${MRR:-16} MAXBS=${MAXBS:-16} CTX=${CTX:-1048576} MF=${MF:-0.96} CPP=${CPP:-4096} MPT=${MPT:-8192} MIN_KV=${MIN_KV:-1048576} RADIX_CACHE=${RADIX_CACHE:-1} EXTRA="--mamba-ssm-dtype bfloat16 --max-mamba-cache-size ${MAMBA:-24} --max-total-tokens ${CTX:-1048576} --enable-metrics --enable-mfu-metrics" bash k2r_v11.sh
