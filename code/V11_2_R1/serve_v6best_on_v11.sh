#!/bin/bash
# ============================================================================
# v6 终版参数（历史最佳：A2 246.7-274.0 / C16 1,415.9-1,455.7 / 16/16 / 0/0）
# 在 Pod 当前 V11.1 代码上运行；不修改任何已安装文件。
# 相比 DEPLOY_V6BEST 版：ALG/STEPS/DRAFT/CPP/MPT 可用环境变量覆盖（供 R1 自动 A/B）。
# 默认值与 v6 完全一致。
#   ALG=NEXTN|none  STEPS=3 DRAFT=4  CPP=4096 MPT=4096  MAMBA=16  DET=1
#   另可透传：ALLOW_WIDE_DRAFT / MTP_INDEX_SHARE / EAGLE_POST_VERIFY_GRAPH / TAG
# ============================================================================
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
SO_DEF=/opt/qwen4_sm80_ops_v11.so
[ -f "$SO_DEF" ] || SO_DEF=/opt/qwen4_sm80_ops_v10.so
SO=${SO:-$SO_DEF}
export MOE_DP4A_M1=1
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
export QWEN4_HC_INT8=0
export QWEN4_HC_MODE=bf16
export QWEN4_HC_SMALLM=1
export QWEN4_HC_SMALLM_MAX_ROWS=64
export QWEN4_HC_COMBINE_FAST=1
export QWEN4_HC_COMBINE_NORM_FUSE=1
export QWEN4_HC_GATE_FUSE=0
export QWEN4_DRAFT_MOE_INT8=${QWEN4_DRAFT_MOE_INT8:-1}
export QWEN4_DRAFT_MOE_INT8_STRICT=1
export QWEN4_QSA_PAGED_PREFILL=1
export QWEN4_FAST_INT8_TIER=3
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
# Humming：默认关闭（V11.1 适配在 0.1.20 下冒烟必失败）；R1 的 humming 实验会显式打开
export QWEN4_MOE_HUMMING=${QWEN4_MOE_HUMMING:-off}
export QWEN4_MOE_ROUTING_TABLE=${QWEN4_MOE_ROUTING_TABLE:-/data/control/v11_moe_routing.json}
export QWEN4_HUMMING_BATCH_INVARIANT=${QWEN4_HUMMING_BATCH_INVARIANT:-0}
[ -n "${QWEN4_HUMMING_CC:-}" ] && export QWEN4_HUMMING_CC
[ -n "${QWEN4_HUMMING_TIER:-}" ] && export QWEN4_HUMMING_TIER
export HUMMING_CACHE_DIR=${HUMMING_CACHE_DIR:-/data/humming_cache}
export MAX_JOBS=${MAX_JOBS:-2}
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
export REASONING_PARSER=qwen3
export TOOL_CALL_PARSER=qwen3_coder
export SGLANG_VLM_CACHE_SIZE_MB=64
export SGLANG_MM_FEATURE_CACHE_MB=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DETARG="--enable-deterministic-inference"
[ "${DET:-1}" = "0" ] && DETARG=""
_TAG=${TAG:-v6best}

cd /opt/sglang_a100
KV=fp8_e5m2 MODEL=/opt/models/qwen4-int8-loop2 TAG=$_TAG ALG=${ALG:-NEXTN} STEPS=${STEPS:-3} TOPK=1 DRAFT=${DRAFT:-4} \
MRR=16 MAXBS=16 CTX=1048576 MF=0.96 CPP=${CPP:-4096} MPT=${MPT:-4096} MIN_KV=1048576 \
RADIX_CACHE=0 REPLAYSSM=1 \
EXTRA="$DETARG --mamba-ssm-dtype bfloat16 --max-mamba-cache-size ${MAMBA:-16} --max-total-tokens 1048576 --enable-metrics --enable-mfu-metrics" \
bash k2r_v11.sh
RC=$?
echo "---- 并发核查（必须看不到 'capped to 4'）----"
grep -E "capped to|max_total_num_tokens=" /opt/logs/sglang_${_TAG}.log | tail -5
exit $RC
