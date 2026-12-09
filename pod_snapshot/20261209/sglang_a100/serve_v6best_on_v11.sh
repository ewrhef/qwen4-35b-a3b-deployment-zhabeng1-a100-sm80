#!/bin/bash
# ============================================================================
# 历史最佳 = "v6 终版"（R6，2026-12-07，原脚本 serve_mtp_1m.sh）
#   A2(MTP 3/4) 246.7-274.0 t/s | C16 1,415.9-1,455.7 t/s | 1M+MTP 263.51s
#   thinking 16/16 | 455/1797/4056/8500 双冷启动 0/0
# 本脚本：在 Pod 当前 V11.1 代码上复刻 v6 启动参数。
#   - 不修改任何已安装文件；放到 /opt/sglang_a100/ 下运行即可
#   - 与 V11.1 生产档的差异：关 Radix、开确定性、mamba=16、CPP/MPT=4096、关 Humming
# 用法： bash /opt/sglang_a100/serve_v6best_on_v11.sh
# 可选： DET=0（关确定性） MAMBA=24（v6 另一档实测 C16=1455.7）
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
# Humming 0.1.20 冒烟必失败（gemm_type 接口不兼容），直接关闭，避免启动期反复报错
export QWEN4_MOE_HUMMING=off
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

cd /opt/sglang_a100
KV=fp8_e5m2 MODEL=/opt/models/qwen4-int8-loop2 TAG=${TAG:-v6best} ALG=NEXTN STEPS=3 TOPK=1 DRAFT=4 \
MRR=16 MAXBS=16 CTX=1048576 MF=0.96 CPP=4096 MPT=4096 MIN_KV=1048576 \
RADIX_CACHE=0 REPLAYSSM=1 \
EXTRA="$DETARG --mamba-ssm-dtype bfloat16 --max-mamba-cache-size ${MAMBA:-16} --max-total-tokens 1048576 --enable-metrics --enable-mfu-metrics" \
bash k2r_v11.sh
RC=$?
echo "---- 并发核查（必须看不到 'capped to 4'）----"
grep -E "capped to|max_running_requests|max_total_num_tokens=" /opt/logs/sglang_${TAG:-v6best}.log | tail -5
exit $RC
