#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export QSA_TOPK_TORCH_MAX_ROWS=8192
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
export QSA_DET_TOPK=1
export MOE_DP4A_M1=0
export QWEN4_W4A8_EXPERTS=1
export QWEN4_W4A8_SO=/opt/qwen4_sm80_ops_v5.so
export QWEN4_USE_V5_DENSE=1
export QWEN4_FAST_INT8_SO=/opt/qwen4_sm80_ops_v4.so
export QWEN4_FAST_INT8_TIER=${TIER:-3}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/sglang_a100
DETARG=""; [ "${DET:-1}" = "1" ] && DETARG="--enable-deterministic-inference"
[ "${MET:-1}" = "1" ] && DETARG="$DETARG --enable-metrics --enable-mfu-metrics"
[ "${ADMIN:-1}" = "1" ] && DETARG="$DETARG --admin-api-key profkey123"
export SGLANG_TORCH_PROFILER_DIR=${PROFDIR:-/data/logs/prof}
MODEL=/opt/models/qwen4-int8-loop2 TAG=${TAG:-w4a8_b1} ALG=${ALG:-none} STEPS=${STEPS:-3} DRAFT=${DRAFT:-4} MRR=${MRR:-16} MF=${MF:-0.95} \
 EXTRA="$DETARG --mamba-ssm-dtype bfloat16 --max-mamba-cache-size ${MAMBA:-24} --disable-radix-cache --chunked-prefill-size ${CPP:-16384}" bash k2r.sh
