#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export LD_LIBRARY_PATH=/opt/conda/lib:${LD_LIBRARY_PATH:-}
export MOE_DP4A_M1=1
export MOE_DP4A_SO=/opt/qwen4_sm80_ops_v6.so
export QSA_DET_TOPK=1
export QSA_DET_TOPK_SO=/opt/qwen4_sm80_ops_v6.so
export QSA_TOPK_TORCH_MAX_ROWS=16384
export QSA_DECODE_TOPK_TORCH=1
export QWEN4_FAST_INT8_SO=/opt/qwen4_sm80_ops_v6.so
export QWEN4_HC_SO=${QWEN4_HC_SO:-/opt/qwen4_sm80_ops_v4.so}
export QWEN4_HC_INT8_SO=/opt/qwen4_sm80_ops_v6.so
export QWEN4_OPS_SO=/opt/qwen4_sm80_ops_v6.so
export QWEN4_HC_INT8=0
export QWEN4_QSA_PAGED_PREFILL=1
export QWEN4_FAST_INT8_TIER=${TIER:-3}
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
export SGLANG_ADMIN_API_KEY=profkey123
export SGLANG_VLM_CACHE_SIZE_MB=64
export SGLANG_MM_FEATURE_CACHE_MB=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/sglang_a100
KV=fp8_e5m2 MODEL=/opt/models/qwen4-int8-loop2 TAG=v6_dflash4 ALG=DFLASH STEPS=1 TOPK=1 DRAFT=4 MRR=16 \
MF=0.96 CPP=${CPP:-16384} MPT=${MPT:-16384} \
EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 24 --max-total-tokens 1048576 --enable-linear-replayssm-spec --linear-replayssm-cache-len 16 --disable-radix-cache --speculative-attention-mode decode --enable-metrics --enable-mfu-metrics --speculative-draft-model-path /opt/models/qwen4-dflash2 --speculative-dflash-block-size 4 --speculative-use-block-verification --speculative-draft-kv-cache-dtype bf16" bash k2r.sh
