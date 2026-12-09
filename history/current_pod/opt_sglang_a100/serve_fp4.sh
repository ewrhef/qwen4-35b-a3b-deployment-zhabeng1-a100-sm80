#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:/opt/conda/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=16384
export QSA_DECODE_TOPK_TORCH=1
export SGLANG_NOOP_BATCH_INVARIANT=1
export SGLANG_MOE_CONFIG_FORCE=1
export SGLANG_ADMIN_API_KEY=profkey123
export QWEN4_FAST_INT8_TIER=${TIER:-3}
export SGLANG_VLM_CACHE_SIZE_MB=64
export SGLANG_MM_FEATURE_CACHE_MB=64
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd /opt/sglang_a100
KV=fp4_mx_block16 MODEL=/opt/models/qwen4-int8-loop2 TAG=mtp1m ALG=NEXTN STEPS=3 TOPK=1 DRAFT=4 MRR=16 \
MF=0.96 CPP=16384 MPT=16384 \
EXTRA="--attention-backend triton --enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 24 --max-total-tokens 1048576 --enable-linear-replayssm-spec --linear-replayssm-cache-len 16 --disable-radix-cache --speculative-attention-mode decode --enable-metrics --enable-mfu-metrics" bash k2r.sh
