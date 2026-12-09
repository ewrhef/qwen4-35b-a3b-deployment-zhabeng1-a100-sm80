#!/bin/bash
# 安装 SGLang 0.5.22（含这次踩过的全部坑）
set -euo pipefail
source "$(dirname "$0")/deploy.env"

# 坑 1：Pod 内 /etc/pip.conf 常指向阿里云镜像，DNS 可能不可用 -> 显式指定可用源
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"   # 备选 https://repo.huaweicloud.com/repository/pypi/simple
VENV=/opt/venv-sglang

echo "[1/4] venv"
python3 -m venv "$VENV"

echo "[2/4] pip 基础包"
PIP_INDEX_URL="$PIP_INDEX" "$VENV/bin/pip" install -q -U pip setuptools wheel

echo "[3/4] sglang 0.5.22（会带 torch 2.14.1 + CUDA13）"
PIP_INDEX_URL="$PIP_INDEX" PIP_DEFAULT_TIMEOUT=120 "$VENV/bin/pip" install sglang==0.5.22

echo "[4/4] flashinfer 头文件 CUDA 13 兼容补丁"
# 坑 2：CUDA 13 里 cuda::maximum / cuda::std::maximum / cub::Max 全没了，
#        flashinfer 的 sampling.cuh 编译会直接失败（表现为 draft graph 捕获"卡住"，
#        实际是 nvcc JIT 报错）。
python3 - <<'PY'
import re
p='/opt/venv-sglang/lib/python3.12/site-packages/flashinfer/data/include/flashinfer/sampling.cuh'
try:
    s=open(p).read()
except FileNotFoundError:
    print('sampling.cuh not found, skip'); raise SystemExit
if 'struct MaxReduceOp' in s:
    print('already patched'); raise SystemExit
s=re.sub(r'using MaxReduceOp = [^;]+;',
 'struct MaxReduceOp { template <typename T> __host__ __device__ constexpr T operator()(const T& a, const T& b) const { return a > b ? a : b; } };', s)
s=re.sub(r'using MinReduceOp = [^;]+;',
 'struct MinReduceOp { template <typename T> __host__ __device__ constexpr T operator()(const T& a, const T& b) const { return a < b ? a : b; } };', s)
open(p,'w').write(s)
print('patched sampling.cuh')
PY

cd /opt && "$VENV/bin/python" -c "import torch;print('torch',torch.__version__,torch.version.cuda,torch.cuda.is_available())"
