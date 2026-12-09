#!/bin/bash
# C 分支：从零建 venv + SGLang 0.5.22 + flashinfer CUDA13 补丁
#   bash 10_install.sh
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
. "$D/deploy.env"
PIP_INDEX="${PIP_INDEX:-https://pypi.tuna.tsinghua.edu.cn/simple}"

echo "[1/4] venv -> $VENV"
python3 -m venv "$VENV"
"$VENV/bin/pip" install -q -U pip setuptools wheel -i "$PIP_INDEX"

echo '[2/4] sglang 0.5.22 (brings torch + CUDA) -- can take ~10 min'
PIP_INDEX_URL="$PIP_INDEX" PIP_DEFAULT_TIMEOUT=120 "$VENV/bin/pip" install sglang==0.5.22

echo '[3/4] flashinfer CUDA13 header patch'
python3 - "$VENV" <<'PY'
import re, sys, os, glob
venv = sys.argv[1]
pats = glob.glob(os.path.join(venv, 'lib/python3*/site-packages/flashinfer/data/include/flashinfer/sampling.cuh'))
if not pats:
    print('  sampling.cuh not found, skip')
    sys.exit(0)
p = pats[0]
s = open(p).read()
if 'struct MaxReduceOp' in s:
    print('  already patched')
    sys.exit(0)
s = re.sub(r'using MaxReduceOp = [^;]+;',
    'struct MaxReduceOp { template <typename T> __host__ __device__ constexpr T operator()(const T& a, const T& b) const { return a > b ? a : b; } };', s)
s = re.sub(r'using MinReduceOp = [^;]+;',
    'struct MinReduceOp { template <typename T> __host__ __device__ constexpr T operator()(const T& a, const T& b) const { return a < b ? a : b; } };', s)
open(p, 'w').write(s)
print('  patched', p)
PY

echo '[4/4] verify'
"$VENV/bin/python" -c 'import torch;print("  torch",torch.__version__,"cuda",torch.version.cuda,"avail",torch.cuda.is_available(),"n",torch.cuda.device_count())'
"$VENV/bin/python" -c 'import sglang;print("  sglang",sglang.__version__)'
