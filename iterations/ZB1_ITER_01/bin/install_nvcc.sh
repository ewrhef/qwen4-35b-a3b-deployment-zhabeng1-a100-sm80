#!/bin/bash
# T03：装与 torch 同主版本的 nvcc（torch 是 cu130 → 要 13.0），写 /data/zb1/toolchain.env，并用 torch 扩展实编一个 kernel 验证
set -u
O=/data/zb1/results/ITER_01/toolchain; mkdir -p $O; PY=/opt/sglang-venv/bin/python; L=$O/nvcc_install.log
TV=$($PY -c "import torch;print(torch.version.cuda)"); MAJ=${TV%%.*}
echo "torch cuda=$TV" | tee $L
CH=""
for c in /usr/local/cuda-$TV /usr/local/cuda-$MAJ /opt/cuda$MAJ; do [ -x "$c/bin/nvcc" ] && { CH=$c; break; }; done
if [ -z "$CH" ] && [ -x /opt/conda/bin/conda ]; then
  echo "== try conda" | tee -a $L
  /opt/conda/bin/conda create -y -p /opt/cuda$MAJ -c "nvidia/label/cuda-$TV.0" cuda-nvcc cuda-cudart-dev cuda-cccl cuda-nvrtc-dev libcublas-dev >> $L 2>&1 && [ -x /opt/cuda$MAJ/bin/nvcc ] && CH=/opt/cuda$MAJ
fi
if [ -z "$CH" ]; then
  echo "== try pip" | tee -a $L
  $PY -m pip install --target /opt/cuda${MAJ}_pip "nvidia-cuda-nvcc==$TV.*" "nvidia-cuda-runtime==$TV.*" "nvidia-cuda-cccl==$TV.*" >> $L 2>&1
  N=$(find /opt/cuda${MAJ}_pip -name nvcc -type f -perm -u+x | head -1)
  if [ -n "$N" ]; then
    CH=$(dirname $(dirname $N))
    for inc in $(find /opt/cuda${MAJ}_pip -name cuda_runtime.h -printf '%h\n'; find /opt/cuda${MAJ}_pip -type d -name cuda -path '*include*' -printf '%h\n'); do
      cp -rsn $inc/. $CH/include/ 2>/dev/null; done
    mkdir -p $CH/lib64; for so in $(find /opt/cuda${MAJ}_pip -name 'libcudart*.so*'); do ln -sf $so $CH/lib64/; done
  fi
fi
[ -n "$CH" ] || { echo "NVCC_INSTALL_FAILED" | tee -a $L; exit 2; }
# ZB1.1：torch 扩展编译需要 cuBLAS/cuSPARSE/cuRAND/cuSOLVER 头文件（ITER_01 实测缺 cusparse.h）
need_h() { for h in cusparse.h cublas_v2.h curand.h cusolverDn.h; do [ -f "$CH/include/$h" ] || return 0; done; return 1; }
if need_h && [ -x /opt/conda/bin/conda ]; then
  /opt/conda/bin/conda install -y -p "$CH" -c "nvidia/label/cuda-$TV.0" cuda-cusparse-dev libcublas-dev libcurand-dev libcusolver-dev >> $L 2>&1 || \
  /opt/conda/bin/conda install -y -p "$CH" -c nvidia libcusparse-dev libcublas-dev libcurand-dev libcusolver-dev >> $L 2>&1
fi
if need_h; then $PY -m pip install --target /opt/cuda${MAJ}_pip "nvidia-cusparse" "nvidia-cublas" "nvidia-curand" "nvidia-cusolver" >> $L 2>&1; fi
for d in "$CH/targets/x86_64-linux/include" $(find /opt/conda /opt/cuda${MAJ}_pip "$CH" -type d -path '*include*' 2>/dev/null | head -200); do
  for h in "$d"/cusparse*.h "$d"/cublas*.h "$d"/curand*.h "$d"/cusolver*.h; do [ -f "$h" ] && [ ! -e "$CH/include/$(basename $h)" ] && ln -s "$h" "$CH/include/"; done
done
need_h && echo "WARN: 仍缺部分 CUDA 库头文件" | tee -a $L
$PY -m pip install ninja >> $L 2>&1; ln -sf /opt/sglang-venv/bin/ninja /usr/local/bin/ninja 2>/dev/null
command -v jq >/dev/null || { apt-get install -y jq >> $L 2>&1 || $PY -m pip install jq >> $L 2>&1; }
cat > /data/zb1/toolchain.env <<EOF
export CUDA_HOME=$CH
export PATH=$CH/bin:\$PATH
export LD_LIBRARY_PATH=$CH/lib64:\${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST=8.0
EOF
source /data/zb1/toolchain.env
nvcc --version | tee $O/nvcc_check.txt
$PY - <<'EOF' 2>&1 | tee -a /data/zb1/results/ITER_01/toolchain/nvcc_check.txt
import torch, json, os
from torch.utils.cpp_extension import load_inline
src = r"""
__global__ void k(const float* x, float* y, int n){int i=blockIdx.x*blockDim.x+threadIdx.x; if(i<n) y[i]=__dp4a(0x01010101,0x02020202,0)*x[i];}
torch::Tensor f(torch::Tensor x){auto y=torch::empty_like(x); int n=x.numel(); k<<<(n+255)/256,256>>>(x.data_ptr<float>(),y.data_ptr<float>(),n); return y;}
"""
m = load_inline(name="zb1_nvcc_probe", cpp_sources="torch::Tensor f(torch::Tensor x);", cuda_sources=src, functions=["f"],
                extra_cuda_cflags=["-O3", "-arch=sm_80"], build_directory="/tmp", verbose=False)
x = torch.ones(1000, device="cuda")
ok = bool(torch.allclose(m.f(x), x * 8))
v = os.popen("nvcc --version | tail -2").read().strip().replace("\n", " ")
json.dump({"nvcc_version": v, "cuda_home": os.environ["CUDA_HOME"], "cpp_ext_ok": ok},
          open("/data/zb1/results/ITER_01/toolchain/metrics.json", "w"), indent=1)
print("CPP_EXT_OK" if ok else "CPP_EXT_WRONG_RESULT")
EOF
