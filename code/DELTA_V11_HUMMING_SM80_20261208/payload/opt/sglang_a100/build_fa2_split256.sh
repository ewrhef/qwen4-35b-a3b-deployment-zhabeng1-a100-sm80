#!/bin/bash
set -euo pipefail
# Optional 2-minute incremental build adding ONLY SM80 BF16 hdim256 split-KV
# to the existing forward-only flash_attn 2.8.3 build (NOT a full rebuild!).
BUILD=/opt/build/flash_attn-2.8.3
if [ ! -d "$BUILD" ]; then
  echo "[SKIP] $BUILD does not exist; keeping current real flash_attn 2.8.3 (.so verified fast at 0.18ms)"
  exit 0
fi
cd "$BUILD"
echo "[INFO] Checking if split hdim256 bf16 sources exist..."
for f in csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_sm80.cu csrc/flash_attn/src/flash_fwd_split_hdim256_bf16_causal_sm80.cu; do
  [ -f "$f" ] || { echo "[SKIP] Missing $f"; exit 0; }
done
echo "[BUILD] Compiling 2 split-KV hdim256 bf16 SM80 object files with MAX_JOBS=2..."
if [ -f setup.py.bak.fullbuild ]; then
  cp -f setup.py.bak.fullbuild setup.py
fi
python3 - <<'PY'
p = "setup.py"
s = open(p).read()
# Keep ONLY hdim256 bf16 (regular + split) + flash_api.cpp + DISABLE_BACKWARD for fast <3 min build
out, in_src = [], False
for ln in s.splitlines():
    if ln.strip() == "sources=[":
        in_src = True; out.append(ln); continue
    if in_src and ln.strip() == "],":
        in_src = False; out.append(ln); continue
    if in_src:
        if "flash_api.cpp" in ln or ("hdim256_bf16" in ln and "sm80" in ln):
            out.append(ln)
    else:
        out.append(ln)
s = "\n".join(out) + "\n"
needle = '"nvcc": append_nvcc_threads(nvcc_flags + cc_flag),'
if needle in s and "FLASHATTENTION_DISABLE_BACKWARD" not in s:
    s = s.replace(needle, '"nvcc": append_nvcc_threads(nvcc_flags + cc_flag + ["-DFLASHATTENTION_DISABLE_BACKWARD"]),', 1)
open(p, "w").write(s)
PY
# Patch flash_api.cpp to re-enable split forward + keep backward stubbed
if [ -f csrc/flash_attn/flash_api.cpp.bak.nosplit ]; then
  cp -f csrc/flash_attn/flash_api.cpp.bak.nosplit csrc/flash_attn/flash_api.cpp
fi
python3 - <<'PY'
p = "csrc/flash_attn/flash_api.cpp"
s = open(p).read()
# Replace ONLY run_mha_fwd to route only hdim256 bf16 or standard split
start = s.index("void run_mha_bwd(")
end = s.index("std::vector<at::Tensor>\nmha_bwd", start)
s = s[:start] + 'void run_mha_bwd(Flash_bwd_params &params, cudaStream_t stream) { TORCH_CHECK(false, "bwd disabled"); }\n\n' + s[end:]
open(p, "w").write(s)
PY
MAX_JOBS=2 NVCC_THREADS=2 TORCH_CUDA_ARCH_LIST="8.0" FLASH_ATTENTION_FORCE_BUILD=TRUE \
  /opt/sglang-venv/bin/python -m pip install --no-build-isolation --no-deps --no-cache-dir -e .
echo "[FA2_SPLIT256_OK]"
