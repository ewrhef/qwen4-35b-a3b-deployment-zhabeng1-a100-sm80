#!/bin/bash
set -euo pipefail
SRC=/opt/llama-master
BUILD=/opt/llama33007b-build
LOG=/data/logs/build33007b.log
exec >>"$LOG" 2>&1
echo "=== BUILD START $(date -u) ==="
cd "$SRC"
export PATH=/opt/conda/bin:/usr/local/cuda/bin:$PATH
export CUDACXX=/usr/local/cuda/bin/nvcc
rm -rf "$BUILD"
/opt/conda/bin/cmake -S . -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DGGML_CUDA_FA_ALL_QUANTS=ON \
  -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF \
  -DLLAMA_BUILD_SERVER=ON \
  -DCMAKE_MAKE_PROGRAM=/opt/conda/bin/ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
nice -n 10 /opt/conda/bin/ninja -C "$BUILD" -j2 llama-server
ls -lh "$BUILD/bin/llama-server"
sha256sum "$BUILD/bin/llama-server"
echo "=== BUILD DONE $(date -u) ==="
