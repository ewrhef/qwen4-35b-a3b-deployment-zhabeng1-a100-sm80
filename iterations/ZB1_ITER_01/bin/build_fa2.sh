#!/bin/bash
# T04：后台构建真 FA2 wheel（只 sm80，限制并发防 OOM），不安装。用法：setsid nohup bash build_fa2.sh &
# ZB1.1：ITER_01 实测 pip wheel 直接编报 Device.h "identifier Device is undefined"——flash-attn setup.py 写死 -std=c++17，
# 而 torch 2.14 头文件要 C++20。改为：下载 sdist → 把 c++17 改成 c++20 → 强制源码编译。
set -u
O=/data/zb1/results/ITER_01/toolchain; mkdir -p $O /data/zb1/wheels /data/zb1/build; L=$O/fa2_build.log
source /data/zb1/toolchain.env || { echo "no toolchain.env" > $L; exit 2; }
PY=/opt/sglang-venv/bin/python
export MAX_JOBS=${MAX_JOBS:-1}  # v1.2.1：-j3 时 cc1plus 被杀（Terminated），单线程编 NVCC_THREADS=1 FLASH_ATTN_CUDA_ARCHS=80 TORCH_CUDA_ARCH_LIST=8.0 FLASH_ATTENTION_FORCE_BUILD=TRUE
T0=$(date +%s); ok=0
for ver in 2.8.3 ""; do
  B=/data/zb1/build/fa_${ver:-latest}; rm -rf $B; mkdir -p $B; cd $B
  echo "===== try flash-attn ${ver:-latest} $(date)" >> $L
  $PY -m pip download "flash-attn${ver:+==$ver}" --no-binary :all: --no-deps --no-build-isolation -d $B >> $L 2>&1 || continue
  tar -xzf $B/flash_attn-*.tar.gz -C $B || continue
  S=$(ls -d $B/flash_attn-*/ | head -1); cd "$S"
  grep -n "std=c++1[47]" setup.py >> $L
  sed -i 's/-std=c++17/-std=c++20/g; s/-std=c++14/-std=c++20/g' setup.py
  nice -n 19 $PY -m pip wheel . --no-build-isolation --no-deps -w /data/zb1/wheels -v >> $L 2>&1 && { ok=1; break; }
  grep -nE " error|Error " $L | tail -5 >> $L.errsum
done
W=$(ls -t /data/zb1/wheels/flash_attn-*.whl 2>/dev/null | head -1)
M=$(( ($(date +%s) - T0) / 60 ))
echo "{\"fa2_wheel\":\"${W}\",\"build_minutes\":$M,\"ok\":$ok}" > $O/fa2_build.json
echo "FA2_BUILD_DONE ok=$ok wheel=$W minutes=$M" >> $L
