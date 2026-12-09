#!/bin/bash
# Low-impact Strata build: resume the existing build-cuda12 with 4 jobs, nice.
set -eu
cd /opt/src/Strata-main
if grep -q '-j "$(nproc)"' packaging/build_cuda_linux.sh; then
  sed -i 's/-j "$(nproc)"/-j 4/g' packaging/build_cuda_linux.sh
fi
PATH=/opt/strata/venv/bin:$PATH \
  VARIANT=cuda12 ARCHS='60;61;70;75;80;86;89' BUILD_VISION=0 \
  nice -n 19 bash packaging/build_cuda_linux.sh
