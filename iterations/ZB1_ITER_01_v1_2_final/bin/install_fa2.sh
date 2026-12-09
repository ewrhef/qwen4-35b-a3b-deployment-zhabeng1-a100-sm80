#!/bin/bash
# T09 第一步：移走 shim，装真 FA2 wheel，验证。回退：install_fa2.sh --revert
set -u
P=/opt/sglang-venv/lib/python3.11/site-packages; PY=/opt/sglang-venv/bin/python; BK=/data/zb1/shim_backup
if [ "${1:-}" = "--revert" ]; then
  $PY -m pip uninstall -y flash-attn flash_attn 2>/dev/null; rm -rf $P/flash_attn $P/flash_attn_2_cuda*
  cp -a $BK/. $P/ && echo "REVERTED to shim"; exit 0
fi
W=$(ls -t /data/zb1/wheels/flash_attn-*.whl | head -1); [ -f "$W" ] || { echo "no wheel"; exit 2; }
mkdir -p $BK; for d in $P/flash_attn $P/flash_attn-*.dist-info $P/flash_attn_2_cuda*; do [ -e "$d" ] && mv "$d" $BK/; done
$PY -m pip install --no-deps --force-reinstall "$W" || { echo "install failed"; cp -a $BK/. $P/; exit 2; }
$PY $(dirname "$0")/fa2_verify.py
