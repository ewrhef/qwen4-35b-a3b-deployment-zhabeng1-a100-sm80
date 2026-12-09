#!/bin/bash
set -euo pipefail
SNAP=/data/a100_qwen4_snapshot
mkdir -p /data/humming_cache /data/control
echo "[BOOTSTRAP] Restoring Qwen4-A100 V11 + Humming environment from $SNAP in <60s..."

if [ -f "$SNAP/sglang-venv.tar.zst" ]; then
  tar --zstd -xf "$SNAP/sglang-venv.tar.zst" -C /opt
elif [ -f "$SNAP/sglang-venv.tar.gz" ]; then
  tar -xzf "$SNAP/sglang-venv.tar.gz" -C /opt
else
  echo "[ERROR] Missing sglang-venv archive in $SNAP" >&2; exit 1
fi

if [ -f "$SNAP/ops_and_ctrl.tar.zst" ]; then
  tar --zstd -xf "$SNAP/ops_and_ctrl.tar.zst" -C /opt
elif [ -f "$SNAP/ops_and_ctrl.tar.gz" ]; then
  tar -xzf "$SNAP/ops_and_ctrl.tar.gz" -C /opt
fi

[ -f "$SNAP/v11_moe_routing.json" ] && cp -f "$SNAP/v11_moe_routing.json" /data/control/v11_moe_routing.json || true

if [ ! -d /opt/models/qwen4-int8-w8a8 ] || [ $(ls -1 /opt/models/qwen4-int8-w8a8/*.safetensors 2>/dev/null | wc -l) -lt 20 ]; then
  echo "[BOOTSTRAP] Fetching model weights via fast_fetch_model.py (16 GiB cgroup safe)..."
  /opt/sglang-venv/bin/python "$SNAP/fast_fetch_model.py"
fi

if [ ! -d /opt/models/qwen4-int8-loop2 ]; then
  /opt/sglang-venv/bin/python /opt/sglang_a100/prepare_int8_model.py     --base_model_dir /opt/models/qwen4-int8-w8a8     --out_dir /opt/models/qwen4-int8-loop
  /opt/sglang-venv/bin/python /opt/sglang_a100/prepare_loop_model.py     --base /opt/models/qwen4-int8-loop     --out /opt/models/qwen4-int8-loop2 --k 2 --start 12 --end 27
  if [ -f /opt/models/qwen4-int8-loop2/tokenizer-compat/chat_template.jinja ] && [ ! -e /opt/models/qwen4-int8-loop2/chat_template.jinja ]; then
    ln -s tokenizer-compat/chat_template.jinja /opt/models/qwen4-int8-loop2/chat_template.jinja
  fi
fi

echo "[BOOTSTRAP_DONE] Run: bash /opt/sglang_a100/serve_v11_humming_prod.sh"
