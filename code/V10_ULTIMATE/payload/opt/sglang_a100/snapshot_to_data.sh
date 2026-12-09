#!/bin/bash
set -euo pipefail
SNAP=/data/a100_qwen4_snapshot
mkdir -p "$SNAP"
echo "[SNAPSHOT] Saving full environment + FA2 + patched sglang to $SNAP ..."

# 1. Verify key bits exist before snapshotting
/opt/sglang-venv/bin/python - <<'PY'
import flash_attn, sglang
assert "shim" not in (flash_attn.__file__ or ""), "Refusing to snapshot fake flash_attn shim"
import sglang.srt.models.qwen4_exp as q4
assert "qwen4_loopus_port" in open(q4.__file__).read(), "Refusing to snapshot without LoopUS hook"
print("Verified flash_attn + LoopUS hook cleanly.")
PY

if ! command -v zstd >/dev/null 2>&1; then
  TAR_OPTS="-czf"
  VENV_ARC="$SNAP/sglang-venv.tar.gz"
  OPS_ARC="$SNAP/ops_and_ctrl.tar.gz"
else
  TAR_OPTS="--zstd -cf"
  VENV_ARC="$SNAP/sglang-venv.tar.zst"
  OPS_ARC="$SNAP/ops_and_ctrl.tar.zst"
fi

tar $TAR_OPTS "$VENV_ARC.tmp" -C /opt sglang-venv
mv -f "$VENV_ARC.tmp" "$VENV_ARC"

# Save ops .so, loopus_adapter.pt, qapi_zh.new, cloudflared config if any, and sglang_a100 (excluding huge tar/logs)
tar $TAR_OPTS "$OPS_ARC.tmp" \
  --exclude='sglang_a100/*.tar.gz' \
  --exclude='sglang_a100/BUNDLE_*' \
  --exclude='sglang_a100/DELTA_*' \
  --exclude='sglang_a100/logs' \
  -C /opt \
  qwen4_sm80_ops_v10.so \
  qwen4_sm80_ops_v8.so \
  sglang-loopus \
  qapi_zh.new \
  sglang_a100
mv -f "$OPS_ARC.tmp" "$OPS_ARC"

cp -f /opt/sglang_a100/bootstrap_from_data.sh "$SNAP/bootstrap_from_data.sh"
cp -f /opt/sglang_a100/fast_fetch_model.py "$SNAP/fast_fetch_model.py"
chmod +x "$SNAP/bootstrap_from_data.sh"

ls -lh "$SNAP"
df -h /data
echo "[SNAPSHOT_DONE]"
