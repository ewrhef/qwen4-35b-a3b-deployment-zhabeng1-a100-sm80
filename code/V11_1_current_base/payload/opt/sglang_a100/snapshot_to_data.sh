#!/bin/bash
set -euo pipefail
SNAP=/data/a100_qwen4_snapshot
mkdir -p "$SNAP" /data/humming_cache /data/control
echo "[SNAPSHOT] Saving full environment + FA2 + V11 + Humming cache to $SNAP ..."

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

SO_LIST=""
for s in qwen4_sm80_ops_v11.so qwen4_sm80_ops_v10.so qwen4_sm80_ops_v8.so qwen4_sm80_ops_v6.so; do
  [ -e "/opt/$s" ] && SO_LIST="$SO_LIST $s"
done

tar $TAR_OPTS "$OPS_ARC.tmp"   --exclude='sglang_a100/*.tar.gz'   --exclude='sglang_a100/*.zip'   --exclude='sglang_a100/BUNDLE_*'   --exclude='sglang_a100/DELTA_*'   --exclude='sglang_a100/logs'   -C /opt   $SO_LIST   sglang-loopus   qapi_zh.new   sglang_a100
mv -f "$OPS_ARC.tmp" "$OPS_ARC"

[ -f /data/control/v11_moe_routing.json ] && cp -f /data/control/v11_moe_routing.json "$SNAP/v11_moe_routing.json" || true
cp -f /opt/sglang_a100/bootstrap_from_data.sh "$SNAP/bootstrap_from_data.sh"
cp -f /opt/sglang_a100/fast_fetch_model.py "$SNAP/fast_fetch_model.py"
chmod +x "$SNAP/bootstrap_from_data.sh"

ls -lh "$SNAP"
df -h /data
echo "[SNAPSHOT_DONE]"
