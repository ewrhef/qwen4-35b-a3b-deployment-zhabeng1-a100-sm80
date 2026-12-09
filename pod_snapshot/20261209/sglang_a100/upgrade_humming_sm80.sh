#!/bin/bash
set -euo pipefail
mkdir -p /data/humming_cache /data/control
chmod 755 /data/humming_cache /data/control

CUR=$(/opt/sglang-venv/bin/python -c "import importlib.metadata; print(importlib.metadata.version('humming-kernels'))" 2>/dev/null || echo "missing")
echo "[HUMMING_AUDIT] current humming-kernels=$CUR"

if [ "${UPGRADE_HUMMING:-0}" != "1" ]; then
  if [ "$CUR" = "0.1.18" ] || [ "$CUR" = "missing" ]; then
    echo "[HUMMING_AUDIT] Note: SM80 PRs #170/#180/#244/#248 are in humming-kernels >= 0.1.19/main."
    echo "[HUMMING_AUDIT] Run 'UPGRADE_HUMMING=1 bash /opt/sglang_a100/upgrade_humming_sm80.sh' to upgrade safely with rollback."
  fi
  exit 0
fi

BK=/tmp/humming_wheel_bk_$(date +%s)
mkdir -p "$BK"
/opt/sglang-venv/bin/python - <<PY
import glob, shutil, humming, os
pkg_dir = os.path.dirname(humming.__file__)
shutil.copytree(pkg_dir, "$BK/humming", dirs_exist_ok=True)
for d in glob.glob(os.path.join(os.path.dirname(pkg_dir), "humming_kernels*.dist-info")):
    shutil.copytree(d, os.path.join("$BK", os.path.basename(d)), dirs_exist_ok=True)
print("[HUMMING_BACKUP] saved to $BK")
PY

if ! /opt/sglang-venv/bin/pip install --no-deps --upgrade humming-kernels; then
  echo "[HUMMING_UPGRADE_FAIL] pip upgrade failed; rolling back $BK" >&2
  SITE=$(/opt/sglang-venv/bin/python -c "import site; print(site.getsitepackages()[0])")
  rm -rf "$SITE/humming" "$SITE"/humming_kernels*.dist-info
  cp -a "$BK"/* "$SITE"/
  exit 1
fi

if ! /opt/sglang-venv/bin/python -c "import humming, humming.layer; print('HUMMING_IMPORT_OK', getattr(humming, '__file__', '?'))"; then
  echo "[HUMMING_IMPORT_FAIL] rolling back $BK" >&2
  SITE=$(/opt/sglang-venv/bin/python -c "import site; print(site.getsitepackages()[0])")
  rm -rf "$SITE/humming" "$SITE"/humming_kernels*.dist-info
  cp -a "$BK"/* "$SITE"/
  exit 1
fi
NEW=$(/opt/sglang-venv/bin/python -c "import importlib.metadata; print(importlib.metadata.version('humming-kernels'))" 2>/dev/null || echo "unknown")
echo "[HUMMING_UPGRADE_OK] $CUR -> $NEW"
