#!/bin/bash
# B 分支：下载 INT4 主权重 + 重建修补版
#   bash 20_download.sh
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)
. "$D/deploy.env"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
RAW=/opt/models/coder390/INT4/W4A16

echo '[1/3] download INT4/W4A16 (19.44 GB)'
python3 - "$REPO" "$RAW" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, raw = sys.argv[1], sys.argv[2]
snapshot_download(repo_id=repo, local_dir=raw,
                  allow_patterns=['INT4/W4A16/*'], max_workers=16)
print('  downloaded to', raw)
PY

echo '[2/3] verify SHA256'
if [ -f "$RAW/SHA256SUMS" ]; then (cd "$RAW" && sha256sum -c SHA256SUMS) || echo '  !! checksum mismatch'; fi

echo '[3/3] rebuild fixed artifact (fetches only 47.2 MB of BF16 via Range)'
python3 "$D/make_int4_fixed.py" --base "$RAW" --out "$MODEL_DIR" --apply

echo '[ok] model dir:' "$MODEL_DIR"
ls "$MODEL_DIR"
