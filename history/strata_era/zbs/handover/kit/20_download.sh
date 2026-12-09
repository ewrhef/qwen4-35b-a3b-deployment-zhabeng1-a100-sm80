#!/bin/bash
# hf-mirror 下载 + SHA256 校验（实测 117MB/s，32GB 约 5 分钟）
set -euo pipefail
source "$(dirname "$0")/deploy.env"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1          # 坑 3：xet CAS 在镜像上 401，必须关
export HF_HUB_DISABLE_TELEMETRY=1

/opt/venv-sglang/bin/python - "$REPO" "$MODEL_ROOT" "$TIER" "$DRAFT_SRC" <<'PY'
import sys, time, os
from huggingface_hub import snapshot_download
repo, root, tier, draft = sys.argv[1:5]
print("START", time.strftime("%H:%M:%S"))
t = time.time()
snapshot_download(repo_id=repo, local_dir=root,
                  allow_patterns=[f"{tier}/*", f"{draft}/*"], max_workers=16)
print(f"DONE {time.time()-t:.0f}s")
PY

echo "== SHA256 =="
cd "$MODEL_ROOT/$TIER" && sha256sum -c SHA256SUMS
