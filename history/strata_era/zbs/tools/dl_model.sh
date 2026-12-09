#!/bin/bash
# 模型下载：ModelScope 优先（Qwen 官方同步上架），失败回退 hf-mirror
# 用法: dl_model.sh <repo_id> <本地目录> [包含模式]
set -u
REPO="$1"; DEST="$2"; INCLUDE="${3:-}"
mkdir -p "$DEST"

echo "[$(date -u +%H:%M:%S)] 目标: $REPO -> $DEST"
echo "[1/2] 尝试 ModelScope ..."
if timeout 60 curl -s -o /dev/null -w '%{http_code}' -m 50 "https://www.modelscope.cn/api/v1/models/$REPO" | grep -q 200; then
  echo "  ModelScope 存在，开始下载"
  pip install -q modelscope 2>/dev/null
  if [ -n "$INCLUDE" ]; then
    python3 - "$REPO" "$DEST" "$INCLUDE" <<'PY'
import sys
from modelscope import snapshot_download
repo,dest,inc=sys.argv[1],sys.argv[2],sys.argv[3]
snapshot_download(repo, local_dir=dest, allow_patterns=[inc])
print('MS_DONE')
PY
  else
    python3 - "$REPO" "$DEST" <<'PY'
import sys
from modelscope import snapshot_download
snapshot_download(sys.argv[1], local_dir=sys.argv[2]); print('MS_DONE')
PY
  fi
  [ $? -eq 0 ] && { echo "完成（ModelScope）"; exit 0; }
  echo "  ModelScope 下载失败，回退镜像"
else
  echo "  ModelScope 没有这个仓库"
fi

echo "[2/2] 回退 hf-mirror ..."
export HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1
if [ -n "$INCLUDE" ]; then
  hf download "$REPO" --include "$INCLUDE" --local-dir "$DEST"
else
  hf download "$REPO" --local-dir "$DEST"
fi
echo "完成（hf-mirror）"
