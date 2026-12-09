#!/bin/bash
# 恢复到 T01 快照并以生产原样档启动。用法: restore.sh [--no-start]
set -uo pipefail
S=/data/zb1/snap
P=/opt/sglang-venv/lib/python3.11/site-packages
[ -f $S/snap.tar.gz ] || { echo "无快照"; exit 1; }
sha256sum -c $S/snap.tar.gz.sha256 || { echo "快照损坏"; exit 1; }
for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM "$p"; done; sleep 4
for p in $(pgrep -f 'sglang::'); do kill -9 "$p" 2>/dev/null; done
# 快照之后新装的 flash_attn（真 FA2）先移走，再解快照
TS=$(date +%Y%m%d_%H%M%S); mkdir -p /data/zb1/restore_moved_$TS
for d in $P/flash_attn $P/flash_attn-* $P/flash_attn_2_cuda*; do [ -e "$d" ] && mv "$d" /data/zb1/restore_moved_$TS/; done
# sglang 目录里快照后新增的文件（补丁新增模块）也移走
cd /
comm -13 <(cut -c67- $S/manifest.sha256 | grep "^${P#/}/sglang/" | sort) \
         <(find ${P#/}/sglang -type f ! -name '*.pyc' ! -path '*__pycache__*' | sort) > /data/zb1/restore_moved_$TS/new_files.txt
while read -r f; do mkdir -p "/data/zb1/restore_moved_$TS/$(dirname $f)"; mv "/$f" "/data/zb1/restore_moved_$TS/$f"; done < /data/zb1/restore_moved_$TS/new_files.txt
tar -xzf $S/snap.tar.gz -C /
find $P/sglang -name __pycache__ -type d -prune -exec rm -rf {} + 2>/dev/null
BAD=$(sha256sum -c --quiet $S/manifest.sha256 2>/dev/null | wc -l)
echo "restore verify mismatches=$BAD (moved to /data/zb1/restore_moved_$TS)"
[ "${1:-}" = "--no-start" ] && exit 0
bash "$(dirname "$0")/serve_zb1.sh" base
