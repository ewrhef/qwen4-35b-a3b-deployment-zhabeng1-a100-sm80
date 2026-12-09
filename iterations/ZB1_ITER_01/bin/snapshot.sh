#!/bin/bash
# T01：全量快照 + 恢复演练（演练只解到 /data/zb1/restore_drill，不覆盖现网）
set -uo pipefail
S=/data/zb1/snap; R=/data/zb1/results/ITER_01; mkdir -p $S $R/snap
P=/opt/sglang-venv/lib/python3.11/site-packages
cd /
PATHS="${P#/}/sglang opt/sglang_a100 opt/sglang-loopus data/qapi"
for d in $P/flash_attn $P/flash_attn-* $P/flash_attn_2_cuda* $P/humming* ; do [ -e "$d" ] && PATHS="$PATHS ${d#/}"; done
for f in /opt/*.so /opt/*.sh /opt/*.py; do [ -e "$f" ] && PATHS="$PATHS ${f#/}"; done
PATHS="$PATHS opt/models/qwen4-int8-loop2"
echo "$PATHS" | tr ' ' '\n' > $S/paths.txt
# 模型目录只收软链接和小文件；大于 300MB 的单文件（权重）排除
find $(cat $S/paths.txt) -type f -size +300M 2>/dev/null | grep -v loopus_adapter > $S/excluded_big.txt
tar --exclude='__pycache__' --exclude='*.pyc' -X $S/excluded_big.txt -czf $S/snap.tar.gz $(cat $S/paths.txt) 2> $S/tar.err
find $(cat $S/paths.txt) -type f ! -name '*.pyc' ! -path '*__pycache__*' 2>/dev/null | grep -vxF -f $S/excluded_big.txt | sort | xargs -d '\n' sha256sum > $S/manifest.sha256
/opt/sglang-venv/bin/pip freeze > $S/pip_freeze.txt 2>/dev/null
ps auxww > $S/ps.txt
sha256sum $S/snap.tar.gz | tee $S/snap.tar.gz.sha256
# 恢复演练
rm -rf /data/zb1/restore_drill; mkdir -p /data/zb1/restore_drill
tar -xzf $S/snap.tar.gz -C /data/zb1/restore_drill
MIS=0; N=0
while read -r h f; do
  N=$((N+1)); g=$(sha256sum "/data/zb1/restore_drill/$f" 2>/dev/null | cut -d' ' -f1)
  [ "$g" = "$h" ] || { MIS=$((MIS+1)); echo "MISMATCH $f" >> $S/drill_mismatch.txt; }
done < $S/manifest.sha256
{ echo "snapshot=$S/snap.tar.gz"; cat $S/snap.tar.gz.sha256; echo "files=$N mismatch=$MIS"; du -sh $S/snap.tar.gz; } | tee $R/snap/drill_report.txt
rm -rf /data/zb1/restore_drill
SHA=$(cut -d' ' -f1 $S/snap.tar.gz.sha256)
echo "{\"snapshot_sha256\":\"$SHA\",\"snapshot_files\":$N,\"drill_mismatch\":$MIS}" > $R/snap/metrics.json
[ $MIS = 0 ] && echo "[OK] 恢复演练通过" || echo "[FAIL] 演练不一致 $MIS 个文件"
