#!/bin/bash
set -u
export PATH=/opt/sglang-venv/bin:$PATH
export QSA_TOPK_TORCH_MAX_ROWS=8192
export SGLANG_NOOP_BATCH_INVARIANT=1
cd /opt/sglang_a100
echo "=== FINALDET START $(date -u +%H:%M:%S) ==="
for RUN in A B; do
  echo "--- cold start $RUN $(date -u +%H:%M:%S) ---"
  MODEL=/opt/models/qwen4-int8-loop2 TAG=finaldet${RUN} ALG=none MRR=16 \
    EXTRA="--enable-deterministic-inference --mamba-ssm-dtype bfloat16 --max-mamba-cache-size 80" bash k2r.sh
  grep -E "Mamba Cache is allocated|#tokens|max_running_requests" /data/logs/sglang_finaldet${RUN}.log | tail -3
  python det_dump.py /data/logs/det_FD${RUN}.json
  echo "--- dump done $RUN $(date -u +%H:%M:%S) ---"
done
python det_cmp.py /data/logs/XX 2>/dev/null || python det_cmp.py /data/logs/det_FDA.json /data/logs/det_FDB.json
echo "=== FINALDET DONE $(date -u +%H:%M:%S) service=finaldetB ==="
