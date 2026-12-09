#!/bin/bash
L=/data/logs/det_$TAG.log
cd /opt/sglang_a100
{ echo "== TAG=$TAG $(date -u +%H:%M:%S) =="; timeout 280 /opt/sglang-venv/bin/python det_logprob.py; echo "== bench =="; timeout 200 /opt/sglang-venv/bin/python bench.py --decode-ctx 8192 --decode 400 --conc 16 --conc-ctx 8192 --conc-tokens 200 --tag $TAG; } > "$L" 2>&1
echo DONE >> "$L"
