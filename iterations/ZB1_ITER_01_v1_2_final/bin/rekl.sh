#!/bin/bash
# ref 跑完之后：给所有已有档补算 kl_vs_ref 并重新汇总（T06 末尾执行；以后任何时候都可以重跑）
PKG=$(cd "$(dirname "$0")/.." && pwd); R=/data/zb1/results/ITER_01; PY=/opt/sglang-venv/bin/python
for d in $R/runs/*/; do d=${d%/}; t=$(basename $d); [ -f $d/kl.npz ] || continue
  $PY $PKG/bin/kl_drift.py compare --ref $R/runs/ref/kl.npz --x $d/kl.npz --out $d/kl_vs_ref.json >/dev/null
  L=$($PY -c "import json;print(json.load(open('$d/summary.json'))['level'])" 2>/dev/null || echo quick)
  OK=$($PY -c "import json;print(0 if json.load(open('$d/summary.json'))['launch_ok'] else 2)" 2>/dev/null || echo 0)
  $PY $PKG/bin/summarize.py --run $d --tag $t --level $L --launch-rc $OK
done
