#!/bin/bash
# T28：依次尝试候选，第一个“启动成功、非 BROKEN/QUALITY_REGRESSION/NOT_ACTIVE、c1 与 c16 都不比 base 差超过 1%”的即为 final。
PKG=$(cd "$(dirname "$0")/.." && pwd); R=/data/zb1/results/ITER_01; PY=/opt/sglang-venv/bin/python; mkdir -p $R/final
$PY $PKG/bin/compose_final.py | tee $R/final/compose.txt
cp /data/zb1/final_candidates/compose.json $R/final/
for c in $(ls /data/zb1/final_candidates/cand_*.env | sort -V); do
  cp $c /data/zb1/final.env; echo "===== try $c" | tee -a $R/final/driver.txt
  bash $PKG/bin/eval_profile.sh final full
  ACC=$($PY - <<EOF
import json; s=json.load(open("$R/runs/final/summary.json")); v=s.get("vs_base") or {}
ok = s["launch_ok"] and s["verdict"] not in ("BROKEN","QUALITY_REGRESSION","NOT_ACTIVE") and v.get("c1_short_tps",0)>=-1 and v.get("c16_tps",0)>=-1
print(1 if ok else 0)
EOF
)
  echo "$c accepted=$ACC verdict=$($PY -c "import json;print(json.load(open('$R/runs/final/summary.json'))['verdict'])")" | tee -a $R/final/driver.txt
  if [ "$ACC" = 1 ]; then cp $c $R/final/final.env; cp -r $R/runs/final $R/runs/final_$(basename $c .env); echo "FINAL=$c"; exit 0; fi
  cp -r $R/runs/final $R/runs/final_rejected_$(basename $c .env)
done
echo "NO_CANDIDATE_ACCEPTED"; exit 2
