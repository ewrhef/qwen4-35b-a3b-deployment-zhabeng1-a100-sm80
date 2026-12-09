#!/bin/bash
# 标准评测流程（每一档都必须走这个）：用法  eval_profile.sh <档名> <quick|full|kl|cap>
# 产出 /data/zb1/results/ITER_01/runs/<档名>/{launch.json,server.log,active.json,bench.json,kl.npz,kl_vs_ref.json,selfcons.json,summary.json}
# 不论成败都会写 summary.json（启动失败时 verdict=BROKEN），退出码恒为 0，方便连续跑。
set -u
PKG=$(cd "$(dirname "$0")/.." && pwd)
TAGP=${1:?profile}; LEVEL=${2:?level}
R=/data/zb1/results/ITER_01; RUN=$R/runs/$TAGP; mkdir -p $RUN
PY=/opt/sglang-venv/bin/python
echo "===== eval $TAGP level=$LEVEL $(date '+%F %T')" | tee $RUN/eval.txt
bash $PKG/bin/serve_zb1.sh $TAGP 2>&1 | tee -a $RUN/eval.txt
RC=${PIPESTATUS[0]}
cp /data/zb1/logs/launch_${TAGP}.json $RUN/launch.json 2>/dev/null
LOG=/data/zb1/logs/sglang_${TAGP}.log
set -a; source $PKG/profiles/base.env; [ "$TAGP" != base ] && source $PKG/profiles/$TAGP.env; [ "$TAGP" = final ] && [ -f /data/zb1/final.env ] && source /data/zb1/final.env; set +a
$PY $PKG/bin/audit.py --log $LOG --require "$REQUIRE_MARKERS" --forbid "$FORBID_MARKERS" --out $RUN/active.json | tee -a $RUN/eval.txt
if [ $RC = 0 ]; then
  if [ "$LEVEL" != kl ]; then
    $PY $PKG/bin/bench_zb1.py --level $([ $LEVEL = cap ] && echo cap || echo $LEVEL) --out $RUN/bench.json --log $LOG --ctx $CTX --mrr $MRR 2>&1 | tee $RUN/bench.txt
  fi
  if [ "$LEVEL" != cap ]; then
    $PY $PKG/bin/kl_drift.py dump --out $RUN/kl.npz 2>&1 | tail -2 | tee -a $RUN/eval.txt
    [ -f $R/runs/ref/kl.npz ] && $PY $PKG/bin/kl_drift.py compare --ref $R/runs/ref/kl.npz --x $RUN/kl.npz --out $RUN/kl_vs_ref.json | tee -a $RUN/eval.txt
    [ "$LEVEL" != kl ] && $PY $PKG/bin/kl_drift.py selfcons --out $RUN/selfcons.json 2>&1 | tail -6 | tee -a $RUN/eval.txt
  fi
fi
cp $LOG $RUN/server.log 2>/dev/null
$PY $PKG/bin/summarize.py --run $RUN --tag $TAGP --level $LEVEL --launch-rc $RC | tee -a $RUN/eval.txt
exit 0
