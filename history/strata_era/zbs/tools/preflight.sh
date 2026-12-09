#!/bin/bash
# 动手前预检（对应 OPS.md §48.2）
# 用法: bash /data/scripts/preflight.sh
pass=0; fail=0
chk() {  # chk "名称" 条件命令
  if eval "$2" >/dev/null 2>&1; then echo "  PASS  $1"; pass=$((pass+1));
  else echo "  FAIL  $1"; fail=$((fail+1)); fi
}

echo "=== 预检 $(date +%H:%M:%S) ==="
N=$(pgrep -x curl | wc -l)
echo "  遗留 curl 进程: $N"
chk "无遗留下载进程" "[ $N -eq 0 ]"
chk "内存护栏在跑" "pgrep -f memguard2.sh"
chk "校验基准存在" "test -s /opt/exp_meta.json"
chk "/opt 余量 >100G" "[ \$(df -P /opt | awk 'NR==2{print \$4}') -gt 104857600 ]"
chk "/data 余量 >20G" "[ \$(df -P /data | awk 'NR==2{print \$4}') -gt 20971520 ]"

if [ -d /opt/models/w45-bf16 ] && [ -s /opt/exp_meta.json ]; then
  OK=$(python3 - <<'PY'
import json,os,hashlib
m=json.load(open('/opt/exp_meta.json')); d='/opt/models/w45-bf16'; ok=0
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda: f.read(1<<24), b''): h.update(b)
    return h.hexdigest()
for fn,meta in m.items():
    p=os.path.join(d,fn)
    if os.path.exists(p) and os.path.getsize(p)==meta['size'] and sha(p)==meta['sha256']: ok+=1
print(ok)
PY
)
  echo "  分片校验通过: $OK/14"
else
  OK=0
  echo "  分片校验通过: 0/14 (目录或基准不存在)"
fi

echo "=== 结果: PASS=$pass FAIL=$fail 分片=$OK/14 ==="
[ "$fail" -eq 0 ] && echo "PREFLIGHT_OK" || echo "PREFLIGHT_FAIL"
