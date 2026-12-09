#!/bin/bash
# 性能与兼容性验收：服务就绪后跑这个，输出可以用来说"达到最佳性能"
# 用法: bash verify_perf.sh [base_url]
set -u
BASE="${1:-http://127.0.0.1:18080}"
MODEL="skystar-67-helium"
PY="${VENV_PY:-/opt/venv-sglang/bin/python}"

hit() { curl -s -o /dev/null -w "%{http_code}" -m 10 "$1"; }

echo "== 1. 端点存活 =="
for p in /healthz /readyz /status /stats /v1/models; do
  printf "  %-12s %s\n" "$p" "$(hit "$BASE$p")"
done

echo "== 2. 引擎指标 =="
curl -s -m 10 "$BASE/stats" | $PY -c "
import json,sys
d=json.load(sys.stdin)
print('  引擎:', 'up' if not d.get('error') else d['error'][:60])
print('  TTFT 均值: %.1f ms（%d 样本）' % (d.get('ttft_avg_ms',0), d.get('ttft_samples',0)))
print('  生成吞吐: %.1f tok/s' % d.get('gen_tps',0))
print('  KV 池: %d token, 占用 %.1f%%' % (d.get('pool_tokens',0), d.get('token_usage_pct',0)))
"

echo "== 3. 单请求速率（10 次） =="
$PY - <<'PYEOF'
import json, time, urllib.request, statistics
BASE="http://127.0.0.1:18080"
prompts = ["用一句话解释什么是光速。","写一个 Python 快速排序函数。","解释 TCP 三次握手。",
           "什么是向量数据库？","写一条 SQL 查前十条记录。","解释什么是 CUDA 核函数。",
           "用中文解释熵增。","写一个正则匹配邮箱。","解释 REST 与 RPC 的区别。",
           "什么是 KV 缓存？"]
rates=[]
for p in prompts:
    b=json.dumps({"model":"skystar-67-helium","messages":[{"role":"user","content":p}],
                  "max_tokens":128,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    r=urllib.request.Request(BASE+"/v1/chat/completions",data=b,headers={"Content-Type":"application/json"})
    t0=time.time()
    try:
        d=json.load(urllib.request.urlopen(r,timeout=300))
        dt=time.time()-t0
        n=d.get("usage",{}).get("completion_tokens",0)
        if n: rates.append(n/dt)
    except Exception as e:
        print("  失败:", e)
if rates:
    print("  中位 %.1f tok/s  最大 %.1f  样本 %d" % (statistics.median(rates), max(rates), len(rates)))
else:
    print("  ❌ 无有效样本")
PYEOF

echo "== 4. 兼容性矩阵 =="
if [ -f /data/coder390_deploy/compat_matrix.py ]; then
  $PY /data/coder390_deploy/compat_matrix.py "$BASE" 2>&1 | tail -2
elif [ -f "$(dirname "$0")/../compat_matrix.py" ]; then
  $PY "$(dirname "$0")/../compat_matrix.py" "$BASE" 2>&1 | tail -2
else
  echo "  (compat_matrix.py 未找到，跳过)"
fi

echo "== 5. 真实输出 =="
curl -s -m 60 "$BASE/v1/chat/completions" -H 'Content-Type: application/json' \
 -d "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"说四个字\"}],\"max_tokens\":20,\"chat_template_kwargs\":{\"enable_thinking\":false}}" \
 | $PY -c "import json,sys; d=json.load(sys.stdin); c=(d['choices'][0]['message'].get('content') or '').strip(); print('  输出:', repr(c[:40]), '→', '✅' if c else '❌ 空')"
