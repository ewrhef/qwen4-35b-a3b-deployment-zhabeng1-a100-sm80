#!/bin/bash
# 一次性优化脚本：把 qapi 元数据对齐真实引擎 + 关品牌/提示 + 验证 384K + 测速
set -e
echo "===== 1. 当前引擎状态 ====="
curl -s -m 5 http://127.0.0.1:8000/get_model_info | head -c 200; echo
grep -aoE 'max_total_num_tokens=[0-9]+' /data/logs/nanbeige.log | tail -1
ACT_CTX=$(tr '\0' '\n' < /proc/$(pgrep -f 'launch_serv[e]r' | head -1)/cmdline | grep -A1 '\-\-context-length' | tail -1)
echo "引擎实际 context-length = $ACT_CTX"

echo "===== 2. qapi 元数据对齐 ====="
python3 - <<PY
import re
p='/data/scripts/run_zh.sh'
s=open(p).read()
s=re.sub(r'-context-length \d+', '-context-length ${ACT_CTX:-393216}', s)
s=re.sub(r'-overflow-context-length \d+', '-overflow-context-length ${ACT_CTX:-393216}', s)
s=s.replace('-brand "你是 skystar-67-helium，由自然算力计算机科技工作室提供。"','-brand ""')
s=re.sub(r'-wait-notice-after [0-9.]+s','-wait-notice-after 0s',s)
# 去掉多模态宣传
if '-caps ' in s:
    s=re.sub(r'-caps "[^"]*"','-caps "chat,completions,streaming,tools,reasoning,json_mode"',s)
open(p,'w').write(s)
print('run_zh.sh 已更新')
PY
grep -oE '\-context-length [0-9]+|\-caps "[^"]*"|\-brand "[^"]*"' /data/scripts/run_zh.sh

echo "===== 3. 重启 qapi ====="
for p in $(pgrep -f 'qapi_zh -liste[n]'); do kill -9 $p 2>/dev/null || true; done
sleep 2
setsid nohup bash /data/scripts/run_zh.sh >/dev/null 2>&1 </dev/null &
sleep 8
curl -s -o /dev/null -w 'qapi=%{http_code}\n' -m 5 http://127.0.0.1:18080/healthz

echo "===== 4. 测速（DFlash 8/8，384K 上下文） ====="
/opt/venv-sglang/bin/python - <<'PY'
import json,time,urllib.request
B='http://127.0.0.1:18080'
def run(p,mt=256):
    b=json.dumps({'model':'skystar-67-helium','messages':[{'role':'user','content':p}],'max_tokens':mt,'chat_template_kwargs':{'enable_thinking':False}}).encode()
    r=urllib.request.Request(B+'/v1/chat/completions',data=b,headers={'Content-Type':'application/json'})
    t0=time.time(); d=json.load(urllib.request.urlopen(r,timeout=300)); dt=time.time()-t0
    u=d['usage']; return dt,u['completion_tokens'],u['completion_tokens']/dt
blk='def foo(x):\n    return x * 2 + 1\n\n\n'
copy='文件内容如下：\n\n'+blk*200+'\n把 foo 改成 x*3，然后原样输出整个文件。'
for name,p,mt in [('代码',"写一个快速排序实现，带注释",256),('短问','用一句话解释光速',128),('复制',copy,700)]:
    dt,n,tps=run(p,mt); print(' %-4s %.2fs %d tok %.1f tok/s' % (name,dt,n,tps))
PY
grep -aoE 'accept len: [0-9.]+' /data/logs/nanbeige.log | tail -3

echo "===== 5. 公网验证 ====="
curl -s -o /dev/null -w 'public=%{http_code}\n' -m 10 https://<GATEWAY_HOST>/healthz
curl -s -m 10 https://<GATEWAY_HOST>/v1/models | head -c 200; echo
echo DONE
