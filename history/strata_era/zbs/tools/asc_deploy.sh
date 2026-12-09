#!/bin/bash
# 昇腾 910B2 SGLang 27B 部署 + 基准（一次跑完）
set -u
LOG=/data/logs
mkdir -p $LOG
echo "===== 1. 环境检查 ====="
python3 -c "import torch, torch_npu; print('torch', torch.__version__, '| npu', torch_npu.npu.device_count())" 2>&1 | tail -1
python3 -c "import sglang; print('sglang', sglang.__version__)" 2>&1 | tail -1

echo "===== 2. 通道自愈 ====="
pgrep -f 'nxec.py --token' >/dev/null || setsid nohup python3 /data/scripts/nxec.py --token <REDACTED> --port 2222 >$LOG/nxec.log 2>&1 </dev/null &
if ! pgrep -f 'cfwatch.sh' >/dev/null; then
  printf '%s\n' '#!/bin/bash' 'CF=$(find /tmp -name cloudflared -type f | head -1)' 'while true; do' '  "$CF" tunnel --no-autoupdate --protocol quic --edge-ip-version 4 --url http://localhost:2222 >> /data/logs/cf_asc.log 2>&1' '  sleep 5' 'done' > /opt/cfwatch.sh
  chmod +x /opt/cfwatch.sh
  setsid nohup /opt/cfwatch.sh >/dev/null 2>&1 </dev/null &
fi
sleep 8
echo "URL: $(grep -oE 'https://[a-z0-9-]+\.trycloudflare\.com' $LOG/cf_asc.log 2>/dev/null | tail -1)"

echo "===== 3. 停旧服务 ====="
ps -eo pid,cmd | grep -E '[s]glang.launch_server' | awk '{print $1}' | xargs -r kill -9
sleep 3

echo "===== 4. 启动 27B（W8A8 msmodelslim，语言模型） ====="
MODEL=${MODEL:-/data/models/qwen35-27b-w8a8}
CTX=${CTX:-131072}
setsid nohup bash -c "python3 -m sglang.launch_server \
  --model-path $MODEL \
  --language-only \
  --attention-backend ascend \
  --weight-loader-disable-mmap \
  --host 0.0.0.0 --port 30101 \
  --context-length $CTX \
  --mem-fraction-static 0.85 \
  --chunked-prefill-size 16384 \
  --max-prefill-tokens 16384 \
  --cuda-graph-max-bs-decode 16 \
  > $LOG/asc_27b_run.log 2>&1" </dev/null >/dev/null 2>&1 &

echo "等待就绪（最多 10 分钟）..."
for i in $(seq 1 120); do
  sleep 5
  if ss -lnt 2>/dev/null | grep -q ':30101'; then echo "READY after $((i*5))s"; break; fi
  if grep -q 'Bus error\|RuntimeError: Rank 0' $LOG/asc_27b_run.log 2>/dev/null; then echo "FAILED"; tail -20 $LOG/asc_27b_run.log; exit 1; fi
done

echo "===== 5. 基准 ====="
python3 - <<'PY' 2>&1 | tee -a /data/logs/asc_bench.log
import json,time,urllib.request,statistics
B='http://127.0.0.1:30101'
def gen(p,mt=256):
    body={'text':p,'sampling_params':{'max_new_tokens':mt,'temperature':0}}
    r=urllib.request.Request(B+'/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    t0=time.time(); d=json.load(urllib.request.urlopen(r,timeout=900)); dt=time.time()-t0
    n=d.get('meta_info',{}).get('completion_tokens',mt)
    return dt,n,n/dt
# 预热
gen('预热',8)
print('--- 单流 ---')
for p,label,mt in [('写一个快速排序实现，带注释','代码',256),('用一句话解释光速','短问',128)]:
    dt,n,tps=gen(p,mt); print(' %-3s %.2fs %4d tok %6.1f tok/s' % (label,dt,n,tps))
# 冷预填
import random,string
random.seed(7)
filler=''.join(random.choice('abcdefghij') for _ in range(60000))
t0=time.time(); gen(filler+'\n只回复OK',8); print(' 6万字符冷预填 %.2fs' % (time.time()-t0))
t0=time.time(); gen(filler+'\n只回复OK',8); print(' 同前缀热命中 %.2fs' % (time.time()-t0))
PY

echo "===== 6. 结果 ====="
tail -12 /data/logs/asc_bench.log 2>/dev/null
echo DONE
