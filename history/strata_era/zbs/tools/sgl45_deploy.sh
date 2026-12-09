#!/bin/bash
# Whittle-Qwen-3.8-45B-A3B 在 SGLang 上的高性能部署
# 关键点：PLE 表用 file 后端（mmap 按需读盘），不吃 16GB 内存
set -u
LOG=/data/logs; mkdir -p $LOG
SRC=${SRC:-/opt/models/whittle45-bf16}
DST=${DST:-/opt/models/whittle45-sgl}
PORT=${PORT:-8000}
CTX=${CTX:-32768}

echo "=== 1. 构建 SGLang 兼容层（不改原始模型）==="
rm -rf $DST; mkdir -p $DST
for f in $SRC/*.safetensors $SRC/*.json $SRC/*.jinja $SRC/*.txt $SRC/*.model; do
  [ -e "$f" ] && ln -sf "$f" $DST/
done
rm -f $DST/config.json
python3 - <<'PY'
import json
src=json.load(open('/opt/models/whittle45-bf16/config.json'))   # 作者原始（只读）
off=json.load(open('/tmp/off.json'))                           # 官方 Flash-Next（补视觉字段）
text=dict(src)
text['model_type']='qwen4_exp_text'
text['ple_offload_backend']='file'        # ★ PLE 表走文件 mmap，不占内存
new={'model_type':'qwen4_exp',
     'architectures':['Qwen4ExpForConditionalGeneration'],
     'text_config':text,'vision_config':off['vision_config']}
for k in ('vision_start_token_id','vision_end_token_id','image_token_id','video_token_id','vision_token_id'):
    if k in off: new[k]=off[k]
json.dump(new,open('/opt/models/whittle45-sgl/config.json','w'),ensure_ascii=False,indent=2)
print('config ready: ple_offload_backend=file, budget=', text.get('indexer_budget'))
PY

echo "=== 2. 停旧服务 ==="
ps -eo pid,cmd | grep -E '[s]glang.launch|[v]llm.entrypoints|[l]lama-server' | awk '{print $1}' | xargs -r kill -9
sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader

echo "=== 3. 启动 SGLang ==="
setsid nohup /opt/venv-sgl/bin/python -m sglang.launch_server \
  --model-path $DST \
  --language-only \
  --context-length $CTX \
  --mem-fraction-static 0.85 \
  --max-running-requests 256 \
  --chunked-prefill-size 16384 \
  --enable-metrics \
  --host 0.0.0.0 --port $PORT > $LOG/sgl45_run.log 2>&1 </dev/null &

echo "等待就绪（最多 12 分钟）..."
for i in $(seq 1 144); do
  sleep 5
  ss -lnt 2>/dev/null | grep -q ":$PORT" && { echo "READY after $((i*5))s"; break; }
  grep -qE 'ValueError|RuntimeError|OSError|Killed' $LOG/sgl45_run.log 2>/dev/null && {
    echo "FAILED:"; grep -aE 'ValueError|RuntimeError|OSError' $LOG/sgl45_run.log | tail -4; exit 1; }
done

echo "=== 4. 基准（单流 + 预填 + 并发）==="
python3 - <<'PY' 2>&1 | tee -a /data/logs/sgl45_bench.log
import json,time,urllib.request,concurrent.futures as cf
B='http://127.0.0.1:8000'
def gen(p,mt=256):
    body={'text':p,'sampling_params':{'max_new_tokens':mt,'temperature':0}}
    r=urllib.request.Request(B+'/generate',data=json.dumps(body).encode(),
                             headers={'Content-Type':'application/json'})
    t0=time.time(); d=json.load(urllib.request.urlopen(r,timeout=900)); dt=time.time()-t0
    n=d.get('meta_info',{}).get('completion_tokens',mt)
    ttft=d.get('meta_info',{}).get('e2e_latency',dt)
    return dt,n,n/dt
gen('预热',8)
dt,n,tps=gen('写一个快速排序实现，带注释',256)
print('单流: %.2fs %d tok → %.1f tok/s' % (dt,n,tps))
for conc in (8,16,32):
    t0=time.time()
    with cf.ThreadPoolExecutor(conc) as ex:
        rs=list(ex.map(lambda _: gen('用 Python 写一个 LRU 缓存',128)[1], range(conc)))
    el=time.time()-t0
    print('并发%-3d 聚合 %.1f tok/s (%d tok / %.2fs)' % (conc, sum(rs)/el, sum(rs), el))
PY
echo DONE
