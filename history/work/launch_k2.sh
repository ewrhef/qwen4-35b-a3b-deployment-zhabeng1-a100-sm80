set +e
echo "=== gen loop2 model dir ==="
if [ ! -f /opt/models/qwen4-int8-loop2/config.json ]; then
  cd /opt/sglang_a100 && /opt/sglang-venv/bin/python prepare_loop_model.py \
    --base /opt/models/qwen4-int8-loop --out /opt/models/qwen4-int8-loop2 --k 2 --start 12 --end 27
else echo "exists"; fi
python3 -c "import json;c=json.load(open('/opt/models/qwen4-int8-loop2/config.json'));tc=c['text_config'];print('virt',tc['num_hidden_layers'],'loop',tc['loop_config'])"
echo "=== kill leftovers ==="
for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM "$p" 2>/dev/null; done
sleep 3
for p in $(pgrep -f 'sglang::scheduler|sglang::detokenizer'); do kill -9 "$p" 2>/dev/null; done
sleep 2
nvidia-smi --query-gpu=memory.used --format=csv,noheader
echo "=== launch K=2 ==="
LOG=/data/logs/sglang_k2.log
setsid env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  SGLANG_QWEN4_LOOPUS_CKPT=/opt/sglang-loopus/adapter/loopus_adapter.pt \
  CUDA_HOME=/usr/local/cuda-12.8 \
  SGLANG_OPT_USE_TILELANG_MHC_PRE=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0 SGLANG_OPT_USE_TILELANG_INDEXER=0 \
  SGLANG_QWEN4_LOOP_K=2 \
  /opt/sglang-venv/bin/python -m sglang.launch_server \
    --model-path /opt/models/qwen4-int8-loop2 --trust-remote-code \
    --host 127.0.0.1 --port 30000 \
    --context-length 1048576 --mem-fraction-static 0.95 \
    --kv-cache-dtype fp8_e5m2 \
    --no-ple-offload-embedding --disable-shared-experts-fusion \
    --disable-prefill-cuda-graph --enable-multimodal \
    --cuda-graph-max-bs-decode 16 \
    --model-loader-extra-config '{"enable_multithread_load": false}' \
    --reasoning-parser qwen3 --tool-call-parser qwen3_coder \
  > "$LOG" 2>&1 < /dev/null &
echo "launched"
for i in $(seq 1 40); do
  sleep 10
  h=$(curl -s -m 2 -o /dev/null -w "%{http_code}" http://127.0.0.1:30000/health)
  if [ "$h" = "200" ]; then echo "READY $((i*10))s"; break; fi
  if ! pgrep -f 'python -m sglang[.]launch_server' >/dev/null; then echo "DIED $((i*10))s"; break; fi
done
echo "health=$h"
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
awk '/^anon /{print "anon="$2}' /sys/fs/cgroup/memory.stat
grep oom_kill /sys/fs/cgroup/memory.events
grep -E "expanded .* virtual layers|QSA layers|max_total_num_tokens|KV Cache is allocated|Error|Traceback|invalid|unrecognized" "$LOG" | tail -20
