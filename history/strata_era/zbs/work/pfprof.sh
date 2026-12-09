#!/bin/bash
# Prefill phase profile on an isolated instance (8081). Production (8080/qapi/CF) is never touched.
set -u
PROF_CFG=/opt/strata_qwen4_pfprof.json
CHILD=/data/logs/engine_child_pfprof.log
SERVE=/data/logs/engine_serve_pfprof.log

echo "=== 0. before ==="
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
grep -E "^(anon|file) " /sys/fs/cgroup/memory.stat

echo "=== 1. build profiled config (64K ctx, T=2, expert-cache 16384, no vision) ==="
python3 - <<'PY'
import json
c = json.load(open("/opt/strata_qwen4_mtp.json"))
c["log"] = "/data/logs/engine_child_pfprof.log"
a = c["args"]
def setopt(name, val):
    if name in a:
        a[a.index(name) + 1] = val
    else:
        a.extend([name, val])
if "--vision" in a:
    a.remove("--vision")
setopt("--max-context", "65536")
setopt("--expert-cache", "16384")
setopt("--vram-reserve-mib", "1024")
setopt("--prefill", "8192")
c.pop("vision", None)
env = c.get("env") or {}
print("existing env keys:", sorted(env.keys())[:8], "count", len(env))
env["STRATA_PREFILL_TIMING"] = "1"
c["env"] = env
json.dump(c, open("/opt/strata_qwen4_pfprof.json", "w"), indent=2)
print("args:", " ".join(a))
PY
md5sum $PROF_CFG

echo "=== 2. stop loop3 only (never production) ==="
python3 - <<'PY'
import os, signal, time
k = []
for pid in os.listdir('/proc'):
    if not pid.isdigit():
        continue
    try:
        c = open('/proc/%s/cmdline' % pid, 'rb').read().replace(b'\0', b' ').decode('utf-8', 'replace')
    except Exception:
        continue
    if 'strata_qwen4_loop3' in c and 'python3 -' not in c:
        try:
            os.kill(int(pid), signal.SIGKILL); k.append(pid)
        except Exception:
            pass
print("killed loop3:", k)
PY
sleep 3
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

echo "=== 3. start profiled instance on 8081 with STRATA_PREFILL_TIMING=1 ==="
cd /opt/strata-src/terminal
setsid env LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. STRATA_PREFILL_TIMING=1 nohup /opt/conda/bin/python serve/server.py \
  --engine strata --config $PROF_CFG --host 127.0.0.1 --port 8081 --parallel 1 \
  > $SERVE 2>&1 < /dev/null &
r=0
for i in $(seq 1 40); do
  if curl -s -m 2 127.0.0.1:8081/health | grep -q '"loaded": *true'; then r=$((i*3)); break; fi
  sleep 3
done
echo "profiled_ready_s=$r"
curl -s -m 3 127.0.0.1:8081/health; echo
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader

echo "=== 4. idle-gate on production qapi (max 180s) ==="
for i in $(seq 1 60); do
  inf=$(curl -s -m 2 127.0.0.1:18080/readyz | python3 -c "import sys,json;print(json.load(sys.stdin).get('inflight','?'))" 2>/dev/null)
  if [ "$inf" = "0" ]; then echo "production idle after $((i*3))s"; break; fi
  sleep 3
done

echo "=== 5. three prefill probes (loop2 8K, loop2 32K, loop1 8K) ==="
python3 - <<'PY'
import json, time, urllib.request
def prompt(n_tok, seed):
    # ~4 chars/token English filler, distinct per request so nothing is prefix-reused
    base = ("The quick brown fox jumps over the lazy dog while the engineer measures prefilling speed "
            "and writes careful notes about the memory layout of the expert cache. ") 
    words = (base * (n_tok * 4 // len(base) + 2))
    return "seed%d " % seed + words[:n_tok * 4]
def run(tag, n_tok, lp, seed):
    body = {"model": "qwen4-35b-a3b-ud-q4_k_xl", "stream": False, "max_tokens": 8,
            "temperature": 0, "loop_passes": lp,
            "messages": [{"role": "user", "content": prompt(n_tok, seed)}]}
    t0 = time.time()
    req = urllib.request.Request("http://127.0.0.1:8081/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
        u = r.get("usage", {})
        print("%s: http=200 prompt_tokens=%s completion=%s wall=%.2fs" %
              (tag, u.get("prompt_tokens"), u.get("completion_tokens"), time.time() - t0))
    except Exception as e:
        print("%s: ERR %s" % (tag, e))
run("A_8k_L2", 8000, 2, 101)
run("B_32k_L2", 32000, 2, 202)
run("C_8k_L1", 8000, 1, 303)
PY

echo "=== 6. prefill timing lines ==="
grep -a "strata prefill timing" $CHILD | tail -12
echo "=== 6b. request lines ==="
grep -a "prompt .* generated in" $CHILD | tail -6
echo "=== 7. resources ==="
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
grep -E "^(anon|file) " /sys/fs/cgroup/memory.stat
grep oom_kill /sys/fs/cgroup/memory.events

echo "=== 8. stop profiled instance, restore loop3 (256K T=3) ==="
python3 - <<'PY'
import os, signal
k = []
for pid in os.listdir('/proc'):
    if not pid.isdigit():
        continue
    try:
        c = open('/proc/%s/cmdline' % pid, 'rb').read().replace(b'\0', b' ').decode('utf-8', 'replace')
    except Exception:
        continue
    if 'strata_qwen4_pfprof' in c and 'python3 -' not in c:
        try:
            os.kill(int(pid), signal.SIGKILL); k.append(pid)
        except Exception:
            pass
print("killed profiled:", k)
PY
sleep 3
cd /opt/strata-src/terminal
setsid env LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. nohup /opt/conda/bin/python serve/server.py \
  --engine strata --config /opt/strata_qwen4_loop3.json --host 127.0.0.1 --port 8081 --parallel 1 \
  > /data/logs/engine_serve_loop3.log 2>&1 < /dev/null &
r=0
for i in $(seq 1 40); do
  if curl -s -m 2 127.0.0.1:8081/health | grep -q '"loaded": *true'; then r=$((i*3)); break; fi
  sleep 3
done
echo "loop3_restored_s=$r"
curl -s -m 3 127.0.0.1:8081/health; echo
echo "=== 9. production untouched? ==="
curl -s -m 3 127.0.0.1:8080/health | head -c 120; echo
curl -s -m 3 127.0.0.1:18080/readyz; echo
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
