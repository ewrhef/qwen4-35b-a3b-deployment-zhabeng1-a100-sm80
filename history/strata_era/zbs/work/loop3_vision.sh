#!/bin/bash
# Give the loop3 play instance (8081) vision, using the same GPU encoder as production.
set -u
CFG=/opt/strata_qwen4_loop3.json
cp -f $CFG ${CFG}.bak-novision-$(date -u +%Y%m%dT%H%M%SZ)
echo "=== 1. add the vision block (same exe/mmproj/model as production) ==="
python3 - <<'PY'
import json
prod = json.load(open("/opt/strata_qwen4_mtp.json"))
c = json.load(open("/opt/strata_qwen4_loop3.json"))
c["vision"] = dict(prod["vision"])          # exe /opt/vision-gpu/bin/strata-vision, gpu true, max_tokens 300
a = c["args"]
if "--vision" not in a:
    a.append("--vision")
json.dump(c, open("/opt/strata_qwen4_loop3.json", "w"), indent=2)
print("vision:", json.dumps(c["vision"])[:160])
print("loop args tail:", " ".join(a[-8:]))
PY
echo "=== 2. restart loop3 only ==="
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
    if 'strata_qwen4_loop3' in c and 'python3 -' not in c:
        try:
            os.kill(int(pid), signal.SIGKILL); k.append(pid)
        except Exception:
            pass
print("killed loop3:", k)
PY
sleep 3
cd /opt/strata-src/terminal
setsid env LD_LIBRARY_PATH=/opt/strata PYTHONPATH=. nohup /opt/conda/bin/python serve/server.py \
  --engine strata --config $CFG --host 127.0.0.1 --port 8081 --parallel 1 \
  > /data/logs/engine_serve_loop3.log 2>&1 < /dev/null &
r=0
for i in $(seq 1 45); do
  if curl -s -m 2 127.0.0.1:8081/health | grep -q '"loaded": *true'; then r=$((i*3)); break; fi
  sleep 3
done
echo "loop3_ready_s=$r"
curl -s -m 3 127.0.0.1:8081/health; echo
echo "=== 3. vision status on 8081 ==="
curl -s -m 3 127.0.0.1:8081/v1/status | python3 -c "import sys,json;d=json.load(sys.stdin);print('vision:',d.get('vision'))" 2>/dev/null || curl -s -m 3 127.0.0.1:8081/v1/status | head -c 300
grep -a "strata-vision" /data/logs/engine_child_loop3.log | tail -2
echo "=== 4. real image probe through 8081 ==="
python3 - <<'PY'
import base64, json, struct, time, urllib.request, zlib
def png(w, h, rgb):
    raw = b"".join(b"\x00" + bytes(rgb) * w for _ in range(h))
    def chunk(t, d):
        c = struct.pack(">I", len(d)) + t + d
        return c + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
img = png(96, 96, (220, 30, 30))          # solid red
b64 = base64.b64encode(img).decode()
body = {"model": "qwen4-35b-a3b-ud-q4_k_xl-Loop3", "stream": False, "max_tokens": 60, "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "这张图是什么颜色？只答颜色。"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}}]}]}
t0 = time.time()
req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
try:
    r = json.load(urllib.request.urlopen(req, timeout=300))
    m = r["choices"][0]["message"]
    print("http=200 wall=%.2fs content=%r" % (time.time() - t0, (m.get("content") or "")[:80]))
    print("reasoning:", (m.get("reasoning_content") or "")[:80].replace("\n", " "))
except Exception as e:
    print("ERR", e)
PY
echo "=== 5. prod + loop3 + resources ==="
curl -s -m 3 127.0.0.1:8080/health | head -c 110; echo
curl -s -m 3 127.0.0.1:18080/v1/models | python3 -c "import sys,json;print([m['id'] for m in json.load(sys.stdin)['data']])"
nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
grep -E "^(anon|file) " /sys/fs/cgroup/memory.stat
grep oom_kill /sys/fs/cgroup/memory.events
