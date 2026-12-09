#!/bin/bash
set -u
echo "=== 1. belt-and-braces: empty notice texts in start script ==="
cp -f /opt/start_qapi.sh /opt/start_qapi.sh.bak-notice-$(date -u +%Y%m%dT%H%M%SZ)
python3 - <<'PY'
p = "/opt/start_qapi.sh"
t = open(p).read()
if "-wait-notice-text" in t:
    print("already has empty note texts")
else:
    anchor = "  -brand \\\n"
    assert t.count(anchor) == 1, t.count(anchor)
    ins = "  -wait-notice-text \\\n  '' \\\n  -queue-notice-text \\\n  '' \\\n"
    t = t.replace(anchor, ins + anchor, 1)
    open(p, "w").write(t)
    print("patched: added empty -wait-notice-text / -queue-notice-text")
PY
grep -A1 "notice-text" /opt/start_qapi.sh | head -8
echo "=== 2. restart qapi (single instance) ==="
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
    if 'qapi_zh.new' in c and 'python3 -' not in c:
        try:
            os.kill(int(pid), signal.SIGKILL)
            k.append(pid)
        except Exception:
            pass
print("killed:", k)
PY
sleep 1
setsid bash /opt/start_qapi.sh &
for i in $(seq 1 15); do
  curl -s -m 2 127.0.0.1:18080/readyz | grep -q ready && { echo "ready_s=$i"; break; }
  sleep 1
done
echo "=== 3. verify cmdline ==="
python3 - <<'PY'
import os
for pid in os.listdir('/proc'):
    if not pid.isdigit():
        continue
    try:
        c = open('/proc/%s/cmdline' % pid, 'rb').read().replace(b'\0', b' ').decode('utf-8', 'replace')
    except Exception:
        continue
    if 'qapi_zh.new' in c and 'python3 -' not in c:
        print("pid", pid)
        for k in ("-wait-notice-after", "-queue-notice-after", "-wait-notice-text", "-queue-notice-text"):
            i = c.find(k)
            print(" ", c[i:i + 60] if i >= 0 else k + " MISSING")
PY
echo "=== 4. streaming probe: any notice text in the SSE bytes? ==="
python3 - <<'PY'
import json, urllib.request
body = {"model": "qwen4-35b-a3b-ud-q4_k_xl", "stream": True, "max_tokens": 24,
        "messages": [{"role": "user", "content": "说三个字：好"}]}
req = urllib.request.Request("http://127.0.0.1:18080/v1/chat/completions",
                             data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
raw = b""
with urllib.request.urlopen(req, timeout=120) as r:
    for chunk in r:
        raw += chunk
        if b"data: [DONE]" in raw:
            break
txt = raw.decode("utf-8", "replace")
hits = [s for s in ("排队", "稍后自动接入", "自然算力计算机科技工作室", "等待首 token") if s in txt]
print("bytes=%d frames=%d notice_hits=%s" % (len(raw), txt.count("data: "), hits if hits else "NONE"))
print("first 200:", txt[:200].replace("\n", "\\n"))
PY
echo "=== 5. prod untouched ==="
curl -s -m 3 127.0.0.1:8080/health | head -c 110
echo
curl -s -m 3 127.0.0.1:18080/readyz
echo
