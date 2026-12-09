#!/bin/bash
set -u
LOG=/code/logs/pipeline.log
log(){ echo "$(date -u +%H:%M:%S) $*" >>"$LOG"; }
mkdir -p /code/logs /code/models/qwen4-q5/UD-Q5_K_XL /code/qapi_src /data/bin/llama-qwen4

log "PIPELINE_START"

# ---- Step 0: O_DIRECT safety gate (64MB, seconds) ----
BEFORE=$(awk '/^file /{print $2}' /sys/fs/cgroup/memory.stat)
dd if=/dev/zero of=/code/.probe bs=4M count=16 oflag=direct conv=fsync >/dev/null 2>&1 || { log "PROBE_FAIL_O_DIRECT"; exit 2; }
sync
AFTER=$(awk '/^file /{print $2}' /sys/fs/cgroup/memory.stat)
log "PROBE file_before=$BEFORE file_after=$AFTER"
rm -f /code/.probe

# ---- Step 1: download (single file at a time, O_DIRECT, 8 workers) ----
setsid nohup python3 /code/direct_dl.py >/code/logs/direct_dl.log 2>&1 </dev/null &
DLPID=$!
log "DL_START pid=$DLPID"
(
  MAX=$(cat /sys/fs/cgroup/memory.max)
  while kill -0 "$DLPID" 2>/dev/null; do
    CUR=$(cat /sys/fs/cgroup/memory.current)
    ANON=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)
    FILE=$(awk '/^file /{print $2}' /sys/fs/cgroup/memory.stat)
    PCT=$(( CUR * 100 / MAX ))
    echo "$(date -u +%H:%M:%S) cur=$CUR anon=$ANON file=$FILE pct=$PCT" >>/code/logs/reclaim.log
    if [ "$PCT" -ge 80 ]; then
      sync
      [ -w /sys/fs/cgroup/memory.reclaim ] && echo 1073741824 >/sys/fs/cgroup/memory.reclaim 2>/dev/null || true
      sleep 8
    fi
    if [ "$ANON" -gt 8589934592 ] || [ "$FILE" -gt 12884901888 ]; then
      log "DL_GUARD_STOP anon=$ANON file=$FILE"
      kill -TERM "$DLPID" 2>/dev/null || true
      exit 3
    fi
    sleep 3
  done
) &
wait "$DLPID" || { log "DL_FAIL"; exit 3; }
log "DL_OK"
ls -l /code/models/qwen4-q5/UD-Q5_K_XL /code/models/qwen4-q5/mmproj-BF16.gguf >>"$LOG"

# ---- Step 2: build qapi with Go 1.22.12 ----
if [ ! -x /code/go/bin/go ]; then
  log "GO_INSTALL"
  curl -fL --retry 3 -m 300 https://mirrors.aliyun.com/golang/go1.22.12.linux-amd64.tar.gz -o /code/go.tgz >>"$LOG" 2>&1
  tar -xzf /code/go.tgz -C /code
  mv /code/go /code/go1.22.12
  ln -sfn /code/go1.22.12 /code/go
  rm -f /code/go.tgz
fi
( cd /code/qapi_src && /code/go/bin/go build -trimpath -ldflags "-s -w" -o /data/bin/qapi_zh . ) >>"$LOG" 2>&1 || log "QAPI_BUILD_FAIL"
log "QAPI_BIN $(ls -l /data/bin/qapi_zh 2>/dev/null)"

# ---- Step 3: llama-server 2M shared KV ----
setsid nohup /data/bin/llama-qwen4/llama-server \
  -m /code/models/qwen4-q5/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf \
  --mmproj /code/models/qwen4-q5/mmproj-BF16.gguf \
  -ngl 99 \
  -fa on \
  -c 2097152 \
  --parallel 16 \
  --kv-unified \
  --kv-unified-per-slot 1048576 \
  -b 8192 \
  -ub 2048 \
  -t 16 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --spec-type draft-mtp \
  --spec-draft-n-max 2 \
  --load-mode mmap \
  --lazy-mode off \
  --host 127.0.0.1 \
  --port 8000 \
  --jinja \
  --metrics >/code/logs/llama.log 2>&1 </dev/null &
log "SERVER_PID=$!"

for i in $(seq 1 120); do
  if curl -sf -m 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then log "SERVER_HEALTH_OK"; break; fi
  sleep 5
done

# ---- Step 4: qapi gateway ----
if [ -x /data/bin/qapi_zh ]; then
  setsid nohup /data/bin/qapi_zh \
    -listen 127.0.0.1:18080 \
    -upstream http://127.0.0.1:8000 \
    -model qwen4-35b-a3b-q5 \
    -context-length 1048576 \
    -overflow-context-length 1048576 \
    -max-slots 16 \
    -gzip-sse on \
    -notice-pad-bytes 0 \
    -wait-notice-after 3s \
    -heartbeat 10s \
    -trim-history-images=false \
    -idle-warmup=false \
    -pool-guard \
    -default-effort xhigh \
    -max-output-tokens 32768 \
    -min-max-tokens 4096 \
    -brand "" >/code/logs/qapi.log 2>&1 </dev/null &
  log "QAPI_PID=$!"
fi

# ---- Step 5: qapi tunnel connectors are started separately with per-protocol edge pools ----
log "CF_SKIPPED_HERE"

log "PIPELINE_END"
