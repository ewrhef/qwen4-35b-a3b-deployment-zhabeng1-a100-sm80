#!/bin/bash
set -u
mkdir -p /opt/models/qwen4-q4 /data/logs
D=/opt/models/qwen4-q4
BASE=https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master
if [ ! -f /data/logs/dl_q4.started ]; then
  touch /data/logs/dl_q4.started
  setsid nohup bash -c 'while true; do sync; for f in /opt/models/qwen4-q4/*.gguf; do [ -f "$f" ] || continue; python3 -c "import os,sys; fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)" "$f" 2>/dev/null; done; echo "$(date +%H:%M:%S) cur=$(cat /sys/fs/cgroup/memory.current) file=$(awk "/^file /{print \$2}" /sys/fs/cgroup/memory.stat)" >>/data/logs/fadv_q4.log; sleep 10; done' >/dev/null 2>&1 </dev/null &
fi
setsid nohup curl -L -C - --retry 5 -o "$D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" "$BASE/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" >/data/logs/dl_q4_1.log 2>&1 </dev/null &
setsid nohup curl -L -C - --retry 5 -o "$D/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" "$BASE/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" >/data/logs/dl_q4_2.log 2>&1 </dev/null &
setsid nohup curl -L -C - --retry 5 -o "$D/mtp-Qwen4-35B-A3B-Q8_0.gguf" "$BASE/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" >/data/logs/dl_q4_mtp.log 2>&1 </dev/null &
setsid nohup curl -L -C - --retry 5 -o "$D/mmproj-BF16.gguf" "$BASE/mmproj-BF16.gguf" >/data/logs/dl_q4_mmproj.log 2>&1 </dev/null &
echo DL_STARTED
sleep 6
ls -l "$D"
cat /sys/fs/cgroup/memory.current
