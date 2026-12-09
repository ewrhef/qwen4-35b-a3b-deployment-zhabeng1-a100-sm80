#!/bin/bash
set -u
export HF_ENDPOINT=https://hf-mirror.com
L=/data/logs/fetch_int8.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$L"; }
mon(){ echo "mon anon=$(awk "/^anon /{print \$2}" /sys/fs/cgroup/memory.stat) file=$(awk "/^file /{print \$2}" /sys/fs/cgroup/memory.stat) oom=$(awk "/^oom_kill /{print \$2}" /sys/fs/cgroup/memory.events)" | tee -a "$L"; }
say start; mon
/opt/sglang-venv/bin/python - <<PY
import glob, os, time
from huggingface_hub import snapshot_download
dst="/opt/models/qwen4-int8-w8a8"
t0=time.time()
snapshot_download("Avesed/Qwen4-35B-A3B-INT8-W8A8", local_dir=dst, max_workers=4,
                  allow_patterns=["*.json","*.safetensors","*.txt","*.jinja","*.py"])
tot=0
for f in glob.glob(dst+"/**/*", recursive=True):
    if os.path.isfile(f):
        tot+=os.path.getsize(f)
        if f.endswith(".safetensors"):
            try:
                fd=os.open(f, os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
            except OSError: pass
print("INT8_DL_OK %.1fs bytes %d (%.1f GiB)" % (time.time()-t0, tot, tot/2**30))
PY
say "rc=$?"; mon
