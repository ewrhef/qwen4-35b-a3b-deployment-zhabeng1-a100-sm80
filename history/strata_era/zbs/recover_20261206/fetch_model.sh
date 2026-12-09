#!/bin/bash
# 2026-12-06 download Qwen4-35B-A3B assets (UD-Q4_K_XL + PLE shard + MTP + mmproj) with sha256 verify.
# No engines run during this. Two big streams in parallel; small files after. Page cache kept in check.
set -u
M=/opt/models/qwen4-q4
mkdir -p "$M" || exit 1
H=https://hf-mirror.com/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
LOG=/data/logs/fetch_model.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

# background cache/anon monitor: sync + fadvise DONTNEED on the .part files every 20 s
mon(){ while :; do
        sync
        python3 - "$M" <<'PY' 2>/dev/null || true
import os,sys
d=sys.argv[1]
for n in os.listdir(d):
    if n.endswith('.part'):
        p=os.path.join(d,n)
        try:
            fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
        except OSError: pass
PY
        anon=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)
        echo "[$(date -u +%H:%M:%S)] mon anon=$anon" >> "$LOG"
        [ "$anon" -gt 5368709120 ] && echo "ANON_ABOVE_5G" >> "$LOG"
        sleep 20
      done; }

dl(){ # rel sha size
  local r="$1" s="$2" sz="$3" n; n=$(basename "$r")
  if [ -f "$M/$n" ] && [ "$(stat -c%s "$M/$n")" = "$sz" ] && [ "$(sha256sum "$M/$n" | cut -d' ' -f1)" = "$s" ]; then say "OK cached $n"; return 0; fi
  rm -f "$M/$n.part"
  say "GET $n ($((sz/1048576)) MiB)"
  if ! curl -fL --connect-timeout 20 --speed-limit 1024 --speed-time 120 --retry 3 --retry-delay 3 \
        -o "$M/$n.part" "$H/$r?download=true" >>"$LOG" 2>&1; then say "FAIL curl $n"; return 1; fi
  local got; got=$(sha256sum "$M/$n.part" | cut -d' ' -f1)
  if [ "$got" != "$s" ] || [ "$(stat -c%s "$M/$n.part")" != "$sz" ]; then say "FAIL verify $n got=$got"; return 1; fi
  mv "$M/$n.part" "$M/$n"; say "OK $n"
}

mon & MON=$!
trap '[ -n "${MON:-}" ] && kill $MON 2>/dev/null' EXIT
rc=0
# two big streams
dl "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8 24719106144 & P1=$!
dl "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4 11520258240 & P2=$!
wait $P1 || rc=1; wait $P2 || rc=1
# sidecars
dl "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89 2006805984 || rc=1
dl "mmproj-BF16.gguf" db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e 902822144 || rc=1
sync
say "DONE rc=$rc"; ls -l "$M" | tee -a "$LOG"
echo "MODEL_FETCH_RC=$rc" > /data/logs/fetch_model.done
