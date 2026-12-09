#!/bin/bash
# 2026-12-06 Qwen4 asset preparation: trunk40 view -> pack -> MTP runtime -> expert profile.
# No engines run. aborts if cgroup anon exceeds 8.5 GiB (user rule).
set -u
T=/opt/terminal-src/terminal/tools
M=/opt/models/qwen4-q4
PY=/opt/conda/bin/python3
L=/data/logs/prep.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$L"; }

for i in $(seq 1 900); do [ -f /data/logs/fetch_model.done ] && break; sleep 4; done
if ! grep -q "MODEL_FETCH_RC=0" /data/logs/fetch_model.done 2>/dev/null; then say "ABORT: model fetch not OK"; echo "PREP_RC=2" >/data/logs/prep.done; exit 2; fi
say "model ready: $(ls -1 $M/*.gguf 2>/dev/null | wc -l) gguf"

drop_cache(){ $PY - "$@" <<'PY' 2>/dev/null || true
import os,sys
for p in sys.argv[1:]:
    try:
        fd=os.open(p,os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)
    except OSError: pass
PY
}

run(){ # label cmd...
  local lab="$1"; shift
  say "START $lab"
  setsid "$@" >>"$L" 2>&1 & local pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    local a; a=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)
    if [ "${a:-0}" -gt 9126805504 ]; then
      say "ANON_LIMIT anon=$a (>8.5GiB) killing $lab"
      kill -TERM -"$pid" 2>/dev/null; sleep 3; kill -KILL -"$pid" 2>/dev/null
      return 9
    fi
    sleep 5
  done
  wait "$pid"; local rc=$?
  say "END $lab rc=$rc anon=$(awk '/^anon /{print $2}' /sys/fs/cgroup/memory.stat)"
  return $rc
}

S1=$M/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
TR=$M/qwen4-35b-a3b-trunk40.gguf
PACK=$M/pack-trunk40
MTPG=$M/mtp-Qwen4-35B-A3B-Q8_0.gguf
MTP=$M/mtp-rt
PROF=$M/expert-profile.bin

rc=0
if [ -f "$TR" ] && [ "$(stat -c%s "$TR")" -gt 20000000000 ]; then say "SKIP split (trunk exists $(stat -c%s "$TR"))"; else
  run split $PY "$T/qwen4_split_gguf.py" --gguf "$S1" --out "$TR" || rc=1
fi
if [ -f "$PACK/native_experts.txt" ]; then say "SKIP pack"; elif [ $rc = 0 ]; then run pack $PY "$T/iq_pack.py" --gguf "$TR" --out "$PACK" --compat-bf16 || rc=1; fi
if [ -d "$MTP" ] && [ -n "$(ls -A "$MTP" 2>/dev/null)" ]; then say "SKIP mtp"; elif [ $rc = 0 ]; then run mtp $PY "$T/mtp_qwen4_rt.py" --gguf "$MTPG" --out "$MTP" || rc=1; fi
if [ -f "$PROF" ]; then say "SKIP profile"; elif [ $rc = 0 ]; then run profile $PY "$T/make_profile.py" --no-base --n-layer 40 --n-expert 256 --out "$PROF" || rc=1; fi

if [ $rc = 0 ]; then
  drop_cache "$S1" "$TR" "$MTPG"
  say "ARTIFACTS:"; ls -l "$TR" "$PROF" 2>/dev/null | tee -a "$L"
  ls -l "$PACK" 2>/dev/null | head -8 | tee -a "$L"; echo "native_experts lines=$(wc -l < "$PACK/native_experts.txt" 2>/dev/null)" | tee -a "$L"
  ls -l "$MTP" 2>/dev/null | head -8 | tee -a "$L"
  [ -f "$PACK/tokenizer/tokenizer.json" ] && say "tokenizer OK" || say "WARN tokenizer missing"
fi
say "PREP_DONE rc=$rc"
echo "PREP_RC=$rc" >/data/logs/prep.done
