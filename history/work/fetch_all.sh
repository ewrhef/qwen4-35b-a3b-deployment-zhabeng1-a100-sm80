#!/bin/bash
set -u
D=/opt/dl; mkdir -p "$D"; cd "$D" || exit 1
L=/data/logs/fetch_v0228.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" >>"$L"; }
say "START"

get(){ # url sha size name
  local u="$1" s="$2" sz="$3" n="$4"
  if [ -f "$n" ] && [ "$(sha256sum "$n"|cut -d' ' -f1)" = "$s" ]; then say "OK cached $n"; return 0; fi
  rm -f "$n.part"
  say "GET $n ($((sz/1048576)) MiB)"
  if ! curl -fL --connect-timeout 20 --speed-limit 1024 --speed-time 120 --retry 3 --retry-delay 2 -o "$n.part" "$u" >>"$L" 2>&1; then
    say "FAIL curl $n"; return 1; fi
  local got; got=$(sha256sum "$n.part"|cut -d' ' -f1)
  if [ "$got" != "$s" ]; then say "FAIL sha $n got=$got"; return 1; fi
  if [ "$sz" != "0" ] && [ "$(stat -c%s "$n.part")" != "$sz" ]; then say "FAIL size $n"; return 1; fi
  mv "$n.part" "$n"; say "OK $n $(stat -c%s "$n")"
}

R=https://github.com/Niko1221/Strata/releases/download/v0.2.28
engine_n=strata-q4-lite-<IP>-linux-x86_64-cuda-cuda12.tar.gz
engine_s=402da75673739fbf15d729e980916a20f42b21fada091a20e0eca1ac2b1aeaae
engine_z=1056982580
ctl_n=strata-control-<IP>-linux-x86_64.tar.gz
ctl_s=f642c09664d6fc4fb8cfea597d933537c5cfc0626ac410881b36f1399ae4998b
ctl_z=96533474

rc=0
get "$R/$engine_n" "$engine_s" "$engine_z" "$engine_n" || rc=1
get "$R/$ctl_n"    "$ctl_s"    "$ctl_z"    "$ctl_n"    || rc=1
# terminal source (repo tag) via codeload
src_n=terminal-v0228.tar.gz
if [ ! -s "$src_n" ]; then
  say "GET $src_n"
  curl -fL --connect-timeout 20 --speed-limit 1024 --speed-time 120 --retry 3 -o "$src_n.part" \
    "https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/v0.2.28" >>"$L" 2>&1 && mv "$src_n.part" "$src_n" && say "OK $src_n $(stat -c%s "$src_n")" || { say "FAIL $src_n"; rc=1; }
fi
# loop adapter
mkdir -p /opt/models/qwen4-strata
LAD=/opt/models/qwen4-strata/Qwen4-35B-A3B-Loop.safetensors
if [ -f "$LAD" ] && [ "$(sha256sum "$LAD"|cut -d' ' -f1)" = "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2" ]; then
  say "OK cached loop"
else
  say "GET loop adapter"
  curl -fL --connect-timeout 20 --speed-limit 1024 --speed-time 120 --retry 3 -o "$LAD.part" \
    "https://hf-mirror.com/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-Loop.safetensors?download=true" >>"$L" 2>&1 \
  && { s=$(sha256sum "$LAD.part"|cut -d' ' -f1); if [ "$s" = "072faae7c344eaa807fa19c0e6c2a1d87bec7503452f5403be75d05e2210b7f2" ]; then mv "$LAD.part" "$LAD"; say "OK loop"; else say "FAIL loop sha $s"; rc=1; fi; } || { say "FAIL loop"; rc=1; }
fi
sync; say "DONE rc=$rc"; ls -l "$D" >>"$L"
echo "FETCH_RC=$rc" > /data/logs/fetch_v0228.done
