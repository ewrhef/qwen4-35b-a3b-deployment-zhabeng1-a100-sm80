#!/bin/bash
# 2026-12-06 recover official Strata v0.2.27 components; hashes from strata-feed.json / SHA256SUMS.txt
set -u
D=/opt/dl
mkdir -p "$D" || exit 1
cd "$D" || exit 1
GP=https://gh-proxy.com/https://github.com/Niko1221/Strata/releases/download/v0.2.27
LOG=/data/logs/fetch_official.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }

get(){ # name sha size(0=skip)
  local n="$1" s="$2" sz="$3"
  if [ -f "$n" ]; then
    if [ "$(sha256sum "$n" | cut -d' ' -f1)" = "$s" ]; then say "OK cached $n"; return 0; fi
    say "cached $n bad sha, refetch"; rm -f "$n"
  fi
  rm -f "$n.part"
  say "GET $n"
  if ! curl -fL --connect-timeout 20 --speed-limit 1024 --speed-time 90 --retry 2 -o "$n.part" "$GP/$n" >>"$LOG" 2>&1; then
    say "FAIL curl $n"; return 1
  fi
  local got; got=$(sha256sum "$n.part" | cut -d' ' -f1)
  if [ "$got" != "$s" ]; then say "FAIL sha $n got=$got want=$s"; return 1; fi
  if [ "$sz" != "0" ] && [ "$(stat -c%s "$n.part")" != "$sz" ]; then say "FAIL size $n"; return 1; fi
  mv "$n.part" "$n"
  say "OK $n $(stat -c%s "$n") B"
}

rc=0
get strata-q4-lite-0.1.74-linux-x86_64-cuda-cuda12.tar.gz \
    7aeaccedbf7bae025bdebfabde204957a2817adccb68bd4b9a2a710f2114567e 994779817 || rc=1
get strata-control-<IP>-linux-x86_64.tar.gz \
    688077849b461c09fa8b0518ea5f19de28457af5a11cb88fc64f418411988cb7 96461535 || rc=1
get Strata-0.2.27-linux-x86_64.AppImage \
    c89b19bfb7381e832d86ea529c288b9a39a420c9c287ef94795dc0c7f05fa532 0 || rc=1
say "DONE rc=$rc"
echo "FETCH_RC=$rc" > /data/logs/fetch_official.done
