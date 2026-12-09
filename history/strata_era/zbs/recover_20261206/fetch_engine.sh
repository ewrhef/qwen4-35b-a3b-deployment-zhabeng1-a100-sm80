#!/bin/bash
# engine component lives under release tag v0.2.26 (per strata-feed.json), not v0.2.27
set -u
D=/opt/dl; mkdir -p "$D"; cd "$D" || exit 1
LOG=/data/logs/fetch_official.log
say(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$LOG"; }
# wait for AppImage to finish (max 180 s) so we keep one download at a time
for i in $(seq 1 60); do
  if [ -f /opt/dl/Strata-0.2.27-linux-x86_64.AppImage ] || ! pgrep -f "Strata-0.2.27-linux-x86_64.AppImag[e]" >/dev/null; then break; fi
  sleep 3
done
N=strata-q4-lite-0.1.74-linux-x86_64-cuda-cuda12.tar.gz
S=7aeaccedbf7bae025bdebfabde204957a2817adccb68bd4b9a2a710f2114567e
SZ=994779817
U=https://gh-proxy.com/https://github.com/Niko1221/Strata/releases/download/v0.2.26/$N
if [ -f "$N" ] && [ "$(sha256sum "$N" | cut -d' ' -f1)" = "$S" ]; then say "OK cached $N"; else
  rm -f "$N.part"
  say "GET $N from v0.2.26"
  if curl -fL --connect-timeout 20 --speed-limit 1024 --speed-time 90 --retry 2 -o "$N.part" "$U" >>"$LOG" 2>&1; then
    got=$(sha256sum "$N.part" | cut -d' ' -f1)
    if [ "$got" = "$S" ] && [ "$(stat -c%s "$N.part")" = "$SZ" ]; then mv "$N.part" "$N"; say "OK $N"; else say "FAIL sha/size got=$got"; fi
  else say "FAIL curl $N"; fi
fi
# re-verify the two that already succeeded
for spec in "strata-control-<IP>-linux-x86_64.tar.gz 688077849b461c09fa8b0518ea5f19de28457af5a11cb88fc64f418411988cb7" \
            "Strata-0.2.27-linux-x86_64.AppImage c89b19bfb7381e832d86ea529c288b9a39a420c9c287ef94795dc0c7f05fa532"; do
  set -- $spec; [ -f "$1" ] && { [ "$(sha256sum "$1" | cut -d' ' -f1)" = "$2" ] && say "VERIFY OK $1" || say "VERIFY BAD $1"; }
done
ls -la "$D" | tee -a "$LOG"
echo "ALLDONE $(date -u +%H:%M:%S)" >> "$LOG"
