#!/bin/bash
# Kill SGLang server + children, excluding this shell and its ancestors.
self=$$
par=$PPID
for p in $(pgrep -f "python -m sglang[.]launch_server" 2>/dev/null); do
  [ "$p" = "$self" ] && continue
  [ "$p" = "$par" ] && continue
  kill -TERM "$p" 2>/dev/null
done
sleep 5
for p in $(pgrep -f "sglang::scheduler|sglang::detokenizer|sglang::subprocess" 2>/dev/null); do
  [ "$p" = "$self" ] && continue
  [ "$p" = "$par" ] && continue
  kill -9 "$p" 2>/dev/null
done
sleep 2
echo "stopped"
