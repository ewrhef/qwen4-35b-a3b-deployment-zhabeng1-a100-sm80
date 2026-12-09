#!/bin/bash
# Qwen4 release watcher: run qwen4_check.sh every INTERVAL seconds (default 600).
# Exits 0 as soon as a HIT line appears, so the harness/job gets notified.
set -u
DIR=$(cd "$(dirname "$0")" && pwd)
INTERVAL="${INTERVAL:-600}"
LOGF="${QWEN4_LOG:-/data/logs/qwen4_watch.log}"
MAX_HOURS="${MAX_HOURS:-168}"
mkdir -p "$(dirname "$LOGF")" 2>/dev/null || true
if ! mkdir /tmp/qwen4_watch.lock 2>/dev/null; then
  echo "qwen4_watch already running" >&2
  exit 0
fi
trap 'rmdir /tmp/qwen4_watch.lock 2>/dev/null' EXIT
END=$(( $(date +%s) + MAX_HOURS*3600 ))
while [ "$(date +%s)" -lt "$END" ]; do
  OUT=$(bash "$DIR/qwen4_check.sh" 2>&1)
  printf '[%s] %s\n' "$(date -u +%FT%TZ)" "$(printf '%s' "$OUT" | tr '\n' ' ')" >> "$LOGF"
  if printf '%s\n' "$OUT" | grep -q '^HIT'; then
    printf '=== RELEASE_DETECTED %s ===\n%s\n' "$(date -u +%FT%TZ)" "$OUT" >> "$LOGF"
    exit 0
  fi
  sleep "$INTERVAL"
done
printf '=== WATCH_TIMEOUT %s ===\n' "$(date -u +%FT%TZ)" >> "$LOGF"
exit 0
