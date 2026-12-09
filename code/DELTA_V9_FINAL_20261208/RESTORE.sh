#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
TSV="$ROOT/FILES.tsv"
[ -f "$TSV" ] || { echo "missing $TSV"; exit 1; }

while IFS=$'\t' read -r target mode category sha src; do
  [ -n "${target:-}" ] || continue
  backup="$target.bak.delta_v8_20261208"
  if [ -f "$backup" ]; then
    install -D -m "$(stat -c '%a' "$backup")" "$backup" "$target"
    echo "restored: $target"
  else
    echo "no-backup (left as-is): $target"
  fi
done < "$TSV"
echo "RESTORE_DONE"
