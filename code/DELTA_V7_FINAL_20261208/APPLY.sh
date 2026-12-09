#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
TSV="$ROOT/FILES.tsv"
[ -f "$TSV" ] || { echo "missing $TSV"; exit 1; }

while IFS=$'\t' read -r target mode category sha src; do
  [ -n "${target:-}" ] || continue
  source="$ROOT/$src"
  if [ ! -f "$source" ]; then
    echo "MISSING payload: $src" >&2
    exit 1
  fi
  if [ -e "$target" ] && [ ! -e "$target.bak.delta_v7_20261208" ]; then
    cp -a "$target" "$target.bak.delta_v7_20261208"
    echo "backup: $target -> $target.bak.delta_v7_20261208"
  fi
  install -D -m "$mode" "$source" "$target"
  echo "installed: $target"
done < "$TSV"

echo "APPLY_OK"
