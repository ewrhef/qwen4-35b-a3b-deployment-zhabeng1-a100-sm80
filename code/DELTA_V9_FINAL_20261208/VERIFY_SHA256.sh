#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
fail=0
while IFS=$'\t' read -r target mode category sha src; do
  [ -n "${target:-}" ] || continue
  actual=$(sha256sum "$src" | awk '{print $1}')
  if [ "$actual" != "$sha" ]; then
    echo "BAD $src expected=$sha actual=$actual"
    fail=1
  else
    echo "OK  $src"
  fi
done < FILES.tsv
[ "$fail" -eq 0 ] && echo "VERIFY_OK" || { echo "VERIFY_FAILED"; exit 1; }
