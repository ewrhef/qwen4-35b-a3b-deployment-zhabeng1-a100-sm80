#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
TSV="$ROOT/FILES.tsv"
[ -f "$TSV" ] || { echo "missing $TSV" >&2; exit 1; }

echo "=== [1/6] Installing V10 payload files from FILES.tsv ==="
while IFS=$'\t' read -r target mode category sha src; do
  [ -n "${target:-}" ] || continue
  source="$ROOT/$src"
  if [ ! -f "$source" ]; then
    echo "MISSING payload: $src" >&2
    exit 1
  fi
  if [ -e "$target" ] && [ ! -e "$target.bak.v10" ]; then
    cp -a "$target" "$target.bak.v10" 2>/dev/null || true
  fi
  install -D -m "$mode" "$source" "$target"
done < "$TSV"
echo "Payload files installed."

echo "=== [2/6] Verifying LoopUS adapter & applying qwen4_exp.py + serving_chat.py hooks ==="
mkdir -p /opt/sglang-loopus/adapter
if [ ! -f /opt/sglang-loopus/adapter/loopus_adapter.pt ] && [ -f /data/a100_qwen4_snapshot/loopus_adapter.pt ]; then
  cp -a /data/a100_qwen4_snapshot/loopus_adapter.pt /opt/sglang-loopus/adapter/loopus_adapter.pt
fi
[ -f /opt/sglang-loopus/adapter/loopus_adapter.pt ] || {
  echo "[WARN] /opt/sglang-loopus/adapter/loopus_adapter.pt missing! Copy from old_handoff_sglang_a100 before booting!" >&2
}

/opt/sglang-venv/bin/python /opt/sglang_a100/apply_loopus_port.py \
  --sglang_dir /opt/sglang-venv/lib/python3.11/site-packages/sglang

if [ -d /opt/models/qwen4-int8-loop2 ] && [ -f /opt/models/qwen4-int8-loop2/tokenizer-compat/chat_template.jinja ]; then
  ln -sf tokenizer-compat/chat_template.jinja /opt/models/qwen4-int8-loop2/chat_template.jinja
  echo "Linked /opt/models/qwen4-int8-loop2/chat_template.jinja"
fi

echo "=== [3/6] Applying idempotent pending-ring fix (#51009/#54413) ==="
/opt/sglang-venv/bin/python /opt/sglang_a100/patch_ring_v10.py

echo "=== [4/6] Compiling /opt/qwen4_sm80_ops_v10.so ==="
/usr/local/cuda-12.8/bin/nvcc -O3 -arch=sm_80 --expt-relaxed-constexpr \
  -shared -Xcompiler -fPIC \
  /opt/sglang_a100/qwen4_sm80_ops_v10.cu \
  -o /opt/qwen4_sm80_ops_v10.so.tmp
mv -f /opt/qwen4_sm80_ops_v10.so.tmp /opt/qwen4_sm80_ops_v10.so
ln -sf /opt/qwen4_sm80_ops_v10.so /opt/qwen4_sm80_ops_v8.so
ls -lh /opt/qwen4_sm80_ops_v10.so

echo "=== [5/6] Syntax checking patched Python files ==="
/opt/sglang-venv/bin/python -m py_compile \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/hyperconnection.py \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/w8a8_int8.py \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_humming_moe.py \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_loopus_port.py \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_exp.py \
  /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/entrypoints/openai/serving_chat.py

echo "=== [6/6] APPLY_V10_OK! Next: run offline tests & probe_humming_sm80.py ==="
