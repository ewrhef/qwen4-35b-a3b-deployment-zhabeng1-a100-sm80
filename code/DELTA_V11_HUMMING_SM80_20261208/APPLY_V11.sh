#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
TSV="$ROOT/FILES.tsv"
[ -f "$TSV" ] || { echo "missing $TSV" >&2; exit 1; }

echo "=== [1/7] Installing V11 + Humming SM80 payload files from FILES.tsv ==="
while IFS=$'	' read -r target mode category sha src; do
  [ -n "${target:-}" ] || continue
  source="$ROOT/$src"
  if [ ! -f "$source" ]; then
    echo "MISSING payload: $src" >&2
    exit 1
  fi
  if [ -e "$target" ] && [ ! -e "$target.bak.v11" ]; then
    cp -a "$target" "$target.bak.v11" 2>/dev/null || true
  fi
  install -D -m "$mode" "$source" "$target"
done < "$TSV"
echo "Payload files installed."

echo "=== [2/7] Preparing persistent /data/humming_cache & /data/control ==="
mkdir -p /data/humming_cache /data/control /opt/logs
chmod 755 /data/humming_cache /data/control

echo "=== [3/7] Verifying LoopUS adapter & applying qwen4_exp.py + serving_chat.py hooks ==="
mkdir -p /opt/sglang-loopus/adapter
if [ ! -f /opt/sglang-loopus/adapter/loopus_adapter.pt ] && [ -f /data/a100_qwen4_snapshot/loopus_adapter.pt ]; then
  cp -a /data/a100_qwen4_snapshot/loopus_adapter.pt /opt/sglang-loopus/adapter/loopus_adapter.pt
fi
[ -f /opt/sglang-loopus/adapter/loopus_adapter.pt ] || {
  echo "[WARN] /opt/sglang-loopus/adapter/loopus_adapter.pt missing!" >&2
}

/opt/sglang-venv/bin/python /opt/sglang_a100/apply_loopus_port.py   --sglang_dir /opt/sglang-venv/lib/python3.11/site-packages/sglang

if [ -d /opt/models/qwen4-int8-loop2 ] && [ -f /opt/models/qwen4-int8-loop2/tokenizer-compat/chat_template.jinja ]; then
  ln -sf tokenizer-compat/chat_template.jinja /opt/models/qwen4-int8-loop2/chat_template.jinja
  echo "Linked /opt/models/qwen4-int8-loop2/chat_template.jinja"
fi

echo "=== [4/7] Applying idempotent pending-ring fix (#51009/#54413) ==="
/opt/sglang-venv/bin/python /opt/sglang_a100/patch_ring_v10.py

echo "=== [5/7] Compiling /opt/qwen4_sm80_ops_v11.so + compat symlinks ==="
CU_SRC=/opt/sglang_a100/qwen4_sm80_ops_v11.cu
[ -f "$CU_SRC" ] || CU_SRC=/opt/sglang_a100/qwen4_sm80_ops_v10.cu
/usr/local/cuda-12.8/bin/nvcc -O3 -arch=sm_80 --expt-relaxed-constexpr   -shared -Xcompiler -fPIC   "$CU_SRC"   -o /opt/qwen4_sm80_ops_v11.so.tmp
mv -f /opt/qwen4_sm80_ops_v11.so.tmp /opt/qwen4_sm80_ops_v11.so
ln -sf /opt/qwen4_sm80_ops_v11.so /opt/qwen4_sm80_ops_v10.so
ln -sf /opt/qwen4_sm80_ops_v11.so /opt/qwen4_sm80_ops_v8.so
ls -lh /opt/qwen4_sm80_ops_v11.so

echo "=== [6/7] Syntax checking patched Python files ==="
/opt/sglang-venv/bin/python -m py_compile   /opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py   /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/hyperconnection.py   /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/w8a8_int8.py   /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py   /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_humming_moe.py   /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_loopus_port.py   /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_exp.py   /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/entrypoints/openai/serving_chat.py

echo "=== [7/7] Running V11 CPU unit tests & auditing Humming version ==="
/opt/sglang-venv/bin/python -m unittest /opt/sglang_a100/tests/test_v11_humming_routing.py
bash /opt/sglang_a100/upgrade_humming_sm80.sh

echo "=== APPLY_V11_OK! ==="
echo "Next:"
echo "  1) Optional Humming wheel upgrade: UPGRADE_HUMMING=1 bash /opt/sglang_a100/upgrade_humming_sm80.sh"
echo "  2) 3-min SM80 PK & routing builder: /opt/sglang-venv/bin/python /opt/sglang_a100/probe_humming_sm80.py"
echo "  3) Offline CUDA contracts: /opt/sglang-venv/bin/python /opt/sglang_a100/test_v11_kernels.py /opt/qwen4_sm80_ops_v11.so --require-wrapper"
echo "  4) Snapshot to /data: bash /opt/sglang_a100/snapshot_to_data.sh"
echo "  5) Launch V11 Prod: bash /opt/sglang_a100/serve_v11_humming_prod.sh"
