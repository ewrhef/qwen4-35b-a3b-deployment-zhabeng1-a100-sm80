#!/bin/bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT"
sha256sum -c MANIFEST.sha256
install -D -m 644 "$ROOT/payload/sp/sglang/kernels/ops/gemm/hc_mix.py" "/opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py"
install -D -m 644 "$ROOT/payload/sp/sglang/srt/layers/hyperconnection.py" "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/hyperconnection.py"
install -D -m 644 "$ROOT/payload/sp/sglang/srt/layers/quantization/w8a8_int8.py" "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/w8a8_int8.py"
install -D -m 644 "$ROOT/payload/sp/sglang/srt/models/qwen4_fast_int8.py" "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py"
install -D -m 644 "$ROOT/payload/sp/sglang/srt/layers/attention/qsa/kernel.py" "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qsa/kernel.py"
install -D -m 644 "$ROOT/payload/sp/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py" "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py"
install -D -m 755 "$ROOT/payload/opt/sglang_a100/k2r_v10.sh" "/opt/sglang_a100/k2r_v10.sh"
install -D -m 755 "$ROOT/payload/opt/sglang_a100/serve_v10_fp8_baseline.sh" "/opt/sglang_a100/serve_v10_fp8_baseline.sh"
install -D -m 755 "$ROOT/payload/opt/sglang_a100/serve_v10_peak_fp4.sh" "/opt/sglang_a100/serve_v10_peak_fp4.sh"
install -D -m 644 "$ROOT/payload/opt/sglang_a100/probe_humming_sm80.py" "/opt/sglang_a100/probe_humming_sm80.py"
install -D -m 644 "$ROOT/payload/opt/sglang_a100/autotune_moe_v10.py" "/opt/sglang_a100/autotune_moe_v10.py"
install -D -m 644 "$ROOT/payload/opt/sglang_a100/test_v10_kernels.py" "/opt/sglang_a100/test_v10_kernels.py"
install -D -m 644 "$ROOT/payload/opt/sglang_a100/diag_v10_ground_truth.py" "/opt/sglang_a100/diag_v10_ground_truth.py"
install -D -m 644 "$ROOT/payload/opt/sglang_a100/verify_mtp_equiv.py" "/opt/sglang_a100/verify_mtp_equiv.py"
install -D -m 644 "$ROOT/payload/opt/sglang_a100/bench_v10_all.py" "/opt/sglang_a100/bench_v10_all.py"
install -D -m 644 "$ROOT/payload/opt/sglang_a100/probe_fp4_kv_sm80.py" "/opt/sglang_a100/probe_fp4_kv_sm80.py"
/opt/sglang-venv/bin/python -m py_compile \
  "/opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py" \
  "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/hyperconnection.py" \
  "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/w8a8_int8.py" \
  "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py" \
  "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qsa/kernel.py" \
  "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py" \
  "/opt/sglang_a100/probe_humming_sm80.py" \
  "/opt/sglang_a100/autotune_moe_v10.py" \
  "/opt/sglang_a100/test_v10_kernels.py" \
  "/opt/sglang_a100/diag_v10_ground_truth.py" \
  "/opt/sglang_a100/verify_mtp_equiv.py" \
  "/opt/sglang_a100/bench_v10_all.py" \
  "/opt/sglang_a100/probe_fp4_kv_sm80.py"
echo "HOTFIX_V10_4_OK"
