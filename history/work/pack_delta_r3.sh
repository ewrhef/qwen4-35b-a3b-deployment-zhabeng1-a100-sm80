#!/bin/bash
set -eu
OUT=/data/control/DELTA_R3
rm -rf "$OUT"; mkdir -p "$OUT"/{ops,quant,patches,scripts,logs,evidence,docs,src}
A=/opt/sglang_a100
S=/opt/sglang-venv/lib/python3.11/site-packages/sglang

cp "$A"/qwen4_sm80_ops_v4.cu "$OUT"/ops/
cp /opt/qwen4_sm80_ops_v4.so "$OUT"/ops/
cp "$A"/test_v3.py "$A"/test_v3_big.py "$A"/test_dense_perf.py "$A"/test_lmhead_f32.py "$A"/test_topk_wire.py "$A"/test_hc.py "$A"/test_hc_graph.py "$OUT"/ops/ 2>/dev/null || true

cp "$S"/srt/models/qwen4_fast_int8.py "$OUT"/quant/
cp "$A"/qwen4_fast_int8.py "$OUT"/quant/qwen4_fast_int8.src.py 2>/dev/null || true

cp "$A"/patch_qsa_det_topk.py "$A"/patch_moe_v3_smallm.py "$A"/patch_port_fast_int8.py \
   "$A"/patch_hc.py "$A"/patch_hc_kernel.py "$A"/patch_hc2.py "$A"/patch_hc3.py "$OUT"/patches/ 2>/dev/null || true

cp "$S"/srt/layers/attention/qsa/kernel.py "$OUT"/patches/kernel.py.r3
cp "$S"/srt/layers/quantization/w8a8_int8.py "$OUT"/patches/w8a8_int8.py.r3
cp "$S"/srt/models/qwen4_loopus_port.py "$OUT"/patches/qwen4_loopus_port.py.r3
cp "$S"/kernels/ops/gemm/hc_mix.py "$OUT"/patches/hc_mix.py.r3 2>/dev/null || true
cp "$S"/layers/hyperconnection.py "$OUT"/patches/hyperconnection.py.r3 2>/dev/null || true

cp "$A"/serve_r3.sh "$A"/k2r.sh "$OUT"/scripts/
cp "$A"/det_cmp_all.py "$A"/det_dump_all.py "$A"/run_quality_16.py "$A"/bench_prefill_exact.py \
   "$A"/multimodal_verify.py "$A"/perf_probe2.py "$OUT"/scripts/

cp /data/logs/sglang_r3*.log "$OUT"/logs/ 2>/dev/null || true
cp /data/logs/quality_k2_sglang.json /data/logs/multimodal_verified.json \
   /data/logs/bench_prefill_exact.json /data/logs/perf_probe2.json "$OUT"/logs/ 2>/dev/null || true
cp /data/logs/prefill1m_r3b.out /data/logs/prefill1m_r3c.out /data/logs/det_r3_cold1.json /data/logs/det_r3_cold2.json "$OUT"/logs/ 2>/dev/null || true
cp /data/logs/c4c8b.out /data/logs/pwr_decode.txt /data/logs/det_r3_d1a.json /data/logs/det_r3_d1b.json "$OUT"/logs/ 2>/dev/null || true
cp /data/logs/c4c8b.out /data/logs/pwr_decode.txt "$OUT"/evidence/ 2>/dev/null || true
cp /data/logs/det_r3_d1a.json "$OUT"/logs/ 2>/dev/null || true
cp /data/logs/quality_k2_sglang.json "$OUT"/evidence/quality_16.json 2>/dev/null || true
cp /data/logs/multimodal_verified.json "$OUT"/evidence/multimodal.json 2>/dev/null || true

cp /opt/sglang_a100/README_R3.md "$OUT"/docs/ 2>/dev/null || true
cp /data/control/DELTA_R3_docs/*.md "$OUT"/docs/ 2>/dev/null || true

cd /data/control
find DELTA_R3 -type f | sort | xargs sha256sum > DELTA_R3/MANIFEST.sha256
tar czf /data/control/DELTA_R3_20261207.tar.gz DELTA_R3
ls -l /data/control/DELTA_R3_20261207.tar.gz
du -sh DELTA_R3
