#!/bin/bash
set -u
cd /data/control
mkdir -p FINAL_DELIVERY/logs FINAL_DELIVERY/scripts FINAL_DELIVERY/patches FINAL_DELIVERY/cuda
cp -f /data/logs/det_F4DA.json /data/logs/det_F4DB.json FINAL_DELIVERY/logs/ 2>/dev/null
cp -f /data/logs/det_G5A.json /data/logs/det_G5B.json FINAL_DELIVERY/logs/ 2>/dev/null
cp -f /data/logs/quality_k2_sglang.json /data/logs/multimodal_verified.json FINAL_DELIVERY/logs/ 2>/dev/null
cp -f /data/logs/bench_prefill_exact.json /data/logs/prefill_4k_warm.json /data/logs/prefill_t2_256_64_128.json FINAL_DELIVERY/logs/ 2>/dev/null
cp -f /data/logs/perf_probe2.json /data/logs/perf_probe_det.json FINAL_DELIVERY/logs/ 2>/dev/null
cp -f /data/logs/dp4a_check.log FINAL_DELIVERY/logs/ 2>/dev/null
for f in final3.out final4.out gdet2.out gdet4.out gdet5.out gdet6.out tier_scan2.out dp4a_check.out fastphase.out qualphase.out final2.out; do
  cp -f /data/logs/$f FINAL_DELIVERY/logs/ 2>/dev/null
done
for f in final3.sh final4.sh gdet.sh gdet2.sh gdet4.sh gdet5.sh gdet6.sh tier_scan2.sh dp4a_check.sh k2r.sh stop_all.sh bench_prefill_exact.py det_dump_all.py det_cmp_all.py perf_probe.py perf_probe2.py multimodal_verify.py run_quality_16.py; do
  cp -f /opt/sglang_a100/$f FINAL_DELIVERY/scripts/ 2>/dev/null
done
cp -f /opt/sglang_a100/qwen4_sm80_ops.cu FINAL_DELIVERY/cuda/ 2>/dev/null
cp -f /opt/qwen4_sm80_ops.so FINAL_DELIVERY/cuda/ 2>/dev/null
cp -f /data/control/moe_cfg/configs/triton_3_8_0/*.json FINAL_DELIVERY/ 2>/dev/null
# regenerate diffs of the three patched sources
SP=/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt
diff -u /data/control/qsa_kernel.py.bak.20261206 $SP/layers/attention/qsa/kernel.py > FINAL_DELIVERY/patches/qsa_kernel.diff 2>/dev/null
diff -u /data/control/qsa_indexer.py.bak.detdecode $SP/layers/attention/qsa/qsa_indexer.py > FINAL_DELIVERY/patches/qsa_indexer_detdecode.diff 2>/dev/null
diff -u /data/control/fused_moe_triton_config.py.bak2 $SP/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py > FINAL_DELIVERY/patches/moe_config.diff 2>/dev/null
diff -u /data/control/model_runner.py.bak.20261207 $SP/model_executor/model_runner.py > FINAL_DELIVERY/patches/model_runner.diff 2>/dev/null
diff -u /data/control/w8a8_int8.py.bak.dp4a $SP/layers/quantization/w8a8_int8.py > FINAL_DELIVERY/patches/w8a8_int8_dp4a.diff 2>/dev/null
cp -f /data/control/*.md FINAL_DELIVERY/ 2>/dev/null
cd /data/control
tar czf FINAL_DELIVERY/BUNDLE_A100_Qwen4_v4_$(date +%Y%m%d).tar.gz -C FINAL_DELIVERY logs scripts patches cuda *.md *.json 2>/dev/null
ls -la FINAL_DELIVERY/BUNDLE_A100_Qwen4_v4_*.tar.gz
echo BUNDLE_DONE
