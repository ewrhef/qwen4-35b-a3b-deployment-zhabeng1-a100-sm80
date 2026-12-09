#!/bin/bash
set -u
D=/data/control/DELTA_R4
rm -rf $D; mkdir -p $D/{ops,patches,scripts,logs,evidence,docs}
cp /opt/qwen4_sm80_ops_v4.cu $D/ops/
cp /opt/qwen4_sm80_ops_v4.so $D/ops/ 2>/dev/null || true
cp /opt/sglang_a100/patch_hc_combine.py $D/patches/
cp /opt/sglang_a100/patch_hc_mix_det.py $D/patches/
cp /opt/sglang_a100/patch_index_qk.py $D/patches/
cp /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/hyperconnection.py $D/patches/hyperconnection.py.patched
cp /opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/hc_mix.py $D/patches/hc_mix.py.patched
cp /opt/sglang_a100/{r5_driver.sh,r6a_driver.sh,revert_index_qk.sh,analyze_prof2.py,analyze_prof3.py,analyze_prof4.py,analyze_prof5.py,test_hc_combine.py,test_hc_combine_prof.py,test_hc_mix_prof.py,serve_r3.sh,k2r.sh} $D/scripts/ 2>/dev/null
cp /data/logs/{r5_driver.out,perf_r5.json,quality_r5.txt,det_r5_c1.json,det_r5_c2.json,r6a_driver.out,perf_r6a.json,quality_r6a.txt,revert_index_qk.out,perf_r5d.json} $D/logs/ 2>/dev/null
/opt/sglang-venv/bin/python /opt/sglang_a100/analyze_prof4.py > $D/evidence/trace_aggregate_r5.txt 2>&1
/opt/sglang-venv/bin/python /opt/sglang_a100/analyze_prof3.py > $D/evidence/trace_aggregate_r5_hc.txt 2>&1
grep -E "ALL_BITWISE|equal=|max\|dlogp\|" /data/logs/r5_driver.out > $D/evidence/det_r5_summary.txt 2>/dev/null
grep -E "quantized|KV Cache is allocated|max_total_num_tokens" /data/logs/sglang_r5a.log > $D/evidence/startup_r5a.txt 2>/dev/null
cp /data/control/DELTA_R4_docs/*.md $D/docs/ 2>/dev/null || true
cd $D && find . -type f | sort > FILELIST.txt
sha256sum $(find . -type f -name "*.cu" -o -name "*.so" -o -name "*.py") 2>/dev/null > MANIFEST.sha256
cd /data/control && tar czf /data/control/DELTA_R4_20261207.tar.gz DELTA_R4
ls -l /data/control/DELTA_R4_20261207.tar.gz; find $D -type f | wc -l
