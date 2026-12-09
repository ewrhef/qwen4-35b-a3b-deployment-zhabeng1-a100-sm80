#!/bin/bash
# T29：生成 SUMMARY.md 并打结果包（不含 npz/原始 trace/权重/密钥）
R=/data/zb1/results/ITER_01; PY=/opt/sglang-venv/bin/python
$PY - <<'EOF'
import json, glob, os
R = "/data/zb1/results/ITER_01"
L = ["# ZB1_ITER_01 结果汇总", "", "| 档 | verdict | 生效 | c1 | c1_30k | c16 | c32 | prefill8k | mt_t2(s) | accept c1/c16 | dNLL vs ref | top1 | vs_base |", "|" + "---|" * 13]
for d in sorted(glob.glob(R + "/runs/*")):
    p = d + "/summary.json"
    if not os.path.exists(p): continue
    s = json.load(open(p)); h = s.get("headline") or {}; k = s.get("kl") or {}
    f = lambda x: "" if x is None else (f"{x:.1f}" if isinstance(x, float) else str(x))
    L.append(f"| {s['tag']} | {s['verdict']} | {s.get('active')} | {f(h.get('c1_short_tps'))} | {f(h.get('c1_30k_tps'))} | {f(h.get('c16_tps'))} | {f(h.get('c32_tps'))} | {f(h.get('prefill_8k_tps'))} | {f(h.get('mt_ttft_t2_s'))} | {f(h.get('accept_len_c1'))}/{f(h.get('accept_len_c16'))} | {f(k.get('dnll'))} | {f(k.get('top1_agree'))} | {json.dumps(s.get('vs_base'), ensure_ascii=False)} |")
L += ["", "## 任务状态", ""]
for p in sorted(glob.glob(R + "/T*.json")):
    j = json.load(open(p)); L.append(f"- {j['task']} {j.get('status')} {j.get('title')} — {j.get('note','')}")
open(R + "/SUMMARY.md", "w").write("\n".join(L)); print("\n".join(L[:60]))
EOF
cp /data/zb1/snap/manifest.sha256 /data/zb1/snap/pip_freeze.txt $R/ 2>/dev/null
cd /data/zb1 && tar --exclude='*.npz' --exclude='*.pt.trace.json*' --exclude='*.safetensors' -czf ZB1_RESULT_01.tar.gz results/ITER_01 logs final_candidates final.env 2>/dev/null
sha256sum ZB1_RESULT_01.tar.gz | tee ZB1_RESULT_01.tar.gz.sha256
echo "{\"result_tar_sha256\":\"$(cut -d' ' -f1 ZB1_RESULT_01.tar.gz.sha256)\"}" > $R/pack_metrics.json
ls -lh ZB1_RESULT_01.tar.gz
