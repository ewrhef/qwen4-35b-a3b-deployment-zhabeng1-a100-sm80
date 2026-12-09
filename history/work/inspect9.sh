set +e
echo "=== mtp tensors in int8 ==="
python3 - <<'PY'
import json,glob,os
idx=[p for p in glob.glob('/opt/models/qwen4-int8-loop/*.safetensors.index.json')]
print("index files:",idx)
if idx:
    wm=json.load(open(idx[0]))['weight_map']
    ks=[k for k in wm if 'mtp' in k.lower()]
    print("mtp tensor count:",len(ks)); print(ks[:6])
    from collections import Counter
    print(Counter(wm[k] for k in ks))
PY
echo "=== ls shards ==="; ls /opt/models/qwen4-int8-loop/*.safetensors | wc -l; ls -la /opt/models/qwen4-int8-loop/ | grep -v "^l" | head -8
echo "=== spec args ==="; grep -n "speculative-algorithm\|speculative_num_steps\|speculative-eagle-topk\|speculative-num-draft" /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/server_args.py | head -12
echo "=== mtp model file ==="; ls -la /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_exp_mtp.py; head -25 /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_exp_mtp.py
