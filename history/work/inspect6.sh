set +e
echo "=== /opt/models ==="; ls -la /opt/models
echo "=== loop3 config loop fields ==="; python3 -c "
import json;d=json.load(open('/opt/models/qwen4-int8-loop3/config.json'));print(json.dumps({k:v for k,v in d.items() if 'loop' in k.lower() or k in ('num_hidden_layers','num_experts','hidden_size','num_experts_per_tok','vocab_size','torch_dtype','quantization_config')},ensure_ascii=False)[:1500])"
echo "=== loop3 symlink? ==="; ls -l /opt/models/qwen4-int8-loop3/model-w8a8-00001.safetensors
echo "=== adapter ==="; ls -la /opt/sglang-loopus/adapter/ /opt/sglang-loopus 2>/dev/null | head -20
echo "=== determinism arg ==="; grep -n "enable-deterministic-inference\|enable_deterministic_inference" /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/server_args.py | head -10
echo "=== loop K env ==="; grep -rn "SGLANG_QWEN4_LOOP_K" /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/*.py | head -5
echo "=== measure.py head ==="; head -40 /opt/sglang_a100/measure.py
