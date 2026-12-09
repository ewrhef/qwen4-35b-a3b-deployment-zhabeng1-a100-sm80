set +e
for d in qwen4-int8-loop qwen4-int8-loop1 qwen4-int8-loop3; do
  echo "###### $d"
  python3 - <<PY
import json
c=json.load(open('/opt/models/$d/config.json'))
print("keys:", list(c.keys()))
print("layers:", c.get('num_hidden_layers'), "loop_config:", c.get('loop_config'))
print("text_config layers:", (c.get('text_config') or {}).get('num_hidden_layers'))
PY
done
echo "=== prepare_loop_model.py ==="; cat /opt/sglang_a100/prepare_loop_model.py
