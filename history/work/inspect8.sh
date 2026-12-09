set +e
echo "=== mtp in int8 model ==="; ls /opt/models/qwen4-int8-loop/ | grep -i mtp; python3 -c "
import json;c=json.load(open('/opt/models/qwen4-int8-loop/config.json'));tc=c['text_config']
print('num_nextn_predict_layers:',tc.get('num_nextn_predict_layers'),'mtp keys:',[k for k in tc if 'mtp' in k.lower() or 'nextn' in k.lower()])
print('qsa/idx:',[k for k in tc if 'index' in k.lower() or 'qsa' in k.lower() or 'sparse' in k.lower()][:12])"
echo "=== qwen4-sgl dirs ==="; ls -la /opt/models/qwen4-sgl/; for d in /opt/models/qwen4-sgl/*/; do echo "--- $d"; ls "$d" | head -6; du -sh "$d"; done
echo "=== quality set ==="; ls -la /data/control/post_recover_20261206/quality_loop3.json 2>/dev/null; head -c 600 /data/control/post_recover_20261206/quality_loop3.json 2>/dev/null
echo; echo "=== eval_set.py ==="; ls -la /opt/sglang_a100/eval* /opt/eval* 2>/dev/null; find /data -maxdepth 3 -name "*eval*" 2>/dev/null | head
echo "=== mtp files anywhere ==="; find /opt/models -maxdepth 2 -iname "*mtp*" 2>/dev/null | head
