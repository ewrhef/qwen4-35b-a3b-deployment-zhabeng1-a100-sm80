set +e
echo "=== sanity chat ==="
curl -s -m 120 -X POST http://127.0.0.1:30000/v1/chat/completions -H 'Content-Type: application/json' \
 -d '{"model":"qwen4","messages":[{"role":"user","content":"用一句话说明为什么 1+1=2。"}],"max_tokens":120,"temperature":0}' \
 | python3 -c "import sys,json;d=json.load(sys.stdin);m=d['choices'][0]['message'];print('CONTENT:',(m.get('content') or '')[:300]);print('REASON:',(m.get('reasoning_content') or '')[:200]);print('USAGE:',d.get('usage'))"
echo "=== bench ==="
cd /opt/sglang_a100
timeout 240 /opt/sglang-venv/bin/python measure.py --base http://127.0.0.1:30000 --model qwen4 --tag k2_first \
  --prefill 2000 8192 16000 --prefill-reps 1 --decode 256 --decode-reps 2 --decode-ctx 8192 \
  --conc 4 16 --conc-prompt 8192 --conc-tokens 128 2>&1 | tail -40
