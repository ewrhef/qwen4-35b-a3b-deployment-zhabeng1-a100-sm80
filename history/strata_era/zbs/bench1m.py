import json, time, urllib.request
URL = "http://127.0.0.1:8000/v1/chat/completions"
N = 1000000
text = ("The quick brown fox jumps over the lazy dog. " * (N // 9 + 1))[: N * 6]
body = json.dumps({
    "model": "qwen4",
    "messages": [{"role": "user", "content": text + "\nReply with OK."}],
    "max_tokens": 8,
    "temperature": 0,
    "stream": False,
    "cache_prompt": False,
}).encode()
print("request_bytes", len(body), flush=True)
t0 = time.time()
req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
try:
    with urllib.request.urlopen(req, timeout=900) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    tm = data.get("timings", {})
    print(json.dumps({
        "wall_s": round(dt, 2),
        "prompt_n": tm.get("prompt_n"),
        "prompt_ms": tm.get("prompt_ms"),
        "prompt_tps": tm.get("prompt_per_second"),
        "pred_n": tm.get("predicted_n"),
        "pred_tps": tm.get("predicted_per_second"),
    }), flush=True)
except Exception as e:
    print("ERR", repr(e), "after", round(time.time() - t0, 2), flush=True)
