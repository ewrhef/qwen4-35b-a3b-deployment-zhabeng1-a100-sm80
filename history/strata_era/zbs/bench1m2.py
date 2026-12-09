import json, time, urllib.request
BASE = "http://127.0.0.1:8000"
sentence = "The quick brown fox jumps over the lazy dog. "
chars = 4_200_000
text = (sentence * (chars // len(sentence) + 1))[:chars]
tok = json.loads(urllib.request.urlopen(urllib.request.Request(
    BASE + "/tokenize", data=json.dumps({"content": text}).encode(),
    headers={"Content-Type": "application/json"}), timeout=120).read())
n_tok = len(tok.get("tokens", []))
print("chars", len(text), "tokens", n_tok, flush=True)
limit = 1040000
if n_tok > limit:
    ratio = limit / n_tok * 0.98
    text = text[: int(len(text) * ratio)]
    tok = json.loads(urllib.request.urlopen(urllib.request.Request(
        BASE + "/tokenize", data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"}), timeout=120).read())
    n_tok = len(tok.get("tokens", []))
    print("adjusted chars", len(text), "tokens", n_tok, flush=True)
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
req = urllib.request.Request(BASE + "/v1/chat/completions", data=body,
                             headers={"Content-Type": "application/json"})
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
