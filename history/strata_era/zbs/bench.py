import json, time, urllib.request, concurrent.futures, sys
URL = "http://127.0.0.1:8000/v1/chat/completions"

def one(n, max_tokens=64):
    text = ("The quick brown fox jumps over the lazy dog. " * (n // 9 + 1))[: n * 6]
    body = json.dumps({
        "model": "qwen4",
        "messages": [{"role": "user", "content": text + "\nReply with OK."}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.loads(r.read())
    dt = time.time() - t0
    tm = data.get("timings", {})
    print(json.dumps({
        "target": n, "wall_s": round(dt, 3),
        "prompt_n": tm.get("prompt_n"), "prompt_ms": tm.get("prompt_ms"),
        "prompt_tps": tm.get("prompt_per_second"),
        "pred_n": tm.get("predicted_n"), "pred_ms": tm.get("predicted_ms"),
        "pred_tps": tm.get("predicted_per_second"),
    }, ensure_ascii=False), flush=True)

for n in (4000, 16000, 90000):
    try:
        one(n)
    except Exception as e:
        print("ERR", n, repr(e), flush=True)

def conc(i):
    try:
        one(4000, 32)
        return True
    except Exception as e:
        print("CONC_ERR", i, repr(e), flush=True)
        return False

t0 = time.time()
with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
    res = list(ex.map(conc, range(16)))
print("CONC_DONE", sum(res), "/16", "wall_s", round(time.time() - t0, 2), flush=True)
