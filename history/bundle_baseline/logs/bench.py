#!/usr/bin/env python3
"""Bench harness for the test engine on 127.0.0.1:8080."""
import json, sys, time, threading, urllib.request

URL = "http://127.0.0.1:8080/v1/chat/completions"

def post(body, timeout=3600):
    data = json.dumps(body).encode()
    req = urllib.request.Request(URL, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read()
        dt = time.time() - t0
        d = json.loads(raw)
        u = d.get("usage") or {}
        ch = (d.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        return dict(ok=True, wall=round(dt, 2), prompt=u.get("prompt_tokens"),
                    completion=u.get("completion_tokens"), finish=ch.get("finish_reason"),
                    content_len=len(msg.get("content") or ""))
    except Exception as e:
        return dict(ok=False, wall=round(time.time() - t0, 2), err=str(e)[:300])

def load(p):
    return json.load(open(p))

def short_body():
    return {"model": "qwen4-35b-a3b-ud-q4_k_xl",
            "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
            "max_tokens": 32, "temperature": 0, "stream": False, "loop_passes": 2}

def vary(body, salt):
    b = json.loads(json.dumps(body))
    c = b["messages"][0]["content"]
    b["messages"][0]["content"] = f"[lane {salt}] " + c
    return b

def main():
    mode = sys.argv[1]
    if mode == "short":
        print(json.dumps({"mode": mode, **post(short_body())})); return
    if mode in ("180k", "180k_l1"):
        f = "/tmp/p180_long_l2.json" if mode == "180k" else "/tmp/p180_long_l1.json"
        print(json.dumps({"mode": mode, **post(load(f))})); return
    if mode == "1m":
        print(json.dumps({"mode": mode, **post(load("/tmp/p1m_l2.json"))})); return
    if mode.startswith("4x180k"):
        base = load("/tmp/p180_long_l2.json")
        if mode.endswith("_l1"):
            base["loop_passes"] = 1
        res = [None] * 4
        def w(i):
            res[i] = post(vary(base, i))
        ths = [threading.Thread(target=w, args=(i,)) for i in range(4)]
        t0 = time.time()
        for t in ths: t.start()
        for t in ths: t.join()
        print(json.dumps({"mode": mode, "wall": round(time.time() - t0, 2), "lanes": res}))
        return
    print(json.dumps({"error": "unknown mode " + mode}))

main()
