#!/usr/bin/env python3
"""qwen4_accept.py - acceptance tests for a running engine/qapi.

Usage:
  python3 qwen4_accept.py --base http://127.0.0.1:8000 --model qwen4-27b
  python3 qwen4_accept.py --base https://<GATEWAY_HOST> --model qwen4-27b --deep

Checks: /health, /v1/models, non-stream content, SSE stream + [DONE],
4-way concurrency, and optional 30K-token cold prefill.
"""
import argparse, json, threading, time, urllib.request, urllib.error

PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
        print(f"PASS {name} {detail}")
    else:
        FAIL += 1
        print(f"FAIL {name} {detail}")


def req(url, payload=None, timeout=180, stream=False):
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        resp = urllib.request.urlopen(r, timeout=timeout)
        if stream:
            return resp.status, resp, time.time() - t0
        body = resp.read()
        return resp.status, body, time.time() - t0
    except urllib.error.HTTPError as e:
        return e.code, e.read(), time.time() - t0
    except Exception as e:
        return 0, str(e).encode(), time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="qwen4-27b")
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--timeout", type=float, default=180)
    args = ap.parse_args()
    base = args.base.rstrip("/")

    c, b, dt = req(base + "/health", timeout=10)
    check("health", c == 200, f"http={c} {dt:.2f}s")

    c, b, dt = req(base + "/v1/models", timeout=20)
    ids = []
    try:
        ids = [m.get("id") for m in json.loads(b).get("data", [])]
    except Exception:
        pass
    check("models", c == 200 and args.model in ids, f"http={c} ids={ids[:4]}")

    payload = {"model": args.model, "messages": [{"role": "user", "content": "用一句话说明什么是栈"}],
               "max_tokens": 64, "temperature": 0,
               "chat_template_kwargs": {"enable_thinking": False}}
    c, b, dt = req(base + "/v1/chat/completions", payload, timeout=args.timeout)
    msg = ""
    usage = {}
    try:
        j = json.loads(b)
        msg = (j["choices"][0]["message"].get("content") or "")
        usage = j.get("usage") or {}
    except Exception:
        pass
    check("chat", c == 200 and len(msg) > 0, f"http={c} chars={len(msg)} wall={dt:.2f}s usage={usage}")
    print("  reply:", msg[:80].replace("\n", " "))

    sp = dict(payload, stream=True, max_tokens=32)
    c, resp, dt = req(base + "/v1/chat/completions", sp, timeout=args.timeout, stream=True)
    got = done = False
    first = None
    if c == 200:
        t0 = time.time()
        try:
            for raw in resp:
                line = raw.decode("utf-8", "ignore")
                if "data:" in line and "[DONE]" in line:
                    done = True
                elif line.startswith("data:"):
                    try:
                        d = json.loads(line[5:].strip())
                        delta = (d.get("choices") or [{}])[0].get("delta") or {}
                        if delta.get("content"):
                            got = True
                            if first is None:
                                first = time.time() - t0
                    except Exception:
                        pass
        except Exception:
            pass
    check("stream", c == 200 and got and done, f"http={c} first_body={first} done={done} wall={dt:.2f}s")

    results = []
    def one(i):
        c2, b2, dt2 = req(base + "/v1/chat/completions",
                         {"model": args.model, "messages": [{"role": "user", "content": f"回复数字 {i}"}],
                          "max_tokens": 16, "temperature": 0,
                          "chat_template_kwargs": {"enable_thinking": False}}, timeout=args.timeout)
        results.append((c2, dt2))
    th = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    [t.start() for t in th]; [t.join() for t in th]
    okc = sum(1 for c3, _ in results if c3 == 200)
    check("concurrent4", okc == 4, f"{okc}/4 wall={[round(x[1],2) for x in results]}")

    if args.deep:
        prompt = "请阅读下面的数据，然后只回答 OK。\n" + ("数据" * 24000)
        c, b, dt = req(base + "/v1/chat/completions",
                       {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                        "max_tokens": 8, "temperature": 0,
                        "chat_template_kwargs": {"enable_thinking": False}}, timeout=900)
        ok = False
        try:
            ok = c == 200 and bool(json.loads(b)["choices"][0]["message"].get("content"))
        except Exception:
            pass
        check("30k_prefill", ok, f"http={c} wall={dt:.2f}s")

    print(f"SUMMARY PASS={PASS} FAIL={FAIL} BASE={base} MODEL={args.model}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
