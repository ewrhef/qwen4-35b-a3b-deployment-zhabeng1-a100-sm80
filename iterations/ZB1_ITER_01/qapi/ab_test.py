#!/usr/bin/env python3
"""旧/新 QAPI A/B（直连本机端口，不经 Cloudflare）。
功能：非流式、流式（usage 齐全）、思考开、思考关（reasoning_effort=none 必须 200——旧版已知 400）、工具调用、
      base64 图片、/v1/messages 与 /v1/responses（新版状态码必须与旧版一致）、错误 key → 401（仅当网关配置了 key）。
性能：短问答流式 TTFT（各 10 次中位数）；多轮第 2 轮 cached_tokens（radix 命中）；C32 并发流式零错误；
      120KB 请求体 8 路并发上传零错误（旧版 -max-body-parallel 8 时第 9 路会被立刻 429）。
pass：新版功能全过、两项并发零错误、新版 TTFT 中位数 ≤ 旧版×1.10+20ms。"""
import argparse, base64, json, statistics, struct, threading, time, uuid, zlib
import requests
ap = argparse.ArgumentParser(); ap.add_argument("--old"); ap.add_argument("--new"); ap.add_argument("--key-file"); ap.add_argument("--out"); a = ap.parse_args()
KEY = (open(a.key_file).read().strip().split() or [""])[0] if a.key_file else ""
H = {"Authorization": f"Bearer {KEY}"} if KEY else {}
def png1x1():
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(b"\x00\xff\x00\x00")) + ch(b"IEND", b"")
IMG = "data:image/png;base64," + base64.b64encode(png1x1()).decode()
def model(base):
    try: return requests.get(base + "/v1/models", headers=H, timeout=10).json()["data"][0]["id"]
    except Exception: return "default"
def post(base, path, body, stream=False, timeout=900):
    t0 = time.perf_counter()
    r = requests.post(base + path, headers=H, json=body, stream=stream, timeout=timeout)
    if not stream:
        try: j = r.json()
        except Exception: j = {"raw": r.text[:300]}
        return r.status_code, j, None
    ttft, usage, n = None, None, 0
    for line in r.iter_lines():
        if not line.startswith(b"data:"): continue
        d = line[5:].strip()
        if d == b"[DONE]": break
        try: j = json.loads(d)
        except Exception: continue
        if j.get("usage"): usage = j["usage"]
        for c in j.get("choices") or []:
            de = c.get("delta") or {}
            if (de.get("content") or de.get("reasoning_content")):
                n += 1
                if ttft is None: ttft = time.perf_counter() - t0
    return r.status_code, {"usage": usage, "chunks": n}, ttft
def msg(j):
    return ((j.get("choices") or [{}])[0].get("message") or {}) if isinstance(j, dict) else {}
def suite(base):
    m = model(base); res = {}
    s, j, _ = post(base, "/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": "1+1=?"}], "max_tokens": 256, "reasoning_effort": "none"})
    res["nothink_200"] = s == 200 and bool(msg(j).get("content"))
    s, j, _ = post(base, "/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": "37*43=?"}], "max_tokens": 2048})
    res["think_200"] = s == 200 and bool(msg(j).get("content") or msg(j).get("reasoning_content"))
    s, j, t = post(base, "/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": "讲个一句话的笑话"}], "max_tokens": 1024, "stream": True, "stream_options": {"include_usage": True}}, stream=True)
    res["stream_usage"] = s == 200 and bool(j["usage"]) and t is not None
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询城市天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    s, j, _ = post(base, "/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": "北京现在天气如何？请调用工具。"}], "tools": tools, "max_tokens": 2048})
    res["tool_call"] = s == 200 and bool(msg(j).get("tool_calls"))
    s, j, _ = post(base, "/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": [{"type": "text", "text": "这张图是什么颜色？"}, {"type": "image_url", "image_url": {"url": IMG}}]}], "max_tokens": 256, "reasoning_effort": "none"})
    res["image_b64"] = s == 200
    s, j, _ = post(base, "/v1/messages", {"model": m, "max_tokens": 256, "messages": [{"role": "user", "content": "hi"}]})
    res["messages_status"] = s
    s, j, _ = post(base, "/v1/responses", {"model": m, "input": "hi", "max_output_tokens": 256})
    res["responses_status"] = s
    if KEY:
        r = requests.post(base + "/v1/chat/completions", headers={"Authorization": "Bearer zb1-invalid-key"}, json={"model": m, "messages": [{"role": "user", "content": "hi"}]}, timeout=30)
        res["bad_key_401"] = r.status_code in (401, 403)
    tt = []
    for _ in range(10):
        s, j, t = post(base, "/v1/chat/completions", {"model": m, "messages": [{"role": "system", "content": uuid.uuid4().hex}, {"role": "user", "content": "用一句话介绍杭州。"}], "max_tokens": 64, "reasoning_effort": "none", "stream": True}, stream=True)
        if t: tt.append(t)
    res["ttft_ms"] = round(statistics.median(tt) * 1000, 1) if tt else None
    hist = "".join(f"第{i}段：这是一段用于测试前缀缓存命中的长文本，包含各种技术细节和编号 {i}。" for i in range(800))
    msgs = [{"role": "system", "content": uuid.uuid4().hex}, {"role": "user", "content": hist + "\n总结一下。"}]
    s, j, _ = post(base, "/v1/chat/completions", {"model": m, "messages": msgs, "max_tokens": 64, "reasoning_effort": "none"})
    msgs += [{"role": "assistant", "content": msg(j).get("content") or "好"}, {"role": "user", "content": "再精简一点。"}]
    s, j, _ = post(base, "/v1/chat/completions", {"model": m, "messages": msgs, "max_tokens": 64, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}, stream=True)
    u = (j or {}).get("usage") or {}
    res["radix_cached_t2"] = (u.get("prompt_tokens_details") or {}).get("cached_tokens"); res["prompt_t2"] = u.get("prompt_tokens")
    def conc(n, body_fn):
        errs = []
        def w(i):
            try:
                s, j, _ = post(base, "/v1/chat/completions", body_fn(i), stream=True)
                if s != 200 or not j.get("usage"): errs.append(s)
            except Exception as e: errs.append(repr(e)[:120])
        th = [threading.Thread(target=w, args=(i,)) for i in range(n)]; [t.start() for t in th]; [t.join() for t in th]
        return errs
    res["c32_errors"] = len(conc(32, lambda i: {"model": m, "messages": [{"role": "user", "content": f"写一首四句短诗，主题{i}。"}], "max_tokens": 256, "stream": True, "stream_options": {"include_usage": True}}))
    big = "数据" * 20000  # 约 120KB / 2.7 万 token，8 路共约 21 万 token，放得进 KV 池
    res["bigbody_errors"] = len(conc(8, lambda i: {"model": m, "messages": [{"role": "user", "content": big + f"\n第{i}份，回答：收到"}], "max_tokens": 16, "reasoning_effort": "none", "stream": True, "stream_options": {"include_usage": True}}))
    return res
old = suite(a.old); new = suite(a.new)
func = ["nothink_200", "think_200", "stream_usage", "tool_call", "image_b64"] + (["bad_key_401"] if KEY else [])
new_ok = all(new.get(k) for k in func) and new["messages_status"] == old["messages_status"] and new["responses_status"] == old["responses_status"]
hit = (new.get("radix_cached_t2") or 0) / max(1, new.get("prompt_t2") or 1)
ttft_ok = new["ttft_ms"] is not None and (old["ttft_ms"] is None or new["ttft_ms"] <= old["ttft_ms"] * 1.10 + 20)
ok = new_ok and new["c32_errors"] == 0 and new["bigbody_errors"] == 0 and ttft_ok
out = {"old": old, "new": new, "new_ok": new_ok, "ttft_old_ms": old["ttft_ms"], "ttft_new_ms": new["ttft_ms"], "radix_hit_new": round(hit, 3),
       "radix_hit_old": round((old.get("radix_cached_t2") or 0) / max(1, old.get("prompt_t2") or 1), 3), "pass": ok}
json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in out.items() if k not in ("old", "new")}, ensure_ascii=False))
print("QAPI_AB_PASS" if ok else "QAPI_AB_FAIL")
raise SystemExit(0 if ok else 1)
