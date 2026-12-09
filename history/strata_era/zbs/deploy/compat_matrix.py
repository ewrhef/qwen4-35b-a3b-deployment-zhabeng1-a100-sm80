#!/usr/bin/env python3
"""客户端兼容性矩阵：把常见客户端会发出的请求形态全打一遍。"""
import json, sys, urllib.request, urllib.error

BASE = sys.argv[1] if len(sys.argv)>1 else "http://127.0.0.1:18080"
M = "skystar-67-helium"

def post(path, body, timeout=180):
    req=urllib.request.Request(BASE+path, data=json.dumps(body).encode(),
                               headers={"Content-Type":"application/json"})
    try:
        r=urllib.request.urlopen(req, timeout=timeout)
        return r.status, r.read()[:200]
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:260]
    except Exception as e:
        return 0, repr(e)[:200].encode()

MSGS=[{"role":"user","content":"回复OK两个字"}]
CASES = [
 ("basic",            "/v1/chat/completions", {"model":M,"messages":MSGS,"max_tokens":20}),
 ("stream+usage",     "/v1/chat/completions", {"model":M,"messages":MSGS,"max_tokens":20,"stream":True,"stream_options":{"include_usage":True}}),
 ("max_completion",   "/v1/chat/completions", {"model":M,"messages":MSGS,"max_completion_tokens":20}),
 ("effort=max",       "/v1/chat/completions", {"model":M,"messages":MSGS,"max_tokens":20,"reasoning_effort":"max"}),
 ("effort=none",      "/v1/chat/completions", {"model":M,"messages":MSGS,"max_tokens":20,"reasoning_effort":"none"}),
 ("effort=high",      "/v1/chat/completions", {"model":M,"messages":MSGS,"max_tokens":20,"reasoning_effort":"high"}),
 ("system_array",     "/v1/chat/completions", {"model":M,"messages":[{"role":"system","content":[{"type":"text","text":"你是助手"}]}]+MSGS,"max_tokens":20}),
 ("tools_auto",       "/v1/chat/completions", {"model":M,"messages":[{"role":"user","content":"北京天气"}],"max_tokens":120,"tools":[{"type":"function","function":{"name":"get_weather","description":"查天气","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto"}),
 ("tools_named",      "/v1/chat/completions", {"model":M,"messages":[{"role":"user","content":"北京天气"}],"max_tokens":120,"tools":[{"type":"function","function":{"name":"get_weather","description":"查天气","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":{"type":"function","function":{"name":"get_weather"}}}),
 ("stop_seq",         "/v1/chat/completions", {"model":M,"messages":MSGS,"max_tokens":20,"stop":["\n\n","###"]}),
 ("json_mode",        "/v1/chat/completions", {"model":M,"messages":[{"role":"user","content":"返回 JSON：{\"a\":1}"}],"max_tokens":60,"response_format":{"type":"json_object"}}),
 ("legacy_completions","/v1/completions",     {"model":M,"prompt":"hello","max_tokens":16}),
 ("anthropic_messages","/v1/messages",        {"model":M,"max_tokens":32,"messages":[{"role":"user","content":"回复OK"}]}),
 ("responses_api",    "/v1/responses",        {"model":M,"input":"回复OK","max_output_tokens":32}),
 ("models_list",      "/v1/models",           None),
]

ok=0; fails=[]
for name, path, body in CASES:
    if body is None:
        try:
            r=urllib.request.urlopen(BASE+path, timeout=30); st=r.status; b=r.read()[:120]
        except urllib.error.HTTPError as e: st=e.code; b=e.read()[:200]
        except Exception as e: st=0; b=repr(e)[:120].encode()
    else:
        st,b = post(path, body)
    good = 200 <= st < 300
    ok += good
    mark = "PASS" if good else "FAIL"
    print(f"{mark:<4} {name:<20} {st}  {b[:90].decode('utf-8','ignore')}")
    if not good: fails.append((name, st, b.decode('utf-8','ignore')[:200]))

print(f"\n{ok}/{len(CASES)} 通过")
for f in fails: print("  FAIL:", f[0], f[1], f[2][:160])
