#!/usr/bin/env python3
"""T24：解析器功能测试（对当前在线服务）。用法 parser_test.py --label qwen3|qwen4"""
import argparse, json, os, requests
ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True); a = ap.parse_args()
U = "http://127.0.0.1:30000/v1/chat/completions"; O = "/data/zb1/results/ITER_01/parser"; os.makedirs(O, exist_ok=True)
mid = requests.get("http://127.0.0.1:30000/v1/models").json()["data"][0]["id"]
tools = [{"type": "function", "function": {"name": "get_weather", "description": "查询城市天气", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}]
res = {"think": [], "tool": [], "nothink": []}
for q in ["37*43 等于多少？", "用一句话解释量子纠缠。", "写一个 Python 函数判断回文。", "1/3+1/6=?", "推荐一本书并说明理由。"]:
    j = requests.post(U, json={"model": mid, "messages": [{"role": "user", "content": q}], "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": True}, "separate_reasoning": True}, timeout=600).json()
    m = j["choices"][0]["message"]; c, r = m.get("content") or "", m.get("reasoning_content") or ""
    res["think"].append(bool(r) and bool(c.strip()) and "<think>" not in c and "</think>" not in c)
    j = requests.post(U, json={"model": mid, "messages": [{"role": "user", "content": q}], "max_tokens": 512, "chat_template_kwargs": {"enable_thinking": False}, "separate_reasoning": True}, timeout=600).json()
    m = j["choices"][0]["message"]; c, r = m.get("content") or "", m.get("reasoning_content") or ""
    res["nothink"].append(bool(c.strip()) and not r and "<think>" not in c)
for city in ["北京", "上海", "Tokyo", "Paris", "深圳"]:
    j = requests.post(U, json={"model": mid, "messages": [{"role": "user", "content": f"{city}现在天气怎么样？用摄氏度。"}], "tools": tools, "max_tokens": 2048, "chat_template_kwargs": {"enable_thinking": True}}, timeout=600).json()
    tc = (j["choices"][0]["message"].get("tool_calls") or [])
    ok = False
    if tc:
        try:
            args = json.loads(tc[0]["function"]["arguments"]); ok = tc[0]["function"]["name"] == "get_weather" and "city" in args
        except Exception:
            ok = False
    res["tool"].append(ok)
score = sum(sum(v) for v in res.values()) / sum(len(v) for v in res.values())
p = O + "/report.json"; rep = json.load(open(p)) if os.path.exists(p) else {}
rep[a.label] = {"detail": res, "ok": score}; json.dump(rep, open(p, "w"), ensure_ascii=False, indent=1)
print(a.label, score, res)
