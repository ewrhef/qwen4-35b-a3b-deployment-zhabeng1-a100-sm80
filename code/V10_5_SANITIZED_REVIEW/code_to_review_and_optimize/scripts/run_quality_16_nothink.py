import json, sys, urllib.request, urllib.error, re, subprocess, tempfile, os

B = "http://127.0.0.1:30000"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/opt/logs/quality_k2_sglang.json"

TOOLS = [
    {"type": "function", "function": {"name": "get_weather", "description": "Get current weather for a city",
     "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    {"type": "function", "function": {"name": "web_search", "description": "Search the web",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "calculator", "description": "Evaluate an arithmetic expression",
     "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]

MARKUP_SYS = (
    "You are a helpful assistant. You have these tools:\n"
    "<tools>\n"
    '{"name": "get_weather", "description": "Get weather for a city", "parameters": {"city": "string"}}\n'
    '{"name": "web_search", "description": "Search the web", "parameters": {"query": "string"}}\n'
    '{"name": "calculator", "description": "Evaluate arithmetic", "parameters": {"expression": "string"}}\n'
    "</tools>\n"
    'When you need a tool, reply exactly with <tool_call>{"name": "...", "arguments": {...}}</tool_call> and nothing else.'
)


def post(path, payload, timeout=300):
    data = json.dumps(payload).encode()
    req = urllib.request.Request(B + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def get(path, timeout=30):
    with urllib.request.urlopen(B + path, timeout=timeout) as r:
        return r.status, r.read().decode()


def chat(messages, tools=None, max_tokens=1024, temperature=0):
    payload = {"model": "qwen4", "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    payload["chat_template_kwargs"] = {"enable_thinking": False}
    if tools:
        payload["tools"] = tools
    d = post("/v1/chat/completions", payload)
    m = d["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": m.get("reasoning_content") or "",
            "tool_calls": m.get("tool_calls") or [], "usage": d.get("usage") or {}}


def tc_name(tc):
    fn = tc.get("function") or {}
    return fn.get("name", "")


def tc_args(tc):
    fn = tc.get("function") or {}
    a = fn.get("arguments")
    if isinstance(a, str):
        try:
            return json.loads(a)
        except Exception:
            return {"_raw": a}
    return a or {}


tests = []


def run(name, fn):
    try:
        ok, detail = fn()
    except Exception as e:
        ok, detail = False, "EXC %s: %s" % (type(e).__name__, str(e)[:160])
    tests.append({"name": name, "pass": bool(ok), "detail": str(detail)[:400]})
    print(("PASS " if ok else "FAIL ") + name + " :: " + str(detail)[:160], flush=True)


def t_health():
    s, body = get("/health")
    s2, info = get("/get_model_info")
    return (s == 200 and s2 == 200), "health=%s info_len=%d" % (s, len(info))


def t_tool_weather_single():
    r = chat([{"role": "user", "content": "What is the weather in Paris?"}], tools=TOOLS)
    tcs = r["tool_calls"]
    if not tcs:
        return False, "no tool_calls; content=%r" % r["content"][:80]
    return tc_name(tcs[0]) == "get_weather" and "Paris" in json.dumps(tc_args(tcs[0]), ensure_ascii=False), \
        "name=%s args=%s" % (tc_name(tcs[0]), json.dumps(tc_args(tcs[0]), ensure_ascii=False))


def t_tool_weather_zh():
    r = chat([{"role": "user", "content": "北京今天天气怎么样？"}], tools=TOOLS)
    tcs = r["tool_calls"]
    if not tcs:
        return False, "no tool_calls; content=%r" % r["content"][:80]
    a = json.dumps(tc_args(tcs[0]), ensure_ascii=False)
    return tc_name(tcs[0]) == "get_weather" and "北京" in a, "name=%s args=%s" % (tc_name(tcs[0]), a)


def t_tool_search():
    r = chat([{"role": "user", "content": "Search the web for Strata engine benchmarks"}], tools=TOOLS)
    tcs = r["tool_calls"]
    if not tcs:
        return False, "no tool_calls; content=%r" % r["content"][:80]
    return tc_name(tcs[0]) == "web_search", "name=%s args=%s" % (tc_name(tcs[0]), json.dumps(tc_args(tcs[0]), ensure_ascii=False))


def t_tool_calc():
    r = chat([{"role": "user", "content": "Use the calculator tool to compute 17*23"}], tools=TOOLS)
    tcs = r["tool_calls"]
    if not tcs:
        return False, "no tool_calls; content=%r" % r["content"][:80]
    a = json.dumps(tc_args(tcs[0]), ensure_ascii=False)
    return tc_name(tcs[0]) == "calculator" and "17" in a and "23" in a, "name=%s args=%s" % (tc_name(tcs[0]), a)


def t_tool_multiturn():
    msgs = [
        {"role": "user", "content": "What is the weather in Berlin?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Berlin"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": '{"temp_c": 18, "sky": "cloudy"}'},
        {"role": "user", "content": "Now check Paris weather too"},
    ]
    r = chat(msgs, tools=TOOLS)
    tcs = r["tool_calls"]
    if not tcs:
        return False, "no tool_calls; content=%r" % r["content"][:80]
    a = json.dumps(tc_args(tcs[0]), ensure_ascii=False)
    return tc_name(tcs[0]) == "get_weather" and "Paris" in a, "name=%s args=%s" % (tc_name(tcs[0]), a)


def t_tool_no_call():
    r = chat([{"role": "user", "content": "What is 1 + 1? Answer directly without tools."}], tools=TOOLS)
    if r["tool_calls"]:
        return False, "unexpected tool_calls"
    return "2" in r["content"] or "2" in r["reasoning"], "content=%r" % r["content"][:80]


def _parse_markup_calls(txt):
    """Accept both valid Qwen tool-call dialects: JSON inside <tool_call> and <function=..><parameter=..>."""
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", txt, re.S):
        try:
            calls.append(json.loads(m.group(1)))
        except Exception:
            pass
    for m in re.finditer(r"<function=([A-Za-z_][\w\-]*)>", txt):
        seg = re.split(r"<function=", txt[m.end():], maxsplit=1)[0]
        args = {}
        for km in re.finditer(r"<parameter=([A-Za-z_][\w\-]*)>(.*?)(?=<parameter=|$)", seg, re.S):
            args[km.group(1)] = km.group(2).strip()
        calls.append({"name": m.group(1), "arguments": args})
    for m in re.finditer(r'\{\s*"name"\s*:\s*"([A-Za-z_][\w\-]*)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}', txt, re.S):
        try:
            calls.append({"name": m.group(1), "arguments": json.loads(m.group(2))})
        except Exception:
            pass
    return calls


def _markup(q, expect_name, expect_kw):
    r = chat([{"role": "system", "content": MARKUP_SYS}, {"role": "user", "content": q}], max_tokens=512)
    txt = r["content"] + "\n" + r["reasoning"]
    calls = _parse_markup_calls(txt)
    for c in calls:
        name = c.get("name")
        args = c.get("arguments", c.get("parameters", {}))
        a = args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)
        if name == expect_name and expect_kw.replace(" ", "") in a.replace(" ", ""):
            return True, "name=%s args=%s" % (name, a[:100])
    return False, "calls=%s content=%r" % ([c.get("name") for c in calls], r["content"][:100])


def t_markup_weather():
    return _markup("查一下巴黎现在的天气，用工具。", "get_weather", "Paris")


def t_markup_search():
    return _markup("搜索 Strata engine benchmarks，用工具。", "web_search", "Strata")


def t_markup_calc():
    return _markup("用计算器算 17*23。", "calculator", "17*23")


def t_markup_zh():
    return _markup("查上海天气，用工具。", "get_weather", "上海")


def t_markup_parallel():
    r = chat([{"role": "system", "content": MARKUP_SYS},
              {"role": "user", "content": "同时查伦敦和东京的天气，用两个工具调用。"}])
    txt = r["content"] + "\n" + r["reasoning"]
    n = len(re.findall(r"<tool_call>", txt))
    return n >= 2, "tool_call_count=%d" % n


def t_code_binary_search():
    r = chat([{"role": "user", "content": "Write a Python function `binary_search(arr, target)` that returns the index of target in a sorted array (or -1). Output only the code."}])
    txt = r["content"]
    m = re.search(r"```(?:python)?\s*(def binary_search.*?)```", txt, re.S)
    code = m.group(1) if m else txt
    tests_src = (
        "assert binary_search([1,3,5,7,9],5)==2\n"
        "assert binary_search([1,3,5,7,9],1)==0\n"
        "assert binary_search([1,3,5,7,9],9)==4\n"
        "assert binary_search([1,3,5,7,9],4)==-1\n"
    )
    try:
        ns = {}
        exec(code + "\n" + tests_src, ns)
        return True, "len=%d asserts_ok" % len(code)
    except Exception as e:
        return False, "exec failed: %s" % str(e)[:120]


def t_code_closure():
    r = chat([{"role": "user", "content": "Explain what a closure is in Python and give a code example."}])
    txt = r["content"]
    return len(txt) > 100 and ("closure" in txt.lower()) and ("def " in txt), "len=%d" % len(txt)


def t_math():
    r = chat([{"role": "user", "content": "17 * 23 = ? Answer with the number only."}])
    txt = r["content"] + " " + r["reasoning"]
    return "391" in txt, "content=%r" % r["content"][:60]


def t_identity():
    r = chat([{"role": "user", "content": "你是谁？请用一句话中文回答。"}])
    txt = r["content"].strip()
    return len(txt) > 0, "content=%r" % txt[:80]


run("health", t_health)
run("tool_weather_single", t_tool_weather_single)
run("tool_weather_zh", t_tool_weather_zh)
run("tool_search", t_tool_search)
run("tool_calc", t_tool_calc)
run("tool_multiturn", t_tool_multiturn)
run("tool_no_call", t_tool_no_call)
run("markup_weather", t_markup_weather)
run("markup_search", t_markup_search)
run("markup_calc", t_markup_calc)
run("markup_zh", t_markup_zh)
run("markup_parallel", t_markup_parallel)
run("code_binary_search", t_code_binary_search)
run("code_closure", t_code_closure)
run("math_17x23", t_math)
run("identity", t_identity)

passed = sum(1 for t in tests if t["pass"])
res = {"base": B, "model": "qwen4-int8-loop2", "passed": passed, "total": len(tests), "tests": tests}
json.dump(res, open(OUT, "w"), ensure_ascii=False, indent=1)
print("RESULT %d/%d -> %s" % (passed, len(tests), OUT))
