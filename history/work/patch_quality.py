import io, sys

P = "/home/user/Doubao/chats/38458829649402114/work/run_quality_16_orig.py"
src = open(P, encoding="utf-8").read()

start = src.index("def _markup(q):")
end = src.index("def t_markup_parallel():")

NEW = r'''def _parse_markup_calls(txt):
    """Accept both valid Qwen tool-call dialects: JSON inside <tool_call> and <function=..><parameter=..>."""
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>|$)", txt, re.S):
        try:
            calls.append(json.loads(m.group(1)))
        except Exception:
            pass
    for m in re.finditer(r"<function=([A-Za-z_][\w\-]*)>(.*?)(?:$)", txt, re.S):
        args = {}
        for km in re.finditer(r"<parameter=([A-Za-z_][\w\-]*)>\s*(.*?)\s*(?:$)", m.group(2), re.S):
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
        if name == expect_name and expect_kw in a:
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


'''
out = src[:start] + NEW + src[end:]
open(P, "w", encoding="utf-8").write(out)
print("patched", len(src), "->", len(out))

import py_compile
py_compile.compile(P, doraise=True)
print("py_compile ok")
