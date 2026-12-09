#!/usr/bin/env python3
"""qwen4_compat.py - client compatibility matrix for the qapi in front of Qwen4.

Usage:
  python3 qwen4_compat.py --base http://127.0.0.1:18080 --model qwen4-27b
  python3 qwen4_compat.py --base https://<GATEWAY_HOST> --model qwen4-27b --vision

Covers the request shapes real clients send: OpenAI chat/completions/legacy,
Anthropic messages, Responses API, tools, JSON mode, effort aliases, system
arrays and multiple system messages, plus 4-way concurrency.
"""
import argparse, base64, json, sys, threading, urllib.error, urllib.request

PASS = FAIL = 0


def post(base, path, body, timeout=180):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, headers={"Content-Type": "application/json"})
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
        return r.status, r.read()[:400]
    except urllib.error.HTTPError as e:
        return e.code, e.read()[:400]
    except Exception as e:
        return 0, repr(e)[:200].encode()


def case(name, base, path, body, want=(200,)):
    global PASS, FAIL
    st, b = post(base, path, body)
    ok = st in want
    PASS += ok
    FAIL += (not ok)
    print(f"{'PASS' if ok else 'FAIL':<4} {name:<22} {st}  {b[:80].decode('utf-8','ignore')}")
    return ok, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default="qwen4-27b")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--vision", action="store_true")
    args = ap.parse_args()
    base, m, t = args.base.rstrip("/"), args.model, args.timeout
    msgs = [{"role": "user", "content": "回复OK两个字"}]

    case("healthz", base, "/healthz", None)
    case("models", base, "/v1/models", None)
    case("basic", base, "/v1/chat/completions", {"model": m, "messages": msgs, "max_tokens": 20, "temperature": 0},)
    case("stream", base, "/v1/chat/completions",
         {"model": m, "messages": msgs, "max_tokens": 20, "stream": True, "stream_options": {"include_usage": True}})
    case("max_completion", base, "/v1/chat/completions", {"model": m, "messages": msgs, "max_completion_tokens": 20})
    for eff in ("max", "high", "none", "low"):
        case(f"effort={eff}", base, "/v1/chat/completions",
             {"model": m, "messages": msgs, "max_tokens": 20, "reasoning_effort": eff})
    case("system_array", base, "/v1/chat/completions",
         {"model": m, "messages": [{"role": "system", "content": [{"type": "text", "text": "你是助手"}]}] + msgs,
          "max_tokens": 20})
    case("two_systems", base, "/v1/chat/completions",
         {"model": m, "messages": [{"role": "system", "content": "A"}, {"role": "system", "content": "B"}] + msgs,
          "max_tokens": 20})
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "查天气",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    case("tools_auto", base, "/v1/chat/completions",
         {"model": m, "messages": [{"role": "user", "content": "北京天气"}], "max_tokens": 120,
          "tools": tools, "tool_choice": "auto"})
    case("tools_named", base, "/v1/chat/completions",
         {"model": m, "messages": [{"role": "user", "content": "北京天气"}], "max_tokens": 120,
          "tools": tools, "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
    case("stop", base, "/v1/chat/completions", {"model": m, "messages": msgs, "max_tokens": 20, "stop": ["\n\n", "###"]})
    case("json_mode", base, "/v1/chat/completions",
         {"model": m, "messages": [{"role": "user", "content": '返回 JSON：{"a":1}'}], "max_tokens": 60,
          "response_format": {"type": "json_object"}})
    case("legacy_completions", base, "/v1/completions", {"model": m, "prompt": "hello", "max_tokens": 16})
    case("anthropic", base, "/v1/messages", {"model": m, "max_tokens": 32, "messages": [{"role": "user", "content": "回复OK"}]})
    case("responses", base, "/v1/responses", {"model": m, "input": "回复OK", "max_output_tokens": 32})
    case("no_v1_path", base, "/chat/completions", {"model": m, "messages": msgs, "max_tokens": 20})
    case("three_turns", base, "/v1/chat/completions",
         {"model": m, "messages": [{"role": "user", "content": "1+1=?"}, {"role": "assistant", "content": "2"},
                                    {"role": "user", "content": "再加 1 呢？"}], "max_tokens": 20,
          "chat_template_kwargs": {"enable_thinking": False}})

    if args.vision:
        png = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")
        case("vision_png", base, "/v1/chat/completions",
             {"model": m, "messages": [{"role": "user", "content": [
                 {"type": "text", "text": "这张图是什么颜色？只回答颜色。"},
                 {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png}}]}],
              "max_tokens": 20, "chat_template_kwargs": {"enable_thinking": False}})

    results = []

    def one(i):
        st, _ = post(base, "/v1/chat/completions",
                     {"model": m, "messages": [{"role": "user", "content": f"只回复 {i}"}],
                      "max_tokens": 12, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        results.append(st)
    th = [threading.Thread(target=one, args=(i,)) for i in range(4)]
    [x.start() for x in th]; [x.join() for x in th]
    ok = sum(1 for s in results if s == 200)
    print(f"{'PASS' if ok == 4 else 'FAIL':<4} {'concurrent4':<22} {ok}/4")
    global PASS, FAIL
    PASS += (ok == 4)
    FAIL += (ok != 4)

    print(f"SUMMARY PASS={PASS} FAIL={FAIL} BASE={base} MODEL={m}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
