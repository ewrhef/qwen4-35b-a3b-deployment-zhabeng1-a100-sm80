#!/usr/bin/env python3
"""qwen4_quality.py - greedy-decode quality smoke test.

Catches the 2026-11-04 INT4 failure mode: repeating number/letter cycles,
empty bodies, or wrong identity. Runs at temperature=0 so sampling noise
cannot hide a broken quantization.

Usage:
  python3 qwen4_quality.py --base http://127.0.0.1:18080 --model qwen4-27b
  python3 qwen4_quality.py --base https://<GATEWAY_HOST> --model qwen4-27b
"""
import argparse, json, re, sys, urllib.error, urllib.request

PROMPTS = [
    ("binary_search", "用 Python 写一个二分查找函数，只输出代码。", 700),
    ("closure", "什么是闭包？请解释并给一个 Python 例子。", 900),
    ("identity", "你是谁？用一句话回答。", 128),
]


def ask(base, model, prompt, max_tokens, timeout=240):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": 0, "top_p": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    r = urllib.request.urlopen(req, timeout=timeout)
    d = json.load(r)
    c = d["choices"][0]["message"].get("content") or ""
    u = d.get("usage") or {}
    return c, u


def loop_reasons(text):
    reasons = []
    t = text.strip()
    if not t:
        return ["empty"]
    # 1) a 24-char block repeated 3+ times (sliding 12)
    seen = {}
    for i in range(0, max(0, len(t) - 24), 12):
        k = t[i:i + 24]
        seen[k] = seen.get(k, 0) + 1
        if seen[k] >= 3:
            reasons.append(f"repeated block x{seen[k]}: {k[:24]!r}")
            break
    tail = t[-400:]
    # 2) consecutive increasing numbers (binary-search 180,181,182...)
    nums = [int(x) for x in re.findall(r"\b\d{2,4}\b", tail)]
    run = 1
    for a, b in zip(nums, nums[1:]):
        run = run + 1 if b == a + 1 else 1
        if run >= 6:
            reasons.append(f"number cycle around {a}")
            break
    # 3) A/B/C/D or A,B,C,D letter cycle, 6+ consecutive letters
    letters = re.findall(r"\b([A-Za-z])\b", tail)
    run = 1
    for a, b in zip(letters, letters[1:]):
        run = run + 1 if ord(b.lower()) == ord(a.lower()) + 1 else 1
        if run >= 6:
            reasons.append(f"letter cycle around {a}/{b}")
            break
    # 4) one line repeated 4+ times
    lines = [x.strip() for x in t.splitlines() if x.strip()]
    if lines:
        from collections import Counter
        line, n = Counter(lines).most_common(1)[0]
        if n >= 4 and len(line) > 8:
            reasons.append(f"line repeated x{n}: {line[:40]!r}")
    return reasons


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18080")
    ap.add_argument("--model", default="qwen4-27b")
    ap.add_argument("--timeout", type=float, default=240)
    args = ap.parse_args()
    failures = 0
    for name, prompt, mt in PROMPTS:
        try:
            text, usage = ask(args.base, args.model, prompt, mt, args.timeout)
        except urllib.error.HTTPError as e:
            print(f"FAIL {name:<14} HTTP {e.code} {e.read()[:120]}")
            failures += 1
            continue
        except Exception as e:
            print(f"FAIL {name:<14} {e!r}")
            failures += 1
            continue
        reasons = loop_reasons(text)
        if name == "identity":
            low = text.lower()
            if "kimi" in low:
                reasons.append("identity says Kimi")
            if not any(k in low for k in ("qwen", "千问", "通义")):
                reasons.append("identity does not say Qwen")
        status = "PASS" if not reasons else "FAIL"
        failures += bool(reasons)
        print(f"{status} {name:<14} chars={len(text):4d} completion={usage.get('completion_tokens')} "
              f"reasons={'; '.join(reasons) if reasons else '-'}")
        print("   head:", text[:90].replace("\n", " "))
        print("   tail:", text[-90:].replace("\n", " "))
    print(f"SUMMARY {'PASS' if failures == 0 else 'FAIL'} failures={failures} BASE={args.base} MODEL={args.model}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
