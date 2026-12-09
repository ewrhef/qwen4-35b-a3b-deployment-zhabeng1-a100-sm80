#!/usr/bin/env python3
"""MTP-greedy vs No-MTP-greedy token equivalence gate (catches #51009/#54413 ring bugs).

Usage:
  1. Run against No-MTP server to record golden baseline:
       python verify_mtp_equiv.py --mode record --out /opt/logs/mtp_equiv_gold.json
  2. Run against MTP server (with /flush_cache before every prompt) and compare:
       python verify_mtp_equiv.py --mode check --gold /opt/logs/mtp_equiv_gold.json
"""
import argparse
import json
import time
import urllib.request

BASE = "http://127.0.0.1:30000"


def post(path, payload=None, timeout=600):
    data = json.dumps(payload or {}).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
        return json.loads(body) if body.strip() else {}


def flush_cache():
    req = urllib.request.Request(BASE + "/flush_cache", data=b"{}", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status != 200:
            raise RuntimeError(f"/flush_cache returned HTTP {r.status}")


def get_server_info():
    req = urllib.request.Request(BASE + "/get_server_info", method="GET")
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status != 200:
            raise RuntimeError(f"/get_server_info returned HTTP {r.status}")
        info = json.loads(r.read().decode())
    sa = info.get("server_args") if isinstance(info.get("server_args"), dict) else info
    return {
        "speculative_algorithm": sa.get("speculative_algorithm") or info.get("speculative_algorithm"),
        "speculative_num_steps": sa.get("speculative_num_steps") or info.get("speculative_num_steps"),
        "speculative_num_draft_tokens": sa.get("speculative_num_draft_tokens") or info.get("speculative_num_draft_tokens"),
        "kv_cache_dtype": sa.get("kv_cache_dtype") or info.get("kv_cache_dtype"),
        "max_total_num_tokens": info.get("max_total_num_tokens") or sa.get("max_total_tokens"),
    }


def build_prompts():
    short_zh = "请简要推导并计算：(17 * 23 + 41) / 3 的精确值，并说明每一步。"
    short_code = "Write a Python function `quicksort(arr)` cleanly with type hints and edge cases."
    # >2500 tokens long context so QSA compression + pending ring transitions multiple times across verify steps
    filler = " ".join(f"Section {i}: telemetry latency bandwidth kernel tensor residual normalization." for i in range(260))
    long_p = filler + "\nQuestion: Summarize the exact topic of the text above in two concise sentences."
    long_needle = (
        " ".join(f"Record {i}: status ok, code={1000+i}." for i in range(130))
        + " CRITICAL_KEY_ALPHA=984712. "
        + " ".join(f"Record {i}: status ok, code={2000+i}." for i in range(130))
        + "\nWhat is the exact value of CRITICAL_KEY_ALPHA? Answer with the number only."
    )
    return [
        ("short_zh", short_zh),
        ("short_code", short_code),
        ("long_2500_summary", long_p),
        ("long_needle_2600", long_needle),
    ]


def _extract_output_ids(res, meta):
    ids = res.get("output_ids") or meta.get("output_ids")
    if ids:
        return [int(x) for x in ids]
    tok_lp = meta.get("output_token_logprobs") or []
    extracted = []
    for step in tok_lp:
        if isinstance(step, (list, tuple)) and len(step) >= 2 and step[1] is not None:
            extracted.append(int(step[1]))
    return extracted


def sample_one(prompt, max_new_tokens=96):
    flush_cache()
    res = post(
        "/generate",
        {
            "text": prompt,
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": max_new_tokens,
            },
            "return_logprob": True,
            "top_logprobs_num": 2,
        },
    )
    meta = res.get("meta_info", {})
    top2 = meta.get("output_top_logprobs", [])
    margins = []
    for step_t in top2 or []:
        if isinstance(step_t, list) and len(step_t) >= 2:
            margins.append(abs(float(step_t[0][0]) - float(step_t[1][0])))
        else:
            margins.append(99.0)
    return {
        "text": res.get("text", ""),
        "output_ids": _extract_output_ids(res, meta),
        "prompt_tokens": meta.get("prompt_tokens"),
        "completion_tokens": meta.get("completion_tokens"),
        "accept_len": meta.get("spec_accept_length"),
        "margins": margins,
    }


def compare_pair(g, c):
    g_text = g.get("text", "")
    c_text = c.get("text", "")
    g_ids = g.get("output_ids") or []
    c_ids = c.get("output_ids") or []
    non_empty = bool(g_text.strip()) and bool(c_text.strip())
    exact_text = g_text == c_text
    first_char_diff = None
    if not exact_text:
        for i, (ch_a, ch_b) in enumerate(zip(g_text, c_text)):
            if ch_a != ch_b:
                first_char_diff = i
                break
        if first_char_diff is None and len(g_text) != len(c_text):
            first_char_diff = min(len(g_text), len(c_text))
    ids_checked = bool(g_ids and c_ids)
    first_diff = None
    reason = None
    if not non_empty:
        passed = False
        reason = "empty_text"
    elif not ids_checked:
        passed = False
        reason = "missing_output_ids"
    else:
        for idx, (a, b) in enumerate(zip(g_ids, c_ids)):
            if a != b:
                first_diff = idx
                break
        if first_diff is None and len(g_ids) != len(c_ids):
            first_diff = min(len(g_ids), len(c_ids))
        passed = exact_text and (first_diff is None)
        if not passed:
            reason = f"mismatch(first_diff={first_diff}, char_diff={first_char_diff})"
    margin_at_diff = None
    if first_diff is not None and first_diff < len(g.get("margins") or []):
        margin_at_diff = g["margins"][first_diff]
    return {
        "pass": passed,
        "reason": reason,
        "non_empty": non_empty,
        "exact_text": exact_text,
        "ids_checked": ids_checked,
        "gold_len": len(g_ids),
        "mtp_len": len(c_ids),
        "first_diff_step": first_diff,
        "first_char_diff": first_char_diff,
        "gold_margin_at_diff": margin_at_diff,
        "gold_text_head": g_text[:120],
        "mtp_text_head": c_text[:120],
    }


def _is_mtp_active(sinfo: dict) -> bool:
    alg = str((sinfo or {}).get("speculative_algorithm") or "").strip().lower()
    return alg not in ("", "none", "null")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("record", "check"), required=True)
    ap.add_argument("--gold", default="/opt/logs/mtp_equiv_gold.json")
    ap.add_argument("--out", default="/opt/logs/mtp_equiv_gold.json")
    ap.add_argument("--max_tokens", type=int, default=96)
    ap.add_argument("--allow-any-mode", action="store_true", help="Skip No-MTP/MTP server mode assertions")
    args = ap.parse_args()

    sinfo = get_server_info()
    print("[SERVER_INFO]", sinfo, flush=True)
    if not args.allow_any_mode:
        if args.mode == "record" and _is_mtp_active(sinfo):
            raise SystemExit(f"ABORT: --mode record must run against No-MTP server, got {sinfo}")
        if args.mode == "check" and not _is_mtp_active(sinfo):
            raise SystemExit(f"ABORT: --mode check must run against MTP-active server, got {sinfo}")

    prompts = build_prompts()
    cur = {"_server_info": sinfo}
    for name, p in prompts:
        t0 = time.perf_counter()
        cur[name] = sample_one(p, args.max_tokens)
        print(
            f"[{args.mode}] {name:18s} p_tok={cur[name]['prompt_tokens']} "
            f"c_tok={cur[name]['completion_tokens']} ids={len(cur[name]['output_ids'])} "
            f"acc_len={cur[name]['accept_len']} wall={time.perf_counter()-t0:.2f}s",
            flush=True,
        )

    if args.mode == "record":
        json.dump(cur, open(args.out, "w"), indent=2, ensure_ascii=False)
        print("RECORDED_GOLD:", args.out)
        return

    gold = json.load(open(args.gold))
    gold_info = gold.get("_server_info") or {}
    if not args.allow_any_mode:
        if _is_mtp_active(gold_info):
            raise SystemExit(f"ABORT: gold file {args.gold} was recorded with MTP active: {gold_info}")
        if not gold_info:
            raise SystemExit(f"ABORT: gold file {args.gold} missing _server_info provenance")

    all_pass = True
    report = {"gold_server_info": gold_info, "check_server_info": sinfo, "prompts": {}}
    for name, _ in prompts:
        entry = compare_pair(gold[name], cur[name])
        if not entry["pass"]:
            all_pass = False
        report["prompts"][name] = entry
        print(
            f"  [{'PASS' if entry['pass'] else 'DIFF'}] {name:18s} exact={entry['exact_text']} "
            f"ids_checked={entry['ids_checked']} first_diff={entry['first_diff_step']} "
            f"reason={entry['reason']} margin={entry['gold_margin_at_diff']}",
            flush=True,
        )

    json.dump(report, open("/opt/logs/mtp_equiv_report.json", "w"), indent=2, ensure_ascii=False)
    if not all_pass:
        raise SystemExit(1)
    print("MTP_EQUIV_GATE_PASS")


if __name__ == "__main__":
    main()
