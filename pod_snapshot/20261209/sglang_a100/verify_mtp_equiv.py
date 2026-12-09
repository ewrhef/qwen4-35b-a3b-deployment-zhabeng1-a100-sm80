#!/usr/bin/env python3
"""Strict MTP vs No-MTP greedy token gate; no GPU libraries needed by the client.

Record against ALG=none, then check against NEXTN (defaults STEPS=3/DRAFT=4).
All original Chinese/code/long-needle prompts remain. Exact-token synthetic
boundary cases additionally cover 455/1797/4056/8500 and compression phases 0..3.
An API mode field that is absent is UNKNOWN, not evidence of No-MTP.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
import urllib.request

BASE = "http://127.0.0.1:30000"


def _admin_headers():
    key = os.environ.get("SGLANG_ADMIN_API_KEY", "").strip()
    if not key and os.path.isfile("/data/.sglang_admin_key"):
        key = open("/data/.sglang_admin_key").read().strip()
    return {"Authorization": f"Bearer {key}"} if key else {}


SCHEMA_VERSION = 2
IDENTITY_FIELDS = ("model_path", "revision", "quantization", "kv_cache_dtype",
                   "context_length", "enable_deterministic_inference")


def post(path, payload=None, timeout=600):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = r.read().decode()
        return json.loads(body) if body.strip() else {}


def flush_cache():
    req = urllib.request.Request(BASE + "/flush_cache", data=b"{}",
                                 headers={"Content-Type": "application/json", **_admin_headers()})
    with urllib.request.urlopen(req, timeout=30) as r:
        if r.status != 200:
            raise RuntimeError(f"/flush_cache returned HTTP {r.status}")
        body = r.read().decode().strip()
    if body:
        try:
            result = json.loads(body)
        except json.JSONDecodeError:
            return  # Some SGLang releases return a plain success message.
        if result is False or (isinstance(result, dict) and
                               (result.get("success") is False or result.get("error"))):
            raise RuntimeError("/flush_cache reported failure despite HTTP 200")


def _algorithm(value):
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Unknown speculative_algorithm value")
    value = value.strip().upper()
    return None if value in ("NONE", "NULL") else value


def normalize_server_info(info):
    if not isinstance(info, dict):
        raise ValueError("/get_server_info must return an object")
    nested = info.get("server_args")
    if nested is not None and not isinstance(nested, dict):
        raise ValueError("Unsupported server_args representation; cannot verify mode")
    sources = [nested, info] if isinstance(nested, dict) else [info]
    out = {}
    keys = ("speculative_algorithm", "speculative_num_steps", "speculative_num_draft_tokens",
            "kv_cache_dtype", "model_path", "revision", "quantization", "context_length",
            "enable_deterministic_inference", "chunked_prefill_size", "disable_radix_cache")
    for key in keys:
        values = [s[key] for s in sources if key in s]
        if not values:
            continue
        if key == "speculative_algorithm":
            values = [_algorithm(v) for v in values]
        if any(v != values[0] for v in values[1:]):
            raise ValueError(f"Conflicting server info for {key}")
        out[key] = values[0]
    out["speculative_algorithm_present"] = any("speculative_algorithm" in s for s in sources)
    for s in sources:
        for key in ("max_total_num_tokens", "max_total_tokens"):
            if s.get(key) is not None:
                out["max_total_num_tokens"] = s[key]
                break
        if "max_total_num_tokens" in out:
            break
    out["source"] = "/get_server_info"
    return out


def get_server_info():
    with urllib.request.urlopen(BASE + "/get_server_info", timeout=30) as r:
        return normalize_server_info(json.loads(r.read().decode()))


def _is_mtp_active(sinfo):
    if not isinstance(sinfo, dict) or not sinfo.get("speculative_algorithm_present", False):
        raise ValueError("speculative_algorithm missing: server mode is unknown")
    return _algorithm(sinfo.get("speculative_algorithm")) is not None


def validate_mode(sinfo, mode, steps=3, draft=4, algorithm="NEXTN"):
    active = _is_mtp_active(sinfo)
    if not sinfo.get("model_path"):
        raise ValueError("model_path missing: model identity cannot be recorded")
    if mode == "record":
        if active:
            raise ValueError("record requires a No-MTP server")
        return
    if not active or _algorithm(sinfo.get("speculative_algorithm")) != _algorithm(algorithm):
        raise ValueError(f"check requires {algorithm}, got {sinfo.get('speculative_algorithm')}")
    for key, expected in (("speculative_num_steps", steps), ("speculative_num_draft_tokens", draft)):
        if sinfo.get(key) != expected:
            raise ValueError(f"{key}: expected {expected}, got {sinfo.get(key)!r}")


def validate_identity(gold_info, current):
    for field in IDENTITY_FIELDS:
        # Missing-vs-present also fails: it is not an equality proof.
        if gold_info.get(field) != current.get(field):
            raise ValueError(f"Model/execution identity changed: {field}")
    if not gold_info.get("model_path"):
        raise ValueError("Gold has no model identity")


def build_prompts():
    short_zh = "请简要推导并计算：(17 * 23 + 41) / 3 的精确值，并说明每一步。"
    short_code = "Write a Python function `quicksort(arr)` cleanly with type hints and edge cases."
    filler = " ".join(f"Section {i}: telemetry latency bandwidth kernel tensor residual normalization." for i in range(260))
    long_p = filler + "\nQuestion: Summarize the exact topic of the text above in two concise sentences."
    long_needle = (" ".join(f"Record {i}: status ok, code={1000+i}." for i in range(130))
                   + " CRITICAL_KEY_ALPHA=984712. "
                   + " ".join(f"Record {i}: status ok, code={2000+i}." for i in range(130))
                   + "\nWhat is the exact value of CRITICAL_KEY_ALPHA? Answer with the number only.")
    return [("short_zh", short_zh), ("short_code", short_code),
            ("long_2500_summary", long_p), ("long_needle_2600", long_needle)]


def build_cases(lengths=(455, 1797, 4056, 8500), phases=(0, 1, 2, 3)):
    cases = [(name, {"text": text}) for name, text in build_prompts()]
    seen = set()
    for length in lengths:
        if length <= 0:
            raise ValueError("boundary lengths must be positive")
        for phase in phases:
            if phase not in range(4):
                raise ValueError("boundary phases must be 0..3 for compress_ratio=4")
            n = length + phase
            if n in seen:
                continue
            seen.add(n)
            rng = random.Random(1234 + n)
            cases.append((f"boundary_{n}_phase{n % 4}",
                          {"input_ids": [rng.randrange(1000, 120000) for _ in range(n)]}))
    return cases


def _ids(value, field):
    if not isinstance(value, list) or any(type(x) is not int or x < 0 for x in value):
        raise ValueError(f"{field} must be a complete list of nonnegative integer token IDs")
    return value


def _extract_output_ids(res, meta):
    sources = []
    for src, field in ((res, "output_ids"), (meta, "output_ids")):
        if field in src and src[field] is not None:
            sources.append((field, _ids(src[field], field)))
    if "output_token_logprobs" in meta and meta["output_token_logprobs"] is not None:
        records = meta["output_token_logprobs"]
        if not isinstance(records, list):
            raise ValueError("output_token_logprobs is not a list")
        extracted = []
        for item in records:
            if not isinstance(item, (list, tuple)) or len(item) < 2 or type(item[1]) is not int or item[1] < 0:
                raise ValueError("Malformed output_token_logprobs; refusing partial ID sequence")
            extracted.append(item[1])
        sources.append(("output_token_logprobs", extracted))
    nonempty = [(label, ids) for label, ids in sources if ids]
    if not nonempty:
        return []
    result = nonempty[0][1]
    if any(ids != result for _, ids in nonempty[1:]):
        raise ValueError("Output ID sources disagree")
    return list(result)


def validate_sample(sample):
    ids = _ids(sample.get("output_ids", []), "output_ids")
    count = sample.get("completion_tokens")
    if not ids:
        raise ValueError("missing_output_ids")
    if type(count) is not int or count <= 0 or len(ids) != count:
        raise ValueError(f"incomplete_output_ids: count={count!r}, ids={len(ids)}")
    if type(sample.get("prompt_tokens")) is not int or sample["prompt_tokens"] <= 0:
        raise ValueError("missing_prompt_tokens")
    if not isinstance(sample.get("text"), str):
        raise ValueError("missing_text")
    if sample.get("finish_type") in ("abort", "error"):
        raise ValueError("aborted_generation")


def fingerprint(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def sample_one(prompt, max_new_tokens=96, respect_eos=False):
    case = {"text": prompt} if isinstance(prompt, str) else dict(prompt)
    payload = dict(case, sampling_params={"temperature": 0.0, "max_new_tokens": max_new_tokens,
                                         "ignore_eos": not respect_eos},
                   return_logprob=True, top_logprobs_num=2)
    flush_cache()
    res = post("/generate", payload)
    meta = res.get("meta_info", {})
    margins = []
    for item in meta.get("output_top_logprobs") or []:
        margin = None
        if isinstance(item, list) and len(item) >= 2:
            try:
                a, b = float(item[0][0]), float(item[1][0])
                if math.isfinite(a) and math.isfinite(b):
                    margin = abs(a - b)
            except (TypeError, ValueError, IndexError):
                pass
        margins.append(margin)
    finish = meta.get("finish_reason")
    result = {"text": res.get("text", ""), "output_ids": _extract_output_ids(res, meta),
              "prompt_tokens": meta.get("prompt_tokens"), "completion_tokens": meta.get("completion_tokens"),
              "accept_len": meta.get("spec_accept_length"), "margins": margins,
              "finish_type": finish.get("type") if isinstance(finish, dict) else finish,
              "request_sha256": fingerprint(payload), "input_kind": "input_ids" if "input_ids" in case else "text"}
    validate_sample(result)
    if "input_ids" in case and result["prompt_tokens"] != len(case["input_ids"]):
        raise ValueError("Server did not process the exact requested boundary length")
    return result


def compare_pair(g, c):
    g_text, c_text = g.get("text", ""), c.get("text", "")
    first_diff = None
    reason = None
    try:
        validate_sample(g)
        validate_sample(c)
    except ValueError as exc:
        reason = str(exc)
    g_ids, c_ids = g.get("output_ids") or [], c.get("output_ids") or []
    ids_checked = reason is None
    if ids_checked:
        first_diff = next((i for i, (a, b) in enumerate(zip(g_ids, c_ids)) if a != b), None)
        if first_diff is None and len(g_ids) != len(c_ids):
            first_diff = min(len(g_ids), len(c_ids))
        if g.get("prompt_tokens") != c.get("prompt_tokens"):
            reason = "prompt_length_changed"
        elif g.get("request_sha256") != c.get("request_sha256") or not g.get("request_sha256"):
            reason = "request_provenance_missing_or_changed"
        elif first_diff is not None:
            reason = "token_mismatch"
        elif g_text != c_text:
            reason = "detokenized_text_mismatch"
    first_char_diff = next((i for i, (a, b) in enumerate(zip(g_text, c_text)) if a != b), None)
    if first_char_diff is None and g_text != c_text:
        first_char_diff = min(len(g_text), len(c_text))
    margins = g.get("margins") or []
    return {"pass": reason is None, "reason": reason,
            "non_empty": bool(g_text.strip()) and bool(c_text.strip()), "exact_text": g_text == c_text,
            "ids_checked": ids_checked, "gold_len": len(g_ids), "mtp_len": len(c_ids),
            "first_diff_step": first_diff, "first_char_diff": first_char_diff,
            "gold_margin_at_diff": margins[first_diff] if first_diff is not None and first_diff < len(margins) else None,
            "gold_text_head": g_text[:120], "mtp_text_head": c_text[:120]}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    global BASE
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("record", "check"), required=True)
    ap.add_argument("--gold", default="/opt/logs/mtp_equiv_gold.json")
    ap.add_argument("--out", default="/opt/logs/mtp_equiv_gold.json")
    ap.add_argument("--report", default="/opt/logs/mtp_equiv_report.json")
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--max_tokens", type=int, default=96)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--draft", type=int, default=4)
    ap.add_argument("--algorithm", default="NEXTN")
    ap.add_argument("--boundary-lengths", default="455,1797,4056,8500")
    ap.add_argument("--boundary-phases", default="0,1,2,3")
    ap.add_argument("--respect-eos", action="store_true")
    ap.add_argument("--allow-any-mode", action="store_true", help="Diagnostics only; never emits an eligible gate PASS")
    args = ap.parse_args()
    BASE = args.base.rstrip("/")
    if min(args.max_tokens, args.steps, args.draft) <= 0:
        ap.error("max_tokens/steps/draft must be positive")
    lengths = tuple(int(x) for x in args.boundary_lengths.split(",") if x.strip())
    phases = tuple(int(x) for x in args.boundary_phases.split(",") if x.strip())
    cases = build_cases(lengths, phases)
    sinfo = get_server_info()
    print("[SERVER_INFO]", sinfo, flush=True)
    if not args.allow_any_mode:
        validate_mode(sinfo, args.mode, args.steps, args.draft, args.algorithm)
    gold = None
    if args.mode == "check":
        gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
        if gold.get("_schema_version") != SCHEMA_VERSION or not gold.get("_complete"):
            raise ValueError("Gold is old/incomplete; re-record with the strict gate")
        if not args.allow_any_mode:
            if not gold.get("_acceptance_eligible"):
                raise ValueError("Gold was recorded in diagnostic/bypass mode")
            validate_mode(gold.get("_server_info", {}), "record")
            validate_identity(gold["_server_info"], sinfo)
        if gold.get("_case_sha256") != fingerprint(cases):
            raise ValueError("Gold case set differs; use identical boundary options")
    covered_lengths = {len(payload["input_ids"]) for _, payload in cases if "input_ids" in payload}
    required_lengths = {base + phase for base in (455, 1797, 4056, 8500) for phase in range(4)}
    full_coverage = required_lengths.issubset(covered_lengths)
    eligible = not args.allow_any_mode and full_coverage
    cur = {"_schema_version": SCHEMA_VERSION, "_server_info": sinfo, "_complete": False,
           "_acceptance_eligible": eligible, "_full_boundary_coverage": full_coverage,
           "_case_sha256": fingerprint(cases), "_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    try:
        for name, payload in cases:
            start = time.perf_counter()
            cur[name] = sample_one(payload, args.max_tokens, args.respect_eos)
            print(f"[{args.mode}] {name} p_tok={cur[name]['prompt_tokens']} c_tok={cur[name]['completion_tokens']} "
                  f"ids={len(cur[name]['output_ids'])} acc_len={cur[name]['accept_len']} "
                  f"wall={time.perf_counter()-start:.2f}s", flush=True)
            save_json(args.out if args.mode == "record" else args.report + ".samples.json", cur)
        end_info = get_server_info()
        if end_info != sinfo:
            raise ValueError("Server configuration changed during equivalence run")
        cur["_complete"] = True
        save_json(args.out if args.mode == "record" else args.report + ".samples.json", cur)
    except Exception as exc:
        cur["_error"] = f"{type(exc).__name__}: {exc}"
        save_json(args.out if args.mode == "record" else args.report + ".samples.json", cur)
        raise
    if args.mode == "record":
        print("RECORDED_GOLD:" if eligible else "RECORDED_DIAGNOSTIC_ONLY:", args.out)
        return
    entries = {name: compare_pair(gold[name], cur[name]) for name, _ in cases}
    all_pass = all(item["pass"] for item in entries.values())
    report = {"gold_server_info": gold["_server_info"], "check_server_info": sinfo,
              "acceptance_eligible": eligible, "full_boundary_coverage": full_coverage,
              "pass": all_pass and eligible,
              "prompts": entries}
    save_json(args.report, report)
    for name, entry in entries.items():
        print(f"[{'PASS' if entry['pass'] else 'DIFF'}] {name}: {entry}", flush=True)
    if not all_pass:
        raise SystemExit(1)
    if not eligible:
        print("MTP_EQUIV_DIAGNOSTIC_ONLY: mode bypass or incomplete boundary coverage; not an acceptance PASS")
        raise SystemExit(2)
    print("MTP_EQUIV_GATE_PASS")


if __name__ == "__main__":
    main()
