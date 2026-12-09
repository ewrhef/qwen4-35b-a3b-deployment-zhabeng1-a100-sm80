#!/usr/bin/env python3
"""V11.2 R1 全自动 A/B：在 v6best 基线上，逐项验证「新 MTP 权重 / 宽 DRAFT / IndexShare /
PostVerify Graph / MAMBA=24 / CPP=8192」，每项都过严格 MTP 等价门才保留，最后自动启动最优配置。

执行方只需： bash RUN_R1.sh
- 任何一步失败：记录并继续；绝不修改容差、测试、内核
- 全程落盘：/opt/logs/r1_<ts>/state.json（每步刷新）、summary.md、results tar.gz
"""
import json, os, re, statistics, subprocess, sys, tarfile, time, glob, hashlib

TS = time.strftime("%Y%m%d_%H%M%S")
OUT = f"/opt/logs/r1_{TS}"
os.makedirs(OUT, exist_ok=True)
PY = "/opt/sglang-venv/bin/python"
SA = "/opt/sglang_a100"
SERVE = f"{SA}/serve_v6best_on_v11.sh"
GOLD = f"{OUT}/gold.json"
CUR = {"gold": GOLD}
EXP_KEYS = ("ALG", "STEPS", "DRAFT", "CPP", "MPT", "MAMBA", "DET", "ALLOW_WIDE_DRAFT",
            "MTP_INDEX_SHARE", "EAGLE_POST_VERIFY_GRAPH", "TAG", "QWEN4_MOE_HUMMING", "QWEN4_MOE_ROUTING_TABLE",
            "QWEN4_HUMMING_CC", "QWEN4_HUMMING_TIER", "QWEN4_HUMMING_BATCH_INVARIANT", "QWEN4_MOE_HUMMING_MIN_M")
QHM_SITE = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_humming_moe.py"
QHM_ORIG_SHA = "570ef6f76dfa04c90cbb62cdb8391b2e1b203deb472269b6ea2cecbdd347283d"
QHM_V112 = f"{SA}/qwen4_humming_moe_v112.py"
V6 = {"ALG": "NEXTN", "STEPS": 3, "DRAFT": 4, "CPP": 4096, "MPT": 4096, "MAMBA": 16, "DET": 1,
      "ALLOW_WIDE_DRAFT": 0, "MTP_INDEX_SHARE": 0, "EAGLE_POST_VERIFY_GRAPH": 0}
STATE = {"ts": TS, "out": OUT, "steps": [], "decisions": [], "best_cfg": dict(V6), "gold_ok": False,
         "mtp_weights": "old"}
SKIP_1M = os.environ.get("R1_SKIP_1M", "0") == "1"


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(f"{OUT}/driver.log", "a") as f:
        f.write(line + "\n")


def save():
    with open(f"{OUT}/state.json", "w") as f:
        json.dump(STATE, f, indent=1, ensure_ascii=False)


def sh(cmd, logfile, env=None, timeout=None):
    e = {k: v for k, v in os.environ.items() if k not in EXP_KEYS}
    if env:
        e.update({k: str(v) for k, v in env.items()})
    t0 = time.time()
    with open(logfile, "w") as f:
        try:
            rc = subprocess.run(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=e,
                                timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 124
    with open(logfile, "rb") as f:
        txt = f.read().decode("utf-8", "replace")
    return rc, round(time.time() - t0, 1), txt


def sysstat():
    d = {}
    try:
        d["gpu_mem_mib"] = subprocess.run(
            "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits", shell=True,
            capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception as ex:
        d["gpu_err"] = str(ex)
    try:
        for line in open("/sys/fs/cgroup/memory.stat"):
            if line.startswith("anon "):
                d["anon_gib"] = round(int(line.split()[1]) / 2 ** 30, 3)
        for line in open("/sys/fs/cgroup/memory.events"):
            if line.startswith("oom_kill "):
                d["oom_kill"] = int(line.split()[1])
    except Exception as ex:
        d["cg_err"] = str(ex)
    return d


def boot(name, cfg):
    tag = "r1_" + name
    env = dict(cfg)
    env["TAG"] = tag
    log(f"BOOT {name}: {cfg}")
    rc, dt, txt = sh(f"bash {SERVE}", f"{OUT}/{name}_boot.log", env, timeout=1800)
    slog = f"/opt/logs/sglang_{tag}.log"
    s = ""
    if os.path.exists(slog):
        with open(slog, "rb") as f:
            s = f.read().decode("utf-8", "replace")
    info = {"rc": rc, "boot_s": dt, "contract": "CONTRACT_ALL_PASS" in txt}
    m = re.search(r"capped to (\d+)", s)
    info["capped_to"] = int(m.group(1)) if m else None
    m = re.findall(r"max_total_num_tokens=(\d+)", s)
    info["kv_tokens"] = int(m[-1]) if m else None
    m = re.findall(r"type=(\w+), quant=[^,]+, avail mem=([0-9.]+) GB, mem usage=([0-9.]+) GB", s)
    info["weights"] = [{"type": a, "avail_gb": float(b), "usage_gb": float(c)} for a, b, c in m]
    info["humming_lines"] = len(re.findall(r"\[humming-v11\]", s))
    info["humming_smoke_pass"] = "SMOKE PASS" in s
    info["humming_smoke_fail"] = len(re.findall(r"SMOKE FAIL", s))
    info["humming_runtime_fallback"] = len(re.findall(r"runtime fallback to Triton", s))
    info["errors_tail"] = [l[:300] for l in s.splitlines() if re.search(r"Traceback|Error|OOM|out of memory", l)][-8:]
    info["ok"] = rc == 0 and info["contract"]
    log(f"  boot ok={info['ok']} rc={rc} {dt}s capped={info['capped_to']} kv={info['kv_tokens']}")
    return info, slog


def perf(name, slog):
    off = os.path.getsize(slog) if os.path.exists(slog) else 0
    j = f"{OUT}/{name}_perf.json"
    rc, dt, txt = sh(f"{PY} {SA}/perf_v6_same_ruler.py --out {j}", f"{OUT}/{name}_perf.log", timeout=2400)
    r = {}
    if os.path.exists(j):
        r = json.load(open(j))
    r["rc"] = rc
    try:
        with open(slog, "rb") as f:
            f.seek(off)
            s = f.read().decode("utf-8", "replace")
        acc = [float(x) for x in re.findall(r"accept len: ([\d.]+)", s)]
        r["server_accept_len_median"] = round(statistics.median(acc), 3) if acc else None
        by = {}
        for line in s.splitlines():
            g = re.search(r"gen throughput \(token/s\): ([\d.]+)", line)
            n = re.search(r"#running-req: (\d+)", line)
            if g and n:
                by.setdefault(int(n.group(1)), []).append(float(g.group(1)))
        r["server_gen_tps_by_running"] = {k: round(statistics.median(v), 1) for k, v in sorted(by.items())}
    except Exception as ex:
        r["server_parse_err"] = str(ex)
    log(f"  perf bs1_v6={r.get('bs1_v6_median')} corr={r.get('bs1_corrected_median')} "
        f"real={r.get('bs1_real_corrected_median')} acc={r.get('bs1_accept_median')}/{r.get('server_accept_len_median')} "
        f"C4={r.get('C4', {}).get('v6_tps')} C16={r.get('C16', {}).get('v6_tps')}")
    return r


def equiv(name, mode, steps=3, draft=4):
    if mode == "record":
        cmd = f"{PY} {SA}/verify_mtp_equiv.py --mode record --out {CUR['gold']} --report {OUT}/{name}_equiv_report.json"
    else:
        cmd = (f"{PY} {SA}/verify_mtp_equiv.py --mode check --gold {CUR['gold']} --report {OUT}/{name}_equiv_report.json "
               f"--steps {steps} --draft {draft}")
    rc, dt, txt = sh(cmd, f"{OUT}/{name}_equiv.log", timeout=5400)
    ok = ("RECORDED_GOLD:" in txt) if mode == "record" else ("MTP_EQUIV_GATE_PASS" in txt)
    log(f"  equiv {mode} pass={ok} rc={rc} {dt}s")
    return {"mode": mode, "rc": rc, "pass": ok, "secs": dt, "tail": txt[-600:]}


def prefill(name, ns):
    j = f"{OUT}/{name}_prefill.json"
    rc, dt, txt = sh(f"{PY} {SA}/bench_prefill_exact.py {' '.join(map(str, ns))}", f"{OUT}/{name}_prefill.log",
                     {"PREFILL_OUT": j}, timeout=5400)
    r = json.load(open(j)) if os.path.exists(j) else [{"error": txt[-400:]}]
    log("  prefill " + " | ".join(f"{x.get('target')}:{round(x['tps']) if x.get('tps') else x.get('error','?')[:60]}" for x in r))
    return r


def exp(name, over, do_perf=True, prefill_ns=None, cfg_base=None):
    cfg = dict(cfg_base or STATE["best_cfg"])
    cfg.update(over)
    rec = {"name": name, "over": over, "cfg": cfg, "start": time.strftime("%H:%M:%S")}
    try:
        b, slog = boot(name, cfg)
        rec["boot"] = b
        rec["sys_boot"] = sysstat()
        if b["ok"]:
            if do_perf:
                rec["perf"] = perf(name, slog)
            if cfg["ALG"] == "none":
                rec["equiv"] = equiv(name, "record")
                STATE["gold_ok"] = rec["equiv"]["pass"]
            elif STATE["gold_ok"]:
                rec["equiv"] = equiv(name, "check", cfg["STEPS"], cfg["DRAFT"])
            if prefill_ns:
                rec["prefill"] = prefill(name, prefill_ns)
            rec["sys_after"] = sysstat()
    except Exception as ex:
        rec["exception"] = repr(ex)
        log(f"  EXCEPTION {ex!r}")
    rec["end"] = time.strftime("%H:%M:%S")
    STATE["steps"].append(rec)
    save()
    return rec


def bs1(rec):
    return (rec.get("perf") or {}).get("bs1_v6_median") or 0


def real(rec):
    return (rec.get("perf") or {}).get("bs1_real_corrected_median") or 0


def c16(rec):
    return ((rec.get("perf") or {}).get("C16") or {}).get("v6_tps") or 0


def gate_ok(rec):
    if not (rec.get("boot") or {}).get("ok"):
        return False
    if not STATE["gold_ok"]:
        return True  # 金标不可用时只看性能，结论标 UNVERIFIED
    return bool((rec.get("equiv") or {}).get("pass"))


def decide(what, cand, ref, metric, thr=1.02, extra_ok=True):
    keep = gate_ok(cand) and extra_ok and metric(cand) >= metric(ref) * thr
    d = {"what": what, "keep": keep, "cand": metric(cand), "ref": metric(ref), "thr": thr,
         "gate": gate_ok(cand), "verified": STATE["gold_ok"]}
    STATE["decisions"].append(d)
    save()
    log(f"DECIDE {what}: keep={keep} cand={d['cand']} ref={d['ref']} gate={d['gate']}")
    return keep


def precheck():
    pre = {"sys": sysstat()}
    for p in [SERVE, f"{SA}/perf_v6_same_ruler.py", f"{SA}/verify_mtp_equiv.py", f"{SA}/bench_prefill_exact.py",
              f"{SA}/update_mtp_weights_v11_1.py", f"{SA}/k2r_v11.sh", f"{SA}/run_quality_16.py",
              QHM_V112, QHM_SITE,
              "/opt/qwen4_sm80_ops_v11.so"]:
        try:
            pre[p] = hashlib.sha256(open(p, "rb").read()).hexdigest()
        except Exception as ex:
            pre[p] = f"MISSING {ex}"
    _, _, t = sh(f"{PY} -c \"import flash_attn,humming;print(flash_attn.__file__);print(getattr(humming,'__version__','?'))\"",
                 f"{OUT}/pre_imports.log", timeout=120)
    pre["imports"] = t.strip()[-400:]
    STATE["precheck"] = pre
    save()
    missing = [k for k, v in pre.items() if isinstance(v, str) and v.startswith("MISSING")]
    log(f"PRECHECK missing={missing}")
    return not missing


def _sha(p):
    try:
        return hashlib.sha256(open(p, "rb").read()).hexdigest()
    except Exception:
        return None


def humming_install():
    cur = _sha(QHM_SITE)
    if cur == _sha(QHM_V112):
        return True
    if cur != QHM_ORIG_SHA:
        log(f"  humming: site file sha {cur} != package original, skip install")
        return False
    bak = QHM_SITE + ".bak.v112r1"
    if not os.path.exists(bak):
        subprocess.run(["cp", "-a", QHM_SITE, bak])
    subprocess.run(["cp", "-f", QHM_V112, QHM_SITE])
    ok = _sha(QHM_SITE) == _sha(QHM_V112)
    STATE["humming_installed"] = ok
    save()
    log(f"  humming: installed v112 adapter ok={ok}")
    return ok


def humming_restore():
    bak = QHM_SITE + ".bak.v112r1"
    if os.path.exists(bak) and _sha(bak) == QHM_ORIG_SHA:
        subprocess.run(["cp", "-f", bak, QHM_SITE])
    STATE["humming_installed"] = False
    STATE["humming_restored_sha"] = _sha(QHM_SITE)
    save()
    log(f"  humming: restored original adapter sha={STATE['humming_restored_sha']}")


def stop_server():
    sh("for p in $(pgrep -f 'python -m sglang[.]launch_server'); do kill -TERM $p; done; sleep 5; "
       "for p in $(pgrep -f 'sglang::|python -m sglang[.]launch_server'); do kill -9 $p; done; "
       "for i in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|head -n1|tr -d ' '); "
       "[ \"${u:-99999}\" -lt 1500 ] && break; sleep 2; done; nvidia-smi --query-gpu=memory.used --format=csv,noheader",
       f"{OUT}/stop_server.log", timeout=180)


def prefill_tps(rec, n):
    for x in (rec.get("prefill") or []):
        if x.get("target") == n:
            return x.get("tps") or 0
    return 0


def main():
    log(f"R1 start, out={OUT}")
    if not precheck():
        log("ABORT: required files missing (see state.json precheck)")
        finish(None)
        return

    # 1) No-MTP：金标 + A1 + Prefill 基线
    nomtp = exp("nomtp", {"ALG": "none"}, prefill_ns=[1024, 4096, 8192, 32768])
    if not STATE["gold_ok"]:
        log("WARN: gold not recorded -> all MTP decisions are UNVERIFIED (perf only)")

    # 2) v6best 基线（旧 MTP）
    base = exp("mtp_old", {}, prefill_ns=[8192, 32768])
    ref = base

    # 3) 新 MTP 权重 c93e56b
    rc, _, t = sh(f"{PY} {SA}/update_mtp_weights_v11_1.py --dry-run", f"{OUT}/mtp_dryrun.log", timeout=3600)
    STATE["mtp_dryrun"] = {"rc": rc, "identical": "SKIP_AB_IDENTICAL" in t, "tail": t[-800:]}
    save()
    if rc == 0 and "SKIP_AB_IDENTICAL" not in t:
        rc2, _, t2 = sh(f"{PY} {SA}/update_mtp_weights_v11_1.py", f"{OUT}/mtp_swap.log", timeout=3600)
        STATE["mtp_swap"] = {"rc": rc2, "tail": t2[-800:]}
        save()
        if rc2 == 0:
            new = exp("mtp_new", {})
            if decide("new_mtp_weights", new, ref, real, thr=1.01):
                STATE["mtp_weights"] = "c93e56b"
                ref = new
            else:
                rr, _, _ = sh(f"{PY} {SA}/update_mtp_weights_v11_1.py --rollback", f"{OUT}/mtp_rollback.log", timeout=1800)
                STATE["mtp_rollback_rc"] = rr
                log(f"  rolled back MTP weights rc={rr}")
    else:
        log("  MTP dry-run failed or identical; keep old weights")

    # 4) 宽 DRAFT（需 ring>=16，已由 patch_ring_v10 打好）
    for s, d in ((4, 5), (5, 6)):
        w = exp(f"wide{s}{d}", {"STEPS": s, "DRAFT": d, "ALLOW_WIDE_DRAFT": 1})
        if decide(f"wide_draft_{s}_{d}", w, ref, real, thr=1.02):
            STATE["best_cfg"].update({"STEPS": s, "DRAFT": d, "ALLOW_WIDE_DRAFT": 1})
            ref = w

    # 5) MTP IndexShare / 6) PostVerify Graph
    for nm, key in (("idxshare", "MTP_INDEX_SHARE"), ("postverify", "EAGLE_POST_VERIFY_GRAPH")):
        x = exp(nm, {key: 1})
        if decide(nm, x, ref, real, thr=1.02):
            STATE["best_cfg"][key] = 1
            ref = x

    # 7) MAMBA=24（看 C16，且不能被钳）
    m = exp("mamba24", {"MAMBA": 24})
    cap_ok = (m.get("boot") or {}).get("capped_to") in (None, 16) and ((m.get("boot") or {}).get("kv_tokens") or 0) >= 1048576
    if decide("mamba24", m, ref, c16, thr=1.02, extra_ok=cap_ok):
        STATE["best_cfg"]["MAMBA"] = 24
        ref = m

    # 8) CPP=8192（看 8K Prefill，且 1M 必须通过）
    ns = [8192, 32768] if SKIP_1M else [8192, 32768, 1000000]
    c = exp("cpp8k", {"CPP": 8192, "MPT": 8192}, prefill_ns=ns)
    pf = {x.get("target"): x for x in (c.get("prefill") or [])}
    ok1m = SKIP_1M or bool((pf.get(1000000) or {}).get("tps"))
    p8 = (pf.get(8192) or {}).get("tps") or 0
    p8_ref = prefill_tps(base, 8192)
    keep_cpp = gate_ok(c) and ok1m and p8 >= p8_ref * 1.05 and real(c) >= real(ref) * 0.98
    STATE["decisions"].append({"what": "cpp8192", "keep": keep_cpp, "p8k": p8, "p8k_ref_nomtp": p8_ref,
                               "ok_1m": ok1m, "gate": gate_ok(c)})
    save()
    log(f"DECIDE cpp8192: keep={keep_cpp} 8k={p8} ref={p8_ref} 1m_ok={ok1m}")
    if keep_cpp:
        STATE["best_cfg"].update({"CPP": 8192, "MPT": 8192})
    pref = c if keep_cpp else base

    # 8b) Humming(蚂蚁) 服务端 A/B：只在单算子 A/B 找到通过等价+更快的 M 区间时才跑
    HUM_ENV = {"QWEN4_MOE_HUMMING": "w8a8", "QWEN4_MOE_HUMMING_MIN_M": "9", "QWEN4_HUMMING_BATCH_INVARIANT": "1"}
    if humming_install():
        # Humming 改变 MoE 数值（与 Triton 不逐位一致）→ 必须用 Humming 自己的 No-MTP 金标做等价门
        _gold_ok_saved = STATE["gold_ok"]
        CUR["gold"] = f"{OUT}/gold_humming.json"
        exp("humming_nomtp", dict(HUM_ENV, ALG="none"), prefill_ns=[8192, 32768])
        hm = exp("humming", dict(HUM_ENV), prefill_ns=[8192, 32768])
        hb_ = hm.get("boot") or {}
        clean = hb_.get("humming_smoke_pass") and not hb_.get("humming_runtime_fallback")
        p8h, p32h = prefill_tps(hm, 8192), prefill_tps(hm, 32768)
        p8r, p32r = prefill_tps(pref, 8192), prefill_tps(pref, 32768)
        faster = (p8h >= p8r * 1.05) or (p32h >= p32r * 1.05)
        keep_h = bool(gate_ok(hm) and clean and faster and c16(hm) >= c16(ref) * 0.98 and real(hm) >= real(ref) * 0.98)
        STATE["decisions"].append({"what": "humming", "keep": keep_h, "p8k": p8h, "p8k_ref": p8r, "p32k": p32h,
                                   "p32k_ref": p32r, "c16": c16(hm), "c16_ref": c16(ref), "clean": clean,
                                   "gate": gate_ok(hm)})
        save()
        log(f"DECIDE humming: keep={keep_h} 8k {p8h}/{p8r} 32k {p32h}/{p32r} C16 {c16(hm)}/{c16(ref)} clean={clean}")
        if keep_h:
            STATE["best_cfg"].update(HUM_ENV)
            ref = hm
        else:
            humming_restore()
            CUR["gold"] = GOLD
            STATE["gold_ok"] = _gold_ok_saved
    else:
        log("  humming: adapter install refused (site file not package original)")

    # 9) 最终配置：再测一遍 + 1M + 16 题质量，保持运行
    fin = exp("final", {}, prefill_ns=([8192] if SKIP_1M else [8192, 1000000]))
    if (fin.get("boot") or {}).get("ok"):
        rc, dt, t = sh(f"{PY} {SA}/run_quality_16.py", f"{OUT}/final_quality16.log", timeout=3600)
        mm = re.search(r"RESULT (\d+)/(\d+)", t)
        STATE["final_quality"] = {"rc": rc, "result": mm.group(0) if mm else None}
        log(f"QUALITY {STATE['final_quality']}")
        if not mm or mm.group(1) != mm.group(2):
            log("WARN quality not 16/16 on final -> falling back to v6best default")
            STATE["fallback"] = True
            if STATE["mtp_weights"] == "c93e56b":
                sh(f"{PY} {SA}/update_mtp_weights_v11_1.py --rollback", f"{OUT}/mtp_rollback_final.log", timeout=1800)
                STATE["mtp_weights"] = "old(rolled back)"
            if STATE.get("humming_installed"):
                humming_restore()
            exp("fallback_v6", {}, do_perf=False, cfg_base=V6)
    else:
        log("WARN final boot failed -> starting v6best default")
        if STATE.get("humming_installed"):
            humming_restore()
        exp("fallback_v6", {}, do_perf=False, cfg_base=V6)
    save()
    finish(fin)


def fmt(v):
    return "-" if v in (None, 0, "") else str(v)


def finish(fin):
    L = [f"# V11.2 R1 结果（{TS}）", "", f"- 输出目录：`{OUT}`",
         f"- 金标可用：{STATE['gold_ok']}（False 时所有保留决策仅按性能，标为 UNVERIFIED）",
         f"- MTP 权重：{STATE['mtp_weights']}", f"- 最终配置：`{json.dumps(STATE['best_cfg'])}`",
         f"- 最终质量：{STATE.get('final_quality')}", "",
         "| 实验 | 启动 | capped | KV | bs1(v6口径) | bs1修正 | bs1真实文本 | accept(合成/服务端/真实) | C4 | C16 | 等价门 | Prefill |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in STATE["steps"]:
        b = r.get("boot") or {}
        p = r.get("perf") or {}
        e = r.get("equiv") or {}
        pf = " ".join(f"{x.get('target')}:{round(x['tps']) if x.get('tps') else 'FAIL'}" for x in (r.get("prefill") or []))
        L.append("| {} | {} | {} | {} | {} | {} | {} | {}/{}/{} | {} | {} | {} | {} |".format(
            r["name"], "OK" if b.get("ok") else f"FAIL rc={b.get('rc')}", fmt(b.get("capped_to")), fmt(b.get("kv_tokens")),
            fmt(p.get("bs1_v6_median")), fmt(p.get("bs1_corrected_median")), fmt(p.get("bs1_real_corrected_median")),
            fmt(p.get("bs1_accept_median")), fmt(p.get("server_accept_len_median")), fmt(p.get("bs1_real_accept_median")),
            fmt((p.get("C4") or {}).get("v6_tps")), fmt((p.get("C16") or {}).get("v6_tps")),
            ("PASS" if e.get("pass") else "FAIL") if e else "-", pf or "-"))
    L += ["", f"- Humming 适配是否保留在线上={STATE.get('humming_installed')}"]
    L += ["", "## 决策", ""] + [f"- {json.dumps(d, ensure_ascii=False)}" for d in STATE["decisions"]]
    L += ["", "v6 历史同口径参照：bs1 246.7–274.0 t/s，C16 1,415.9–1,455.7 t/s，1M+MTP 263.51 s"]
    open(f"{OUT}/summary.md", "w").write("\n".join(L) + "\n")
    save()
    tgz = f"/opt/logs/v11_2_r1_results_{TS}.tar.gz"
    with tarfile.open(tgz, "w:gz") as t:
        t.add(OUT, arcname=os.path.basename(OUT))
        for f in glob.glob("/opt/logs/sglang_r1_*.log"):
            t.add(f, arcname=os.path.basename(OUT) + "/server_logs/" + os.path.basename(f))
    log(f"DONE -> {tgz}")
    print("R1_RESULTS_TGZ=" + tgz)


if __name__ == "__main__":
    try:
        main()
    except Exception as ex:
        log(f"FATAL {ex!r}")
        STATE["fatal"] = repr(ex)
        save()
        finish(None)
