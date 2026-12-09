#!/usr/bin/env python3
"""看门狗：主机 16GiB 无 swap，绝不允许 OOM。
anon > 13.0GiB：杀编译器和压测/工具客户端（先 TERM，3 秒后 KILL）
anon > 14.5GiB：再对 SGLang 主进程发 TERM（宁可重启也不能让内核 OOM）
每 10 秒记一行；oom_kill 计数一旦变化立刻记 ALERT。
启动：setsid nohup python3 watchdog.py >/dev/null 2>&1 &
"""
import os, signal, subprocess, time

LOG = "/data/zb1/results/ITER_01/watchdog/watchdog.log"
os.makedirs(os.path.dirname(LOG), exist_ok=True)
open("/data/zb1/watchdog.pid", "w").write(str(os.getpid()))
CLIENT = ["bench_zb1.py", "kl_drift.py", "tune_moe", "build_tokmap", "microbench", "cicc", "ptxas", "nvcc", "ninja", "cc1plus", "gen_tokmap"]
SOFT, HARD = 13.0 * 2**30, 14.5 * 2**30


def stat():
    d = {}
    try:
        for l in open("/sys/fs/cgroup/memory.stat"):
            k, v = l.split()
            d[k] = int(v)
    except Exception:
        pass
    try:
        d["current"] = int(open("/sys/fs/cgroup/memory.current").read())
        for l in open("/sys/fs/cgroup/memory.events"):
            k, v = l.split()
            d["ev_" + k] = int(v)
    except Exception:
        pass
    return d


def pids(pats):
    out = []
    for p in os.listdir("/proc"):
        if not p.isdigit() or int(p) == os.getpid():
            continue
        try:
            cmd = open(f"/proc/{p}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except Exception:
            continue
        if any(x in cmd for x in pats):
            out.append(int(p))
    return out


def kill(ps, why, f):
    for p in ps:
        try:
            os.kill(p, signal.SIGTERM)
        except Exception:
            pass
    time.sleep(3)
    for p in ps:
        try:
            os.kill(p, signal.SIGKILL)
        except Exception:
            pass
    f.write(f"{time.strftime('%F %T')} KILL {why} pids={ps}\n")
    f.flush()


def gpu():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return "?"


last_oom, n = None, 0
with open(LOG, "a") as f:
    f.write(f"{time.strftime('%F %T')} START pid={os.getpid()}\n")
    while True:
        s = stat()
        anon = s.get("anon", 0)
        oom = s.get("ev_oom_kill", 0)
        if last_oom is not None and oom != last_oom:
            f.write(f"{time.strftime('%F %T')} ALERT oom_kill {last_oom}->{oom}\n")
        last_oom = oom
        if anon > HARD:
            kill(pids(CLIENT), f"anon={anon/2**30:.2f}GiB>hard(clients)", f)
            kill(pids(["sglang.launch_server"]), f"anon={anon/2**30:.2f}GiB>hard(sglang)", f)
        elif anon > SOFT:
            kill(pids(CLIENT), f"anon={anon/2**30:.2f}GiB>soft", f)
        if n % 10 == 0:
            f.write(f"{time.strftime('%F %T')} anon={anon/2**30:.2f}GiB file={s.get('file',0)/2**30:.2f}GiB "
                    f"cur={s.get('current',0)/2**30:.2f}GiB oom_kill={oom} gpu={gpu()}\n")
            f.flush()
        n += 1
        time.sleep(1)
