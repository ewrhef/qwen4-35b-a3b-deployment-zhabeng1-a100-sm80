#!/usr/bin/env python3
"""Manifest downloader with page-cache pressure control (16GB cgroup).
Writes to /code (host xfs, persistent across container restarts).
"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = "Avesed/Qwen4-35B-A3B-INT8-W8A8"
BASE = "https://hf-mirror.com"
DST = "/code/models/qwen4-int8-w8a8"
LOG = "/code/logs/fetch_model.log"
MAN = "/code/sglang_a100/model_files.json"

os.makedirs(DST, exist_ok=True)
os.makedirs("/code/logs", exist_ok=True)


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def drop_cache(path):
    try:
        with open(path, "rb") as f:
            os.posix_fadvise(f.fileno(), 0, os.fstat(f.fileno()).st_size, os.POSIX_FADV_DONTNEED)
    except Exception:
        pass


def get(f):
    path = f["path"]
    size = f.get("size", 0)
    dst = os.path.join(DST, path)
    if os.path.exists(dst) and os.path.getsize(dst) == size:
        return path, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{BASE}/{REPO}/resolve/main/{path}?download=true"
    tmp = dst + ".part"
    for attempt in range(1, 8):
        rc = subprocess.call([
            "curl", "-fL", "--retry", "2", "--retry-delay", "5",
            "--connect-timeout", "20", "--max-time", "7200",
            "--limit-rate", "80M", "-o", tmp, url
        ])
        if rc == 0 and os.path.exists(tmp) and os.path.getsize(tmp) == size:
            drop_cache(tmp)
            os.replace(tmp, dst)
            subprocess.call(["sync"])
            return path, f"ok {size}"
        got = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        log(f"retry {attempt} {path} rc={rc} got={got}/{size}")
        time.sleep(8)
    return path, "FAIL"


def main():
    d = json.load(open(MAN))
    files = [f for f in d if f.get("type") == "file"]
    files.sort(key=lambda f: f.get("size", 0), reverse=True)
    log(f"files={len(files)} total={sum(f.get('size', 0) for f in files)} dst={DST}")
    fails = []
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(get, f): f for f in files}
        for i, fu in enumerate(as_completed(futs), 1):
            p, st = fu.result()
            if st == "FAIL":
                fails.append(p)
            log(f"{i}/{len(files)} {p} {st}")
    log(f"DONE fails={len(fails)} {fails}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
