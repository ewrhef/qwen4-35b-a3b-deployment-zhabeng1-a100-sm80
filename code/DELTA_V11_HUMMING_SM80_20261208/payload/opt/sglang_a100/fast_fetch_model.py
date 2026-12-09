#!/usr/bin/env python3
"""Fast parallel model downloader (6 streams, no artificial 80M throttle, periodic fadvise)."""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = os.environ.get("QWEN4_REPO", "Avesed/Qwen4-35B-A3B-INT8-W8A8")
BASE = os.environ.get("QWEN4_HF_MIRROR", "https://hf-mirror.com")
DST = "/opt/models/qwen4-int8-w8a8"
MAN = "/opt/sglang_a100/model_files.json"
WORKERS = int(os.environ.get("FETCH_WORKERS", "6"))
CHUNK = 16 * 1024 * 1024  # 16 MiB

os.makedirs(DST, exist_ok=True)
_lock = threading.Lock()


def drop_cache(fd, offset=0, length=0):
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
    except Exception:
        pass


def fetch_one(entry):
    path = entry["path"]
    size = int(entry.get("size", 0))
    dst = os.path.join(DST, path)
    if os.path.exists(dst) and (size == 0 or os.path.getsize(dst) == size):
        return path, "skip"
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    url = f"{BASE}/{REPO}/resolve/main/{path}?download=true"
    tmp = dst + ".part"
    for attempt in range(1, 8):
        try:
            got = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            headers = {"User-Agent": "curl/8.0"}
            if got > 0 and (size == 0 or got < size):
                headers["Range"] = f"bytes={got}-"
                mode = "ab"
            else:
                got = 0
                mode = "wb"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, mode) as f:
                fd = f.fileno()
                flushed = got
                while True:
                    buf = resp.read(CHUNK)
                    if not buf:
                        break
                    f.write(buf)
                    got += len(buf)
                    if got - flushed >= 64 * 1024 * 1024:
                        f.flush()
                        drop_cache(fd, flushed, got - flushed)
                        flushed = got
                f.flush()
                os.fsync(fd)
                drop_cache(fd, 0, 0)
            if size == 0 or os.path.getsize(tmp) == size:
                os.replace(tmp, dst)
                return path, f"ok {os.path.getsize(dst)}"
        except Exception as exc:
            with _lock:
                print(f"[retry {attempt}] {path}: {exc}", flush=True)
            time.sleep(min(15, 2 * attempt))
    return path, "FAIL"


def main():
    files = [f for f in json.load(open(MAN)) if f.get("type") == "file"]
    files.sort(key=lambda f: f.get("size", 0), reverse=True)
    t0 = time.perf_counter()
    fails = []
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = [ex.submit(fetch_one, f) for f in files]
        for fu in as_completed(futs):
            path, st = fu.result()
            print(f"[{time.perf_counter()-t0:6.1f}s] {st:18s} {path}", flush=True)
            if st == "FAIL":
                fails.append(path)
    if fails:
        print("FAILED:", fails, file=sys.stderr)
        sys.exit(1)
    print(f"ALL {len(files)} FILES READY in {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()
