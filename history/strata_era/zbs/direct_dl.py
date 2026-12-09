import os, sys, mmap, subprocess, threading, queue, time

CHUNK = 32 * 1024 * 1024
WORKERS = 8
BLOCK = 4096


def get_size(url):
    out = subprocess.check_output(
        ["curl", "-sL", "--max-time", "60", "-r", "0-0", "-D", "-", "-o", "/dev/null", url],
        text=True
    )
    last = None
    for line in out.splitlines():
        low = line.lower()
        if low.startswith("content-range:"):
            part = line.split("/")[-1].strip()
            if part.isdigit():
                last = int(part)
        elif low.startswith("content-length:"):
            # fallback only; ranged response may be 1
            val = line.split(":", 1)[1].strip()
            if val.isdigit() and int(val) > 1:
                last = int(val)
    if not last:
        raise RuntimeError("no content-length/content-range")
    return last


def curl_range(url, start, end):
    return subprocess.Popen(
        ["curl", "-L", "--fail", "--retry", "2", "--max-time", "600",
         "-r", f"{start}-{end}", url],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )


def one(url, dest):
    size = get_size(url)
    print(f"FILE {dest} size={size}", flush=True)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_DIRECT, 0o644)
    os.ftruncate(fd, size)
    fd2 = os.open(dest, os.O_WRONLY | os.O_CREAT, 0o644)
    q = queue.Queue()
    for off in range(0, size, CHUNK):
        q.put((off, min(size, off + CHUNK) - 1))
    lock = threading.Lock()
    done = 0
    err = []

    def worker():
        nonlocal done
        buf = mmap.mmap(-1, CHUNK)
        view = memoryview(buf)
        while True:
            try:
                start, end = q.get_nowait()
            except queue.Empty:
                break
            exp = end - start + 1
            p = curl_range(url, start, end)
            got = 0
            try:
                while got < exp:
                    n = p.stdout.readinto(view[got:exp])
                    if not n:
                        break
                    got += n
                rc = p.wait()
            except Exception as e:
                rc = -1
                with lock:
                    err.append(str(e))
            if got != exp or rc != 0:
                with lock:
                    err.append(f"range {start}-{end} got={got} exp={exp} rc={rc}")
                break
            nd = got & ~(BLOCK - 1)
            if nd:
                os.pwrite(fd, view[:nd], start)
            if got > nd:
                os.pwrite(fd2, view[nd:got], start + nd)
            with lock:
                before = done // (1024 ** 3)
                done += got
                after = done // (1024 ** 3)
                if after != before:
                    print(f"PROGRESS {dest} {done}/{size}", flush=True)
        view.release()
        buf.close()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(WORKERS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    os.close(fd)
    os.close(fd2)
    st = os.stat(dest)
    if err:
        print("ERRORS", err[:5], flush=True)
        sys.exit(2)
    if st.st_size != size:
        print(f"SIZE_MISMATCH {dest} {st.st_size}!={size}", flush=True)
        sys.exit(3)
    print(f"DONE {dest} {size}", flush=True)


files = [
    ("https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf",
     "/code/models/qwen4-q5/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00001-of-00002.gguf"),
    ("https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf",
     "/code/models/qwen4-q5/UD-Q5_K_XL/Qwen4-35B-A3B-UD-Q5_K_XL-00002-of-00002.gguf"),
    ("https://modelscope.cn/models/unsloth/Qwen4-35B-A3B-GGUF/resolve/master/mmproj-BF16.gguf",
     "/code/models/qwen4-q5/mmproj-BF16.gguf"),
]
for u, d in files:
    one(u, d)
print("ALL_DONE", flush=True)
