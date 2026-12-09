#!/usr/bin/env python3
"""qwen4_fetch.py - download a Qwen4 repo from hf-mirror (fallback ModelScope).

Usage:
  python3 qwen4_fetch.py Qwen/Qwen4-27B /opt/models/qwen4-27b --dry-run
  python3 qwen4_fetch.py Qwen/Qwen4-27B /opt/models/qwen4-27b --workers 24

Downloads only inference files (safetensors/json/jinja/txt/...); big files go
through /data/tools/pdl.py for 16-24 way ranged downloads. Verifies size and,
when hf-mirror exposes an LFS oid, sha256. Writes MANIFEST.tsv.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time
import urllib.parse, urllib.request

HF = "https://hf-mirror.com"
MS = "https://modelscope.cn"
UA = {"User-Agent": "qwen4-fetch/1.0"}
PDL = "/data/tools/pdl.py"
GIB = 1024 ** 3

EXCLUDE_DIRS = ("original/", "bf16/", "fp8/", "int4/", "int8/", "gguf/", "awq/", "gptq/", ".cache/")
EXCLUDE_EXT = (".md", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".mp4", ".gguf", ".pth", ".bin", ".zip", ".tar", ".gz", ".onnx", ".pt")


def get(url, timeout=60):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def tree_hf(repo):
    data = json.loads(get(f"{HF}/api/models/{repo}/tree/main?recursive=true"))
    out = []
    for f in data:
        if f.get("type") != "file":
            continue
        out.append((f["path"], int(f.get("size") or 0), (f.get("lfs") or {}).get("oid")))
    return out


def tree_ms(repo):
    data = json.loads(get(f"{MS}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"))
    files = ((data.get("Data") or {}).get("Files") or [])
    out = []
    for f in files:
        if not f.get("Path"):
            continue
        sha = f.get("Sha256")
        if not (isinstance(sha, str) and len(sha) == 64):
            sha = None
        out.append((f["Path"], int(f.get("Size") or 0), sha))
    return out


def resolve(repo, path, source):
    q = urllib.parse.quote(path)
    return f"{MS}/models/{repo}/resolve/master/{q}" if source == "ms" else f"{HF}/{repo}/resolve/main/{q}"


def wanted(path, prefix, all_files):
    if path in (".gitattributes", "README.md") or path.endswith(".md"):
        return False
    if not all_files:
        low = path.lower()
        if any(low.startswith(d) or ("/" + d) in low for d in EXCLUDE_DIRS):
            return False
        if low.endswith(EXCLUDE_EXT):
            return False
        if prefix and not path.startswith(prefix):
            return False
    return True


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def http_download(url, out, timeout=120):
    tmp = out + ".part"
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r, open(tmp, "wb") as w:
        shutil.copyfileobj(r, w, 1 << 20)
    os.replace(tmp, out)


def pdl_download(url, out, workers, chunk_mb):
    if not os.path.exists(PDL):
        http_download(url, out)
        return
    tmp = out + ".part"
    subprocess.run([sys.executable, PDL, url, tmp, str(workers), str(chunk_mb)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
    os.replace(tmp, out)
    shutil.rmtree(tmp + ".parts", ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("dest")
    ap.add_argument("--source", choices=["auto", "hf", "ms"], default="auto")
    ap.add_argument("--prefix", default="")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--chunk-mb", type=int, default=32)
    ap.add_argument("--small-mb", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files, source, err = None, args.source, []
    for s in (["hf", "ms"] if args.source == "auto" else [args.source]):
        try:
            files = tree_hf(args.repo) if s == "hf" else tree_ms(args.repo)
            if files:
                source = s
                break
        except Exception as e:
            err.append(f"{s}: {e}")
    if not files:
        print("FETCH_FAIL repo not reachable:", "; ".join(err))
        return 3

    todo = [(p, sz, sha) for (p, sz, sha) in files if wanted(p, args.prefix, args.all)]
    total = sum(sz for _, sz, _ in todo)
    print(f"repo={args.repo} source={source} files={len(todo)} total={total/GIB:.2f} GiB dest={args.dest}")
    for p, sz, _ in todo:
        print(f"  {sz/GIB:8.2f} GiB  {p}")
    if args.dry_run:
        return 0

    os.makedirs(args.dest, exist_ok=True)
    manifest = os.path.join(args.dest, "MANIFEST.tsv")
    ok = skip = fail = 0
    t0 = time.time()
    with open(manifest, "a", encoding="utf-8") as mf:
        for i, (p, sz, expect) in enumerate(todo, 1):
            dst = os.path.join(args.dest, p)
            os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
            if os.path.exists(dst) and os.path.getsize(dst) == sz:
                print(f"[{i}/{len(todo)}] SKIP {p}", flush=True)
                skip += 1
                continue
            url = resolve(args.repo, p, source)
            print(f"[{i}/{len(todo)}] GET  {p} ({sz/GIB:.2f} GiB)", flush=True)
            try:
                if sz <= args.small_mb * 1024 * 1024:
                    http_download(url, dst)
                else:
                    pdl_download(url, dst, args.workers, args.chunk_mb)
            except Exception as e:
                print(f"  FAIL {p}: {e}", flush=True)
                fail += 1
                continue
            got = os.path.getsize(dst)
            if got != sz:
                print(f"  SIZE_MISMATCH {p} got={got} want={sz}", flush=True)
                fail += 1
                continue
            digest = sha256_file(dst) if (sz > 1024 * 1024 or expect) else ""
            if expect and digest != expect:
                print(f"  SHA_MISMATCH {p} got={digest} want={expect}", flush=True)
                fail += 1
                continue
            mf.write(f"{digest}\t{sz}\t{p}\n")
            mf.flush()
            ok += 1
    el = time.time() - t0
    open(os.path.join(args.dest, ".download_complete"), "w").write(
        f"repo={args.repo} source={source} files={len(todo)} total={total} ok={ok} skip={skip} fail={fail}\n")
    print(f"DONE ok={ok} skip={skip} fail={fail} elapsed={el:.0f}s avg={(total*ok/len(todo)/max(el,1))/1e6:.1f} MB/s")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())