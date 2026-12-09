#!/usr/bin/env python3
"""炸绷 A100 仓库脱敏自查。

用法:
    python scripts/check_secrets.py            # 扫描当前仓库
    python scripts/check_secrets.py <path>     # 扫描指定目录

退出码 1 表示发现疑似敏感信息。CI 会跑这个脚本。
"""
import os
import re
import sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", ".idea", ".vscode"}
SKIP_EXT = {
    ".so", ".a", ".o", ".dll", ".dylib", ".exe", ".pyc", ".whl", ".pt", ".pth",
    ".safetensors", ".gguf", ".bin", ".onnx", ".zip", ".7z", ".tar", ".tgz",
    ".gz", ".bz2", ".xz", ".zst", ".zstd", ".png", ".jpg", ".jpeg", ".webp",
    ".gif", ".ico", ".pdf", ".db", ".sqlite", ".pack", ".idx", ".npy", ".npz",
}

PATTERNS = {
    "github_token": (re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"), None),
    "github_pat": (re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), None),
    "gitlab_token": (re.compile(r"glpat-[A-Za-z0-9_\-]{16,}"), None),
    "openai_key": (re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}\b"), None),
    "hf_token": (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), None),
    "aws_key": (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), None),
    "aliyun_key": (re.compile(r"\bLTAI[0-9A-Za-z]{12,}\b"), None),
    "google_key": (re.compile(r"\bAIza[0-9A-Za-z_\-]{30,}\b"), None),
    "slack_token": (re.compile(r"xox[baprs]-[A-Za-z0-9\-]{10,}"), None),
    "private_key": (re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----"), None),
    "ssh_public_key": (re.compile(r"(?:ssh-(?:rsa|ed25519|dss)|ecdsa-sha2-nistp\d+)\s+AAAA[A-Za-z0-9+/=]{20,}"), re.compile(r"<SSH_PUBLIC_KEY>")),
    "gateway_domain": (re.compile(r"587\.lol", re.I), None),
    "internal_domain": (re.compile(r"(?:pjlab\.org\.cn|baidu-int\.com)", re.I), None),
    "windows_user_path": (re.compile(r"C:\\Users\\(?!<USER>)[A-Za-z0-9._-]+"), re.compile(r"<USER>")),
    "home_user_path": (re.compile(r"/home/(?!<USER>)[A-Za-z0-9._-]+"), re.compile(r"/home/(?:<USER>|foo|bench|me|user)\b")),
    "cloudflare_token": (re.compile(r"(?i)(?:CF_API_TOKEN|TUNNEL_TOKEN)\s*[=:]\s*[A-Za-z0-9_\-]{10,}"), None),
    "quick_tunnel": (re.compile(r"\b(?!api\.|www\.)(?:[a-z0-9-]+\.)+trycloudflare\.com\b", re.I), re.compile(r"<QUICK_TUNNEL_HOST>")),
}

IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
ALLOWED_IPS = {"127.0.0.1", "0.0.0.0", "255.255.255.255", "255.255.255.0"}


def iter_files():
    for dp, dn, fns in os.walk(ROOT):
        dn[:] = [d for d in dn if d not in SKIP_DIRS]
        for fn in fns:
            p = os.path.join(dp, fn)
            if os.path.splitext(fn)[1].lower() in SKIP_EXT:
                continue
            try:
                if os.path.getsize(p) > 30 * 1024 * 1024:
                    continue
            except OSError:
                continue
            yield p


def main():
    hits = []
    for p in iter_files():
        rel = os.path.relpath(p, ROOT)
        try:
            text = open(p, "r", encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for name, (rx, allow) in PATTERNS.items():
            for m in rx.finditer(text):
                s = m.group(0)
                if allow and allow.search(s):
                    continue
                line = text.count("\n", 0, m.start()) + 1
                hits.append((name, rel, line, s[:120]))
        for m in IPV4.finditer(text):
            if m.group(0) not in ALLOWED_IPS:
                line = text.count("\n", 0, m.start()) + 1
                hits.append(("ipv4", rel, line, m.group(0)))

    if not hits:
        print(f"[OK] 扫描 {ROOT}：未发现敏感模式")
        return 0

    print(f"[FAIL] 发现 {len(hits)} 处疑似敏感信息：\n")
    for name, rel, line, s in hits[:200]:
        print(f"  {name:18s} {rel}:{line}  {s}")
    if len(hits) > 200:
        print(f"  ... 其余 {len(hits) - 200} 处已省略")
    print("\n请脱敏后再提交。规则见 SANITIZATION.md。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
