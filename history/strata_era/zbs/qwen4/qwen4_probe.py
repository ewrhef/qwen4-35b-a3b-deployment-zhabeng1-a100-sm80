#!/usr/bin/env python3
"""qwen4_probe.py - inspect a Qwen4 repo before downloading.

Usage:
  python3 qwen4_probe.py Qwen/Qwen4-27B
  python3 qwen4_probe.py Qwen/Qwen4-27B --source ms --json /tmp/probe.json

Reads the repo tree + config.json from hf-mirror (or ModelScope), prints
architecture, quantization, MTP/vision/PLE presence, size, and a KV budget
estimate for A100-80G. Exit 2 if no safetensors are present.
"""
import argparse, json, os, sys, urllib.request, urllib.parse

HF = "https://hf-mirror.com"
MS = "https://modelscope.cn"
UA = {"User-Agent": "qwen4-probe/1.0"}
GIB = 1024 ** 3


def get(url, timeout=40):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def tree_hf(repo):
    data = json.loads(get(f"{HF}/api/models/{repo}/tree/main?recursive=true"))
    return [(f["path"], int(f.get("size") or 0)) for f in data if f.get("type") == "file"]


def tree_ms(repo):
    data = json.loads(get(f"{MS}/api/v1/models/{repo}/repo/files?Revision=master&Recursive=true"))
    d = data.get("Data") or {}
    files = d.get("Files") or []
    out = []
    for f in files:
        if f.get("Type") in ("blob", "file") or f.get("Path"):
            out.append((f["Path"], int(f.get("Size") or 0)))
    return out


def resolve(repo, path, source):
    q = urllib.parse.quote(path)
    if source == "ms":
        return f"{MS}/models/{repo}/resolve/master/{q}"
    return f"{HF}/{repo}/resolve/main/{q}"


def human(n):
    return f"{n/GIB:.2f} GiB" if n >= GIB else f"{n/1024/1024:.1f} MiB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("--source", choices=["auto", "hf", "ms"], default="auto")
    ap.add_argument("--json", default="")
    ap.add_argument("--mem-gib", type=float, default=80.0)
    ap.add_argument("--mem-frac", type=float, default=0.90)
    ap.add_argument("--ctx", type=int, default=524288)
    args = ap.parse_args()

    source = args.source
    files = None
    err = []
    order = ["hf", "ms"] if source == "auto" else [source]
    for s in order:
        try:
            files = tree_hf(args.repo) if s == "hf" else tree_ms(args.repo)
            if files:
                source = s
                break
        except Exception as e:
            err.append(f"{s}: {e}")
    if not files:
        print("PROBE_FAIL repo not reachable:", "; ".join(err))
        return 3

    total = sum(sz for _, sz in files)
    safet = [(p, sz) for p, sz in files if p.endswith(".safetensors")]
    mtp = [p for p, _ in files if "mtp" in p.lower()]
    ple = [p for p, _ in files if "ple" in p.lower() or "ngram" in p.lower()]
    cfg = None
    try:
        cfg = json.loads(get(resolve(args.repo, "config.json", source)))
    except Exception as e:
        print("WARN config.json not readable:", e)

    text = (cfg or {}).get("text_config") or (cfg or {})
    arch = (cfg or {}).get("architectures")
    model_type = (cfg or {}).get("model_type") or text.get("model_type")
    n_layers = text.get("num_hidden_layers")
    hidden = text.get("hidden_size")
    n_heads = text.get("num_attention_heads")
    kvh = text.get("num_key_value_heads") or n_heads
    hd = text.get("head_dim") or ((hidden // n_heads) if hidden and n_heads else None)
    layer_types = text.get("layer_types") or []
    interval = text.get("full_attention_interval")
    full = sum(1 for x in layer_types if x != "linear_attention")
    if not full and n_layers:
        full = (n_layers // interval) if interval else n_layers
    ctx = text.get("max_position_embeddings") or (cfg or {}).get("max_position_embeddings")
    quant = (cfg or {}).get("quantization_config") or text.get("quantization_config") or {}
    qm = (quant or {}).get("quant_method")
    qf = (quant or {}).get("format")
    vision = "vision_config" in (cfg or {}) or any("visual" in p for p, _ in files)
    mtp_n = text.get("mtp_num_hidden_layers")

    kv_bpt = None
    if full and kvh and hd:
        kv_bpt = 2 * full * kvh * hd * 1  # fp8 KV = 1 byte
    weights = sum(sz for _, sz in safet)
    mamba_gib = 20.0 if layer_types else 0.0  # empirical for 64 GDN slots incl. spec intermediates
    budget = args.mem_gib * args.mem_frac
    draft_gib = (sum(sz for p, sz in files if "mtp" in p.lower()) / GIB) if mtp else 0.0
    kv_gib = budget - weights / GIB - mamba_gib - 2.0 - draft_gib
    kv_tokens = int(kv_gib * GIB / kv_bpt) if kv_bpt and kv_gib > 0 else 0

    print("repo        ", args.repo)
    print("source      ", source)
    print("files       ", len(files), "total", human(total), "safetensors", len(safet), human(weights))
    print("arch        ", arch, "model_type", model_type)
    print("layers      ", n_layers, "hidden", hidden, "heads", n_heads, "kv_heads", kvh, "head_dim", hd)
    print("attention   ", f"attn_layers={full} (non-linear) interval={interval} types={len(layer_types)}")
    print("context     ", ctx, "-> target", args.ctx)
    print("quant       ", qm, qf)
    print("mtp         ", sr(mtp, 5), "layers", mtp_n)
    print("vision      ", vision, "ple", sr(ple, 5))
    print("weights     ", f"{weights/GIB:.2f} GiB")
    print("kv/token    ", f"{kv_bpt/1024:.1f} KiB" if kv_bpt else "unknown")
    print("kv budget   ", f"{kv_gib:.1f} GiB -> {kv_tokens:,} tokens" if kv_tokens else "unknown")
    print("fit 512K    ", "YES" if kv_tokens >= args.ctx * 1.05 else "NO/RISKY")
    if mtp:
        print("spec        ", "NEXTN (official MTP present)")
    print("gated/empty ", "NO SAFETENSORS" if not safet else "ok")
    if args.json:
        json.dump({
            "repo": args.repo, "source": source, "total": total, "files": len(files),
            "safetensors": len(safet), "weights": weights, "arch": arch, "model_type": model_type,
            "n_layers": n_layers, "hidden": hidden, "kv_heads": kvh, "head_dim": hd,
            "full_attention_layers": full, "context": ctx, "quant_method": qm, "quant_format": qf,
            "mtp": mtp, "ple": ple, "vision": vision, "kv_bytes_per_token": kv_bpt,
            "kv_tokens_estimate": kv_tokens,
        }, open(args.json, "w"), indent=1)
    return 0 if safet else 2


def sr(xs, n):
    if not xs:
        return "-"
    return ", ".join(xs[:n]) + (" ..." if len(xs) > n else "")


if __name__ == "__main__":
    sys.exit(main())