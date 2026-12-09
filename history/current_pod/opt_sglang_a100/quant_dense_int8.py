#!/usr/bin/env python3
"""Stream-quantize Qwen4 dense backbone to W8A8 INT8 (per-channel symmetric).

Targets (weight -> int8, + weight_scale bf16 [N,1]):
  linear_attn.{in_proj_qkv,in_proj_z,out_proj}
  self_attn.{q_proj,k_proj,v_proj,o_proj}
  mlp.shared_expert.{gate_proj,up_proj,down_proj}
Everything else is copied byte-identical (HC, router, norms, conv1d, in_proj_a/b,
indexer, PLE, visual, mtp, lm_head stay BF16/FP8).

Memory discipline: reads each source shard lazily, accumulates <=~1.5 GB per
output shard, never holds the whole shard.

Usage:
  python quant_dense_int8.py --src DIR --dst DIR [--dry-run] [--shard-gb 1.5]
"""
import argparse
import json
import os
import re
import shutil
import sys
import time

import torch
from safetensors import safe_open
from safetensors.torch import save_file

TARGET_PATTERNS = [
    re.compile(r"\.linear_attn\.(in_proj_qkv|in_proj_z|out_proj)\.weight$"),
    re.compile(r"\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.weight$"),
    re.compile(r"\.mlp\.shared_expert\.(gate_proj|up_proj|down_proj)\.weight$"),
]

NEW_IGNORE = [
    "lm_head",
    "re:.*lm_head.*",
    "re:.*embed_tokens.*",
    "re:.*visual.*",
    "re:.*linear_attn\\.A_log.*",
    "re:.*linear_attn\\.conv1d.*",
    "re:.*linear_attn\\.dt_bias.*",
    "re:.*linear_attn\\.norm.*",
    "re:.*linear_attn\\.in_proj_a.*",
    "re:.*linear_attn\\.in_proj_b.*",
    "re:.*self_attn\\.q_norm.*",
    "re:.*self_attn\\.k_norm.*",
    "re:.*self_attn\\.indexer.*",
    "re:.*shared_expert_gate.*",
    "re:.*mlp\\.gate.*",
    "re:.*hyper_connection.*",
    "re:.*[.]ple[.].*",
    "re:.*mtp.*",
]


def is_target(name: str) -> bool:
    if name.startswith("mtp."):
        return False
    return any(p.search(name) for p in TARGET_PATTERNS)


def quant_one(t: torch.Tensor):
    """[N,K] bf16 -> (int8 [N,K], bf16 [N,1]) per-channel symmetric."""
    amax = t.abs().max(dim=1, keepdim=True).values.float()
    scale = (amax / 127.0).clamp(min=1e-8)
    q = torch.round(t.float() / scale).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="/opt/models/qwen4-int8-loop2")
    ap.add_argument("--dst", default="/opt/models/qwen4-int8-loop2-d8")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--shard-gb", type=float, default=1.5)
    a = ap.parse_args()

    idx = json.load(open(os.path.join(a.src, "model.safetensors.index.json"))
                    )["weight_map"]
    src_files = sorted({v for v in idx.values()})
    per_file = {}
    for name, fn in idx.items():
        per_file.setdefault(fn, []).append(name)

    tg = [n for n in idx if is_target(n)]
    print("targets: %d tensors in %d/%d shards" % (
        len(tg), len({idx[n] for n in tg}), len(src_files)))
    # size estimate needs per-tensor shape; use header scan
    if a.dry_run:
        from safetensors import safe_open as so
        tot = 0
        kinds = {}
        for f in src_files:
            with so(os.path.join(a.src, f), framework="pt") as h:
                for n in h.keys():
                    if is_target(n):
                        sl = h.get_slice(n)
                        tot += sl.get_shape()[0] * sl.get_shape()[1] * 2
                        kinds[n.split(".")[-2]] = kinds.get(n.split(".")[-2], 0) + 1
        print("target BF16 bytes: %.3f GB" % (tot / 1e9))
        print("by module:", kinds)
        print("ignore list would be:", NEW_IGNORE)
        return

    dst = a.dst
    if os.path.exists(dst):
        print("dst exists, aborting: " + dst, file=sys.stderr)
        sys.exit(1)
    os.makedirs(dst, exist_ok=True)

    # non-tensor files
    for fn in os.listdir(a.src):
        src_fp = os.path.join(a.src, fn)
        if fn.endswith(".safetensors") or fn == "model.safetensors.index.json":
            continue
        if not os.path.isfile(src_fp):
            print("  skip non-file:", fn)
            continue
        shutil.copy2(src_fp, os.path.join(dst, fn))
    cfg = json.load(open(os.path.join(a.src, "config.json")))
    cfg["quantization_config"]["ignore"] = NEW_IGNORE
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=1)

    new_map = {}
    buf, buf_bytes = {}, 0
    out_i = [0]
    limit = int(a.shard_gb * 1e9)
    t0 = time.time()
    done_targets = 0

    def flush():
        nonlocal buf, buf_bytes
        if not buf:
            return
        out_i[0] += 1
        fn = "model-d8-%05d.safetensors" % out_i[0]
        save_file(buf, os.path.join(dst, fn), metadata={"format": "pt"})
        for k in buf:
            if k.endswith(".weight_scale") and k[:-len(".weight_scale")] not in idx:
                new_map[k] = fn
            else:
                new_map[k] = fn
        print("  wrote %s (%.2f GB, %d tensors, %.0fs)" % (
            fn, buf_bytes / 1e9, len(buf), time.time() - t0), flush=True)
        buf, buf_bytes = {}, 0

    for f in src_files:
        path = os.path.join(a.src, f)
        has_t = any(is_target(n) for n in per_file[f])
        if not has_t:
            os.link(path, os.path.join(dst, os.path.basename(f)))
            for n in per_file[f]:
                new_map[n] = os.path.basename(f)
            print("  hardlinked %s (%d tensors)" % (f, len(per_file[f])), flush=True)
            continue
        with safe_open(path, framework="pt") as h:
            for name in h.keys():
                t = h.get_tensor(name)
                if is_target(name):
                    q, s = quant_one(t)
                    buf[name] = q
                    buf[name[:-len(".weight")] + ".weight_scale"] = s
                    buf_bytes += q.numel() + s.numel() * 2
                    done_targets += 1
                else:
                    buf[name] = t
                    buf_bytes += t.numel() * t.element_size()
                del t
                if buf_bytes >= limit:
                    flush()
        print("done shard %s (%.0fs)" % (f, time.time() - t0), flush=True)
    flush()

    old_map = idx
    full = {}
    for k, fn in new_map.items():
        full[k] = fn
    # sanity: every original key present (targets replaced by q+scale)
    missing = [k for k in old_map if k not in full and not is_target(k)]
    print("missing untouched keys:", len(missing), missing[:3])
    json.dump({"metadata": {"format": "pt"}, "weight_map": full},
              open(os.path.join(dst, "model.safetensors.index.json"), "w"), indent=1)
    print("OK targets=%d files=%d total=%.1f GB elapsed=%.0fs" % (
        done_targets, out_i[0], sum(os.path.getsize(os.path.join(dst, x))
                                   for x in os.listdir(dst) if x.endswith(".safetensors")) / 1e9,
        time.time() - t0))


main()
