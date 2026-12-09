#!/usr/bin/env python3
"""CPU-only recon for the INT4 surgery: which layers must be de-quantized back to BF16.

Reads only safetensors *headers* via HTTP Range, so it costs a few MB, not 55 GB.
This is the exact logic of deploy/w4_fix_step1.py, with no torch dependency.

Usage: python3 probe_w4_fix.py
"""
import json, struct, sys, urllib.request

REPO = ("nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-"
        "Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2")
BASE = "https://hf-mirror.com/" + REPO + "/resolve/main"

def get(url, rng=None, tries=3):
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            if rng:
                req.add_header("Range", "bytes=%d-%d" % rng)
            with urllib.request.urlopen(req, timeout=180) as r:
                return r.read()
        except Exception as e:
            last = e
    raise last

def read_header(shard):
    n = struct.unpack("<Q", get(BASE + "/BF16/" + shard, (0, 7)))[0]
    hdr = json.loads(get(BASE + "/BF16/" + shard, (8, 8 + n - 1)))
    hdr.pop("__metadata__", None)
    return n, hdr

def main():
    # 1. quantized layer set from the INT4 index
    idx4 = json.loads(get(BASE + "/INT4/W4A16/model.safetensors.index.json"))
    packed = {k[:-len(".weight_packed")] for k in idx4["weight_map"]
              if k.endswith(".weight_packed")}
    print("INT4 quantized layers:", len(packed))

    # 2. BF16 shard headers (metadata only)
    idxb = json.loads(get(BASE + "/BF16/model.safetensors.index.json"))
    shards = sorted(set(idxb["weight_map"].values()))
    print("BF16 shards:", len(shards))
    shapes = {}
    for sh in shards:
        n, hdr = read_header(sh)
        print("  %-40s header %6.0f KB  %4d tensors" % (sh, n / 1024, len(hdr)))
        for name, meta in hdr.items():
            shapes[name] = (sh, meta["data_offsets"], meta["dtype"], meta["shape"])

    # 3. layers whose fused / raw N is not a multiple of 64
    bad = []
    for layer in sorted(packed):
        key = layer + ".weight"
        if key not in shapes:
            continue
        sh, off, dt, shape = shapes[key]
        if shape and shape[0] % 64 != 0:
            bad.append({"layer": layer, "shard": sh, "off": off,
                        "dtype": dt, "shape": shape})
    total = sum(b["off"][1] - b["off"][0] for b in bad)
    print()
    print("LAYERS NEEDING BF16 PATCH: %d" % len(bad))
    print("BYTES TO FETCH FROM BF16: %d (%.1f MB)" % (total, total / 1e6))
    for b in bad[:8]:
        print("   %-58s %s %s" % (b["layer"], b["dtype"], b["shape"]))
    if len(bad) > 8:
        print("   ... %d more" % (len(bad) - 8))
    json.dump(bad, open("/tmp/bad_layers.json", "w"), indent=1)
    print("wrote /tmp/bad_layers.json")

if __name__ == "__main__":
    main()
