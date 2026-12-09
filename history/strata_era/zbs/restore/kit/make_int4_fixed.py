#!/usr/bin/env python3
"""Rebuild a COMPLETE INT4 "fixed" model dir from the public repo - no torch, no GPU.

Why this exists
---------------
The repo's INT4/W4A16 ships 48 pairs of in_proj_a / in_proj_b whose output dim is 48,
not a multiple of 64, so Marlin / compressed-tensors cannot pack them. Production fixed it
by de-quantizing those layers back to BF16 and fusing a+b into one in_proj_ba with N=96.

That fusion is row-major concat along dim 0, so it is pure byte concatenation: the whole
patch can be built with the stdlib only. Total download is 47.2 MB, not 55 GB.

It also produces a self-contained model directory (shard symlinks + patched index +
512K YaRN config), i.e. exactly what --model-path needs.

Usage:
  python3 make_int4_fixed.py --base /opt/models/coder390/INT4/W4A16 \\
                             --out  /opt/models/coder390-int4-fixed --apply
  python3 make_int4_fixed.py --help
"""
import argparse, json, os, shutil, struct, sys, urllib.request

REPO = ("nerkyor/Qwen3.8-27B-Coder390-EfficientThink-Opus5.5-GPT6Astra-"
        "Grok4.7-DSV4Pro-K3-SFT-RLOO-MTP-DFlash2")
BASE = "https://hf-mirror.com/" + REPO + "/resolve/main"
PATCH = "patch_bf16.safetensors"

def get(url, rng=None, tries=3):
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl/8"})
            if rng:
                req.add_header("Range", "bytes=%d-%d" % rng)
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.read()
        except Exception as e:
            last = e
    raise last

def remote_index(path):
    return json.loads(get(BASE + "/" + path))

def plan(bad_layers_file):
    if bad_layers_file:
        bad = json.load(open(bad_layers_file))
        packed = {b["layer"] for b in bad}
    else:
        idx4 = remote_index("INT4/W4A16/model.safetensors.index.json")
        packed = {k[:-len(".weight_packed")] for k in idx4["weight_map"]
                  if k.endswith(".weight_packed")}
        idxb = remote_index("BF16/model.safetensors.index.json")
        shapes = {}
        for sh in sorted(set(idxb["weight_map"].values())):
            n = struct.unpack("<Q", get(BASE + "/BF16/" + sh, (0, 7)))[0]
            hdr = json.loads(get(BASE + "/BF16/" + sh, (8, 8 + n - 1)))
            hdr.pop("__metadata__", None)
            for name, meta in hdr.items():
                shapes[name] = (sh, meta["data_offsets"], meta["dtype"], meta["shape"])
        bad = []
        for layer in sorted(packed):
            key = layer + ".weight"
            if key not in shapes:
                continue
            sh, off, dt, shape = shapes[key]
            if shape and shape[0] % 64 != 0:
                bad.append({"layer": layer, "shard": sh, "off": off,
                            "dtype": dt, "shape": shape})
    pairs = {}
    for b in bad:
        if b["layer"].endswith(".in_proj_a"):
            pairs.setdefault(b["layer"][:-len(".in_proj_a")], {})["a"] = b
        elif b["layer"].endswith(".in_proj_b"):
            pairs.setdefault(b["layer"][:-len(".in_proj_b")], {})["b"] = b
    return bad, pairs

def fetch_patch(bad):
    blobs = {}
    for i, b in enumerate(bad):
        s, e = b["off"]
        blobs[b["layer"]] = get(BASE + "/BF16/" + b["shard"], (s, e - 1))
        if (i + 1) % 20 == 0:
            print("      %d/%d" % (i + 1, len(bad)), flush=True)
    return blobs

def build_patch(bad, pairs, blobs):
    tensors, consumed = {}, set()
    for base, p in pairs.items():
        if "a" not in p or "b" not in p:
            continue
        ra, rb = blobs[base + ".in_proj_a"], blobs[base + ".in_proj_b"]
        sa, sb = p["a"]["shape"], p["b"]["shape"]
        assert sa[1:] == sb[1:], "trailing dims differ"
        tensors[base + ".in_proj_ba.weight"] = {
            "dtype": "BF16", "shape": [sa[0] + sb[0]] + list(sa[1:]),
            # SGLang fused in_proj_ba = [in_proj_b ; in_proj_a]（qwen3_5.py:1657/1940-1941），
            # b 在前。拼成 [a; b] 会让每个 GDN 层 beta/alpha 对调，模型静默崩坏。
            "data": rb + ra}
        consumed.add(base + ".in_proj_a")
        consumed.add(base + ".in_proj_b")
    for layer, raw in blobs.items():
        if layer in consumed:
            continue
        shp = next(x["shape"] for x in bad if x["layer"] == layer)
        tensors[layer + ".weight"] = {"dtype": "BF16", "shape": shp, "data": raw}
    return tensors

def write_safetensors(path, tensors):
    hdr, blobs, off = {}, [], 0
    for name in sorted(tensors):
        t = tensors[name]
        hdr[name] = {"dtype": t["dtype"], "shape": t["shape"],
                     "data_offsets": [off, off + len(t["data"])]}
        blobs.append(t["data"])
        off += len(t["data"])
    hj = json.dumps(hdr, separators=(",", ":")).encode()
    hj += b" " * ((-len(hj)) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)

def apply_yarn(cfg, ctx=524288, orig=262144):
    tc = cfg.get("text_config") or cfg
    rope = tc.get("rope_parameters") or {}
    rope.update({"rope_type": "yarn", "factor": float(ctx) / float(orig),
                 "original_max_position_embeddings": orig})
    tc["rope_parameters"] = rope
    tc["max_position_embeddings"] = ctx
    cfg["text_config"] = tc
    cfg["max_position_embeddings"] = ctx
    return cfg

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="dir with INT4 shards+index (local, or empty)")
    ap.add_argument("--out", required=True, help="dir to produce (becomes --model-path)")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--bad-layers", default=None, help="reuse a previously computed list (skips remote recon)")
    ap.add_argument("--patch-from", default=None, help="reuse an existing patch_bf16.safetensors")
    a = ap.parse_args()

    print("[1/5] planning ...")
    bad, pairs = plan(a.bad_layers)
    fusible = {k: v for k, v in pairs.items() if "a" in v and "b" in v}
    nbytes = sum(b["off"][1] - b["off"][0] for b in bad)
    print("      layers=%d  pairs=%d  fetch=%.1f MB" % (len(bad), len(fusible), nbytes / 1e6))
    if not a.apply:
        print("[dry-run] add --apply to write")
        return

    print("[2/5] patch ...")
    os.makedirs(a.out, exist_ok=True)
    dst_patch = os.path.join(a.out, PATCH)
    if a.patch_from:
        shutil.copyfile(a.patch_from, dst_patch)
        print("      copied from", a.patch_from)
    elif os.path.exists(dst_patch):
        print("      reusing existing", dst_patch)
    else:
        blobs = fetch_patch(bad)
        write_safetensors(dst_patch, build_patch(bad, pairs, blobs))
    print("      patch %.1f MB" % (os.path.getsize(dst_patch) / 1e6))

    print("[3/5] linking shards into model dir ...")
    ip = os.path.join(a.base, "model.safetensors.index.json")
    idx = json.load(open(ip)) if os.path.exists(ip) else remote_index("INT4/W4A16/model.safetensors.index.json")
    linked = 0
    for shard in sorted(set(idx["weight_map"].values())):
        src = os.path.join(a.base, shard)
        dst = os.path.join(a.out, shard)
        if os.path.exists(dst):
            continue
        if not os.path.exists(src):
            print("      WARN missing shard", shard)
            continue
        os.symlink(os.path.abspath(src), dst)
        linked += 1
    for extra in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                  "generation_config.json", "preprocessor_config.json",
                  "video_preprocessor_config.json"):
        src = os.path.join(a.base, extra)
        dst = os.path.join(a.out, extra)
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(os.path.abspath(src), dst)
            linked += 1
    print("      linked %d files" % linked)

    print("[4/5] rewriting index ...")
    wm = idx["weight_map"]
    for layer in {b["layer"] for b in bad}:
        for suf in (".weight_packed", ".weight_scale", ".weight_shape", ".weight"):
            wm.pop(layer + suf, None)
    consumed = set()
    for base in fusible:
        consumed.add(base + ".in_proj_a")
        consumed.add(base + ".in_proj_b")
    names = {}
    for base in fusible:
        names[base + ".in_proj_ba.weight"] = PATCH
    for b in bad:
        if b["layer"] in consumed:
            continue
        names[b["layer"] + ".weight"] = PATCH
    wm.update(names)
    json.dump(idx, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    missing = [v for v in set(wm.values()) if not os.path.exists(os.path.join(a.out, v))]
    if missing:
        print("      !! index references missing files:", missing[:3])
    else:
        print("      every index entry resolves inside model dir")

    print("[5/5] writing 512K config ...")
    cp = os.path.join(a.base, "config.json")
    cfg = json.load(open(cp)) if os.path.exists(cp) else remote_index("INT4/W4A16/config.json")
    apply_yarn(cfg)
    sub = cfg.get("text_config") or cfg
    q = sub.get("quantization_config") or cfg.get("quantization_config")
    if q is not None:
        ign = {i for i in (q.get("ignore") or [])
               if not (i.endswith("in_proj_a") or i.endswith("in_proj_b"))}
        for n in names:
            ign.add(n[:-len(".weight")])
        q["ignore"] = sorted(ign)
        print("      ignore entries: %d" % len(q["ignore"]))
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=2)
    print("DONE ->", a.out)

if __name__ == "__main__":
    main()
