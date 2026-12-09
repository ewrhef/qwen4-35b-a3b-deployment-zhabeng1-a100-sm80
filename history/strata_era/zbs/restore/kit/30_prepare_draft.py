#!/usr/bin/env python3
"""Dequantize the DFlash2 draft from FP8 to BF16 (A100 has no FP8 tensor cores).

Ported from the proven deploy/kit/30_prepare_model.py, but rewritten to stream one
tensor at a time. The original loaded the whole 2.4 GB draft into RAM and built a
full BF16 copy (peak ~8 GB) - dangerous under this host's 16 GiB cgroup.

Usage:
  python3 30_prepare_draft.py --src /opt/models/coder390/BF16/DFlash2-FP8 --dst /opt/models/coder390/dflash2/DFlash2-BF16
"""
import argparse, json, os, struct, sys

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--block-size", type=int, default=12,
                    help="dflash_config.block_size; must equal --speculative-dflash-block-size. "
                         "repo is trained at 8, production ran 12")
    a = ap.parse_args()
    import torch
    from safetensors import safe_open
    torch.set_grad_enabled(False)

    src = os.path.join(a.src, "model.safetensors")
    if not os.path.exists(src):
        sys.exit("no model.safetensors in " + a.src)
    os.makedirs(a.dst, exist_ok=True)

    with safe_open(src, framework="pt", device="cpu") as f:
        keys = list(f.keys())
        meta = {}
        for k in keys:
            sl = f.get_slice(k)
            meta[k] = (tuple(sl.get_shape()), str(sl.get_dtype()))

        scale_of = {}
        for k in keys:
            if k.endswith(".weight_scale_inv"):
                scale_of[k[:-len(".weight_scale_inv")] + ".weight"] = k

        outs = []
        for k in keys:
            if k.endswith(".weight_scale_inv"):
                continue
            outs.append((k, meta[k][0]))

        print("tensors in : %d" % len(keys))
        print("tensors out: %d" % len(outs))
        print("fp8 weights: %d" % len(scale_of))

        off, hdr = 0, {}
        for k, shape in outs:
            n = 1
            for dim in shape:
                n *= dim
            hdr[k] = {"dtype": "BF16", "shape": list(shape),
                      "data_offsets": [off, off + n * 2]}
            off += n * 2
        hj = json.dumps(hdr, separators=(",", ":")).encode()
        hj += b" " * ((-len(hj)) % 8)

        dst_path = os.path.join(a.dst, "model.safetensors")
        with open(dst_path, "wb") as out:
            out.write(struct.pack("<Q", len(hj)))
            out.write(hj)
            for i, (k, shape) in enumerate(outs):
                w = f.get_tensor(k)
                if k in scale_of and str(meta[k][1]).startswith("F8"):
                    sc = f.get_tensor(scale_of[k]).to(torch.bfloat16)
                    need_h = (w.shape[0] + 127) // 128
                    need_w = (w.shape[1] + 127) // 128
                    if sc.shape[0] < need_h or sc.shape[1] < need_w:
                        sys.exit("scale_inv %s too small: %s for weight %s"
                                 % (scale_of[k], tuple(sc.shape), tuple(w.shape)))
                    sc = sc.repeat_interleave(128, 0).repeat_interleave(128, 1)
                    sc = sc[:w.shape[0], :w.shape[1]]
                    b = (w.to(torch.bfloat16).float() * sc.float()).to(torch.bfloat16)
                else:
                    b = w.to(torch.bfloat16) if w.dtype != torch.bfloat16 else w
                out.write(b.contiguous().view(torch.uint16).numpy().tobytes())
                del w, b
                if (i + 1) % 20 == 0:
                    print("   %d/%d" % (i + 1, len(outs)), flush=True)
    print("wrote", dst_path, "%.2f GB" % (os.path.getsize(dst_path) / 1e9))

    cp = os.path.join(a.src, "config.json")
    if os.path.exists(cp):
        c = json.load(open(cp))
        c.pop("quantization_config", None)
        c["dtype"] = c["torch_dtype"] = "bfloat16"
        dc = c.get("dflash_config") or {}
        trained = dc.get("block_size")
        dc["block_size"] = a.block_size
        c["dflash_config"] = dc
        json.dump(c, open(os.path.join(a.dst, "config.json"), "w"), indent=2)
        print("config -> bfloat16, quantization_config dropped")
        print("dflash_config.block_size: trained=%s -> %d (launch MUST match, else silent degrade)"
              % (trained, a.block_size))

if __name__ == "__main__":
    main()
