"""Write an SGLang virtual model dir whose config declares the EXPANDED LoopUS stack.

The LoopUS runtime needs one KV row and one GatedDeltaNet state slot per loop pass.
SGLang sizes both pools from the HF config:

  * ModelLayerInfo.end_layer  <- num_hidden_layers        (trims full_attention_layer_ids)
  * full_attention_layer_ids  <- layer_types (every 4th)  -> 18 for K=3
  * linear_layer_ids          <- layer_types (the rest)   -> 54 for K=3

so the config must say 72 layers with the core block repeated K times.  The model itself
still builds only the 40 physical modules (the port shrinks the config for construction
and then expands with weight-sharing clones), so this costs no VRAM and no disk: every
other file is a symlink.

Usage:
  python prepare_loop_model.py --base /opt/models/qwen4-int8-loop \
      --out /opt/models/qwen4-int8-loop3 --k 3 --start 12 --end 27
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="prepared (quant-rewritten) model dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--start", type=int, default=12)
    ap.add_argument("--end", type=int, default=27)
    args = ap.parse_args()

    cfg = json.load(open(os.path.join(args.base, "config.json"), "r", encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    phys = int(tc["num_hidden_layers"])
    lt = list(tc["layer_types"])
    assert len(lt) == phys, (len(lt), phys)
    ls, le = args.start, args.end
    core_len = le - ls + 1
    virt = phys + (args.k - 1) * core_len
    lt_new = lt[:ls] + lt[ls:le + 1] * args.k + lt[le + 1:]
    assert len(lt_new) == virt, (len(lt_new), virt)

    tc["num_hidden_layers"] = virt
    tc["layer_types"] = lt_new
    tc["loop_config"] = {
        "physical_layers": phys,
        "start": ls,
        "end": le,
        "k": args.k,
        "mode": "block",
        "beta": 0.0,
        "pin_routing": False,
        "decode_mode": "full",
    }

    os.makedirs(args.out, exist_ok=True)
    for fn in os.listdir(args.base):
        if fn == "config.json":
            continue
        src = os.path.abspath(os.path.join(args.base, fn))
        dst = os.path.join(args.out, fn)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(src, dst)
    with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    n_attn = sum(1 for t in lt_new if t in ("full_attention", "qwen_sparse_attention",
                                            "indexed_attention"))
    n_linear = virt - n_attn
    print(f"wrote {args.out}: num_hidden_layers={virt} (physical {phys}, core "
          f"{ls}..{le} x{args.k}), attention_layers={n_attn}, linear_layers={n_linear}")
    print(f"  full_attention ids: {[i for i, t in enumerate(lt_new) if t != 'linear_attention']}")


if __name__ == "__main__":
    main()
