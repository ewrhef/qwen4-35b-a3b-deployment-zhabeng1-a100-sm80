#!/usr/bin/env python3
"""Virtual model dir for Avesed/Qwen4-35B-A3B-INT8-W8A8, loadable by SGLang 1.0.0.

Two rewrites, both config-only:

1. `model_type` / `architectures`: the checkpoint says `qwen4_moe` /
   `Qwen4MoeForConditionalGeneration`; SGLang 1.0.0 ships `qwen4_exp` /
   `Qwen4ExpForConditionalGeneration` (srt/configs/qwen4_exp.py). transformers 5.19 knows
   neither, so AutoConfig fails before SGLang is even reached.

2. `quantization_config.quant_method`: `compressed-tensors` -> `w8a8_int8`.
   SGLang 1.0.0's compressed-tensors INT8 **MoE** scheme is NPU-only
   (`compressed_tensors_w8a8_int8_moe.py:25` exports only
   `NPUCompressedTensorsW8A8Int8DynamicMoE`; dispatch raises
   "The W8A8Int8 Fused MoE scheme is implemented only for NPU for now.").
   The native `w8a8_int8` config (layers/quantization/w8a8_int8.py) is CUDA and matches this
   checkpoint exactly: min capability 75, `int8_scaled_mm` for linears, Triton int8 fused MoE
   with `per_channel_quant=True` + dynamic per-token activations, and it imports the *same*
   `should_ignore_layer` (regex `re:` capable), so the checkpoint's own ignore list keeps
   QSA/DeltaNet/shared_expert/router/hyper-connection/MTP/PLE/vision/embed/lm_head in BF16.

BLE stays in VRAM (ple_offload_embedding=False per user requirement).
Also links the payload files that the FP8 repo shipped but this one may lack
(`tiktoken.model` for Qwen4Tokenizer, `tokenizer-compat/` fallback vocab).

Usage:
  python prepare_int8_model.py --base_model_dir /opt/models/qwen4-int8-w8a8 \
      --out_dir /opt/models/qwen4-int8-loop [--donor /opt/models/qwen4-sgl/fp8]
"""
import argparse
import json
import os
import shutil


def link_dir(src_dir: str, out_dir: str, skip=("config.json",)):
    n = 0
    for fn in os.listdir(src_dir):
        if fn in skip:
            continue
        src = os.path.abspath(os.path.join(src_dir, fn))
        dst = os.path.join(out_dir, fn)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(src, dst)
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--donor", default="", help="dir that already has tiktoken.model/tokenizer-compat")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    n = link_dir(a.base_model_dir, a.out_dir)

    cfg = json.load(open(os.path.join(a.base_model_dir, "config.json"), encoding="utf-8"))
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    cfg["model_type"] = "qwen4_exp"
    tc = cfg.setdefault("text_config", {})
    tc["model_type"] = "qwen4_exp_text"
    tc.pop("architectures", None)
    tc["ple_offload_embedding"] = False   # PLE in VRAM
    # Build the n-gram table in fp8 from the start. The checkpoint stores it as fp8; if the
    # model is built with bf16 storage, qwen4_exp.load_qwen4_exp_ple_shard swaps in a NEW
    # 19.07 GiB fp8 tensor while the bf16 one (38.1 GiB) is still alive -> 2x peak -> CUDA OOM
    # at 1M. SGLang's own error message says to set this key instead of swapping.
    tc["ple_embedding_dtype"] = "float8_e4m3fn"
    for k in ("ple_offload_backend", "ple_offload_dir"):
        tc.pop(k, None)
    vc = cfg.get("vision_config")
    if isinstance(vc, dict):
        vc["model_type"] = "qwen4_exp"

    qc = cfg.get("quantization_config") or {}
    old = qc.get("quant_method")
    kept_ignore = qc.get("ignore") or []
    qc["quant_method"] = "w8a8_int8"
    qc["is_dynamic"] = True
    qc["ignore"] = kept_ignore
    cfg["quantization_config"] = qc

    json.dump(cfg, open(os.path.join(a.out_dir, "config.json"), "w", encoding="utf-8"), indent=2)

    # payload files this repo may not ship
    added = []
    if a.donor and os.path.isdir(a.donor):
        for fn in ("tiktoken.model", "tokenizer-compat"):
            dst = os.path.join(a.out_dir, fn)
            src = os.path.join(a.donor, fn)
            if not os.path.lexists(dst) and os.path.exists(src):
                os.symlink(os.path.abspath(src), dst)
                added.append(fn)
    print(f"prepared {a.out_dir}: {n} links | quant {old} -> w8a8_int8 | "
          f"ignore {len(kept_ignore)} patterns | ple_offload {tc['ple_offload_embedding']} | "
          f"donor links {added}")
    print("ignore:", kept_ignore)


if __name__ == "__main__":
    main()
