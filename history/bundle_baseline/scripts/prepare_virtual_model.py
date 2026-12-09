#!/usr/bin/env python3
"""Build an SGLang-compatible virtual model dir for the official Qwen4 FP8 checkpoint.

Why: `Qwen/Qwen4-35B-A3B-FP8` declares `model_type=qwen4_moe`,
`architectures=[Qwen4MoeForConditionalGeneration]`; SGLang 1.0.0 ships the same model as
`qwen4_exp` / `Qwen4ExpForConditionalGeneration` (srt/configs/qwen4_exp.py model_type
"qwen4_exp", text "qwen4_exp_text").  transformers 5.19.0 has neither, so AutoConfig raises
`ValueError: ... model type qwen4_moe but Transformers does not recognize this architecture`.

This mirrors LoopUS `scripts/prepare_qwen4_virtual_model.py`, except:
  * PLE is NOT offloaded (user requirement: PLE lives in VRAM) -> ple_offload_embedding=False
  * the tokenizer/weights are symlinked, so the dir costs ~0 bytes

Usage: python prepare_virtual_model.py --base_model_dir DIR --out_dir DIR2
"""
import argparse
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    for fn in os.listdir(a.base_model_dir):
        if fn == "config.json":
            continue
        src = os.path.abspath(os.path.join(a.base_model_dir, fn))
        dst = os.path.join(a.out_dir, fn)
        if os.path.lexists(dst):
            os.unlink(dst)
        os.symlink(src, dst)

    cfg = json.load(open(os.path.join(a.base_model_dir, "config.json"), encoding="utf-8"))
    cfg["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    cfg["model_type"] = "qwen4_exp"
    tc = cfg.setdefault("text_config", {})
    tc["model_type"] = "qwen4_exp_text"
    tc.pop("architectures", None)
    # PLE in VRAM (do not offload to host)
    tc["ple_offload_embedding"] = False
    tc.pop("ple_offload_backend", None)
    tc.pop("ple_offload_dir", None)
    tc.pop("ple_embedding_dtype", None)
    # MTP/nextn draft weights in the same checkpoint
    if "mtp_num_hidden_layers" not in tc and cfg.get("mtp_num_hidden_layers"):
        tc["mtp_num_hidden_layers"] = cfg["mtp_num_hidden_layers"]
    vc = cfg.get("vision_config")
    if isinstance(vc, dict):
        vc["model_type"] = "qwen4_exp"

    json.dump(cfg, open(os.path.join(a.out_dir, "config.json"), "w", encoding="utf-8"), indent=2)
    print("prepared", a.out_dir,
          "| model_type", cfg["model_type"],
          "| arch", cfg["architectures"],
          "| text", tc["model_type"],
          "| ple_offload", tc["ple_offload_embedding"],
          "| layers", tc.get("num_hidden_layers"),
          "| mtp", tc.get("mtp_num_hidden_layers"))
    print("symlinked", len(os.listdir(a.out_dir)) - 1, "files")


if __name__ == "__main__":
    main()
