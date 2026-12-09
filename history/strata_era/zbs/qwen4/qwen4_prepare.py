#!/usr/bin/env python3
"""qwen4_prepare.py - turn a downloaded Qwen4 repo into a ready-to-launch SGLang config.

- reads config.json (top-level or text_config)
- extends context to --ctx with YaRN when the native window is smaller
- maps quantization_config -> SGLang --quantization
- detects GDN / vision / MTP
- writes /opt/scripts/run_engine_qwen4.sh and /opt/scripts/qwen4.env

Usage:
  python3 qwen4_prepare.py /opt/models/qwen4-27b --name qwen4-27b
  python3 qwen4_prepare.py /opt/models/qwen4-27b --dry-run
"""
import argparse, json, os, re, shutil, stat, sys

GIB = 1024 ** 3


def load_cfg(d):
    p = os.path.join(d, "config.json")
    if not os.path.exists(p):
        sys.exit(f"PREP_FAIL no config.json in {d}")
    return p, json.load(open(p))


def patch_ctx(cfg_path, cfg, ctx, dry=False):
    text = cfg.get("text_config") or cfg
    native = text.get("max_position_embeddings") or cfg.get("max_position_embeddings")
    if not native:
        print("WARN no max_position_embeddings; skip YaRN patch")
        return
    if ctx <= native:
        print(f"context: native={native} target={ctx} (no YaRN needed)")
        return
    factor = round(ctx / native, 4)
    for d in (text, cfg):
        rp = dict(d.get("rope_parameters") or {})
        rp.update({"rope_type": "yarn", "factor": factor,
                   "original_max_position_embeddings": native})
        d["rope_parameters"] = rp
        d["max_position_embeddings"] = ctx
        if "rope_scaling" in d:
            rs = dict(d["rope_scaling"] or {})
            rs.update({"rope_type": "yarn", "factor": factor,
                       "original_max_position_embeddings": native})
            d["rope_scaling"] = rs
    if cfg.get("text_config"):
        cfg["text_config"] = text
    if dry:
        print(f"context: native={native} -> {ctx} (YaRN factor {factor}), dry-run not written")
        return
    bak = cfg_path + ".pre-qwen4"
    if not os.path.exists(bak):
        shutil.copy2(cfg_path, bak)
    json.dump(cfg, open(cfg_path, "w"), indent=2, ensure_ascii=False)
    print(f"context: native={native} -> {ctx} (YaRN factor {factor}), backup {bak}")


def quant_flag(cfg):
    text = cfg.get("text_config") or cfg
    q = cfg.get("quantization_config") or text.get("quantization_config") or {}
    qm = (q.get("quant_method") or "").lower()
    fmt = str(q.get("format") or "").lower()
    groups = json.dumps(q.get("config_groups") or {}, default=str).lower()
    if qm == "compressed-tensors":
        if "w8a8" in groups or "int-quantized" in fmt or '"num_bits": 8' in groups:
            return "w8a8_int8"
        if "fp8" in fmt or "float-quantized" in fmt:
            return "fp8"
        return "compressed-tensors"
    if qm in ("fp8", "modelopt") or "fp8" in fmt:
        return "fp8"
    if qm == "awq":
        return "awq"
    if qm == "gptq":
        return "gptq"
    if qm:
        return qm
    return ""


def kv_bytes_per_token(cfg):
    t = cfg.get("text_config") or cfg
    layers = t.get("num_hidden_layers") or 0
    types = t.get("layer_types") or []
    full = sum(1 for x in types if x != "linear_attention")
    if not full:
        interval = t.get("full_attention_interval")
        full = (layers // interval) if interval else layers
    kvh = t.get("num_key_value_heads") or t.get("num_attention_heads")
    hd = t.get("head_dim")
    if not hd and t.get("hidden_size") and t.get("num_attention_heads"):
        hd = t["hidden_size"] // t["num_attention_heads"]
    return (2 * full * kvh * hd) if (full and kvh and hd) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--name", default="")
    ap.add_argument("--ctx", type=int, default=524288)
    ap.add_argument("--mem-frac", type=float, default=0.90)
    ap.add_argument("--mamba", type=int, default=64)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--venv", default="/opt/venv-sglang")
    ap.add_argument("--out-dir", default="/opt/scripts")
    ap.add_argument("--allow-bf16", action="store_true")
    ap.add_argument("--no-mtp", action="store_true")
    ap.add_argument("--no-thinking", action="store_true", default=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    d = os.path.abspath(args.model_dir)
    cfg_path, cfg = load_cfg(d)
    text = cfg.get("text_config") or cfg
    name = args.name or os.path.basename(d).replace("_", "-").lower()
    quant = quant_flag(cfg)
    if not quant and not args.allow_bf16:
        print("PREP_REFUSED: no quantization_config (BF16 weights).")
        print("Policy: BF16 is not allowed as a deployment tier. Use the official -FP8 repo,")
        print("or a community INT8/W8A8/AWQ repo, or pass --allow-bf16 explicitly.")
        return 2

    patch_ctx(cfg_path, cfg, args.ctx, args.dry_run)
    text = cfg.get("text_config") or cfg
    lt = text.get("layer_types") or []
    gdn = ("linear_attention" in lt) if lt else bool(text.get("linear_num_key_heads"))
    ple = bool(text.get("ple_layer_ids") or text.get("ngram_embedding") or text.get("use_ngram_embedding") or text.get("ngram_table"))
    vision = "vision_config" in cfg or any(
        f.startswith("model_visual") or f.startswith("visual") for f in os.listdir(d))
    files = os.listdir(d)
    mtp = None if args.no_mtp else next((f for f in files if "mtp" in f.lower() and f.endswith(".safetensors")), None)
    if mtp is None:
        mtp = next((f for f in files if f.startswith("mtp")), None)
    weights = sum(os.path.getsize(os.path.join(d, f)) for f in files if f.endswith(".safetensors"))
    kvb = kv_bytes_per_token(cfg)
    ctx = args.ctx
    budget = 80 * args.mem_frac
    kv_gib = budget - weights / GIB - ((20.0 * args.mamba / 64.0) if gdn else 0.0) - 2.0 - (0.9 if mtp else 0.0)
    kv_tokens = int(kv_gib * GIB / kvb) if kvb and kv_gib > 0 else 0

    py = args.venv + "/bin/python"
    arr = [py, "-m", "sglang.launch_server",
           "--model-path", d,
           "--served-model-name", name,
           "--host", "127.0.0.1", "--port", str(args.port),
           "--context-length", str(ctx),
           "--kv-cache-dtype", "fp8_e4m3",
           "--mem-fraction-static", str(args.mem_frac),
           "--max-running-requests", "16",
           "--chunked-prefill-size", "8192",
           "--max-prefill-tokens", "8192",
           "--attention-backend", "flashinfer",
           "--disable-prefill-cuda-graph",
           "--cuda-graph-max-bs-decode", "4",
           "--enable-mixed-chunk",
           "--num-continuous-decode-steps", "4",
           "--reasoning-parser", "auto",
           "--tool-call-parser", "auto",
           "--watchdog-timeout", "1200",
           "--enable-metrics", "--enable-cache-report"]
    if quant:
        arr += ["--quantization", quant]
    if ple:
        print("WARN PLE/n-gram table detected: on A100 the default pinned backend shares the weight pool so it frees nothing; check the table size before adding --ple-offload-embedding.")
    if gdn:
        arr += ["--mamba-backend", "flashinfer",
                "--mamba-radix-cache-strategy", "extra_buffer",
                "--mamba-ssm-dtype", "bfloat16",
                "--max-mamba-cache-size", str(args.mamba),
                "--page-size", "64"]
    if os.path.exists(os.path.join(d, "chat_template.jinja")):
        arr += ["--chat-template", os.path.join(d, "chat_template.jinja")]
    if vision:
        arr += ["--enable-multimodal"]
    if mtp:
        arr += ["--speculative-algorithm", "NEXTN",
                "--speculative-draft-model-path", d,
                "--speculative-num-draft-tokens", "4"]
    if args.no_thinking:
        arr += ["--default-chat-template-kwargs", '{"enable_thinking": false}']

    env = f"""# generated by qwen4_prepare.py {os.uname().nodename}
MODEL_DIR={d}
SERVED_NAME={name}
QUANT={quant or 'bf16'}
CTX={ctx}
PORT={args.port}
MEM_FRAC={args.mem_frac}
MAMBA={args.mamba}
GDN={1 if gdn else 0}
VISION={1 if vision else 0}
MTP={1 if mtp else 0}
PLE={1 if ple else 0}
VENV={args.venv}
ENGINE_SCRIPT={args.out_dir}/run_engine_qwen4.sh
ENGINE_LOG=/opt/logs/sglang_qwen4.log
"""
    exports = f"""export CUDA_HOME={args.venv}/lib/python3.12/site-packages/nvidia/cu13
export PATH={args.venv}/bin:$CUDA_HOME/bin:$PATH
export NVCC_PREPEND_FLAGS=-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK
export CCCL_IGNORE_CTK_VERSION_CHECK=1
export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export TRITON_CACHE_DIR=/opt/cache/triton
"""
    def q(x):
        return "'" + str(x).replace("'", "'\''") + "'"
    script = "#!/bin/bash\n" + exports + "exec " + " ".join(q(x) for x in arr) + "\n"

    print("=" * 60)
    print("model_dir  ", d)
    print("served_name", name)
    print("arch       ", cfg.get("architectures"), cfg.get("model_type"))
    print("quant      ", quant or "bf16")
    print("gdn/mtp/vis/ple", gdn, bool(mtp), vision, ple)
    print("weights    ", f"{weights/GIB:.2f} GiB")
    print("kv/token   ", f"{kvb/1024:.1f} KiB" if kvb else "unknown")
    print("ctx        ", ctx, "kv_tokens_est", f"{kv_tokens:,}" if kv_tokens else "?")
    print("mem_frac   ", args.mem_frac)
    print("=" * 60)
    if args.dry_run:
        print(script)
        print(env)
        return 0

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "qwen4.env"), "w") as f:
        f.write(env)
    runp = os.path.join(args.out_dir, "run_engine_qwen4.sh")
    with open(runp, "w") as f:
        f.write(script)
    os.chmod(runp, 0o755)
    print(f"wrote {runp} and {args.out_dir}/qwen4.env")
    return 0


if __name__ == "__main__":
    sys.exit(main())