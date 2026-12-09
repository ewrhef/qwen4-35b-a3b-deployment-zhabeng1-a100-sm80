"""Qwen4 in-place INT8 quantization of the dense backbone + lm_head (GPU, zero disk I/O).

WHY: the W8A8 checkpoint keeps the dense linears (GDN in_proj_qkvz/out_proj, QSA
qkv_proj/o_proj, shared-expert gate_up/down) and lm_head in BF16 (~5.0 GB).  LoRA
merging happens in `G.load_weights`; SGLang allocates the KV/mamba pools only AFTER
weights are loaded.  Quantizing those modules in place right after the merge frees
~2.5 GB that the cache pool then claims -> 1M KV + MTP can coexist.

Numerics: W per-output-channel symmetric int8 (row-wise amax/127, exact same scheme
the checkpoint used for the experts).  Activations: Group-64 dynamic quant for M<=8
(torch-free __dp4a kernel, bitwise deterministic, zero atomics), per-token quant +
INT8 tensor-core GEMM for M>8 (prefill).
"""
import ctypes
import gc
import logging
import os

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

_LIB = None
_LIB5 = None


def _default_so_path(env_name: str = "QWEN4_FAST_INT8_SO") -> str:
    val = os.environ.get(env_name, "").strip()
    if val:
        return val
    return "/opt/qwen4_sm80_ops_v11.so" if os.path.exists("/opt/qwen4_sm80_ops_v11.so") else "/opt/qwen4_sm80_ops_v10.so"


def _lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(_default_so_path("QWEN4_FAST_INT8_SO"))
        dp4a_args = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        lib.dense_dp4a_smallm_forward.argtypes = dp4a_args
        lib.dense_dp4a_smallm_forward.restype = ctypes.c_int
        lib.dense_dp4a_smallm_forward_f32.argtypes = dp4a_args
        lib.dense_dp4a_smallm_forward_f32.restype = ctypes.c_int
        lib.bf16_linear_smallm_forward.argtypes = [ctypes.c_void_p] * 4 + [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.bf16_linear_smallm_forward.restype = ctypes.c_int
        if hasattr(lib, "rmsnorm_quant_int8_forward"):
            lib.rmsnorm_quant_int8_forward.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p,
            ]
            lib.rmsnorm_quant_int8_forward.restype = ctypes.c_int
        if hasattr(lib, "bf16_gemv_m1_forward"):
            lib.bf16_gemv_m1_forward.restype = ctypes.c_int
            lib.bf16_gemv_m1_forward.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _LIB = lib
    return _LIB


def _lib5():
    global _LIB5
    if _LIB5 is None:
        lib = ctypes.CDLL(_default_so_path("QWEN4_W4A8_SO"))
        lib.dense_dp4a_g64_fused_forward.restype = ctypes.c_int
        lib.dense_dp4a_g64_fused_forward.argtypes = [ctypes.c_void_p] * 7 + [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        _LIB5 = lib
    return _LIB5


def fused_rmsnorm_per_token_int8(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, is_gemma: bool = False):
    """Fused BF16 RMSNorm + per-token symmetric INT8 quantizer via SM80 CUDA op."""
    xb = x if (x.dtype == torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    wb = weight if (weight.dtype == torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
    M, K = xb.shape
    out_q = torch.empty((M, K), dtype=torch.int8, device=xb.device)
    out_s = torch.empty((M, 1), dtype=torch.float32, device=xb.device)
    rc = _lib().rmsnorm_quant_int8_forward(
        ctypes.c_void_p(xb.data_ptr()),
        ctypes.c_void_p(wb.data_ptr()),
        ctypes.c_void_p(out_q.data_ptr()),
        ctypes.c_void_p(out_s.data_ptr()),
        int(M), int(K), float(eps), int(bool(is_gemma)),
        ctypes.c_void_p(torch.cuda.current_stream(xb.device).cuda_stream),
    )
    if rc != 0:
        raise RuntimeError("rmsnorm_quant_int8_forward rc=%d" % rc)
    return out_q, out_s


def _tier():
    try:
        return int(os.environ.get("QWEN4_FAST_INT8_TIER", "0"))
    except ValueError:
        return 0


_TIER1 = ("lm_head", "shared_head.head")
_TIER2 = (
    "linear_attn.in_proj_qkvz",
    "qkv_proj",
    "mlp.shared_expert.gate_up_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
)
_TIER3 = (
    "linear_attn.out_proj",
    "o_proj",
    "mlp.shared_expert.down_proj",
)


_PATCHED_MM = False


_MM_W_CACHE = {}


def _mm_weight_kn(b):
    key = (b.data_ptr(), tuple(b.shape), getattr(b, "_version", 0))
    entry = _MM_W_CACHE.get(key)
    if entry is None:
        entry = b.t().contiguous()
        _MM_W_CACHE[key] = entry
    return entry


def patch_mm():
    """Route 2-D bf16 [1..4,K]@[K,N] (N<=2048, K<=8192) through deterministic GEMV."""
    global _PATCHED_MM
    if _PATCHED_MM:
        return
    import os as _os
    if _os.environ.get("QWEN4_MM_GEMV", "1") != "1":
        return
    import torch as _torch
    orig = _torch.mm

    def _mm(a, b, *args, **kwargs):
        try:
            if (
                a.dim() == 2 and b.dim() == 2
                and 1 <= a.shape[0] <= 4
                and a.dtype == _torch.bfloat16 and b.dtype == _torch.bfloat16
                and a.is_cuda and a.is_contiguous() and b.is_contiguous()
                and a.shape[1] == b.shape[0]
                and a.shape[1] % 8 == 0 and a.shape[1] <= 8192
                and b.shape[1] <= 2048
            ):
                w = _mm_weight_kn(b)
                M, N, K = a.shape[0], b.shape[1], a.shape[1]
                out = _torch.empty((M, N), dtype=_torch.bfloat16, device=a.device)
                rc = _lib().bf16_linear_smallm_forward(
                    ctypes.c_void_p(a.data_ptr()),
                    ctypes.c_void_p(w.data_ptr()),
                    ctypes.c_void_p(None),
                    ctypes.c_void_p(out.data_ptr()),
                    int(M), int(N), int(K),
                    ctypes.c_void_p(_torch.cuda.current_stream().cuda_stream))
                if rc == 0:
                    return out
        except Exception:
            pass
        return orig(a, b, *args, **kwargs)

    _torch.mm = _mm
    _PATCHED_MM = True
    logger.info("[fast_int8] torch.mm small-M GEMV interception installed")


def _want(name, tier):
    if name.endswith("lm_head") or name.endswith("shared_head.head"):
        return tier >= 1
    if "visual." in name:
        return False
    if any(name.endswith(x) for x in ("eh_proj", "fc", "fc_embedding", "fc_hidden")):
        return tier >= 2
    if ".layers." not in name:
        return False
    if any(name.endswith(x) for x in _TIER2):
        return tier >= 2
    if any(name.endswith(x) for x in _TIER3):
        return tier >= 3
    return False


def quantize_module_(mod, name="", group_size=0):
    """Row-wise symmetric int8 in place.  Keeps bf16/f32 scale copies."""
    if getattr(mod, "_q4_int8", False):
        return False
    w = getattr(mod, "weight", None)
    if w is None or w.dim() != 2 or w.dtype != torch.bfloat16:
        return False
    K = w.shape[1]
    if K % 64 != 0:
        return False
    if group_size:
        g = int(group_size)
        assert K % g == 0
        wg = w.data.float().view(w.shape[0], K // g, g)
        sc = (wg.abs().amax(dim=2, keepdim=True) / 127.0).clamp(min=1e-8)
        wq = torch.round(wg / sc).clamp(-127, 127).to(torch.int8).reshape(w.shape[0], K).contiguous()
        sc = sc.reshape(w.shape[0], K // g).contiguous()
    else:
        amax = w.data.abs().amax(dim=1, keepdim=True).float()
        sc = (amax / 127.0).clamp(min=1e-8)
        wq = torch.round(w.data.float() / sc).clamp(-127, 127).to(torch.int8).contiguous()
    mod.weight = nn.Parameter(wq, requires_grad=False)
    mod._ws_f32 = sc.reshape(-1).contiguous() if not group_size else sc.contiguous()
    mod._ws_bf16 = sc.to(torch.bfloat16).reshape(-1).contiguous()
    mod._ws_group = int(group_size) if group_size else 0
    mod._q4_int8 = True
    try:
        from sglang.srt.models.qwen4_humming_moe import humming_dense_mode, maybe_prepare_humming_dense
        if humming_dense_mode() != "off":
            maybe_prepare_humming_dense(mod)
    except Exception:
        pass
    logger.info("[fast_int8] %s %s -> int8 %s (K=%d, group=%d)", name, tuple(w.shape), tuple(wq.shape), K, int(group_size))
    return True


def _buffers(mod, K, N, device):
    buf = getattr(mod, "_q4_buf", None)
    if buf is None:
        buf = {
            "xq": torch.empty((8, K), dtype=torch.int8, device=device),
            "xs": torch.empty((8, K // 64), dtype=torch.float32, device=device),
            "out": torch.empty((8, N), dtype=torch.bfloat16, device=device),
        }
        mod._q4_buf = buf
    return buf


def _lm_buffers(mod, K, N, device):
    buf = getattr(mod, "_q4_buf_f32", None)
    if buf is None:
        buf = {
            "xq": torch.empty((8, K), dtype=torch.int8, device=device),
            "xs": torch.empty((8, K // 64), dtype=torch.float32, device=device),
            "out": torch.empty((8, N), dtype=torch.float32, device=device),
        }
        mod._q4_buf_f32 = buf
    return buf


def _fast_linear(mod, x):
    if getattr(mod, "_q4_humming_dense", None):
        from sglang.srt.models.qwen4_humming_moe import run_humming_dense
        hout = run_humming_dense(mod, x)
        if hout is not None:
            return hout
    w = mod.weight
    if x.dtype != torch.bfloat16:
        x = x.to(torch.bfloat16)
    M, K = x.shape
    N = w.shape[0]
    xc = x if x.is_contiguous() else x.contiguous()
    bias = getattr(mod, "bias", None)
    stream = torch.cuda.current_stream(x.device).cuda_stream
    lib = _lib()
    if M <= 8 and K % 64 == 0 and xc.dtype == torch.bfloat16:
        buf = _buffers(mod, K, N, x.device)
        if M <= 4 and K <= 4096 and os.environ.get("QWEN4_USE_V5_DENSE", "1") == "1":
            try:
                rc = _lib5().dense_dp4a_g64_fused_forward(
                    ctypes.c_void_p(xc.data_ptr()),
                    ctypes.c_void_p(w.data_ptr()),
                    ctypes.c_void_p(mod._ws_f32.data_ptr()),
                    ctypes.c_void_p(None if bias is None else bias.data_ptr()),
                    ctypes.c_void_p(buf["xq"].data_ptr()),
                    ctypes.c_void_p(buf["xs"].data_ptr()),
                    ctypes.c_void_p(buf["out"].data_ptr()),
                    int(M), N, K, ctypes.c_void_p(stream))
                if rc == 0:
                    return buf["out"][:M]
            except Exception:
                logger.exception("[fast_int8] v5 dense fused failed; fallback v4")
        rc = lib.dense_dp4a_smallm_forward(
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(mod._ws_f32.data_ptr()),
            ctypes.c_void_p(None if bias is None else bias.data_ptr()),
            ctypes.c_void_p(buf["xq"].data_ptr()),
            ctypes.c_void_p(buf["xs"].data_ptr()),
            ctypes.c_void_p(buf["out"].data_ptr()),
            int(M), N, K, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError("dense_dp4a_smallm_forward rc=%d" % rc)
        return buf["out"][:M]
    from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
    from sgl_kernel import int8_scaled_mm

    xq, xs = per_token_quant_int8(xc.reshape(-1, K))
    out = int8_scaled_mm(
        xq,
        w.T,
        xs,
        mod._ws_f32.unsqueeze(1),
        out_dtype=torch.bfloat16,
        bias=None if bias is None else bias.to(torch.bfloat16),
    )
    return out.view(*x.shape[:-1], N)


def _lm_head_f32(mod, hidden, out=None):
    w = mod.weight
    M, K = hidden.shape
    assert K % 64 == 0 and w.shape[1] == K
    stream = torch.cuda.current_stream(hidden.device).cuda_stream
    lib = _lib()
    if M <= 8:
        buf = _lm_buffers(mod, K, w.shape[0], hidden.device)
        xc = hidden if hidden.is_contiguous() else hidden.contiguous()
        rc = lib.dense_dp4a_smallm_forward_f32(
            ctypes.c_void_p(xc.data_ptr()),
            ctypes.c_void_p(w.data_ptr()),
            ctypes.c_void_p(mod._ws_f32.data_ptr()),
            ctypes.c_void_p(None),
            ctypes.c_void_p(buf["xq"].data_ptr()),
            ctypes.c_void_p(buf["xs"].data_ptr()),
            ctypes.c_void_p(buf["out"].data_ptr()),
            int(M), w.shape[0], K, ctypes.c_void_p(stream))
        if rc != 0:
            raise RuntimeError("dense_dp4a_smallm_forward_f32 rc=%d" % rc)
        logits = buf["out"][:M]
        if out is not None and out.shape == logits.shape and out.dtype == torch.float32:
            out.copy_(logits)
            return out
        return logits
    return _fast_linear(mod, hidden).float()


_PATCHED_LINEAR = False
_PATCHED_LMHEAD = False


def _mk_patch(orig, tuple_out):
    def fwd(self, x, *args, **kwargs):
        if getattr(self, "_q4_int8", False) and x.is_cuda and x.dim() >= 2:
            out_sink = kwargs.pop("output_tensor", None)
            shape = x.shape
            xf = x.reshape(-1, shape[-1])
            o = _fast_linear(self, xf).reshape(*shape[:-1], -1)
            if out_sink is not None:
                out_sink.copy_(o)
                return (out_sink, None) if tuple_out else out_sink
            if tuple_out:
                return o, (self.bias if self.skip_bias_add else None)
            return o
        return orig(self, x, *args, **kwargs)

    return fwd


def patch_linears():
    global _PATCHED_LINEAR
    if _PATCHED_LINEAR:
        return
    from sglang.srt.layers.linear import (
        ColumnParallelLinear,
        MergedColumnParallelRepeatedLinear,
        ReplicatedLinear,
        RowParallelLinear,
    )

    import torch as _t
    for cls, tuple_out in (
        (ColumnParallelLinear, True),
        (RowParallelLinear, True),
        (ReplicatedLinear, True),
        (MergedColumnParallelRepeatedLinear, False),
        (_t.nn.Linear, False),
    ):
        if getattr(cls, "_q4_fast_patched", False):
            continue
        cls.forward = _mk_patch(cls.forward, tuple_out)
        cls._q4_fast_patched = True
    _PATCHED_LINEAR = True
    logger.info("[fast_int8] linear forward patch installed")


def patch_lm_head():
    global _PATCHED_LMHEAD
    if _PATCHED_LMHEAD:
        return
    from sglang.srt.layers.logits_processor import LogitsProcessor

    orig = LogitsProcessor._compute_lm_head

    def _compute(self, hidden_states, lm_head, embedding_bias=None, *, out=None):
        if getattr(lm_head, "_q4_int8", False) and embedding_bias is None:
            return _lm_head_f32(lm_head, hidden_states, out)
        return orig(self, hidden_states, lm_head, embedding_bias, out=out)

    LogitsProcessor._compute_lm_head = _compute
    _PATCHED_LMHEAD = True
    logger.info("[fast_int8] lm_head fp32 patch installed")


def quantize_hc_modules(model):
    """Lossless per-row INT8 for HyperConnection w_down / w_up only."""
    if os.environ.get("QWEN4_HC_INT8", "0") != "1":
        return 0
    n = 0
    mods = dict(model.named_modules())
    seen_parents = set()
    for name, mod in model.named_modules():
        if not name.endswith("input_mix_weight_down"):
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        if parent_name in seen_parents:
            continue
        parent = mods.get(parent_name)
        if parent is None:
            continue
        up = getattr(parent, "input_mix_weight_up", None)
        if up is None:
            continue
        try:
            n += int(quantize_module_(mod, name, group_size=64))
            n += int(quantize_module_(up, name.replace("input_mix_weight_down", "input_mix_weight_up")))
            if getattr(mod, "_q4_int8", False) and getattr(up, "_q4_int8", False):
                parent._q4_hc_int8 = True
                seen_parents.add(parent_name)
        except Exception:
            logger.exception("[fast_int8] HC quantize failed for %s", parent_name)
    if n:
        logger.info("[fast_int8] HC INT8 quantized %d modules", n)
    return n


def _debug_dump_bf16(model):
    import os as _os
    if _os.environ.get("QWEN4_FAST_INT8_DEBUG", "0") != "1":
        return
    tot = 0.0
    for n, m in model.named_modules():
        w = getattr(m, "weight", None)
        if w is None or not hasattr(w, "dim") or w.dim() != 2:
            continue
        if str(w.dtype) != "torch.bfloat16":
            continue
        mb = w.numel() * 2 / (1024 * 1024)
        if mb < 1.0:
            continue
        tot += mb
        logger.info("[bf16-scan] %-70s %8.2f MB  shape=%s", n, mb, tuple(w.shape))
    logger.info("[bf16-scan] TOTAL bf16 2D weights >=1MB: %.2f MB", tot)


def apply_all(model, allow_lm_head=True):
    tier = _tier()
    if tier <= 0:
        return 0
    n = 0
    seen = set()
    for name, mod in model.named_modules():
        if id(mod) in seen:
            continue
        seen.add(id(mod))
        if name.endswith("lm_head") and not allow_lm_head:
            continue
        if _want(name, tier):
            try:
                n += int(quantize_module_(mod, name))
            except Exception:
                logger.exception("[fast_int8] quantize failed for %s", name)
    n += quantize_hc_modules(model)
    if n:
        patch_linears()
        patch_lm_head()
        patch_mm()
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        logger.info("[fast_int8] tier=%d quantized %d modules; free VRAM now %.2f GiB",
                    tier, n, free / 2**30)
    _debug_dump_bf16(model)
    return n




def _quantize_expert_3d_bf16_chunked(w: torch.Tensor, chunk_experts: int = 32):
    E, R, K = w.shape
    dev = w.device
    wq = torch.empty((E, R, K), dtype=torch.int8, device=dev)
    sc = torch.empty((E, R, 1), dtype=torch.float32, device=dev)
    for e0 in range(0, E, chunk_experts):
        e1 = min(E, e0 + chunk_experts)
        sub = w.data[e0:e1].float()
        s = (sub.abs().amax(dim=2, keepdim=True) / 127.0).clamp(min=1e-8)
        wq[e0:e1] = torch.round(sub / s).clamp(-127, 127).to(torch.int8)
        sc[e0:e1] = s
    return wq, sc


def _install_draft_moe_weights_(mod, qm_new, moe_cfg, w13q, w13s, w2q, w2s,
                                channel_quant, set_attrs):
    """Commit a staged conversion, restoring registration maps and caches on error.

    Called only during single-threaded load. Existing tensors are retained until
    runner initialization, parameter registration and dispatch replacement finish.
    """
    saved = dict(mod.__dict__)
    maps = [(mapping, dict(mapping)) for key in ("_parameters", "_buffers", "_modules")
            if isinstance((mapping := saved.get(key)), dict)]
    nonpersistent = saved.get("_non_persistent_buffers_set")
    saved_nonpersistent = set(nonpersistent) if nonpersistent is not None else None
    try:
        qm_new.create_moe_runner(mod, moe_cfg)
        mod.w13_weight = nn.Parameter(w13q, requires_grad=False)
        mod.w2_weight = nn.Parameter(w2q, requires_grad=False)
        mod.register_parameter("w13_weight_scale", nn.Parameter(w13s, requires_grad=False))
        mod.register_parameter("w2_weight_scale", nn.Parameter(w2s, requires_grad=False))
        set_attrs(mod.w13_weight_scale, {"quant_method": channel_quant})
        set_attrs(mod.w2_weight_scale, {"quant_method": channel_quant})
        mod.register_parameter("w13_input_scale", None)
        mod.register_parameter("w2_input_scale", None)
        # These buffers contain scale pointers; they must refer to this conversion.
        mod.__dict__.pop("_v3_buf", None)
        qm_new.process_weights_after_loading(mod)
        mod._modules.pop("quant_method", None)
        mod.__dict__.pop("quant_method", None)
        if isinstance(qm_new, nn.Module):
            mod.add_module("quant_method", qm_new)
        else:
            object.__setattr__(mod, "quant_method", qm_new)
        mod._q4_draft_moe_int8 = True
    except Exception:
        for mapping, contents in maps:
            mapping.clear()
            mapping.update(contents)
        if nonpersistent is not None:
            nonpersistent.clear()
            nonpersistent.update(saved_nonpersistent)
        mod.__dict__.clear()
        mod.__dict__.update(saved)
        raise


def verify_draft_moe_int8_contract_(mod, name: str = "draft_moe") -> None:
    """Assert V11 5-point Draft MoE INT8 runtime contract before leaving loader."""
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8MoEMethod

    w13 = getattr(mod, "w13_weight", None)
    w2 = getattr(mod, "w2_weight", None)
    s13 = getattr(mod, "w13_weight_scale", None)
    s2 = getattr(mod, "w2_weight_scale", None)
    qm = getattr(mod, "quant_method", None)
    owns_w4 = bool(getattr(mod, "_q4_humming_owns_weights", False))
    if not owns_w4:
        if w13 is None or w2 is None or w13.dtype != torch.int8 or w2.dtype != torch.int8:
            raise RuntimeError(f"Draft MoE {name} weights not int8: w13={getattr(w13, 'dtype', None)}, w2={getattr(w2, 'dtype', None)}")
        if s13 is None or s2 is None or tuple(s13.shape[:2]) != tuple(w13.shape[:2]) or tuple(s2.shape[:2]) != tuple(w2.shape[:2]):
            raise RuntimeError(f"Draft MoE {name} scale shape mismatch")
    if not isinstance(qm, W8A8Int8MoEMethod):
        raise RuntimeError(f"Draft MoE {name} quant_method={type(qm).__name__}, expected W8A8Int8MoEMethod")
    if getattr(qm, "runner", None) is None and not getattr(mod, "_q4_humming_ready", False):
        raise RuntimeError(f"Draft MoE {name} has neither Triton runner nor Humming ready")
    logger.info(
        "[fast_int8] Draft contract verified (%s): qm=%s humming_ready=%s owns_w4=%s",
        name, type(qm).__name__, bool(getattr(mod, "_q4_humming_ready", False)), owns_w4,
    )


def quantize_draft_moe_(model):
    """Stage and commit per-channel W8A8 weights for the MTP Draft MoE.

    Memory savings and speed remain GPU measurements. Dispatch follows the
    configured MOE_DP4A_MAX_M; an INT8 marker alone is not a correctness gate.
    """
    from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported
    from sglang.srt.layers.quantization.w8a8_int8 import W8A8Int8Config, W8A8Int8MoEMethod
    from sglang.srt.layers.utils.common import set_weight_attrs

    n = 0
    for name, mod in model.named_modules():
        w13 = getattr(mod, "w13_weight", None)
        w2 = getattr(mod, "w2_weight", None)
        if w13 is None or w2 is None or w13.dim() != 3 or w2.dim() != 3:
            continue
        if w13.dtype != torch.bfloat16 or w2.dtype != torch.bfloat16:
            continue
        if getattr(mod, "_q4_draft_moe_int8", False):
            continue
        qm_old = getattr(mod, "quant_method", None)
        moe_cfg = getattr(qm_old, "moe_runner_config", None)
        if moe_cfg is None:
            logger.warning("[fast_int8] Draft MoE %s has no moe_runner_config; skipped", name)
            continue

        w13q, w13s = _quantize_expert_3d_bf16_chunked(w13)
        w2q, w2s = _quantize_expert_3d_bf16_chunked(w2)
        qm_new = W8A8Int8MoEMethod(W8A8Int8Config({"is_dynamic": True}))
        _install_draft_moe_weights_(
            mod, qm_new, moe_cfg, w13q, w13s, w2q, w2s,
            FusedMoeWeightScaleSupported.CHANNEL.value, set_weight_attrs,
        )
        verify_draft_moe_int8_contract_(mod, name=name)
        n += 1
        del w13, w2
        gc.collect()
        torch.cuda.empty_cache()
        free, _ = torch.cuda.mem_get_info()
        logger.info(
            "[fast_int8] Draft MoE INT8 %s %s -> int8 (free VRAM now %.2f GiB)",
            name, tuple(w13q.shape), free / 2**30,
        )
    return n


def _hook_mtp_cls(cls):
    if cls is None or getattr(cls, "_q4_fast_hooked", False):
        return
    orig = cls.load_weights

    def load_weights(self, weights):
        out = orig(self, weights)
        try:
            apply_all(self, allow_lm_head=False)
        except Exception:
            logger.exception("[fast_int8] MTP quantize failed")
        try:
            if os.environ.get("QWEN4_DRAFT_MOE_INT8", "1") == "1":
                quantize_draft_moe_(self)
                if not any(getattr(m, "_q4_draft_moe_int8", False) for m in self.modules()):
                    raise RuntimeError("Draft INT8 requested but no MoE conversion was installed")
        except Exception:
            logger.exception("[fast_int8] Draft MoE INT8 quantize failed (conversion rolled back)")
            if os.environ.get("QWEN4_DRAFT_MOE_INT8_STRICT", "1") == "1":
                raise
            logger.warning("[fast_int8] explicit Draft BF16 fallback; recheck 1M memory budget")
        return out

    cls.load_weights = load_weights
    cls._q4_fast_hooked = True


def patch_mtp_class():
    try:
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP
        _hook_mtp_cls(Qwen4ExpForCausalLMMTP)
        logger.info("[fast_int8] hooked Qwen4ExpForCausalLMMTP")
    except Exception:
        logger.exception("[fast_int8] MTP class hook failed")
