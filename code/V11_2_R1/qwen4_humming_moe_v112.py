"""SM80 Humming (Ant Group + vLLM humming-kernels) MoE & Dense engine for Qwen4-A100 V11.

Supports:
  - Modes via QWEN4_MOE_HUMMING / HUMMING (default "auto"):
      "auto"  : uses /data/control/v11_moe_routing.json when present; otherwise
                routes M<=MOE_DP4A_MAX_M to moe_dp4a and M>MAX_M to Humming (or Triton)
      "w8a8"  : INT8 weights x INT8 activations (lossless vs checkpoint, M >= min_m)
      "w4a8"  : GPU chunked INT8->sym-INT4 weights x INT8 activations (-16 GB VRAM)
      "w4a16" : GPU chunked INT8->sym-INT4 weights x BF16 activations (-16 GB VRAM)
      "off"   : bypass Humming completely (moe_dp4a + Triton only)
  - Persistent JIT cache in /data/humming_cache with bounded compile concurrency
    for the 16 GiB container memory.max guard.
  - Loop K=2 physical Parameter id() + data_ptr() deduplication so L12..L27
    virtual clones never double-pack weights.
  - 3-tier dynamic binding:
      1) humming.layer.HummingLayer (0.1.18+ native Layer API)
      2) sglang.srt.layers.moe.moe_runner.humming (SGLang HummingMoeQuantInfo)
      3) humming.ops direct MoE launch
  - Built-in first-layer smoke & finiteness gate (catches SM80 Issue #217 NaNs
    before ever touching/freeing original weights).
"""

from __future__ import annotations

import dataclasses
import gc
import inspect
import json
import logging
import os
from typing import TYPE_CHECKING, Any, Optional

if TYPE_CHECKING:
    import torch

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # Allow pure-CPU control-plane tests without torch
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_HUMMING_PACK_CACHE: dict[tuple, dict[str, Any]] = {}
_HUMMING_DENSE_CACHE: dict[tuple, dict[str, Any]] = {}
_HUMMING_ROUTING_CACHE: dict[str, Any] = {"path": None, "mtime": None, "data": None}
_FAST_CFG: Optional[dict[str, Any]] = None
_HUMMING_SMOKE_DONE = False
_HUMMING_LOGGED_API = False


def invalidate_humming_caches() -> None:
    """Clear routing and fast-config snapshots (used in unit tests or runtime reloads)."""
    global _FAST_CFG
    _FAST_CFG = None
    _HUMMING_ROUTING_CACHE["path"] = None
    _HUMMING_ROUTING_CACHE["mtime"] = None
    _HUMMING_ROUTING_CACHE["data"] = None

_VALID_MODES = ("auto", "w8a8", "w4a8", "w4a16", "off")


def ensure_humming_env() -> dict[str, str]:
    """Configure persistent JIT cache & bounded compile jobs before importing humming."""
    cache_dir = os.environ.get("HUMMING_CACHE_DIR", "").strip()
    if not cache_dir:
        cache_dir = "/data/humming_cache"
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except OSError:
        cache_dir = "/tmp/humming_cache"
        os.makedirs(cache_dir, exist_ok=True)
    os.environ.setdefault("HUMMING_CACHE_DIR", cache_dir)
    os.environ.setdefault("MAX_JOBS", os.environ.get("QWEN4_HUMMING_MAX_JOBS", "2"))
    os.environ.setdefault(
        "HUMMING_MAX_COMPILE_WORKERS",
        os.environ.get("QWEN4_HUMMING_MAX_JOBS", "2"),
    )
    return {
        "HUMMING_CACHE_DIR": os.environ["HUMMING_CACHE_DIR"],
        "MAX_JOBS": os.environ["MAX_JOBS"],
    }


def humming_mode() -> str:
    """Return normalized Humming MoE mode from QWEN4_MOE_HUMMING / HUMMING."""
    raw = os.environ.get("QWEN4_MOE_HUMMING", os.environ.get("HUMMING", "auto"))
    mode = raw.strip().lower()
    if mode in ("1", "true", "on"):
        return "auto"
    if mode in ("0", "false", "none"):
        return "off"
    if mode not in _VALID_MODES:
        logger.warning("[humming-v11] unknown QWEN4_MOE_HUMMING=%r; falling back to off", raw)
        return "off"
    return mode


def humming_dense_mode() -> str:
    """Return optional dense Humming mode (default off)."""
    raw = os.environ.get("QWEN4_DENSE_HUMMING", "off").strip().lower()
    return raw if raw in ("w8a8", "w4a8", "w4a16") else "off"


def humming_w4_group_size() -> int:
    """Return validated group size for GPU chunked sym-INT4 conversion."""
    try:
        gs = int(os.environ.get("QWEN4_HUMMING_W4_GROUP_SIZE", "128"))
        return gs if gs in (32, 64, 128, 256) else 128
    except Exception:
        return 128


def humming_min_m(mode: Optional[str] = None) -> int:
    """Return minimum M threshold to enter Humming when no routing table is loaded."""
    m = mode or humming_mode()
    default_min = "1" if m in ("w4a8", "w4a16") else "9"
    raw = os.environ.get("QWEN4_MOE_HUMMING_MIN_M", os.environ.get("HUMMING_MIN_M", default_min))
    try:
        return max(1, int(raw))
    except Exception:
        return int(default_min)


def humming_batch_invariant() -> bool:
    """Check whether batch-invariant deterministic Humming kernels should be requested."""
    override = os.environ.get("QWEN4_HUMMING_BATCH_INVARIANT", "").strip().lower()
    if override in ("1", "true", "on"):
        return True
    if override in ("0", "false", "off"):
        return False
    try:
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

        return bool(is_batch_invariant_mode_enabled())
    except Exception:
        return os.environ.get("SGLANG_DETERMINISTIC_INFERENCE", "0") == "1"


def load_routing_table(path: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Load cached per-M backend routing decisions generated by probe_humming_sm80.py."""
    target = path or os.environ.get("QWEN4_MOE_ROUTING_TABLE", "/data/control/v11_moe_routing.json")
    if not target or not os.path.exists(target):
        return None
    try:
        mtime = os.path.getmtime(target)
        if _HUMMING_ROUTING_CACHE["path"] == target and _HUMMING_ROUTING_CACHE["mtime"] == mtime:
            return _HUMMING_ROUTING_CACHE["data"]
        with open(target, encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            return None
        _HUMMING_ROUTING_CACHE["path"] = target
        _HUMMING_ROUTING_CACHE["mtime"] = mtime
        _HUMMING_ROUTING_CACHE["data"] = data
        return data
    except Exception as exc:
        logger.warning("[humming-v11] failed reading routing table %s: %s", target, exc)
        return None


def _lookup_table_winner(table: dict[str, Any], m: int, effective_mode: str, det: bool) -> Optional[str]:
    """Lookup winner backend ('humming'|'dp4a'|'triton') for batch M from routing JSON."""
    profile_key = "w4_compressed" if effective_mode in ("w4a8", "w4a16") else "w8a8_lossless"
    section = table.get("profiles", {}).get(profile_key) or table.get("routing") or {}
    if det and isinstance(table.get("profiles", {}).get(profile_key + "_det"), dict):
        section = table["profiles"][profile_key + "_det"]
    by_m = section.get("by_m") if isinstance(section, dict) else None
    if not isinstance(by_m, dict) or not by_m:
        return None
    if str(m) in by_m:
        cand = by_m[str(m)]
        return cand.get("winner") if isinstance(cand, dict) else str(cand)
    numeric = sorted((int(k), v) for k, v in by_m.items() if str(k).isdigit())
    if not numeric:
        return None
    chosen = numeric[0][1]
    for k_val, v_val in numeric:
        if k_val <= m:
            chosen = v_val
        else:
            break
    return chosen.get("winner") if isinstance(chosen, dict) else str(chosen)


def _ensure_fast_cfg() -> dict[str, Any]:
    """Snapshot routing config + routing table once so hot-path dispatch does 0 syscalls."""
    global _FAST_CFG
    if _FAST_CFG is not None:
        return _FAST_CFG
    mode = humming_mode()
    det = humming_batch_invariant()
    tbl = load_routing_table() if mode == "auto" else None
    numeric_map: dict[str, list[tuple[int, str]]] = {}
    if isinstance(tbl, dict):
        for pkey in ("w8a8_lossless", "w4_compressed", "w8a8_lossless_det", "w4_compressed_det"):
            sec = tbl.get("profiles", {}).get(pkey)
            by_m = sec.get("by_m") if isinstance(sec, dict) else None
            if isinstance(by_m, dict) and by_m:
                items = []
                for k, v in by_m.items():
                    if str(k).isdigit():
                        w = v.get("winner") if isinstance(v, dict) else str(v)
                        items.append((int(k), w))
                items.sort()
                if items:
                    numeric_map[pkey] = items
    _FAST_CFG = {
        "mode": mode,
        "min_m": humming_min_m(mode),
        "det": det,
        "numeric_map": numeric_map,
    }
    return _FAST_CFG


def _fast_lookup_winner(cfg: dict[str, Any], m: int, eff_mode: str) -> Optional[str]:
    nmap = cfg["numeric_map"]
    if not nmap:
        return None
    pkey = "w4_compressed" if eff_mode in ("w4a8", "w4a16") else "w8a8_lossless"
    items = (nmap.get(pkey + "_det") if cfg["det"] else None) or nmap.get(pkey)
    if not items:
        return None
    chosen = items[0][1]
    for k_val, w_val in items:
        if k_val <= m:
            chosen = w_val
        else:
            break
    return chosen


def select_backend_for_m_fast(m: int, layer: Any = None, dp4a_max_m: int = 8) -> str:
    """Zero-syscall, zero-env hot-path backend selector for W8A8Int8MoEMethod.apply()."""
    if layer is not None:
        ready = bool(getattr(layer, "_q4_humming_ready", False))
        if ready and getattr(layer, "_q4_humming_owns_weights", False):
            return "humming"
        ctx = getattr(layer, "_q4_humming_ctx", None)
        eff_mode = (ctx or {}).get("effective_mode", "w8a8")
    else:
        ready = False
        eff_mode = "w8a8"
    if ready and eff_mode in ("w4a8", "w4a16"):
        return "humming"

    cfg = _FAST_CFG if _FAST_CFG is not None else _ensure_fast_cfg()
    mode = cfg["mode"]
    if mode == "off":
        return "dp4a" if 1 <= m <= dp4a_max_m else "triton"
    if mode == "auto":
        winner = _fast_lookup_winner(cfg, m, eff_mode)
        if winner == "humming" and ready:
            return "humming"
        if winner == "dp4a" and 1 <= m <= dp4a_max_m:
            return "dp4a"
        if winner == "triton":
            return "triton"
        if ready and m > max(dp4a_max_m, cfg["min_m"] - 1):
            return "humming"
        return "dp4a" if 1 <= m <= dp4a_max_m else "triton"
    if ready and m >= cfg["min_m"]:
        return "humming"
    return "dp4a" if 1 <= m <= dp4a_max_m else "triton"


def select_backend_for_m(
    m: int,
    layer: Any = None,
    dp4a_max_m: int = 8,
    routing_table: Optional[dict[str, Any]] = None,
) -> str:
    """Select MoE backend ('humming', 'dp4a', or 'triton') for token count M.

    CRITICAL: If weights were converted to W4 and originals were freed
    (_q4_humming_owns_weights == True), MUST always return 'humming' when ready.
    """
    mode = humming_mode()
    ready = bool(getattr(layer, "_q4_humming_ready", False)) if layer is not None else False
    owns_weights = bool(getattr(layer, "_q4_humming_owns_weights", False)) if layer is not None else False
    ctx = getattr(layer, "_q4_humming_ctx", None) if layer is not None else None
    eff_mode = (ctx or {}).get("effective_mode", mode)

    if ready and (owns_weights or eff_mode in ("w4a8", "w4a16")):
        return "humming"

    if mode == "off":
        return "dp4a" if 1 <= m <= dp4a_max_m else "triton"

    if mode == "auto":
        tbl = routing_table if routing_table is not None else load_routing_table()
        if tbl is not None:
            winner = _lookup_table_winner(tbl, m, eff_mode, humming_batch_invariant())
            if winner == "humming" and ready:
                return "humming"
            if winner == "dp4a" and 1 <= m <= dp4a_max_m:
                return "dp4a"
            if winner == "triton":
                return "triton"
        if ready and m > max(dp4a_max_m, humming_min_m("auto") - 1):
            return "humming"
        return "dp4a" if 1 <= m <= dp4a_max_m else "triton"

    if mode == "w8a8":
        if ready and m >= humming_min_m("w8a8"):
            return "humming"
        return "dp4a" if 1 <= m <= dp4a_max_m else "triton"

    # mode in ("w4a8", "w4a16")
    if ready and m >= humming_min_m(mode):
        return "humming"
    return "dp4a" if 1 <= m <= dp4a_max_m else "triton"


def quantize_int8_experts_to_sym_int4_chunked(
    w_i8: torch.Tensor,
    w_scale: torch.Tensor,
    group_size: int = 128,
    chunk_experts: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert [E, N, K] per-channel INT8 weights to symmetric group-wise INT4 on GPU.

    Processes `chunk_experts` at a time so peak extra VRAM stays ~16 MB (zero CPU spill).
    Returns:
      - q_u8: uint8 packed [E, N, K // 2], low nibble = even col + 8 (biased [1..15]),
              high nibble = odd col + 8 (signed range [-7, 7] via nibble - 8).
      - g_scale: float16 [E, N, K // group_size] positive per-group scale.
    """
    if w_i8.ndim != 3:
        raise ValueError(f"Expected 3D expert tensor [E, N, K], got {tuple(w_i8.shape)}")
    E, N, K = w_i8.shape
    if K % group_size != 0 or K % 2 != 0:
        raise ValueError(f"K={K} must be divisible by group_size={group_size} and 2")
    sc = w_scale.reshape(E, N, 1)
    q_u8 = torch.empty((E, N, K // 2), dtype=torch.uint8, device=w_i8.device)
    g_scale = torch.empty((E, N, K // group_size), dtype=torch.float16, device=w_i8.device)

    for s in range(0, E, chunk_experts):
        e = min(E, s + chunk_experts)
        deq = w_i8[s:e].float() * sc[s:e].float()
        grp = deq.view(e - s, N, K // group_size, group_size)
        amax = grp.abs().amax(dim=-1, keepdim=True)
        gs = (amax / 7.0).clamp(min=1e-8)
        q4 = torch.round(grp / gs).clamp(-7, 7).to(torch.int16).view(e - s, N, K) + 8
        lo = (q4[..., 0::2] & 0xF).to(torch.uint8)
        hi = ((q4[..., 1::2] & 0xF) << 4).to(torch.uint8)
        q_u8[s:e].copy_(lo | hi)
        g_scale[s:e].copy_(gs.squeeze(-1).to(torch.float16))
        del deq, grp, amax, gs, q4, lo, hi
    return q_u8, g_scale


def dequantize_sym_int4_to_bf16_chunked(
    q_u8: torch.Tensor,
    g_scale: torch.Tensor,
    group_size: int = 128,
    out_dtype: Optional[torch.dtype] = None,
    chunk_experts: int = 16,
) -> torch.Tensor:
    """Unpack symmetric group-wise INT4 back to [E, N, K] out_dtype in GPU chunks."""
    if out_dtype is None:
        out_dtype = torch.bfloat16
    E, N, K2 = q_u8.shape
    K = K2 * 2
    out = torch.empty((E, N, K), dtype=out_dtype, device=q_u8.device)
    for s in range(0, E, chunk_experts):
        e = min(E, s + chunk_experts)
        p = q_u8[s:e].to(torch.int16)
        lo = (p & 0xF) - 8
        hi = ((p >> 4) & 0xF) - 8
        q4 = torch.stack((lo, hi), dim=-1).view(e - s, N, K // group_size, group_size)
        val = q4.float() * g_scale[s:e].float().unsqueeze(-1)
        out[s:e].copy_(val.view(e - s, N, K).to(out_dtype))
        del p, lo, hi, q4, val
    return out


def _probe_humming_apis() -> dict[str, Any]:
    global _HUMMING_LOGGED_API
    ensure_humming_env()
    info: dict[str, Any] = {
        "version": None,
        "humming": None,
        "humming_layer": None,
        "humming_ops": None,
        "sglang_runner": None,
    }
    try:
        import importlib.metadata

        info["version"] = importlib.metadata.version("humming-kernels")
    except Exception:
        pass
    try:
        import humming

        info["humming"] = humming
    except Exception:
        pass
    try:
        import humming.layer as hlayer

        info["humming_layer"] = getattr(hlayer, "HummingLayer", None)
    except Exception:
        pass
    try:
        import humming.ops as hops

        info["humming_ops"] = hops
    except Exception:
        pass
    try:
        import sglang.srt.layers.moe.moe_runner.humming as sh

        info["sglang_runner"] = sh
    except Exception:
        pass
    if not _HUMMING_LOGGED_API:
        _HUMMING_LOGGED_API = True
        logger.info(
            "[humming-v11] version=%s HummingLayer=%s sglang_runner=%s ops=%s",
            info["version"] or "unknown",
            "ok" if info["humming_layer"] is not None else "missing",
            "ok" if info["sglang_runner"] is not None else "missing",
            [k for k in dir(info["humming_ops"]) if not k.startswith("_")][:12]
            if info["humming_ops"] is not None
            else "none",
        )
    return info


def _build_humming_layer(
    shape_n: int,
    shape_k: int,
    num_experts: int,
    w_cfg: dict[str, Any],
    a_cfg: Optional[dict[str, Any]],
    gemm_type: str,
    batch_invariant: bool,
    device: torch.device,
):
    """Instantiate HummingLayer adaptively across humming-kernels 0.1.18+ API variants."""
    apis = _probe_humming_apis()
    HL = apis.get("humming_layer")
    if HL is None:
        return None
    sig = inspect.signature(HL.__init__)
    params = sig.parameters
    kw: dict[str, Any] = {}
    if "shape_n" in params:
        kw["shape_n"] = shape_n
    if "shape_k" in params:
        kw["shape_k"] = shape_k
    if "num_experts" in params:
        kw["num_experts"] = num_experts
    if "weight_config" in params:
        kw["weight_config"] = w_cfg
    if "input_config" in params and a_cfg is not None:
        kw["input_config"] = a_cfg
    if "torch_dtype" in params:
        kw["torch_dtype"] = torch.bfloat16
    elif "dtype" in params:
        kw["dtype"] = torch.bfloat16
    if "gemm_type" in params:
        kw["gemm_type"] = gemm_type
    if "use_batch_invariant" in params:
        kw["use_batch_invariant"] = bool(batch_invariant)
    elif "compute_config" in params:
        cc: dict[str, Any] = {"use_batch_invariant": bool(batch_invariant)}
        if gemm_type:
            cc["gemm_type"] = gemm_type
        kw["compute_config"] = cc
    hl = HL(**kw)
    if hasattr(hl, "to"):
        hl = hl.to(device)
    return hl


def _build_indexed_routing(topk_ids: torch.Tensor, num_experts: int, block_m: int = 32):
    """Build (sorted_token_ids, expert_ids, num_tokens_post_padded) for indexed Humming MoE."""
    try:
        from sglang.srt.layers.moe.fused_moe_triton.fused_moe import moe_align_block_size

        sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, block_m, num_experts)
        return sorted_ids, expert_ids, num_post
    except Exception:
        flat_e = topk_ids.reshape(-1).to(torch.int64)
        total = flat_e.numel()
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e.clamp(min=0, max=num_experts - 1), minlength=num_experts)
        blocks_per_e = torch.div(counts + block_m - 1, block_m, rounding_mode="floor")
        total_padded = int(blocks_per_e.sum().item()) * block_m
        sorted_ids = torch.full((max(total_padded, block_m),), total, dtype=torch.int32, device=topk_ids.device)
        expert_ids = torch.repeat_interleave(
            torch.arange(num_experts, dtype=torch.int32, device=topk_ids.device),
            blocks_per_e,
        )
        pos = 0
        src = 0
        for e_id in range(num_experts):
            c = int(counts[e_id].item())
            if c > 0:
                sorted_ids[pos : pos + c] = order[src : src + c].to(torch.int32)
                src += c
                pos += ((c + block_m - 1) // block_m) * block_m
        num_post = torch.tensor([max(pos, block_m)], dtype=torch.int32, device=topk_ids.device)
        return sorted_ids, expert_ids, num_post


def _get_humming_block_m(hl: Any, m: int = 1) -> int:
    """Determine indexed-GEMM alignment block_m from HummingLayer or env override."""
    override = os.environ.get("QWEN4_HUMMING_BLOCK_M", "").strip()
    if override.isdigit() and int(override) > 0:
        return int(override)
    for attr in ("block_m", "align_block_m"):
        val = getattr(hl, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    getter = getattr(hl, "get_block_m", None)
    if callable(getter):
        try:
            val = getter(m)
            if isinstance(val, int) and val > 0:
                return val
        except Exception:
            pass
    for sub_attr in ("tuning_config", "config", "compute_config"):
        sub = getattr(hl, sub_attr, None)
        val = getattr(sub, "block_m", None) if sub is not None else None
        if isinstance(val, int) and val > 0:
            return val
    return 32


_Q4_TUNE_CACHE: dict[tuple, dict[str, Any]] = {}


def _q4_indexed_tuning(hl: Any, shape_m: int, batch_inv: bool) -> Optional[dict[str, Any]]:
    """V11.2 (humming-kernels 0.1.20): pick the indexed-MoE kernel config for this M ourselves.

    0.1.20 requires gemm_type at call time (ComputeConfig) and selects block_shape per M via
    heuristics. sorted_ids MUST be aligned to exactly that block_shape[0]; V11.1 aligned to a
    hard-coded 32, which mismatches the kernel tile -> wrong rows (cos 0.55) / illegal address.
    We fetch the same heuristic config, align routing to its block_m, and pass it explicitly.
    """
    cfg = getattr(hl, "humming_config", None)
    if cfg is None:
        return None
    key = (id(hl), int(shape_m), bool(batch_inv))
    tc = _Q4_TUNE_CACHE.get(key)
    if tc is None:
        from humming.tune import get_heuristics_config

        dev = getattr(getattr(hl, "weight", None), "device", None)
        tc = dict(get_heuristics_config(cfg, shape_m=int(shape_m), use_batch_invariant=bool(batch_inv),
                                        gemm_type="indexed", device=dev))
        _Q4_TUNE_CACHE[key] = tc
    return tc


def _call_humming_layer_moe(hl: Any, x: torch.Tensor, sorted_ids, expert_ids, num_post, top_k: int,
                            tuning: Optional[dict[str, Any]] = None, batch_inv: bool = False,
                            valid_shape_m: int = 0) -> torch.Tensor:
    """Invoke a MoE HummingLayer forward adapting across positional/keyword forward signatures."""
    sig = inspect.signature(hl.forward)
    pnames = list(sig.parameters.keys())
    kw: dict[str, Any] = {}
    if "sorted_ids" in pnames:
        kw["sorted_ids"] = sorted_ids
    elif "sorted_token_ids" in pnames:
        kw["sorted_token_ids"] = sorted_ids
    if "expert_ids" in pnames:
        kw["expert_ids"] = expert_ids
    if "num_tokens_padded" in pnames:
        kw["num_tokens_padded"] = num_post
    elif "num_tokens_post_padded" in pnames:
        kw["num_tokens_post_padded"] = num_post
    if "top_k" in pnames:
        kw["top_k"] = top_k
    if "compute_config" in pnames:
        kw["compute_config"] = {"gemm_type": "indexed", "use_batch_invariant": bool(batch_inv)}
    if tuning is not None and "tuning_config" in pnames:
        kw["tuning_config"] = tuning
    if valid_shape_m and "valid_shape_m" in pnames:
        kw["valid_shape_m"] = int(valid_shape_m)
    return hl(x, **kw)


def _silu_and_mul(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    g = x[..., :half]
    u = x[..., half:]
    return (F.silu(g.float()) * u.float()).to(x.dtype)


def _fp32_ref_moe(
    x: torch.Tensor,
    w13_q: torch.Tensor,
    w13_s: torch.Tensor,
    w2_q: torch.Tensor,
    w2_s: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_w: torch.Tensor,
) -> torch.Tensor:
    """Exact small-M FP32 reference MoE for smoke validation."""
    M, H = x.shape
    E, N2, _ = w13_q.shape
    I = N2 // 2
    out = torch.zeros((M, H), dtype=torch.float32, device=x.device)
    s13 = w13_s.reshape(E, N2, 1).float()
    s2 = w2_s.reshape(E, H, 1).float()
    for m in range(M):
        xm = x[m].float()
        for k_idx in range(topk_ids.shape[1]):
            eid = int(topk_ids[m, k_idx].item())
            wt = float(topk_w[m, k_idx].item())
            w13_e = w13_q[eid].float() * s13[eid]
            gu = torch.matmul(xm, w13_e.t())
            act = F.silu(gu[:I]) * gu[I:]
            w2_e = w2_q[eid].float() * s2[eid]
            out[m].add_(torch.matmul(act, w2_e.t()), alpha=wt)
    return out.to(x.dtype)


def _try_build_humming_layer_ctx(
    layer,
    eff_mode: str,
    group_size: int,
    batch_inv: bool,
) -> Optional[dict[str, Any]]:
    """Tier 1: Build w13 + w2 HummingLayer MoE context."""
    apis = _probe_humming_apis()
    if apis.get("humming_layer") is None:
        return None
    w13 = layer.w13_weight
    w2 = layer.w2_weight
    w13_s = layer.w13_weight_scale
    w2_s = layer.w2_weight_scale
    E, N13, H = w13.shape
    _, H2, I = w2.shape
    if eff_mode == "w8a8":
        w_cfg = {"dtype": "int8"}
        a_cfg = {"dtype": "int8"}
    elif eff_mode == "w4a8":
        w_cfg = {"dtype": "int4", "group_size": group_size}
        a_cfg = {"dtype": "int8"}
    else:
        w_cfg = {"dtype": "int4", "group_size": group_size}
        a_cfg = None

    try:
        hl13 = _build_humming_layer(N13, H, E, w_cfg, a_cfg, "indexed", batch_inv, w13.device)
        hl2 = _build_humming_layer(H2, I, E, w_cfg, a_cfg, "indexed", batch_inv, w2.device)
        if hl13 is None or hl2 is None:
            return None

        if eff_mode in ("w4a8", "w4a16"):
            # Direct chunked INT8 -> BF16 into HummingLayer's native quantizer (eliminates
            # intermediate sym-INT4 -> BF16 double-rounding while bounding transient VRAM).
            bf13 = torch.empty((E, N13, H), dtype=torch.bfloat16, device=w13.device)
            s13 = w13_s.reshape(E, N13, 1).float()
            for s in range(0, E, 16):
                e = min(E, s + 16)
                bf13[s:e].copy_((w13[s:e].float() * s13[s:e]).to(torch.bfloat16))
            hl13.load_from_unquantized(bf13)
            del bf13

            bf2 = torch.empty((E, H2, I), dtype=torch.bfloat16, device=w2.device)
            s2 = w2_s.reshape(E, H2, 1).float()
            for s in range(0, E, 16):
                e = min(E, s + 16)
                bf2[s:e].copy_((w2[s:e].float() * s2[s:e]).to(torch.bfloat16))
            hl2.load_from_unquantized(bf2)
            del bf2
        else:
            # Lossless INT8 path: pass direct dequantized BF16 in chunks if load_from_quantized absent
            if hasattr(hl13, "load_from_quantized") and hasattr(hl2, "load_from_quantized"):
                hl13.load_from_quantized(w13, w13_s)
                hl2.load_from_quantized(w2, w2_s)
            else:
                bf13 = (w13.float() * w13_s.reshape(E, N13, 1).float()).to(torch.bfloat16)
                hl13.load_from_unquantized(bf13)
                del bf13
                bf2 = (w2.float() * w2_s.reshape(E, H2, 1).float()).to(torch.bfloat16)
                hl2.load_from_unquantized(bf2)
                del bf2

        hl13.transform()
        hl2.transform()
        return {
            "kind": "humming_layer",
            "hl13": hl13,
            "hl2": hl2,
            "num_experts": E,
            "hidden_size": H,
            "inter_size": I,
            "effective_mode": eff_mode,
            "batch_invariant": batch_inv,
            "ready": True,
        }
    except Exception as exc:
        logger.info("[humming-v11] HummingLayer build skipped (%s); trying next tier", exc)
        return None


def _try_native_sglang_humming(layer, moe_runner_config, eff_mode: str) -> Optional[dict[str, Any]]:
    """Tier 2: Try SGLang built-in Humming MoeRunner dynamically via dataclasses.fields."""
    if eff_mode != "w8a8":
        return None
    apis = _probe_humming_apis()
    sh = apis.get("sglang_runner")
    if sh is None:
        return None
    try:
        from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend

        backend = getattr(MoeRunnerBackend, "HUMMING", None)
        info_cls = getattr(sh, "HummingMoeQuantInfo", None)
        if backend is None or info_cls is None:
            return None
        prep_fn = getattr(sh, "prepare_humming_w8a8_moe_weights", None) or getattr(
            sh, "maybe_repack_moe_weights", None
        )
        if not callable(prep_fn):
            return None
        runner = MoeRunner(backend, moe_runner_config)
        packed = prep_fn(
            layer.w13_weight,
            layer.w2_weight,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
        )
        return {
            "kind": "sglang_runner",
            "runner": runner,
            "packed": packed,
            "effective_mode": eff_mode,
            "ready": True,
        }
    except Exception as exc:
        logger.info("[humming-v11] sglang HUMMING runner skipped: %s", exc)
        return None


def _try_direct_humming_ops(layer, eff_mode: str) -> Optional[dict[str, Any]]:
    """Tier 3: Check direct humming.ops MoE entrypoints."""
    apis = _probe_humming_apis()
    hops = apis.get("humming_ops")
    if hops is None:
        return None
    launch_fn = getattr(hops, "launch_moe_gemm", None) or getattr(hops, "moe_gemm", None)
    if launch_fn is None:
        return None
    logger.info("[humming-v11] found humming.ops.%s (requires custom weight packing)", getattr(launch_fn, "__name__", "op"))
    return None


def _make_smoke_dispatch(x, topk_weights, topk_ids):
    """Build StandardDispatchOutput (or compatible duck-typed object) for Tier-2 smoke."""
    from typing import NamedTuple

    try:
        from sglang.srt.layers.moe.topk import StandardTopKOutput as _StdTopK

        topk_out = _StdTopK(topk_weights=topk_weights, topk_ids=topk_ids, router_logits=None)
    except Exception:
        class _SmokeTopK(NamedTuple):
            topk_weights: Any
            topk_ids: Any
            router_logits: Any = None

        topk_out = _SmokeTopK(topk_weights=topk_weights, topk_ids=topk_ids, router_logits=None)

    try:
        from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput

        try:
            return StandardDispatchOutput(hidden_states=x, topk_output=topk_out)
        except TypeError:
            return StandardDispatchOutput(hidden_states=x, hidden_states_scale=None, topk_output=topk_out)
    except Exception:
        class _SmokeDispatch:
            def __init__(self, hidden_states, topk_output, hidden_states_scale=None):
                self.hidden_states = hidden_states
                self.topk_output = topk_output
                self.hidden_states_scale = hidden_states_scale

        return _SmokeDispatch(hidden_states=x, topk_output=topk_out)


def _run_ctx_moe_raw(ctx: dict[str, Any], x: torch.Tensor, topk_ids: torch.Tensor, topk_w: torch.Tensor, dispatch_output=None) -> torch.Tensor:
    kind = ctx.get("kind")
    if kind == "humming_layer":
        M, H = x.shape
        top_k = int(topk_ids.shape[1]) if topk_ids.ndim == 2 else (topk_ids.numel() // max(M, 1))
        tids_2d = topk_ids.reshape(M, top_k)
        tw_2d = topk_w.reshape(M, top_k)
        bi = bool(ctx.get("batch_invariant", False))
        rows = M * top_k
        tc13 = _q4_indexed_tuning(ctx["hl13"], rows, bi)
        tc2 = _q4_indexed_tuning(ctx["hl2"], rows, bi)
        bm13 = int(tc13["block_shape"][0]) if tc13 else _get_humming_block_m(ctx["hl13"], M)
        bm2 = int(tc2["block_shape"][0]) if tc2 else _get_humming_block_m(ctx["hl2"], M)
        sorted13, exp13, post13 = _build_indexed_routing(tids_2d, ctx["num_experts"], block_m=bm13)
        y13 = _call_humming_layer_moe(ctx["hl13"], x, sorted13, exp13, post13, top_k, tc13, bi, rows)
        act = _silu_and_mul(y13)
        if bm2 == bm13:
            sorted2, exp2, post2 = sorted13, exp13, post13
        else:
            sorted2, exp2, post2 = _build_indexed_routing(tids_2d, ctx["num_experts"], block_m=bm2)
        y2 = _call_humming_layer_moe(ctx["hl2"], act, sorted2, exp2, post2, 1, tc2, bi, rows)
        y2 = y2.reshape(M, top_k, H).float() * tw_2d.float().unsqueeze(-1)
        return y2.sum(dim=1).to(x.dtype)
    if kind == "sglang_runner":
        disp = dispatch_output if dispatch_output is not None else _make_smoke_dispatch(x, topk_w, topk_ids)
        res = ctx["runner"].run(disp, ctx["packed"])
        return res.hidden_states if hasattr(res, "hidden_states") else res
    raise RuntimeError(f"Unsupported Humming ctx kind={kind!r}")


def _verify_humming_ctx(ctx: dict[str, Any], layer: Any) -> bool:
    """First-layer smoke check: finiteness (catches SM80 #217 NaN), FP32 parity, determinism."""
    if os.environ.get("QWEN4_HUMMING_SKIP_SMOKE", "0") == "1":
        return True
    eff_mode = ctx.get("effective_mode", "w8a8")
    min_cos = 0.995 if eff_mode == "w8a8" else 0.975
    det_req = bool(ctx.get("batch_invariant", False))
    try:
        E, N13, H = layer.w13_weight.shape
        dev = layer.w13_weight.device
        for M in (1, 16):
            x = torch.randn((M, H), device=dev, dtype=torch.bfloat16) * 0.25
            tids = torch.randint(0, E, (M, 8), device=dev, dtype=torch.int32)
            tw = torch.full((M, 8), 1.0 / 8.0, device=dev, dtype=torch.float32)
            out1 = _run_ctx_moe_raw(ctx, x, tids, tw)
            if not torch.isfinite(out1).all():
                logger.error("[humming-v11] SMOKE FAIL: non-finite output at M=%d mode=%s (SM80 #217 guard)", M, eff_mode)
                return False
            if det_req:
                out2 = _run_ctx_moe_raw(ctx, x, tids, tw)
                md = float((out1.float() - out2.float()).abs().max().item())
                if md != 0.0:
                    logger.error("[humming-v11] SMOKE FAIL: non-deterministic output max_diff=%g at M=%d", md, M)
                    return False
            ref = _fp32_ref_moe(x, layer.w13_weight, layer.w13_weight_scale, layer.w2_weight, layer.w2_weight_scale, tids, tw)
            cos = float(F.cosine_similarity(out1.float().flatten(), ref.float().flatten(), dim=0).item())
            if cos < min_cos:
                logger.error("[humming-v11] SMOKE FAIL: cos=%.5f < %.3f at M=%d mode=%s", cos, min_cos, M, eff_mode)
                return False
        logger.info("[humming-v11] SMOKE PASS: mode=%s det=%s (finite + parity verified)", eff_mode, det_req)
        return True
    except Exception as exc:
        logger.warning("[humming-v11] SMOKE FAIL (%s); rejecting Humming context", exc)
        return False


def maybe_prepare_humming_layer(layer: torch.nn.Module, moe_runner_config=None) -> bool:
    """Prepare SM80 Humming MoE context for `layer`, deduplicating Loop K=2 virtual clones."""
    global _HUMMING_SMOKE_DONE
    mode = humming_mode()
    if mode == "off":
        layer._q4_humming_ready = False
        return False

    if not hasattr(layer, "w13_weight") or not hasattr(layer, "w2_weight"):
        layer._q4_humming_ready = False
        return False

    w13 = layer.w13_weight
    w2 = layer.w2_weight
    if w13.dtype != torch.int8 or w2.dtype != torch.int8:
        layer._q4_humming_ready = False
        return False

    eff_mode = "w8a8" if mode == "auto" else mode
    group_size = humming_w4_group_size()
    batch_inv = humming_batch_invariant()
    id_key = ("id", id(w13), id(w2), eff_mode, group_size, batch_inv)
    ptr_key = ("ptr", int(w13.data_ptr()), int(w2.data_ptr()), tuple(w13.shape), tuple(w2.shape), eff_mode, group_size, batch_inv)

    cached = _HUMMING_PACK_CACHE.get(id_key) or _HUMMING_PACK_CACHE.get(ptr_key)
    if cached is not None:
        layer._q4_humming_ctx = cached
        layer._q4_humming_ready = bool(cached.get("ready", False))
        layer._q4_humming_owns_weights = bool(cached.get("owns_weights", False))
        return layer._q4_humming_ready

    ensure_humming_env()
    _ensure_fast_cfg()
    ctx = _try_build_humming_layer_ctx(layer, eff_mode, group_size, batch_inv)
    if ctx is None:
        ctx = _try_native_sglang_humming(layer, moe_runner_config, eff_mode)
    if ctx is None:
        ctx = _try_direct_humming_ops(layer, eff_mode)

    if ctx is None:
        fail_ctx = {"ready": False, "effective_mode": eff_mode, "owns_weights": False}
        _HUMMING_PACK_CACHE[id_key] = fail_ctx
        _HUMMING_PACK_CACHE[ptr_key] = fail_ctx
        layer._q4_humming_ctx = fail_ctx
        layer._q4_humming_ready = False
        layer._q4_humming_owns_weights = False
        return False

    if not _HUMMING_SMOKE_DONE:
        if not _verify_humming_ctx(ctx, layer):
            fail_ctx = {"ready": False, "effective_mode": eff_mode, "owns_weights": False}
            _HUMMING_PACK_CACHE[id_key] = fail_ctx
            _HUMMING_PACK_CACHE[ptr_key] = fail_ctx
            layer._q4_humming_ctx = fail_ctx
            layer._q4_humming_ready = False
            layer._q4_humming_owns_weights = False
            return False
        _HUMMING_SMOKE_DONE = True

    owns = False
    if eff_mode in ("w4a8", "w4a16") and os.environ.get("QWEN4_HUMMING_FREE_ORIG", "1") == "1":
        try:
            w13.data = torch.empty((0,), dtype=torch.int8, device=w13.device)
            w2.data = torch.empty((0,), dtype=torch.int8, device=w2.device)
            if hasattr(layer, "w13_weight_scale") and layer.w13_weight_scale is not None:
                layer.w13_weight_scale.data = torch.empty((0,), dtype=layer.w13_weight_scale.dtype, device=w13.device)
            if hasattr(layer, "w2_weight_scale") and layer.w2_weight_scale is not None:
                layer.w2_weight_scale.data = torch.empty((0,), dtype=layer.w2_weight_scale.dtype, device=w2.device)
            owns = True
            gc.collect()
        except Exception as exc:
            logger.warning("[humming-v11] could not reclaim original weights: %s", exc)

    ctx["owns_weights"] = owns
    _HUMMING_PACK_CACHE[id_key] = ctx
    _HUMMING_PACK_CACHE[ptr_key] = ctx
    layer._q4_humming_ctx = ctx
    layer._q4_humming_ready = bool(ctx.get("ready", False))
    layer._q4_humming_owns_weights = owns
    return layer._q4_humming_ready


def run_humming_moe(layer: torch.nn.Module, dispatch_output, moe_runner_config=None):
    """Execute prepared Humming MoE context and wrap output in StandardCombineInput."""
    ctx = getattr(layer, "_q4_humming_ctx", None)
    if not ctx or not ctx.get("ready", False):
        return None
    try:
        if ctx["kind"] == "sglang_runner":
            return ctx["runner"].run(dispatch_output, ctx["packed"])
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_out = dispatch_output.topk_output
        out = _run_ctx_moe_raw(ctx, x, topk_out.topk_ids, topk_out.topk_weights, dispatch_output)
        return StandardCombineInput(hidden_states=out)
    except Exception as exc:
        logger.warning("[humming-v11] runtime fallback to Triton/DP4A: %s", exc)
        if not getattr(layer, "_q4_humming_owns_weights", False):
            ctx["ready"] = False
            layer._q4_humming_ready = False
            return None
        raise


def maybe_prepare_humming_dense(mod: torch.nn.Module) -> bool:
    """Optional SM80 Humming Dense linear wrapper (activated by QWEN4_DENSE_HUMMING)."""
    dmode = humming_dense_mode()
    if dmode == "off" or getattr(mod, "weight", None) is None:
        return False
    w = mod.weight
    if w.ndim != 2:
        return False
    key = ("dense", id(w), dmode)
    if key in _HUMMING_DENSE_CACHE:
        mod._q4_humming_dense = _HUMMING_DENSE_CACHE[key]
        return bool(mod._q4_humming_dense.get("ready", False))
    try:
        ensure_humming_env()
        N, K = w.shape
        w_cfg = {"dtype": "int8"} if dmode == "w8a8" else {"dtype": "int4", "group_size": humming_w4_group_size()}
        a_cfg = None if dmode == "w4a16" else {"dtype": "int8"}
        hl = _build_humming_layer(N, K, 0, w_cfg, a_cfg, "dense", humming_batch_invariant(), w.device)
        if hl is None:
            _HUMMING_DENSE_CACHE[key] = {"ready": False}
            return False
        if w.dtype == torch.int8 and hasattr(mod, "_ws_f32"):
            bf = (w.float() * mod._ws_f32.reshape(N, 1).float()).to(torch.bfloat16)
        else:
            bf = w.to(torch.bfloat16)
        hl.load_from_unquantized(bf)
        del bf
        hl.transform()
        entry = {"ready": True, "hl": hl, "bias": getattr(mod, "bias", None)}
        _HUMMING_DENSE_CACHE[key] = entry
        mod._q4_humming_dense = entry
        return True
    except Exception as exc:
        logger.info("[humming-v11] dense prep skipped: %s", exc)
        _HUMMING_DENSE_CACHE[key] = {"ready": False}
        return False


def run_humming_dense(mod: torch.nn.Module, x: torch.Tensor) -> Optional[torch.Tensor]:
    entry = getattr(mod, "_q4_humming_dense", None)
    if not entry or not entry.get("ready", False):
        return None
    out = entry["hl"](x)
    bias = entry.get("bias")
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out
