"""SM80 Humming 0.1.18 MoE adapter for Qwen4-A100 (V10 Ultimate).

Modes (via env QWEN4_MOE_HUMMING):
  - "off"  (default): disabled, uses moe_dp4a (M<=64) + tuned Triton (M>64)
  - "w8a8": packs INT8 weights for SM80 Humming W8A8 MoE on M >= QWEN4_MOE_HUMMING_MIN_M (default 65)
  - "w4a8": optional exploration mode if humming supports SM80 W4A8 MoE cleanly

Fail-safe by design: if humming-kernels 0.1.18 does not expose a matching
interface or fails offline/init checks, it logs the reason and transparently
falls back to Triton without breaking server startup.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

import torch

logger = logging.getLogger(__name__)

_HUMMING_PACK_CACHE: dict[tuple, dict[str, Any]] = {}
_HUMMING_LOGGED_API = False


def humming_mode() -> str:
    return os.environ.get("QWEN4_MOE_HUMMING", "off").strip().lower()


def humming_min_m() -> int:
    default_min = "1" if humming_mode() == "w4a8" else "65"
    try:
        return max(1, int(os.environ.get("QWEN4_MOE_HUMMING_MIN_M", default_min)))
    except Exception:
        return 65


def _probe_humming_apis():
    global _HUMMING_LOGGED_API
    info = {"sglang_runner": None, "humming": None, "humming_ops": None}
    try:
        import humming
        info["humming"] = humming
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
            "[humming-moe] mode=%s sglang_runner=%s humming=%s ops=%s",
            humming_mode(),
            "ok" if info["sglang_runner"] is not None else "missing",
            "ok" if info["humming"] is not None else "missing",
            [k for k in dir(info["humming_ops"]) if not k.startswith("_")][:12]
            if info["humming_ops"] is not None
            else "none",
        )
    return info


def _try_native_sglang_humming(layer, moe_runner_config, mode: str) -> Optional[dict[str, Any]]:
    try:
        from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend
        backend = getattr(MoeRunnerBackend, "HUMMING", None)
        if backend is None:
            return None
        sh = _probe_humming_apis().get("sglang_runner")
        if sh is None:
            return None
        info_cls = getattr(sh, "HummingMoeQuantInfo", None)
        if info_cls is None:
            return None
        runner = MoeRunner(backend, moe_runner_config)
        # Check whether HummingMoeQuantInfo accepts standard INT8 W8A8 fields
        return {
            "kind": "sglang_runner",
            "runner": runner,
            "info_cls": info_cls,
            "module": sh,
            "mode": mode,
        }
    except Exception as exc:
        logger.info("[humming-moe] sglang native HUMMING runner init skipped: %s", exc)
        return None


def _try_direct_humming_layer(layer, mode: str) -> Optional[dict[str, Any]]:
    try:
        import humming
        from humming import ops as hops
    except Exception as exc:
        logger.info("[humming-moe] humming import failed: %s", exc)
        return None

    # Check common vllm-project/humming kernel entrypoints (0.1.x)
    launch_fn = getattr(hops, "launch_moe_gemm", None) or getattr(hops, "moe_gemm", None)
    prepare_fn = (
        getattr(humming, "prepare_moe_weights", None)
        or getattr(hops, "prepare_moe_weights", None)
        or getattr(hops, "repack_weight", None)
    )
    if launch_fn is None:
        return None

    return {
        "kind": "direct_ops",
        "humming": humming,
        "ops": hops,
        "launch_fn": launch_fn,
        "prepare_fn": prepare_fn,
        "mode": mode,
    }


def maybe_prepare_humming_layer(layer: torch.nn.Module, moe_runner_config=None) -> bool:
    mode = humming_mode()
    if mode not in ("w8a8", "w4a8"):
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

    cache_key = (int(w13.data_ptr()), int(w2.data_ptr()), tuple(w13.shape), tuple(w2.shape), mode)
    cached = _HUMMING_PACK_CACHE.get(cache_key)
    if cached is not None:
        layer._q4_humming_ctx = cached
        layer._q4_humming_ready = bool(cached.get("ready", False))
        return layer._q4_humming_ready

    _probe_humming_apis()
    ctx = _try_native_sglang_humming(layer, moe_runner_config, mode)
    if ctx is None:
        ctx = _try_direct_humming_layer(layer, mode)

    if ctx is None:
        _HUMMING_PACK_CACHE[cache_key] = {"ready": False}
        layer._q4_humming_ready = False
        return False

    # Validate runtime compatibility once with a lightweight attribute check
    if ctx["kind"] == "sglang_runner":
        try:
            sh = ctx["module"]
            # SGLang 1.0.0 Humming runner often targets FP4/W4A16/W8A8; build quant_info lazily
            prep_fn = getattr(sh, "prepare_humming_w8a8_moe_weights", None) or getattr(
                sh, "maybe_repack_moe_weights", None
            )
            if callable(prep_fn) and mode == "w8a8":
                packed = prep_fn(
                    layer.w13_weight,
                    layer.w2_weight,
                    layer.w13_weight_scale,
                    layer.w2_weight_scale,
                )
                ctx["packed"] = packed
                ctx["ready"] = True
            else:
                ctx["ready"] = False
        except Exception as exc:
            logger.info("[humming-moe] layer prepare skipped (%s), falling back to Triton", exc)
            ctx["ready"] = False
    else:
        ctx["ready"] = False

    _HUMMING_PACK_CACHE[cache_key] = ctx
    layer._q4_humming_ctx = ctx
    layer._q4_humming_ready = bool(ctx.get("ready", False))
    return layer._q4_humming_ready


def run_humming_moe(layer: torch.nn.Module, dispatch_output, moe_runner_config):
    ctx = getattr(layer, "_q4_humming_ctx", None)
    if not ctx or not ctx.get("ready", False):
        return None
    if ctx["kind"] == "sglang_runner":
        try:
            qinfo = ctx["packed"]
            return ctx["runner"].run(dispatch_output, qinfo)
        except Exception as exc:
            logger.warning("[humming-moe] runtime fallback to Triton: %s", exc)
            ctx["ready"] = False
            layer._q4_humming_ready = False
            return None
    return None
