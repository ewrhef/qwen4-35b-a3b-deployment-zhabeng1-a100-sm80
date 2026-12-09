"""Fused HC low-rank mix for decode-size batches.
import os

One persistent kernel replaces the five-kernel `GatedResidual._mix_compute` chain.
One CTA per SM keeps every CTA resident, so the software grid barrier cannot deadlock;
the last CTA to finish resets the barrier counters,
so a captured CUDA graph replays with them in their initial state.
Row counts beyond ``_FUSED_MIX_MAX_ROWS`` stay on the torch.compile path.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.srt.utils import is_npu

_is_npu = is_npu()

_FUSED_MIX_MAX_ROWS = 16


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    zero_span = ROWS * LOWRANK
    offs_z = tl.arange(0, 256)
    for z0 in range(pid * 256, zero_span, num_ctas * 256):
        idx = z0 + offs_z
        tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
    _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc,
            mask=mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(3, dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


def _deterministic_inference() -> bool:
    from sglang.srt.runtime_context import get_exec

    try:
        exec_cfg = get_exec()
    except ValueError:
        return False
    return bool(exec_cfg.deterministic.enable_deterministic_inference)


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    # The persistent kernel accumulates the down projection with
    # device-scope atomics, so summation order varies across replays.
    import os as _os
    if _os.environ.get("QWEN4_DISABLE_FUSED_HC", "0") == "1":
        return False
    if _deterministic_inference():
        # QWEN4_HC_SMALLM_DET_OK: our small-M CUDA kernel has no atomics and a
        # fixed reduction order, so it is bitwise deterministic across replays.
        import os as _os
        if _os.environ.get("QWEN4_HC_SMALLM", "1") != "1":
            return False
        if not (
            hyper_input_normed.is_cuda
            and hyper_input_normed.dtype == torch.bfloat16
            and hyper_input_normed.dim() == 2
            and hyper_input_normed.shape[0] <= 8
            and hyper_input_normed.shape[1] % 2048 == 0
        ):
            return False
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


_HC_LIB = None
_HC_T2 = {}
_HC_OUT = {}
_HC_STREAM = {}
_P = {"n": 0, "s": 0.0}


def _hc_lib():
    global _HC_LIB
    if _HC_LIB is None:
        import ctypes as _ct
        lib = _ct.CDLL(os.environ.get("QWEN4_HC_SO", "/opt/qwen4_sm80_ops_v4.so"))
        lib.hc_mix_forward.restype = _ct.c_int
        _HC_LIB = (lib, _ct)
    return _HC_LIB


def _stream_of(dev):
    import torch as _t
    s = _HC_STREAM.get(dev)
    if s is None:
        s = _t.cuda.current_stream(dev).cuda_stream
        _HC_STREAM[dev] = s
    return s


def _hc_smallm(hyper_input_normed, w_down, w_up, hc, hs):
    import torch as _t
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    lib, ct = _hc_lib()
    dev = hyper_input_normed.device
    key = (dev, lowrank)
    t2 = _HC_T2.get(key)
    if t2 is None:
        t2 = _t.empty((8, lowrank), dtype=_t.float32, device=dev)
        _HC_T2[key] = t2
    okey = (dev, hs, rows)
    out = _HC_OUT.get(okey)
    if out is None:
        out = _t.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)
        _HC_OUT[okey] = out
    import time as _tm
    _t0 = _tm.perf_counter()
    rc = lib.hc_mix_forward(
        ct.c_void_p(hyper_input_normed.data_ptr()),
        ct.c_void_p(w_down.data_ptr()),
        ct.c_void_p(w_up.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        ct.c_void_p(t2.data_ptr()),
        int(rows), int(hc), int(hs), int(lowrank), int(k),
        ct.c_void_p(_stream_of(dev)))
    _dt = _tm.perf_counter() - _t0
    _P["n"] += 1
    _P["s"] += _dt
    if _P["n"] % 500 == 0:
        import logging
        logging.getLogger(__name__).info("[hc] calls=%d avg=%.1f us rows=%d", _P["n"], _P["s"] / _P["n"] * 1e6, rows)
    if rc != 0:
        raise RuntimeError("hc_mix_forward rc=%d" % rc)
    return out


_HC_INT8_LIB = None
_HC_INT8_T2 = {}
_HC_INT8_OUT = {}


def _hc_int8_lib():
    global _HC_INT8_LIB
    if _HC_INT8_LIB is None:
        import ctypes as _ct
        lib = _ct.CDLL(os.environ.get("QWEN4_HC_INT8_SO", "/opt/qwen4_sm80_ops_v6.so"))
        lib.hc_mix_int8_forward.restype = _ct.c_int
        _HC_INT8_LIB = (lib, _ct)
    return _HC_INT8_LIB


def fused_hc_mix_int8(
    hyper_input_normed: torch.Tensor,
    w_down_q: torch.Tensor,
    w_down_s: torch.Tensor,
    w_up_q: torch.Tensor,
    w_up_s: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    """Lossless per-row INT8 HC mix for M<=8 decode / MTP verify."""
    import torch as _t
    rows, k = hyper_input_normed.shape
    lowrank = w_down_q.shape[0]
    lib, ct = _hc_int8_lib()
    dev = hyper_input_normed.device
    t2 = _HC_INT8_T2.get(dev)
    if t2 is None or t2.shape[0] < rows:
        t2 = _t.empty((max(rows, 8), 256), dtype=_t.float32, device=dev)
        _HC_INT8_T2[dev] = t2
    okey = (dev, hs, rows)
    out = _HC_INT8_OUT.get(okey)
    if out is None:
        out = _t.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)
        _HC_INT8_OUT[okey] = out
    rc = lib.hc_mix_int8_forward(
        ct.c_void_p(hyper_input_normed.data_ptr()),
        ct.c_void_p(w_down_q.data_ptr()),
        ct.c_void_p(w_down_s.data_ptr()),
        ct.c_void_p(w_up_q.data_ptr()),
        ct.c_void_p(w_up_s.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        ct.c_void_p(t2.data_ptr()),
        int(rows), int(hc), int(hs), int(lowrank), int(k),
        ct.c_void_p(_stream_of(dev)))
    if rc != 0:
        raise RuntimeError("hc_mix_int8_forward rc=%d" % rc)
    return out


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    if (
        os.environ.get("QWEN4_HC_SMALLM", "1") == "1"
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype == torch.bfloat16
        and rows <= 8
        and k % 2048 == 0
    ):
        return _hc_smallm(hyper_input_normed, w_down, w_up, hc, hs)
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        out,
        _get_counters(device),
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out
