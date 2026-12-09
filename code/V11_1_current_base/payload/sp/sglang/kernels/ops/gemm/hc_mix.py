"""Fused HC low-rank mix + combine_rmsnorm for SM80 A100 (V10 Ultimate).

Supports:
  - 8-warp BF16 down/up + 4x-ILP up up to QWEN4_HC_SMALLM_MAX_ROWS (default 64)
  - Optional OCP FP8 E4M3FN HC weights via QWEN4_HC_MODE=fp8 (default bf16)
  - Optional fused down+winj_sa via fused_hc_mix_with_gate (C-item, QWEN4_HC_GATE_FUSE=1)
  - Null-safe fused combine+grouped_gemma_rmsnorm (B-item & C-item)
  - Always queries torch.cuda.current_stream(dev) dynamically (CUDA Graph safe!)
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


def _hc_max_rows() -> int:
    try:
        return max(8, int(os.environ.get("QWEN4_HC_SMALLM_MAX_ROWS", "64")))
    except Exception:
        return 64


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
    if os.environ.get("QWEN4_DISABLE_FUSED_HC", "0") == "1":
        return False
    max_r = _hc_max_rows()
    if _deterministic_inference():
        if os.environ.get("QWEN4_HC_SMALLM", "1") != "1":
            return False
        if not (
            hyper_input_normed.is_cuda
            and hyper_input_normed.dtype == torch.bfloat16
            and hyper_input_normed.dim() == 2
            and 1 <= hyper_input_normed.shape[0] <= max_r
            and hyper_input_normed.shape[1] % 2048 == 0
        ):
            return False
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and 1 <= hyper_input_normed.shape[0] <= max(_FUSED_MIX_MAX_ROWS, max_r)
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


_HC_LIB = None
_HC_T2 = {}
_HC_SA = {}
_HC_OUT = {}
_HC_FP8_CACHE = {}


def _hc_so_path() -> str:
    so = (
        os.environ.get("QWEN4_HC_SO", "").strip()
        or os.environ.get("QWEN4_HC_V7_SO", "").strip()
        or os.environ.get("QWEN4_OPS_SO", "").strip()
    )
    if so:
        return so
    return "/opt/qwen4_sm80_ops_v11.so" if os.path.exists("/opt/qwen4_sm80_ops_v11.so") else "/opt/qwen4_sm80_ops_v10.so"


def _hc_lib():
    global _HC_LIB
    if _HC_LIB is None:
        import ctypes as _ct

        lib = _ct.CDLL(_hc_so_path())
        P, I, F = _ct.c_void_p, _ct.c_int, _ct.c_float
        sigs = {
            "hc_mix_bf16_v7_forward": [P] * 5 + [I] * 5 + [P],
            "hc_mix_forward": [P] * 5 + [I] * 5 + [P],
            "hc_mix_fp8_forward": [P] * 7 + [I] * 5 + [P],
            "hc_mix_bf16_with_gate_v10": [P] * 7 + [I] * 5 + [P],
            "hc_mix_fp8_with_gate_v10": [P] * 9 + [I] * 5 + [P],
            "hc_combine_rmsnorm_branch_forward": [P] * 7 + [I] * 3 + [F, I, I, P],
            "hc_combine_rmsnorm_from_sa_v8": [P] * 6 + [I] * 3 + [F, I, I, P],
        }
        for fn, argtypes in sigs.items():
            if hasattr(lib, fn):
                f = getattr(lib, fn)
                f.argtypes = argtypes
                f.restype = I
        _HC_LIB = (lib, _ct)
    return _HC_LIB


def _stream_of(dev):
    return torch.cuda.current_stream(dev).cuda_stream


def _get_t2(dev, rows: int, lowrank: int) -> torch.Tensor:
    key = (dev, lowrank)
    t2 = _HC_T2.get(key)
    need = max(64, rows)
    if t2 is None or t2.shape[0] < need:
        t2 = torch.empty((need, lowrank), dtype=torch.float32, device=dev)
        _HC_T2[key] = t2
    return t2


def _get_sa(dev, rows: int, hc: int) -> torch.Tensor:
    key = (dev, hc)
    sa = _HC_SA.get(key)
    need = max(64, rows)
    if sa is None or sa.shape[0] < need:
        sa = torch.empty((need, hc), dtype=torch.float32, device=dev)
        _HC_SA[key] = sa
    return sa


def _get_fp8_cached(w: torch.Tensor):
    key = (int(w.data_ptr()), tuple(w.shape), str(w.device))
    entry = _HC_FP8_CACHE.get(key)
    if entry is None:
        s = (w.float().abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
        q = (w.float() / s[:, None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        entry = (q, s)
        _HC_FP8_CACHE[key] = entry
    return entry


def _hc_smallm(hyper_input_normed, w_down, w_up, hc, hs):
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    lib, ct = _hc_lib()
    dev = hyper_input_normed.device
    t2 = _get_t2(dev, rows, lowrank)
    okey = (dev, hs, rows)
    out = _HC_OUT.get(okey)
    if out is None:
        out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)
        _HC_OUT[okey] = out

    mode = os.environ.get("QWEN4_HC_MODE", "bf16").lower()
    if mode == "fp8" and hasattr(lib, "hc_mix_fp8_forward"):
        wd_q, wd_s = _get_fp8_cached(w_down)
        wu_q, wu_s = _get_fp8_cached(w_up)
        rc = lib.hc_mix_fp8_forward(
            ct.c_void_p(hyper_input_normed.data_ptr()),
            ct.c_void_p(wd_q.data_ptr()),
            ct.c_void_p(wd_s.data_ptr()),
            ct.c_void_p(wu_q.data_ptr()),
            ct.c_void_p(wu_s.data_ptr()),
            ct.c_void_p(out.data_ptr()),
            ct.c_void_p(t2.data_ptr()),
            int(rows), int(hc), int(hs), int(lowrank), int(k),
            ct.c_void_p(_stream_of(dev)),
        )
        if rc != 0:
            raise RuntimeError("hc_mix_fp8_forward rc=%d" % rc)
        return out

    fn = getattr(lib, "hc_mix_bf16_v7_forward", None) or lib.hc_mix_forward
    rc = fn(
        ct.c_void_p(hyper_input_normed.data_ptr()),
        ct.c_void_p(w_down.data_ptr()),
        ct.c_void_p(w_up.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        ct.c_void_p(t2.data_ptr()),
        int(rows), int(hc), int(hs), int(lowrank), int(k),
        ct.c_void_p(_stream_of(dev)),
    )
    if rc != 0:
        raise RuntimeError("hc_mix_bf16_v7_forward rc=%d" % rc)
    return out


def fused_hc_mix_with_gate(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inj: torch.Tensor,
    hc: int,
    hs: int,
):
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    lib, ct = _hc_lib()
    dev = hyper_input_normed.device
    t2 = _get_t2(dev, rows, lowrank)
    sa = _get_sa(dev, rows, hc)
    okey = (dev, hs, rows)
    out = _HC_OUT.get(okey)
    if out is None:
        out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)
        _HC_OUT[okey] = out

    mode = os.environ.get("QWEN4_HC_MODE", "bf16").lower()
    if mode == "fp8" and hasattr(lib, "hc_mix_fp8_with_gate_v10"):
        wd_q, wd_s = _get_fp8_cached(w_down)
        wu_q, wu_s = _get_fp8_cached(w_up)
        rc = lib.hc_mix_fp8_with_gate_v10(
            ct.c_void_p(hyper_input_normed.data_ptr()),
            ct.c_void_p(wd_q.data_ptr()),
            ct.c_void_p(wd_s.data_ptr()),
            ct.c_void_p(w_inj.data_ptr()),
            ct.c_void_p(wu_q.data_ptr()),
            ct.c_void_p(wu_s.data_ptr()),
            ct.c_void_p(out.data_ptr()),
            ct.c_void_p(t2.data_ptr()),
            ct.c_void_p(sa.data_ptr()),
            int(rows), int(hc), int(hs), int(lowrank), int(k),
            ct.c_void_p(_stream_of(dev)),
        )
        if rc != 0:
            raise RuntimeError("hc_mix_fp8_with_gate_v10 rc=%d" % rc)
        return out, sa[:rows]

    rc = lib.hc_mix_bf16_with_gate_v10(
        ct.c_void_p(hyper_input_normed.data_ptr()),
        ct.c_void_p(w_down.data_ptr()),
        ct.c_void_p(w_inj.data_ptr()),
        ct.c_void_p(w_up.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        ct.c_void_p(t2.data_ptr()),
        ct.c_void_p(sa.data_ptr()),
        int(rows), int(hc), int(hs), int(lowrank), int(k),
        ct.c_void_p(_stream_of(dev)),
    )
    if rc != 0:
        raise RuntimeError("hc_mix_bf16_with_gate_v10 rc=%d" % rc)
    return out, sa[:rows]


def fused_hc_combine_rmsnorm(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    normed: torch.Tensor,
    inject_w: torch.Tensor,
    norm_w: torch.Tensor | None,
    hc: int,
    hs: int,
    eps: float,
    nw_stride: int,
    is_gemma: int = 1,
):
    rows = block_output.shape[0]
    dev = block_output.device
    lib, ct = _hc_lib()
    out_res = torch.empty_like(residual)
    out_normed = torch.empty_like(residual) if norm_w is not None else None
    rc = lib.hc_combine_rmsnorm_branch_forward(
        ct.c_void_p(block_output.data_ptr()),
        ct.c_void_p(residual.data_ptr()),
        ct.c_void_p(normed.data_ptr()),
        ct.c_void_p(inject_w.data_ptr()),
        ct.c_void_p(None if norm_w is None else norm_w.data_ptr()),
        ct.c_void_p(out_res.data_ptr()),
        ct.c_void_p(None if out_normed is None else out_normed.data_ptr()),
        int(rows), int(hc), int(hs), ct.c_float(float(eps)), int(nw_stride), int(is_gemma),
        ct.c_void_p(_stream_of(dev)),
    )
    if rc != 0:
        raise RuntimeError("hc_combine_rmsnorm_branch_forward rc=%d" % rc)
    return out_res, out_normed


def fused_hc_combine_rmsnorm_from_sa(
    block_output: torch.Tensor,
    residual: torch.Tensor,
    sa: torch.Tensor,
    norm_w: torch.Tensor | None,
    hc: int,
    hs: int,
    eps: float,
    nw_stride: int,
    is_gemma: int = 1,
):
    rows = block_output.shape[0]
    dev = block_output.device
    lib, ct = _hc_lib()
    out_res = torch.empty_like(residual)
    out_normed = torch.empty_like(residual) if norm_w is not None else None
    rc = lib.hc_combine_rmsnorm_from_sa_v8(
        ct.c_void_p(block_output.data_ptr()),
        ct.c_void_p(residual.data_ptr()),
        ct.c_void_p(sa.data_ptr()),
        ct.c_void_p(None if norm_w is None else norm_w.data_ptr()),
        ct.c_void_p(out_res.data_ptr()),
        ct.c_void_p(None if out_normed is None else out_normed.data_ptr()),
        int(rows), int(hc), int(hs), ct.c_float(float(eps)), int(nw_stride), int(is_gemma),
        ct.c_void_p(_stream_of(dev)),
    )
    if rc != 0:
        raise RuntimeError("hc_combine_rmsnorm_from_sa_v8 rc=%d" % rc)
    return out_res, out_normed


_HC_INT8_LIB = None
_HC_INT8_T2 = {}
_HC_INT8_OUT = {}


def _hc_int8_lib():
    global _HC_INT8_LIB
    if _HC_INT8_LIB is None:
        import ctypes as _ct

        lib = _ct.CDLL(os.environ.get("QWEN4_HC_INT8_SO", _hc_so_path()))
        lib.hc_mix_int8_forward.argtypes = [_ct.c_void_p] * 7 + [_ct.c_int] * 5 + [_ct.c_void_p]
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
    rows, k = hyper_input_normed.shape
    lowrank = w_down_q.shape[0]
    lib, ct = _hc_int8_lib()
    dev = hyper_input_normed.device
    t2 = _HC_INT8_T2.get((dev, lowrank))
    if t2 is None or t2.shape[0] < max(16, rows):
        t2 = torch.empty((max(16, rows), lowrank), dtype=torch.float32, device=dev)
        _HC_INT8_T2[(dev, lowrank)] = t2
    out = _HC_INT8_OUT.get((dev, hs, rows))
    if out is None:
        out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=dev)
        _HC_INT8_OUT[(dev, hs, rows)] = out
    rc = lib.hc_mix_int8_forward(
        ct.c_void_p(hyper_input_normed.data_ptr()),
        ct.c_void_p(w_down_q.data_ptr()),
        ct.c_void_p(w_down_s.data_ptr()),
        ct.c_void_p(w_up_q.data_ptr()),
        ct.c_void_p(w_up_s.data_ptr()),
        ct.c_void_p(out.data_ptr()),
        ct.c_void_p(t2.data_ptr()),
        int(rows), int(hc), int(hs), int(lowrank), int(k),
        ct.c_void_p(_stream_of(dev)),
    )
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
        and 1 <= rows <= _hc_max_rows()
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
