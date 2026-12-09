#!/usr/bin/env python3
"""V10.5 FP4 extractor probe, importable without torch or SGLang.

The mandatory GPU test is a SYNTHETIC BYTE-LAYOUT CONTRACT, not proof that an
installed official writer emits this layout or that stock FlashInfer QSA runs
on SM80. It checks BOTH scale modes using 10 rows, shuffled/repeated request
IDs, invalid logical indices, duplicate valid indices, >256 top-k compaction,
all-invalid rows/batches, exact compact_slots, BF16 bits, and output canaries.

Layout under test (from the reviewed C ABI): packed bytes [slot,H,D/2], scales
[slot,H,D/16], low nibble is even feature, 8 bytes share one scale. Mode 0 legal
E8M0 bytes are 0..254 (0 means 2**-127, NOT zero); 255 means NaN in the format
but current CUDA reads it as Inf. Mode 1 legal nonnegative finite E4M3FN scale
bytes are 0..126; sign-bit/NaN bytes are rejected by the fixture validator.
Current CUDA ignores the sign and decodes 0x7f as 480, so it is NOT a general
E4M3FN decoder. The independent CPU format decoder retains sign/NaN semantics.

No API guessing: --official-writer-hook module:function may return documented
native-writer fixtures and an independent expected BF16 result; absent that,
OFFICIAL_WRITER_PARITY=NOT_TESTED. Symbol discovery searches submodules and
never interprets a missing top-level alias as absent functionality.

GPU allocation for defaults is <16 MiB plus PyTorch/CUDA context/allocator.
Run on an idle standalone GPU. CPU unittest needs no torch; --list likewise.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import pkgutil
import struct
import sys

ABI_SIGNATURE = "PPPPPIPPPPPPPIIIIIFFP"
E2M1_VALUES = (0.0, .5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0, -.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
SYMBOLS = ("qsa_sparse_paged_attention", "nvfp4_quantize_append_paged_kv_cache_with_slot_mapping")


def f32(value):
    try:
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


def bf16_bits(value):
    bits = struct.unpack("<I", struct.pack("<f", f32(value)))[0]
    if (bits & 0x7f800000) == 0x7f800000 and bits & 0x7fffff:
        return (bits >> 16) | 0x40
    return ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) & 0xffff


def decode_e4m3fn(code):
    """Format reference including signed zero, subnormal, finite exp=15 and NaN."""
    if not isinstance(code, int) or not 0 <= code <= 255:
        raise ValueError("E4M3FN code must be one byte")
    sign = -1.0 if code & 0x80 else 1.0
    exponent, mantissa = (code >> 3) & 15, code & 7
    if exponent == 15 and mantissa == 7:
        return math.nan
    if exponent == 0:
        return math.copysign(math.ldexp(mantissa, -9), sign)
    return sign * math.ldexp(1.0 + mantissa / 8.0, exponent - 7)


def decode_e8m0(code):
    if not isinstance(code, int) or not 0 <= code <= 255:
        raise ValueError("E8M0 code must be one byte")
    return math.nan if code == 255 else math.ldexp(1.0, code - 127)


def _decode_fp4_scale(code, scale_mode, gscale):
    """Independent legal-input scale contract, with binary32 multiply rounding."""
    if scale_mode not in (0, 1):
        raise ValueError("scale_mode must be 0 (E8M0) or 1 (nonnegative E4M3FN)")
    global_scale = f32(gscale)
    if not math.isfinite(global_scale) or global_scale <= 0:
        raise ValueError("global scale must be finite and positive in binary32")
    value = decode_e8m0(code) if scale_mode == 0 else decode_e4m3fn(code)
    if math.isnan(value) or (scale_mode == 1 and code & 0x80):
        raise ValueError("scale byte is outside the finite nonnegative CUDA input contract")
    return f32(value * global_scale)


def raw_cuda_scale_diagnostic(code, mode, gscale=1.0):
    """Explain known malformed-input differences; NOT the parity reference."""
    if not isinstance(code, int) or not 0 <= code <= 255 or mode not in (0, 1):
        raise ValueError("invalid diagnostic input")
    if mode == 0:
        raw = math.inf if code == 255 else math.ldexp(1.0, code - 127)
    else:
        e, m = (code >> 3) & 15, code & 7
        raw = math.ldexp(m, -9) if e == 0 else math.ldexp(1 + m / 8.0, e - 7)
    return f32(raw * f32(gscale))


def compact_reference(req_to_token, req_indices, topk_indices, seq_lens, rtt_stride=None):
    """Stable CPU gather by logical row order, with duplicate valid positions kept."""
    batch = len(req_indices)
    if batch == 0 or len(topk_indices) != batch or len(seq_lens) != batch or not req_to_token:
        raise ValueError("metadata batch mismatch/empty batch")
    stride = len(req_to_token[0]) if rtt_stride is None else rtt_stride
    if stride <= 0 or any(len(row) != stride for row in req_to_token):
        raise ValueError("req_to_token must be rectangular with positive stride")
    topk = len(topk_indices[0])
    if topk <= 0 or any(len(row) != topk for row in topk_indices):
        raise ValueError("topk_indices must be a nonempty rectangular matrix")
    slots, cu = [], [0]
    for req, positions, length in zip(req_indices, topk_indices, seq_lens):
        if not isinstance(req, int) or not 0 <= req < len(req_to_token):
            raise ValueError("request index outside table")
        if not isinstance(length, int) or not 0 <= length <= stride:
            raise ValueError("sequence length outside req_to_token stride")
        for position in positions:
            if not isinstance(position, int):
                raise ValueError("logical positions must be integers")
            if 0 <= position < length:
                slots.append(req_to_token[req][position])
        cu.append(len(slots))
    return slots, cu


def validate_fixture(fixture):
    required = ("batch", "topk", "h_kv", "head_dim", "pool_slots", "rtt_stride", "k_u8", "v_u8",
                "k_sc", "v_sc", "req_to_token", "req_indices", "topk_indices", "seq_lens", "cu", "mode", "kg", "vg")
    if any(key not in fixture for key in required):
        raise ValueError("fixture missing required fields")
    f = fixture
    if any(not isinstance(f[key], int) or f[key] <= 0 for key in ("batch", "topk", "h_kv", "head_dim", "pool_slots", "rtt_stride")):
        raise ValueError("positive integer dimensions required")
    if f["head_dim"] % 16:
        raise ValueError("head_dim must be divisible by scale block size 16")
    if len(f["req_indices"]) != f["batch"] or any(len(row) != f["topk"] for row in f["topk_indices"]):
        raise ValueError("declared batch/topk differs from metadata")
    slots, cu = compact_reference(f["req_to_token"], f["req_indices"], f["topk_indices"], f["seq_lens"], f["rtt_stride"])
    if f["cu"] != cu:
        raise ValueError("cu_seqlens must equal the exact cumulative valid counts")
    if any(not isinstance(slot, int) or not 0 <= slot < f["pool_slots"] for row in f["req_to_token"] for slot in row):
        raise ValueError("physical slot outside allocated pool")
    nbytes = f["pool_slots"] * f["h_kv"] * f["head_dim"] // 2
    nscales = f["pool_slots"] * f["h_kv"] * f["head_dim"] // 16
    for name, size in (("k_u8", nbytes), ("v_u8", nbytes), ("k_sc", nscales), ("v_sc", nscales)):
        if len(f[name]) != size or any(not isinstance(v, int) or not 0 <= v <= 255 for v in f[name]):
            raise ValueError("byte storage shape/domain mismatch: " + name)
    # Validate every scale, including bytes not selected by this request.
    for name, global_scale in (("k_sc", f["kg"]), ("v_sc", f["vg"])):
        for code in set(f[name]):
            _decode_fp4_scale(code, f["mode"], global_scale)
    return slots, cu


def make_fixture(mode, *, topk=300, all_invalid=False):
    """Ten-row deterministic native-byte fixture; no official writer is invoked."""
    if mode not in (0, 1) or topk <= 0:
        raise ValueError("invalid fixture mode/topk")
    batch, heads, dim, pool, stride = 10, 2, 256, 97, 32
    requests = [7, 2, 9, 0, 5, 2, 8, 3, 6, 4]  # shuffled, including a repeated request
    lengths = [0, 12, 7, 18, 5, 16, 10, 31, 1, 20]
    table = [[(req * 37 + pos * 11 + 3) % pool for pos in range(stride)] for req in range(batch)]
    indices = []
    for row, length in enumerate(lengths):
        pattern = [-1, 0, length - 1, length, 2, 2, 99, -3, 1, 3, 4, 5]
        positions = [pattern[(j + row) % len(pattern)] for j in range(topk)]
        if all_invalid or row == 3:
            positions = [-1 if j % 2 else length + 17 for j in range(topk)]
        indices.append(positions)
    slots, cu = compact_reference(table, requests, indices, lengths, stride)
    count_bytes = pool * heads * dim // 2
    count_scales = pool * heads * dim // 16
    # Cycle the entire legal nonnegative finite code domain, including extrema.
    domain = list(range(255)) if mode == 0 else list(range(127))
    fixture = {"batch": batch, "topk": topk, "h_kv": heads, "head_dim": dim,
               "pool_slots": pool, "rtt_stride": stride,
               "k_u8": [(i * 13 + i // 128 * 17) % 256 for i in range(count_bytes)],
               "v_u8": [(i * 29 + 137) % 256 for i in range(count_bytes)],
               "k_sc": [domain[(i * 7) % len(domain)] for i in range(count_scales)],
               "v_sc": [domain[(i * 11 + 5) % len(domain)] for i in range(count_scales)],
               "req_to_token": table, "req_indices": requests, "topk_indices": indices,
               "seq_lens": lengths, "cu": cu, "mode": mode, "kg": 1.3, "vg": .7,
               "provenance": "synthetic native byte layout; no official append kernel",
               "all_invalid": all_invalid}
    validate_fixture(fixture)
    return fixture


def reference_bits(fixture):
    """Independent CPU layout indexing + format arithmetic + BF16 RN-even."""
    slots, cu = validate_fixture(fixture)
    h, d = fixture["h_kv"], fixture["head_dim"]
    outputs = []
    for data_name, scale_name, global_scale in (("k_u8", "k_sc", fixture["kg"]), ("v_u8", "v_sc", fixture["vg"])):
        data, scales = fixture[data_name], fixture[scale_name]
        result = []
        for slot in slots:
            for head in range(h):
                for feature in range(d):
                    byte_offset = (slot * h + head) * (d // 2) + feature // 2
                    code = (data[byte_offset] >> (4 * (feature % 2))) & 15
                    scale_offset = (slot * h + head) * (d // 16) + feature // 16
                    scale = _decode_fp4_scale(scales[scale_offset], fixture["mode"], global_scale)
                    result.append(bf16_bits(f32(E2M1_VALUES[code] * scale)))
        outputs.append(result)
    return slots, cu, outputs[0], outputs[1]


def discover_flashinfer():
    report = {"status": "SYMBOL_DISCOVERY_ONLY", "sm80_execution": "NOT_TESTED", "symbols": {name: [] for name in SYMBOLS}, "import_errors": {}}
    try:
        root = importlib.import_module("flashinfer")
    except Exception as exc:
        report.update(status="NOT_AVAILABLE_OR_IMPORT_FAILED", error=f"{type(exc).__name__}: {exc}")
        return report
    report["version"] = getattr(root, "__version__", "unknown")
    names = {"flashinfer", "flashinfer.sparse", "flashinfer.quantization", "flashinfer.fp4_quantization", "flashinfer.page"}
    if hasattr(root, "__path__"):
        for info in pkgutil.iter_modules(root.__path__, "flashinfer."):
            if any(word in info.name.lower() for word in ("qsa", "sparse", "quant", "fp4")):
                names.add(info.name)
    for name in sorted(names):
        try:
            module = importlib.import_module(name)
        except Exception as exc:
            report["import_errors"][name] = f"{type(exc).__name__}: {exc}"
            continue
        for symbol in SYMBOLS:
            fn = getattr(module, symbol, None)
            if callable(fn):
                try:
                    signature = str(inspect.signature(fn))
                except (TypeError, ValueError):
                    signature = "unavailable"
                report["symbols"][symbol].append({"module": name, "signature": signature})
    report["interpretation"] = "A found symbol/version is not a successful SM80 call; no stock attention or official writer was executed by discovery."
    return report


def inspect_sglang_patch():
    try:
        module = importlib.import_module("sglang.srt.layers.attention.qwen_sparse_attn_backend")
        source = Path(module.__file__).read_text(encoding="utf-8")
        return {"status": "SOURCE_MARKERS_ONLY", "file": str(module.__file__),
                "fp4_dtype_marker": "float4_e2m1fn_x2" in source,
                "scale_mode_marker": "QWEN4_FP4_SCALE_MODE" in source,
                "interpretation": "Markers do not prove control-flow reachability or prefill correctness."}
    except Exception as exc:
        return {"status": "NOT_TESTED", "reason": f"{type(exc).__name__}: {exc}"}


def bind_extractor(path):
    lib = ctypes.CDLL(str(path))
    fn = lib.qsa_extract_fp4_to_bf16
    types = {"P": ctypes.c_void_p, "I": ctypes.c_int, "F": ctypes.c_float}
    fn.argtypes = [types[c] for c in ABI_SIGNATURE]
    fn.restype = ctypes.c_int
    return lib, fn


def _bf16_tensor_bits(tensor):
    return [int(v) & 0xffff for v in tensor.detach().cpu().view(-1).view(__import__("torch").int16).tolist()]


def run_gpu_fixture(torch, fn, fixture, *, repeat=3, graph=True):
    slots, cu, expected_k, expected_v = reference_bits(fixture)
    f = fixture
    device = "cuda"
    tensors = {}
    for name in ("k_u8", "v_u8", "k_sc", "v_sc"):
        tensors[name] = torch.tensor(f[name], dtype=torch.uint8, device=device)
    for name in ("req_to_token", "req_indices", "topk_indices", "seq_lens"):
        tensors[name] = torch.tensor(f[name], dtype=torch.int32, device=device)
    tensors["cu"] = torch.tensor(cu, dtype=torch.int32, device=device)
    valid, guard = len(slots), 32
    capacity = max(valid, 1)
    slot_store = torch.full((capacity + 2 * guard,), -1234567, device=device, dtype=torch.int32)
    slot_view = slot_store[guard:guard + capacity]
    elements = capacity * f["h_kv"] * f["head_dim"]
    k_store = torch.full((elements + 2 * guard,), 7.0, device=device, dtype=torch.bfloat16)
    v_store = torch.full_like(k_store, 7.0)
    k_view, v_view = k_store[guard:guard + elements], v_store[guard:guard + elements]
    def launch():
        rc = fn(tensors["k_u8"].data_ptr(), tensors["k_sc"].data_ptr(), tensors["v_u8"].data_ptr(), tensors["v_sc"].data_ptr(),
                tensors["req_to_token"].data_ptr(), f["rtt_stride"], tensors["req_indices"].data_ptr(), tensors["topk_indices"].data_ptr(),
                tensors["seq_lens"].data_ptr(), tensors["cu"].data_ptr(), slot_view.data_ptr(), k_view.data_ptr(), v_view.data_ptr(),
                f["batch"], f["topk"], f["h_kv"], f["head_dim"], f["mode"], f["kg"], f["vg"], torch.cuda.current_stream().cuda_stream)
        if rc != 0:
            raise RuntimeError(f"extractor returned rc={rc}")
    def reset():
        slot_store.fill_(-1234567)
        k_store.fill_(7.0)
        v_store.fill_(7.0)
    def check():
        torch.cuda.synchronize()
        got_slots = slot_view[:valid].cpu().tolist()
        if got_slots != slots:
            raise AssertionError("compact_slots differs: stable order/request mapping/invalid filtering")
        for name, tensor, expected in (("K", k_view, expected_k), ("V", v_view, expected_v)):
            got = _bf16_tensor_bits(tensor[:len(expected)])
            if got != expected:
                first = next(i for i, (a, b) in enumerate(zip(got, expected)) if a != b)
                raise AssertionError(f"{name} BF16 bit mismatch at {first}: got=0x{got[first]:04x} expected=0x{expected[first]:04x}")
        for store, sentinel in ((slot_store, -1234567), (k_store, 7.0), (v_store, 7.0)):
            if not bool((store[:guard] == sentinel).all()) or not bool((store[-guard:] == sentinel).all()):
                raise AssertionError("output canary overwritten")
            if valid == 0 and not bool((store == sentinel).all()):
                raise AssertionError("all-invalid batch wrote an output")
    launch()
    check()
    for _ in range(repeat):
        reset()
        launch()
        check()
    if graph:
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            launch()
        for _ in range(repeat):
            reset()
            captured.replay()
            check()
    return {"status": "PASS_SYNTHETIC_LAYOUT", "mode": f["mode"], "rows": f["batch"], "topk": f["topk"],
            "valid_slots": valid, "all_invalid": valid == 0, "compact_slots": "EXACT", "bf16_bits": "EXACT",
            "canaries": "PASS", "repeat": repeat, "graph": "PASS" if graph else "NOT_TESTED",
            "kg": f["kg"], "vg": f["vg"], "provenance": f.get("provenance", "user hook")}


def official_writer_hook(torch, lib, fn, hook_name, repeat, graph):
    """Explicit hook contract; callers adapt their INSTALLED writer, we guess no API.

    hook(torch=..., library=...) -> {
      'writer_name': str, 'writer_version': str, 'writer_called': True,
      'cases': [{'fixture': <make_fixture-compatible CPU lists>,
                 'official_expected_k_bits': [int...],
                 'official_expected_v_bits': [int...]}] }
    The expected bits must come from an independent official writer/dequant path,
    not reference_bits(). The probe verifies both those bits and the kernel.
    """
    module_name, separator, function_name = hook_name.partition(":")
    if not separator or not module_name or not function_name:
        raise ValueError("official writer hook must be module:function")
    hook = getattr(importlib.import_module(module_name), function_name)
    if not callable(hook):
        raise ValueError("official writer hook is not callable")
    evidence = hook(torch=torch, library=lib)
    if (not isinstance(evidence, dict) or evidence.get("writer_called") is not True
            or not evidence.get("writer_name") or not evidence.get("writer_version") or not evidence.get("cases")):
        raise ValueError("official writer hook omitted required provenance/cases")
    results = []
    for case in evidence["cases"]:
        fixture = case["fixture"]
        _, _, expected_k, expected_v = reference_bits(fixture)
        if (expected_k != case.get("official_expected_k_bits") or expected_v != case.get("official_expected_v_bits")):
            raise AssertionError("official writer/dequant result disagrees with assumed native byte layout")
        results.append(run_gpu_fixture(torch, fn, fixture, repeat=repeat, graph=graph))
    return {"status": "PASS_USER_SUPPLIED_WRITER_HOOK", "writer_name": evidence["writer_name"],
            "writer_version": evidence["writer_version"], "cases": results,
            "stock_sm80_qsa_attention": "NOT_TESTED"}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--so", default=os.environ.get("QWEN4_OPS_SO", "/opt/qwen4_sm80_ops_v10.so"))
    parser.add_argument("--topk", type=int, default=300)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--no-graph", action="store_true")
    parser.add_argument("--official-writer-hook", help="module:function implementing the documented explicit hook contract")
    parser.add_argument("--symbols-only", action="store_true", help="discover symbols only; NEVER reports GPU/writer PASS")
    parser.add_argument("--inspect-sglang", action="store_true", help="optional source marker inspection; SGLang is not required")
    parser.add_argument("--list", action="store_true", help="show input domains and memory estimate, no torch import")
    parser.add_argument("--json-out", type=Path)
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.topk < 12 or args.repeat < 2:
        parser.error("topk must be >=12 and repeat >=2")
    if args.list:
        print(json.dumps({"synthetic_rows": 10, "scale_modes": [0, 1], "scale_domain": {"E8M0": "0..254; 0=2^-127; 255 NaN unsupported by CUDA", "E4M3FN": "0..126 nonnegative finite; signed/NaN scales unsupported"},
                          "memory": "<16 MiB tensors for topk=300, excluding CUDA context/reserve", "official_writer": "NOT_TESTED unless explicit hook", "stock_sm80_attention": "NOT_TESTED"}, indent=2))
        return 0
    report = {"flashinfer": discover_flashinfer(), "synthetic_gpu": "NOT_RUN", "official_writer": "NOT_TESTED", "stock_sm80_attention": "NOT_TESTED"}
    if args.inspect_sglang:
        report["sglang"] = inspect_sglang_patch()
    code = 0
    if not args.symbols_only:
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable: no GPU parity tests executed")
            lib, fn = bind_extractor(args.so)
            report["gpu"] = {"name": torch.cuda.get_device_name(), "capability": torch.cuda.get_device_capability(), "torch": torch.__version__}
            report["synthetic_gpu"] = [run_gpu_fixture(torch, fn, make_fixture(mode, topk=args.topk, all_invalid=invalid),
                                                        repeat=args.repeat, graph=not args.no_graph)
                                         for mode in (0, 1) for invalid in (False, True)]
            if args.official_writer_hook:
                report["official_writer"] = official_writer_hook(torch, lib, fn, args.official_writer_hook, args.repeat, not args.no_graph)
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["status"] = "FAIL_OR_NOT_RUN"
            code = 1
    report.setdefault("status", "DISCOVERY_ONLY" if args.symbols_only else "PASS_SYNTHETIC_LAYOUT_ONLY")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
