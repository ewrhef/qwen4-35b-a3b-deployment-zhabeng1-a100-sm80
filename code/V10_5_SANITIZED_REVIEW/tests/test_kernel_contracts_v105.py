"""CPU-only V10.5 contract regressions. No torch, CUDA, SGLang or network needed.

Run: python -B -m unittest discover -s tests -p test_kernel_contracts_v105.py -v
These tests validate reference arithmetic, byte layouts, ABI declarations,
fixture rejection, import/CLI behavior and discovery scope. They do NOT execute
or certify the CUDA kernels. GPU commands are in the two scripts' --help.
"""
from __future__ import annotations

import builtins
import contextlib
import copy
import ctypes
import importlib.util
import io
import math
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "code_to_review_and_optimize" / "scripts"
CUDA = ROOT / "code_to_review_and_optimize" / "cuda" / "qwen4_sm80_ops_v10.cu"


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


kernels = load_script("v105_kernel_contracts_subject", "test_v10_kernels.py")
fp4 = load_script("v105_fp4_contracts_subject", "probe_fp4_kv_sm80.py")


class ImportAndCliTests(unittest.TestCase):
    def test_import_and_list_need_no_torch(self):
        original = builtins.__import__
        def no_torch(name, *args, **kwargs):
            if name == "torch" or name.startswith("torch."):
                raise AssertionError("CPU import/list unexpectedly imported torch")
            return original(name, *args, **kwargs)
        with patch("builtins.__import__", side_effect=no_torch), contextlib.redirect_stdout(io.StringIO()):
            a = load_script("v105_lazy_kernel", "test_v10_kernels.py")
            b = load_script("v105_lazy_fp4", "probe_fp4_kv_sm80.py")
            self.assertEqual(a.main(["--list"]), 0)
            self.assertEqual(b.main(["--list"]), 0)

    def test_cuda_unavailable_fails_without_pass(self):
        fake = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False))
        stdout, stderr = io.StringIO(), io.StringIO()
        with patch.dict(sys.modules, {"torch": fake}), contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            rc = kernels.main(["--suites", "guards"])
        self.assertEqual(rc, 1)
        self.assertIn("CUDA is unavailable", stderr.getvalue())
        self.assertNotIn("PASS_SELECTED", stdout.getvalue())

    def test_argparse_contract(self):
        opts = kernels.build_parser().parse_args(["/tmp/a.so", "--suites", "moe", "--moe-experts", "256", "--require-wrapper"])
        self.assertEqual(opts.moe_experts, 256)
        self.assertTrue(opts.require_wrapper)
        self.assertEqual(opts.so_positional, "/tmp/a.so")
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            kernels.main(["--suites", "missing", "--list"])
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            fp4.main(["--topk", "0", "--list"])


class ScalarArithmeticTests(unittest.TestCase):
    def test_bf16_round_even_signed_zero_and_limits(self):
        self.assertEqual(kernels.bf16_bits(1.0), 0x3f80)
        self.assertEqual(kernels.bf16_bits(1 + 2**-8), 0x3f80)
        self.assertEqual(kernels.bf16_bits(1 + 3 * 2**-8), 0x3f82)
        self.assertEqual(kernels.bf16_bits(-0.0), 0x8000)
        self.assertEqual(kernels.bf16_bits(2**-133), 1)
        self.assertEqual(kernels.bf16_bits(math.inf), 0x7f80)
        self.assertEqual(kernels.bf16_bits(-math.inf), 0xff80)
        self.assertEqual(fp4.bf16_bits(1.0), kernels.bf16_bits(1.0))
        self.assertTrue(math.isnan(kernels.bf16_value(math.nan)))

    def test_group64_rn_even_and_independent_groups(self):
        values = [127, -127, .5, 1.5, 2.5] + [0] * 59
        quant, scale = kernels.group64_quantize(values + [254] + [0] * 63)
        self.assertEqual(quant[:5], [127, -127, 0, 2, 2])
        self.assertEqual(scale, [1.0, 2.0])
        self.assertEqual(quant[64], 127)
        qz, sz = kernels.group64_quantize([0] * 64)
        self.assertEqual(qz, [0] * 64)
        self.assertEqual(sz, [kernels.f32(1e-8)])

    def test_quantizer_rejects_invalid_fixture(self):
        for vals in ([], [1] * 63, [math.nan] * 64, [math.inf] * 64):
            with self.assertRaises(ValueError):
                kernels.group64_quantize(vals)

    def test_dense_reference_checks_scale_magnitude_not_only_direction(self):
        x = [127, -127, .5, 1.5, 2.5] + [0] * 59
        weights = [[1] * 64, [2] * 64]
        out = kernels.dense_reference_cpu(x, weights, [1.0, .5], bias=[.25, -.25])
        self.assertEqual(out, [4.25, 3.75])
        wrong_scale = kernels.dense_reference_cpu(x, weights, [2.0, 1.0], bias=[.25, -.25])
        self.assertNotEqual(out, wrong_scale)
        self.assertGreater(abs(wrong_scale[0] - out[0]), 1)
        with self.assertRaises(ValueError):
            kernels.dense_reference_cpu(x, weights, [1])
        with self.assertRaises(ValueError):
            kernels.dense_reference_cpu(x, [[1] * 63], [1])

    def test_moe_reference_bf16_intermediate_and_down_requant(self):
        width = 64
        identity_rows = [[1 if i == j else 0 for j in range(width)] for i in range(width)]
        w13 = [identity_rows + identity_rows]
        s13 = [[.25] * width + [.5] * width]
        w2 = [identity_rows]
        s2 = [[.125] * width]
        hidden, out = kernels.moe_reference_cpu([127] + [0] * 63, w13, s13, w2, s2, [0], [1.0])
        self.assertEqual(hidden[0][0], 2016.0)  # SiLU(31.75)*63.5 rounds to BF16
        self.assertEqual(out[0], 252.0)
        self.assertEqual(out[1:], [0.0] * 63)
        with self.assertRaises(ValueError):
            kernels.moe_reference_cpu([127] + [0] * 63, w13, s13, w2, s2, [1], [1])

    def test_python_guards_prevent_unsafe_C_launches(self):
        kernels.validate_dense_contract(8, 37, 8192)
        for dims in ((9, 37, 2048), (0, 1, 64), (1, 0, 64), (1, 1, 65)):
            with self.assertRaises(ValueError):
                kernels.validate_dense_contract(*dims)
        kernels.validate_moe_contract(1, 8, [list(range(8))])
        for args in ((1, 7, [list(range(8))]), (1, 8, [[0] * 7]), (1, 8, [[8] * 8])):
            with self.assertRaises(ValueError):
                kernels.validate_moe_contract(*args)


class Fp4FormatTests(unittest.TestCase):
    def test_e8m0_zero_is_minimum_power_not_zero(self):
        self.assertEqual(fp4.decode_e8m0(0), math.ldexp(1.0, -127))
        self.assertEqual(fp4.decode_e8m0(127), 1.0)
        self.assertEqual(fp4.decode_e8m0(254), math.ldexp(1.0, 127))
        self.assertTrue(math.isnan(fp4.decode_e8m0(255)))
        self.assertEqual(fp4._decode_fp4_scale(0, 0, 1.0), kernels.f32(2**-127))
        self.assertTrue(math.isinf(fp4.raw_cuda_scale_diagnostic(255, 0)))
        with self.assertRaises(ValueError):
            fp4._decode_fp4_scale(255, 0, 1.0)

    def test_e4m3fn_sign_nan_and_positive_extrema(self):
        for code, value in ((0, 0), (1, 2**-9), (7, 7 * 2**-9), (8, 2**-6), (56, 1), (120, 256), (126, 448), (129, -2**-9), (254, -448)):
            self.assertEqual(fp4.decode_e4m3fn(code), value)
        self.assertEqual(math.copysign(1, fp4.decode_e4m3fn(128)), -1)
        self.assertTrue(math.isnan(fp4.decode_e4m3fn(127)))
        self.assertTrue(math.isnan(fp4.decode_e4m3fn(255)))
        self.assertEqual(fp4.raw_cuda_scale_diagnostic(127, 1), 480)
        self.assertEqual(fp4.raw_cuda_scale_diagnostic(185, 1), fp4.decode_e4m3fn(57))
        for code in (127, 128, 129, 254, 255):
            with self.assertRaises(ValueError):
                fp4._decode_fp4_scale(code, 1, 1)

    def test_scale_modes_nonpower_global_and_invalids(self):
        self.assertEqual(fp4._decode_fp4_scale(127, 0, 1.3), kernels.f32(1.3))
        self.assertEqual(fp4._decode_fp4_scale(56, 1, .7), kernels.f32(.7))
        for mode, global_scale in ((2, 1), (1, -1), (0, 0), (0, math.nan), (1, math.inf), (0, 1e100)):
            with self.assertRaises(ValueError):
                fp4._decode_fp4_scale(56, mode, global_scale)
        for code in (-1, 256, 1.5):
            with self.assertRaises(ValueError):
                fp4.decode_e4m3fn(code)

    def test_compaction_order_duplicates_request_permutation(self):
        slots, cu = fp4.compact_reference([[10, 11, 12], [20, 21, 22]], [1, 0],
                                          [[-1, 1, 1, 2], [2, 0, -1, 1]], [2, 3])
        self.assertEqual(slots, [21, 21, 12, 10, 11])
        self.assertEqual(cu, [0, 2, 5])

    def test_ten_rows_all_scale_domains_and_cross_256(self):
        for mode, domain in ((0, set(range(255))), (1, set(range(127)))):
            fixture = fp4.make_fixture(mode, topk=300)
            slots, cu = fp4.validate_fixture(fixture)
            self.assertEqual(fixture["batch"], 10)
            self.assertEqual(len(fixture["topk_indices"][0]), 300)
            self.assertEqual(set(fixture["k_sc"]), domain)
            self.assertNotEqual(fixture["req_indices"], list(range(10)))
            self.assertEqual(cu[0], cu[1])  # sequence length zero
            self.assertEqual(cu[3], cu[4])  # positive length but every index invalid
            self.assertGreater(len(slots), 256)
            self.assertEqual(len(slots), cu[-1])
            self.assertFalse(float(fixture["kg"]).is_integer())

    def test_all_invalid_has_no_output(self):
        for mode in (0, 1):
            fixture = fp4.make_fixture(mode, topk=12, all_invalid=True)
            slots, cu, k, v = fp4.reference_bits(fixture)
            self.assertEqual(slots, [])
            self.assertEqual(cu, [0] * 11)
            self.assertEqual(k, [])
            self.assertEqual(v, [])

    def test_layout_nibbles_block16_and_signed_zero(self):
        packed = [0x10, 0x32, 0x54, 0x76, 0x98, 0xba, 0xdc, 0xfe]
        f = {"batch": 1, "topk": 4, "h_kv": 1, "head_dim": 16, "pool_slots": 2, "rtt_stride": 2,
             "k_u8": packed + [0x77] * 8, "v_u8": packed + [0x77] * 8,
             "k_sc": [127, 128], "v_sc": [127, 128], "req_to_token": [[0, 1]], "req_indices": [0],
             "topk_indices": [[1, 0, 1, -1]], "seq_lens": [2], "cu": [0, 3], "mode": 0, "kg": 1, "vg": 1}
        slots, cu, k, v = fp4.reference_bits(f)
        self.assertEqual(slots, [1, 0, 1])
        self.assertEqual(k[:16], [kernels.bf16_bits(12)] * 16)
        self.assertEqual(k[16:32], [kernels.bf16_bits(x) for x in fp4.E2M1_VALUES])
        self.assertEqual(k[24], 0x8000)
        self.assertEqual(k, v)
        f.update(mode=1, k_sc=[56, 126], v_sc=[56, 126], kg=1.3, vg=.7)
        _, _, k, v = fp4.reference_bits(f)
        self.assertEqual(k[0], kernels.bf16_bits(kernels.f32(6 * kernels.f32(448 * kernels.f32(1.3)))))
        self.assertNotEqual(k[0], v[0])

    def test_fixture_guards_reject_bad_layout_metadata_and_domains(self):
        base = fp4.make_fixture(1, topk=12)
        mutations = [lambda f: f.update(head_dim=255), lambda f: f.update(mode=2),
                     lambda f: f["cu"].__setitem__(1, 123), lambda f: f["req_indices"].__setitem__(0, 10),
                     lambda f: f["seq_lens"].__setitem__(0, 33), lambda f: f["req_to_token"][0].__setitem__(0, 97),
                     lambda f: f["k_sc"].__setitem__(0, 127), lambda f: f["v_sc"].__setitem__(0, 128),
                     lambda f: f["k_u8"].pop(), lambda f: f.update(kg=math.inf)]
        for mutate in mutations:
            candidate = copy.deepcopy(base)
            mutate(candidate)
            with self.assertRaises(ValueError):
                fp4.validate_fixture(candidate)


class AbiAndDiscoveryTests(unittest.TestCase):
    def test_ctypes_abi_matches_reviewed_C_exports(self):
        source = CUDA.read_text(encoding="utf-8-sig")
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
        signatures = dict(kernels.ABI)
        signatures["qsa_extract_fp4_to_bf16"] = fp4.ABI_SIGNATURE
        for name, signature in signatures.items():
            match = re.search(r"\bint\s+" + re.escape(name) + r"\s*\((.*?)\)\s*\{", source, flags=re.S)
            self.assertIsNotNone(match, name)
            params = [x.strip() for x in match.group(1).split(",")]
            observed = "".join("P" if "*" in value else "F" if re.match(r"float\b", value) else "I" for value in params)
            self.assertEqual(observed, signature, name)

    def test_binding_is_strict_and_has_all_argtypes(self):
        class Function:
            def __call__(self, *args):
                return 0
        fake = SimpleNamespace(**{name: Function() for name in kernels.ABI})
        with patch.object(kernels.ctypes, "CDLL", return_value=fake):
            self.assertIs(kernels.bind_library("unused.so"), fake)
        for name, signature in kernels.ABI.items():
            self.assertEqual(len(getattr(fake, name).argtypes), len(signature))
            self.assertIs(getattr(fake, name).restype, ctypes.c_int)
        with patch.object(kernels.ctypes, "CDLL", return_value=SimpleNamespace()), self.assertRaises(AttributeError):
            kernels.bind_library("unused.so")
        fake_fp4 = SimpleNamespace(qsa_extract_fp4_to_bf16=Function())
        with patch.object(fp4.ctypes, "CDLL", return_value=fake_fp4):
            _, fn = fp4.bind_extractor("unused.so")
        self.assertEqual(len(fn.argtypes), len(fp4.ABI_SIGNATURE))

    def test_submodule_symbol_discovery_does_not_require_top_level_alias(self):
        def sparse_call(query, cache):
            return None
        def writer_call(value):
            return None
        root = SimpleNamespace(__version__="fixture", __path__=[])
        modules = {"flashinfer": root, "flashinfer.sparse": SimpleNamespace(qsa_sparse_paged_attention=sparse_call),
                   "flashinfer.quantization": SimpleNamespace(nvfp4_quantize_append_paged_kv_cache_with_slot_mapping=writer_call)}
        def import_fixture(name):
            if name not in modules:
                raise ImportError("fixture missing")
            return modules[name]
        with patch.object(fp4.importlib, "import_module", side_effect=import_fixture):
            report = fp4.discover_flashinfer()
        self.assertEqual(report["symbols"][fp4.SYMBOLS[0]][0]["module"], "flashinfer.sparse")
        self.assertEqual(report["symbols"][fp4.SYMBOLS[1]][0]["module"], "flashinfer.quantization")
        self.assertEqual(report["sm80_execution"], "NOT_TESTED")

    def test_bad_official_writer_hook_fails_before_gpu(self):
        with self.assertRaises(ValueError):
            fp4.official_writer_hook(None, None, None, "unknown", 3, True)
        module = SimpleNamespace(hook=lambda **kwargs: {"status": "PASS"})
        with patch.object(fp4.importlib, "import_module", return_value=module), self.assertRaises(ValueError):
            fp4.official_writer_hook(None, None, None, "fake:hook", 3, True)


if __name__ == "__main__":
    unittest.main()
