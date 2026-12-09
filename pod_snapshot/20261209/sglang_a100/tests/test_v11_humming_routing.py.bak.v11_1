#!/usr/bin/env python3
"""CPU-only unit tests for V11 Humming SM80 routing, Loop K=2 dedup, NaN guard, and profiler."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

_PAYLOAD = Path(__file__).resolve().parents[3]  # payload root if run inside payload/opt/sglang_a100/tests
# Support running both from V11 package root and installed /opt/sglang_a100/tests
_SP_HUMMING = _PAYLOAD / "sp" / "sglang" / "srt" / "models" / "qwen4_humming_moe.py"
if not _SP_HUMMING.exists():
    _SP_HUMMING = Path("/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_humming_moe.py")

_PROFILER = Path(__file__).resolve().parents[1] / "diag_v11_profiler.py"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


humming_mod = _load_mod("v11_humming_moe", _SP_HUMMING)
prof_mod = _load_mod("v11_profiler", _PROFILER)


class FakeLayer:
    def __init__(self, ready=True, owns=False, mode="w8a8"):
        self._q4_humming_ready = ready
        self._q4_humming_owns_weights = owns
        self._q4_humming_ctx = {"ready": ready, "effective_mode": mode, "owns_weights": owns}


class V11RoutingTests(unittest.TestCase):
    def test_unclamped_dp4a_max_m_and_modes(self):
        layer_ready = FakeLayer(ready=True, owns=False, mode="w8a8")
        layer_unready = FakeLayer(ready=False, owns=False, mode="w8a8")
        with patch.dict(os.environ, {"QWEN4_MOE_HUMMING": "off"}, clear=False):
            self.assertEqual(humming_mod.select_backend_for_m(1, layer_ready, dp4a_max_m=8), "dp4a")
            self.assertEqual(humming_mod.select_backend_for_m(16, layer_ready, dp4a_max_m=8), "triton")
            self.assertEqual(humming_mod.select_backend_for_m(1, layer_ready, dp4a_max_m=0), "triton")

        with patch.dict(os.environ, {"QWEN4_MOE_HUMMING": "auto", "QWEN4_MOE_HUMMING_MIN_M": "9"}, clear=False):
            self.assertEqual(humming_mod.select_backend_for_m(1, layer_ready, dp4a_max_m=8, routing_table={}), "dp4a")
            self.assertEqual(humming_mod.select_backend_for_m(8, layer_ready, dp4a_max_m=8, routing_table={}), "dp4a")
            self.assertEqual(humming_mod.select_backend_for_m(16, layer_ready, dp4a_max_m=8, routing_table={}), "humming")
            self.assertEqual(humming_mod.select_backend_for_m(16, layer_unready, dp4a_max_m=8, routing_table={}), "triton")

    def test_routing_table_selection_and_w4_ownership(self):
        table = {
            "profiles": {
                "w8a8_lossless": {
                    "by_m": {
                        "1": {"winner": "dp4a"},
                        "8": {"winner": "dp4a"},
                        "16": {"winner": "triton"},
                        "64": {"winner": "humming"},
                    }
                }
            }
        }
        layer_ready = FakeLayer(ready=True, owns=False, mode="w8a8")
        with patch.dict(os.environ, {"QWEN4_MOE_HUMMING": "auto", "QWEN4_HUMMING_BATCH_INVARIANT": "0"}, clear=False):
            self.assertEqual(humming_mod.select_backend_for_m(4, layer_ready, dp4a_max_m=8, routing_table=table), "dp4a")
            self.assertEqual(humming_mod.select_backend_for_m(16, layer_ready, dp4a_max_m=8, routing_table=table), "triton")
            self.assertEqual(humming_mod.select_backend_for_m(128, layer_ready, dp4a_max_m=8, routing_table=table), "humming")

        # When W4 owns weights (originals reclaimed), MUST route every M to humming when ready
        layer_w4 = FakeLayer(ready=True, owns=True, mode="w4a8")
        with patch.dict(os.environ, {"QWEN4_MOE_HUMMING": "w4a8"}, clear=False):
            for m in (1, 4, 16, 4096):
                self.assertEqual(humming_mod.select_backend_for_m(m, layer_w4, dp4a_max_m=8, routing_table=table), "humming")

    def test_ensure_humming_env_sets_cache_and_bounds_jobs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = os.path.join(tmp, "hcache")
            with patch.dict(os.environ, {"HUMMING_CACHE_DIR": cache_dir}, clear=False):
                os.environ.pop("MAX_JOBS", None)
                res = humming_mod.ensure_humming_env()
                self.assertEqual(res["HUMMING_CACHE_DIR"], cache_dir)
                self.assertTrue(os.path.isdir(cache_dir))
                self.assertEqual(res["MAX_JOBS"], "2")


class V11LoopDedupAndNaNGuardTests(unittest.TestCase):
    def test_loop_k2_id_dedup_when_orig_reclaimed(self):
        class FakeTensor:
            def __init__(self, val, ptr):
                self.dtype = "int8"
                self.shape = (2, 4, 8)
                self._ptr = ptr
                self.device = "cpu"
                self.data = val

            def data_ptr(self):
                return self._ptr

        class FakeScale:
            def __init__(self):
                self.dtype = "float32"
                self.data = [1.0]

        class FakeWeightLayer:
            def __init__(self, w13, w2):
                self.w13_weight = w13
                self.w2_weight = w2
                self.w13_weight_scale = FakeScale()
                self.w2_weight_scale = FakeScale()

        # Simulate shared parameter objects across Loop K=2 virtual clones (pass 0 & pass 1)
        w13_shared = FakeTensor([1, 2, 3], ptr=11111)
        w2_shared = FakeTensor([4, 5, 6], ptr=22222)
        v0 = FakeWeightLayer(w13_shared, w2_shared)
        v1 = FakeWeightLayer(w13_shared, w2_shared)

        fake_torch = types.SimpleNamespace(
            int8="int8",
            empty=lambda *a, **kw: "EMPTY",
        )
        build_calls = []

        def fake_build(layer, eff_mode, gs, bi):
            build_calls.append((eff_mode, gs, bi))
            return {"kind": "mock", "ready": True, "effective_mode": eff_mode, "batch_invariant": bi}

        humming_mod._HUMMING_PACK_CACHE.clear()
        orig_smoke = humming_mod._HUMMING_SMOKE_DONE
        try:
            humming_mod._HUMMING_SMOKE_DONE = False
            with tempfile.TemporaryDirectory() as tmp, \
                 patch.dict(os.environ, {"QWEN4_MOE_HUMMING": "w4a8", "QWEN4_HUMMING_FREE_ORIG": "1", "HUMMING_CACHE_DIR": tmp}, clear=False), \
                 patch.object(humming_mod, "torch", fake_torch), \
                 patch.object(humming_mod, "_try_build_humming_layer_ctx", side_effect=fake_build), \
                 patch.object(humming_mod, "_verify_humming_ctx", return_value=True):
                self.assertTrue(humming_mod.maybe_prepare_humming_layer(v0))
                # Original data shrunk to "EMPTY" and ptr effectively changed
                self.assertEqual(w13_shared.data, "EMPTY")
                w13_shared._ptr = 99999
                # Virtual clone v1 sharing w13_shared MUST hit id() cache without double-building!
                self.assertTrue(humming_mod.maybe_prepare_humming_layer(v1))
                self.assertEqual(len(build_calls), 1)
                self.assertTrue(v1._q4_humming_owns_weights)
        finally:
            humming_mod._HUMMING_PACK_CACHE.clear()
            humming_mod._HUMMING_SMOKE_DONE = orig_smoke

    def test_nan_smoke_gate_rejects_and_preserves_weights(self):
        class FakeTensor:
            dtype = "int8"
            shape = (2, 4, 8)
            data = "ORIGINAL_INT8_KEEP"
            device = "cpu"

            def data_ptr(self):
                return 77777

        class FakeLayerObj:
            w13_weight = FakeTensor()
            w2_weight = FakeTensor()
            w13_weight_scale = FakeTensor()
            w2_weight_scale = FakeTensor()

        fake_torch = types.SimpleNamespace(int8="int8")
        humming_mod._HUMMING_PACK_CACHE.clear()
        orig_smoke = humming_mod._HUMMING_SMOKE_DONE
        try:
            humming_mod._HUMMING_SMOKE_DONE = False
            layer = FakeLayerObj()
            with tempfile.TemporaryDirectory() as tmp, \
                 patch.dict(os.environ, {"QWEN4_MOE_HUMMING": "w4a16", "QWEN4_HUMMING_FREE_ORIG": "1", "HUMMING_CACHE_DIR": tmp}, clear=False), \
                 patch.object(humming_mod, "torch", fake_torch), \
                 patch.object(humming_mod, "_try_build_humming_layer_ctx", return_value={"kind": "mock", "ready": True, "effective_mode": "w4a16"}), \
                 patch.object(humming_mod, "_verify_humming_ctx", return_value=False):
                ok = humming_mod.maybe_prepare_humming_layer(layer)
                self.assertFalse(ok)
                self.assertFalse(layer._q4_humming_ready)
                self.assertFalse(layer._q4_humming_owns_weights)
                self.assertEqual(layer.w13_weight.data, "ORIGINAL_INT8_KEEP")
        finally:
            humming_mod._HUMMING_PACK_CACHE.clear()
            humming_mod._HUMMING_SMOKE_DONE = orig_smoke


class V11ProfilerCategorizeTests(unittest.TestCase):
    def test_categorize_and_summarize_events(self):
        self.assertEqual(prof_mod.categorize_kernel("void k_hc_down_bf16_with_gate_m<1>(...)"), "HC")
        self.assertEqual(prof_mod.categorize_kernel("humming_moe_gemm_sm80"), "MoE_Humming")
        self.assertEqual(prof_mod.categorize_kernel("k_moe_int8_gate_up_fused"), "MoE_DP4A")
        self.assertEqual(prof_mod.categorize_kernel("fused_moe_kernel_gptq_awq"), "MoE_Triton")
        self.assertEqual(prof_mod.categorize_kernel("gated_delta_rule_fwd"), "GDN")
        self.assertEqual(prof_mod.categorize_kernel("flash_fwd_splitkv_kernel"), "QSA_FA2_Indexer")
        self.assertEqual(prof_mod.categorize_kernel("k_dense_dp4a_g64_fused_smem<1, false>"), "Dense")

        events = [
            {"cat": "kernel", "name": "k_hc_down_bf16_with_gate_m<1>", "ts": 1000.0, "dur": 400.0},
            {"cat": "kernel", "name": "humming_moe_gemm_sm80", "ts": 1500.0, "dur": 500.0},
            {"cat": "cuda_runtime", "name": "cudaGraphLaunch", "ts": 900.0, "dur": 10.0},
        ]
        summary = prof_mod.summarize_trace_events(events)
        self.assertTrue(math.isclose(summary["total_kernel_ms"], 0.9, rel_tol=1e-6))
        self.assertTrue(math.isclose(summary["wall_span_ms"], 1.0, rel_tol=1e-6))
        self.assertTrue(math.isclose(summary["cpu_gap_ms"], 0.1, rel_tol=1e-6))
        self.assertIn("HC", summary["by_category"])
        self.assertIn("MoE_Humming", summary["by_category"])


class V11HotPathAndScriptsTests(unittest.TestCase):
    def test_select_backend_for_m_fast_zero_stat_syscalls(self):
        with tempfile.TemporaryDirectory() as tmp:
            rfile = Path(tmp) / "routing.json"
            rfile.write_text(json.dumps({
                "profiles": {"w8a8_lossless": {"by_m": {"1": {"winner": "dp4a"}, "16": {"winner": "humming"}}}}
            }), encoding="utf-8")
            layer = FakeLayer(ready=True, owns=False, mode="w8a8")
            humming_mod.invalidate_humming_caches()
            with patch.dict(os.environ, {"QWEN4_MOE_HUMMING": "auto", "QWEN4_MOE_ROUTING_TABLE": str(rfile), "QWEN4_HUMMING_BATCH_INVARIANT": "0"}, clear=False):
                self.assertEqual(humming_mod.select_backend_for_m_fast(4, layer, dp4a_max_m=8), "dp4a")
                with patch.object(os.path, "exists", side_effect=AssertionError("os.path.exists in hot path!")), \
                     patch.object(os, "stat", side_effect=AssertionError("os.stat in hot path!")):
                    for m in (1, 4, 8, 16, 64, 4096):
                        res = humming_mod.select_backend_for_m_fast(m, layer, dp4a_max_m=8)
                        self.assertIn(res, ("dp4a", "humming", "triton"))
                self.assertEqual(humming_mod.select_backend_for_m_fast(16, layer, dp4a_max_m=8), "humming")
            humming_mod.invalidate_humming_caches()

    def test_get_humming_block_m_probes_attributes_and_override(self):
        with patch.dict(os.environ, {"QWEN4_HUMMING_BLOCK_M": ""}, clear=False):
            self.assertEqual(humming_mod._get_humming_block_m(types.SimpleNamespace(block_m=64), 1), 64)
            self.assertEqual(humming_mod._get_humming_block_m(types.SimpleNamespace(get_block_m=lambda m: 16 if m < 8 else 128), 4), 16)
            self.assertEqual(humming_mod._get_humming_block_m(types.SimpleNamespace(tuning_config=types.SimpleNamespace(block_m=48)), 1), 48)
            self.assertEqual(humming_mod._get_humming_block_m(types.SimpleNamespace(), 1), 32)
        with patch.dict(os.environ, {"QWEN4_HUMMING_BLOCK_M": "64"}, clear=False):
            self.assertEqual(humming_mod._get_humming_block_m(types.SimpleNamespace(block_m=16), 1), 64)

    def test_tier2_sglang_runner_receives_dispatch_output_in_smoke(self):
        captured = {}

        class FakeRunner:
            def run(self, disp, packed):
                captured["disp"] = disp
                captured["packed"] = packed
                return types.SimpleNamespace(hidden_states="OK_OUT")

        ctx = {"kind": "sglang_runner", "runner": FakeRunner(), "packed": "PACKED"}
        out = humming_mod._run_ctx_moe_raw(ctx, "X_TENSOR", "TIDS", "TW", dispatch_output=None)
        self.assertEqual(out, "OK_OUT")
        self.assertEqual(captured["disp"].hidden_states, "X_TENSOR")
        self.assertEqual(captured["disp"].topk_output.topk_ids, "TIDS")
        self.assertEqual(captured["packed"], "PACKED")

    def test_k2r_v11_and_start_qapi_contracts(self):
        import re
        scripts_dir = Path(__file__).resolve().parents[1]
        k2r = (scripts_dir / "k2r_v11.sh").read_text(encoding="utf-8")
        for flag in (
            "--linear-attn-prefill-backend",
            "--linear-attn-decode-backend",
            "--linear-attn-verify-backend",
            "--mamba-radix-cache-strategy",
            "--enable-linear-replayssm-spec",
            "--enable-profile-cuda-graph",
            "SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH",
            "index_share_for_mtp_iteration",
            "REASONING_PARSER",
            "TOOL_CALL_PARSER",
        ):
            self.assertIn(flag, k2r)
        self.assertNotIn("--qsa-indexer-dtype", k2r)
        self.assertNotIn("QSA_INDEXER_" + "DTYPE", k2r)
        rx = re.search(r're\.search\(r"([^"]+)"', k2r).group(1)
        self.assertIsNotNone(re.search(rx, "Qwen4ExpForConditionalGeneration, quant=w8a8_int8, avail mem=12.0 GB, mem usage=55.93 GB"))
        self.assertIsNotNone(re.search(rx, "Qwen4ExpForConditionalGeneration, quant=compressed-tensors, avail mem=28.0 GB, mem usage=42.10 GB"))

        qapi = (scripts_dir / "start_qapi.sh").read_text(encoding="utf-8")
        self.assertIn("QAPI_MAX_SLOTS:-16", qapi)
        self.assertNotIn("-max-slots 1\n", qapi)


if __name__ == "__main__":
    unittest.main()
