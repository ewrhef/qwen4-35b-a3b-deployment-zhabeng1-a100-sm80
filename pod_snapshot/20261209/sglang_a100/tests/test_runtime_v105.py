"""CPU tests of registration rollback and diagnostics; no torch installation."""
import ast
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]


def load_function(relative, name, env):
    path = ROOT / relative
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), env)
    return env[name]


class Parameter:
    def __init__(self, data, requires_grad=False):
        self.data = data
        self.requires_grad = requires_grad


class Module:
    def __init__(self):
        object.__setattr__(self, "_parameters", {})
        object.__setattr__(self, "_buffers", {})
        object.__setattr__(self, "_modules", {})
        object.__setattr__(self, "_non_persistent_buffers_set", set())

    def __getattr__(self, name):
        for group in (self._parameters, self._buffers, self._modules):
            if name in group:
                return group[name]
        raise AttributeError(name)

    def __setattr__(self, name, value):
        if name == "_q4_draft_moe_int8" and self.__dict__.get("fail_flag"):
            raise RuntimeError("failure after quant_method installation")
        if isinstance(value, Parameter):
            self._parameters[name] = value
        elif isinstance(value, Module):
            self._modules[name] = value
        elif name in self._modules:
            raise TypeError("cannot assign non-Module to child module")
        else:
            object.__setattr__(self, name, value)

    def register_parameter(self, name, value):
        self._parameters[name] = value

    def add_module(self, name, value):
        self._modules[name] = value


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.install = staticmethod(load_function(
            "code_to_review_and_optimize/sglang_patches/qwen4_fast_int8.py",
            "_install_draft_moe_weights_", {"nn": types.SimpleNamespace(Parameter=Parameter, Module=Module)}))

    def fixture(self, fail=None, method_is_module=False):
        layer = Module()
        layer.w13_weight = Parameter("bf16-w13")
        layer.w2_weight = Parameter("bf16-w2")
        layer.w13_weight_scale = Parameter("original-scale")
        layer.w13_input_scale = Parameter("original-input-scale")
        old_method = Module()
        layer.quant_method = old_method
        layer._v3_buf = {"old": "scale pointers"}
        layer.fail_flag = fail == "flag"
        class NewMethod(Module if method_is_module else object):
            def __init__(self):
                if method_is_module:
                    super().__init__()
            def create_moe_runner(self, mod, cfg):
                mod.new_runner_attribute = cfg
                mod._non_persistent_buffers_set.add("new-buffer")
                if fail == "create":
                    raise RuntimeError("create failed")
            def process_weights_after_loading(self, mod):
                mod._v3_buf = {"new": "scale pointers"}
                mod._buffers["new-buffer"] = "transient"
                if fail == "process":
                    raise RuntimeError("process failed")
        return layer, old_method, NewMethod()

    def test_plain_method_replaces_registered_child_without_shadow(self):
        layer, old, new = self.fixture()
        self.install(layer, new, "config", "i8-w13", "scale13", "i8-w2", "scale2", "CHANNEL", lambda *a: None)
        self.assertIs(layer.quant_method, new)
        self.assertNotIn("quant_method", layer._modules)
        self.assertTrue(layer._q4_draft_moe_int8)
        self.assertEqual(layer.w13_weight.data, "i8-w13")
        self.assertEqual(layer._v3_buf, {"new": "scale pointers"})

    def test_module_method_uses_module_registry(self):
        layer, old, new = self.fixture(method_is_module=True)
        self.install(layer, new, "config", "i8-w13", "scale13", "i8-w2", "scale2", "CHANNEL", lambda *a: None)
        self.assertIs(layer._modules["quant_method"], new)
        self.assertNotIn("quant_method", layer.__dict__)

    def test_every_failure_phase_restores_weights_scales_method_and_caches(self):
        for stage in ("create", "process", "flag"):
            with self.subTest(stage=stage):
                layer, old, new = self.fixture(fail=stage)
                before = dict(layer.__dict__)
                saved_maps = {k: dict(layer.__dict__[k]) for k in ("_parameters", "_buffers", "_modules")}
                old_buffers = layer._v3_buf
                with self.assertRaises(RuntimeError):
                    self.install(layer, new, "config", "i8-w13", "s13", "i8-w2", "s2", "CHANNEL", lambda *a: None)
                self.assertEqual(set(layer.__dict__), set(before))
                for key, values in saved_maps.items():
                    self.assertIs(layer.__dict__[key], before[key])
                    self.assertEqual(layer.__dict__[key], values)
                self.assertIs(layer.quant_method, old)
                self.assertIs(layer._v3_buf, old_buffers)
                self.assertEqual(layer._non_persistent_buffers_set, set())
                self.assertEqual(layer.w13_weight_scale.data, "original-scale")
                self.assertNotIn("quant_method", layer.__dict__)
                self.assertFalse(getattr(layer, "_q4_draft_moe_int8", False))

    def test_visual_want_guard_preserved(self):
        env = {"_TIER2": ("qkv_proj",), "_TIER3": ("o_proj",)}
        want = load_function("code_to_review_and_optimize/sglang_patches/qwen4_fast_int8.py", "_want", env)
        self.assertFalse(want("model.visual.fc", 3))
        self.assertTrue(want("model.mtp.eh_proj", 3))
        self.assertTrue(want("model.lm_head", 3))

    def test_diag_does_not_print_admin_credentials(self):
        path = ROOT / "code_to_review_and_optimize/scripts/diag_v10_ground_truth.py"
        spec = importlib.util.spec_from_file_location("diag_v105", path)
        diag = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(diag)
        for name in ("SGLANG_ADMIN_API_KEY", "QWEN4_TOKEN", "QWEN4_PASSWORD"):
            self.assertNotIn("test-secret", diag._safe_env_line(name, "test-secret"))
        self.assertEqual(diag._safe_env_line("QWEN4_HC_MODE", "bf16"), "QWEN4_HC_MODE=bf16")

    def test_diag_never_reuses_old_trace_and_supports_plain_json(self):
        path = ROOT / "code_to_review_and_optimize/scripts/diag_v10_ground_truth.py"
        spec = importlib.util.spec_from_file_location("diag_v105_trace", path)
        diag = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(diag)
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            old = Path(tmp) / "old.trace.json.gz"
            old.write_bytes(b"old")
            self.assertIsNone(diag._new_trace(tmp, {str(old)}, 0))
            current = Path(tmp) / "current.trace.json"
            current.write_text('{"traceEvents":[]}')
            self.assertEqual(diag._new_trace(tmp, {str(old)}, 0), str(current))


if __name__ == "__main__":
    unittest.main()
