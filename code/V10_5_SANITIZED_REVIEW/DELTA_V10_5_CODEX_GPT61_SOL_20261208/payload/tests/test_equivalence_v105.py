"""CPU regressions for the strict equivalence client; no server/GPU required."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mtp_v105", ROOT / "code_to_review_and_optimize/scripts/verify_mtp_equiv.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)


def sample(ids=None, text="answer"):
    ids = [10, 20] if ids is None else ids
    return {"output_ids": ids, "completion_tokens": len(ids), "prompt_tokens": 455,
            "text": text, "request_sha256": "same-request", "margins": [0.1, 0.01]}


class EquivalenceTests(unittest.TestCase):
    def test_missing_ids_cannot_pass_even_if_text_matches(self):
        a = sample([])
        self.assertFalse(m.compare_pair(a, a)["pass"])
        self.assertIn("missing_output_ids", m.compare_pair(a, a)["reason"])

    def test_different_ids_same_text_fails(self):
        result = m.compare_pair(sample([10, 20]), sample([10, 21]))
        self.assertFalse(result["pass"])
        self.assertEqual(result["first_diff_step"], 1)

    def test_complete_identical_sequences_pass(self):
        self.assertTrue(m.compare_pair(sample(), sample())["pass"])

    def test_partial_matching_sequence_is_not_evidence(self):
        a = sample([10])
        a["completion_tokens"] = 2
        self.assertFalse(m.compare_pair(a, copy.deepcopy(a))["pass"])

    def test_changed_request_or_prompt_length_fails(self):
        for key, value in (("request_sha256", "changed"), ("prompt_tokens", 456)):
            b = sample()
            b[key] = value
            self.assertFalse(m.compare_pair(sample(), b)["pass"])

    def test_bad_token_id_types_and_aborts_fail(self):
        for ids in ([True, 20], ["10", 20], [-1, 20]):
            with self.subTest(ids=ids):
                self.assertFalse(m.compare_pair(sample(ids), sample(ids))["pass"])
        a = sample()
        a["finish_type"] = "abort"
        self.assertFalse(m.compare_pair(a, a)["pass"])

    def test_logprob_fallback_is_complete_and_does_not_skip_bad_rows(self):
        self.assertEqual(m._extract_output_ids({}, {"output_token_logprobs": [[-0.1, 10], [-0.2, 20]]}), [10, 20])
        with self.assertRaises(ValueError):
            m._extract_output_ids({}, {"output_token_logprobs": [[-0.1, 10], [None, None]]})
        with self.assertRaises(ValueError):
            m._extract_output_ids({"output_ids": [10, 20]}, {"output_token_logprobs": [[-0.1, 10]]})

    def test_unknown_server_mode_is_not_no_mtp(self):
        unknown = m.normalize_server_info({"server_args": {"model_path": "/model"}})
        with self.assertRaises(ValueError):
            m.validate_mode(unknown, "record")
        off = m.normalize_server_info({"server_args": {"model_path": "/model", "speculative_algorithm": None}})
        m.validate_mode(off, "record")

    def test_mode_does_not_accept_other_spec_algorithms_or_wrong_width(self):
        info = m.normalize_server_info({"server_args": {"model_path": "/model", "speculative_algorithm": "NEXTN",
                                       "speculative_num_steps": 3, "speculative_num_draft_tokens": 4}})
        m.validate_mode(info, "check")
        for key, value in (("speculative_algorithm", "NGRAM"), ("speculative_num_draft_tokens", 6),
                           ("speculative_num_steps", None)):
            other = dict(info, **{key: value})
            with self.assertRaises(ValueError):
                m.validate_mode(other, "check")

    def test_conflicting_mode_fields_fail(self):
        with self.assertRaises(ValueError):
            m.normalize_server_info({"speculative_algorithm": "NEXTN", "server_args": {"speculative_algorithm": None}})

    def test_model_or_kv_identity_cannot_change_silently(self):
        info = {"model_path": "/model", "kv_cache_dtype": "fp8_e5m2"}
        m.validate_identity(info, dict(info))
        with self.assertRaises(ValueError):
            m.validate_identity(info, dict(info, kv_cache_dtype="fp4"))

    def test_original_prompts_retained_and_boundaries_cover_every_phase(self):
        cases = m.build_cases()
        self.assertEqual([n for n, _ in cases[:4]], [n for n, _ in m.build_prompts()])
        boundary = cases[4:]
        self.assertEqual(len(boundary), 16)
        for base in (455, 1797, 4056, 8500):
            self.assertTrue(set(range(base, base+4)).issubset({len(p["input_ids"]) for _, p in boundary}))
        self.assertEqual(m.fingerprint(cases), m.fingerprint(m.build_cases()))

    def test_flush_explicit_failure_is_not_http_success(self):
        class Response:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return b'{"success":false}'
        with patch.object(m.urllib.request, "urlopen", return_value=Response()):
            with self.assertRaises(RuntimeError):
                m.flush_cache()

    def test_output_file_parent_created_and_nan_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            path = Path(tmp) / "nested/report.json"
            m.save_json(path, {"pass": False})
            self.assertEqual(json.loads(path.read_text()), {"pass": False})
            with self.assertRaises(ValueError):
                m.save_json(path, {"value": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"pass": False})

    def test_gold_record_cannot_complete_after_partial_id_response(self):
        args = ["verify_mtp_equiv.py", "--mode", "record", "--boundary-lengths", ""]
        off = m.normalize_server_info({"speculative_algorithm": None, "model_path": "/model"})
        with tempfile.TemporaryDirectory(dir=ROOT / "tests") as tmp:
            out = Path(tmp) / "gold.json"
            with patch.object(m, "get_server_info", return_value=off), patch.object(m, "flush_cache"), \
                    patch.object(m, "post", return_value={"text": "answer", "output_ids": [10],
                         "meta_info": {"completion_tokens": 2, "prompt_tokens": 455}}), \
                    patch.object(m, "build_cases", return_value=[("case", {"text": "test"})]), \
                    patch.object(m, "BASE", "http://127.0.0.1:30000"), \
                    patch("sys.argv", args + ["--out", str(out)]):
                with self.assertRaises(ValueError):
                    m.main()
            data = json.loads(out.read_text())
            self.assertFalse(data["_complete"])
            self.assertIn("incomplete_output_ids", data["_error"])


if __name__ == "__main__":
    unittest.main()
