#!/usr/bin/env python3
"""CPU-verifiable unit tests for V11.1 upgrades (MTP c93e56b88723044caa5fb44d752795e41f7a0cc8 hot-swap & hash compare, QSA wide draft, k2r guards, secret hygiene, 5-file ring verification)."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import types
import unittest


TESTS_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = TESTS_DIR.parent
ROOT_DIR = SCRIPTS_DIR.parents[2] if len(SCRIPTS_DIR.parents) > 2 and (SCRIPTS_DIR.parents[2] / "payload").is_dir() else None


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _find_qsa_backend_path() -> Path:
    if ROOT_DIR is not None:
        return ROOT_DIR / "payload" / "sp" / "sglang" / "srt" / "layers" / "attention" / "qwen_sparse_attn_backend.py"
    return Path("/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qwen_sparse_attn_backend.py")


def _make_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata=None) -> None:
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    offset = 0
    chunks = []
    for k, (dtype, shape, payload) in tensors.items():
        header[k] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(payload)]}
        offset += len(payload)
        chunks.append(payload)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hdr_bytes)))
        fh.write(hdr_bytes)
        for c in chunks:
            fh.write(c)


class V111MtpHotSwapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_module("update_mtp_weights_v11_1", SCRIPTS_DIR / "update_mtp_weights_v11_1.py")

    def test_default_revision_is_exact_c93e56b_head(self):
        self.assertEqual(self.mod.DEFAULT_REVISION, "c93e56b88723044caa5fb44d752795e41f7a0cc8")
        self.assertEqual(self.mod.DEFAULT_SHARD_NAME, "model-mtp-c93e56b.safetensors")

    def test_plan_hash_compare_extract_apply_receipt_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            model_dir = tpath / "local_model"
            remote_dir = tpath / "remote_c93e56b"
            model_dir.mkdir()
            remote_dir.mkdir()

            base_shard = model_dir / "model-00001-of-00001.safetensors"
            base_bytes = b"\x01\x02\x03\x04\x05\x06\x07\x08"
            old_mtp_bytes = b"\xaa\xbb\xcc\xdd"
            _make_safetensors(base_shard, {
                "model.layers.0.weight": ("INT8", [2, 4], base_bytes),
                "mtp.fc.weight": ("BF16", [2], old_mtp_bytes),
                "mtp.old_only": ("BF16", [2], old_mtp_bytes),
            })
            orig_base_bytes = base_shard.read_bytes()
            local_index = {
                "metadata": {"total_size": 100},
                "weight_map": {
                    "model.layers.0.weight": "model-00001-of-00001.safetensors",
                    "mtp.fc.weight": "model-00001-of-00001.safetensors",
                    "mtp.old_only": "model-00001-of-00001.safetensors",
                },
            }
            (model_dir / "model.safetensors.index.json").write_text(json.dumps(local_index), encoding="utf-8")

            r1 = remote_dir / "model-00001-of-00002.safetensors"
            r2 = remote_dir / "model-00002-of-00002.safetensors"
            _make_safetensors(r1, {"model.layers.0.weight": ("BF16", [4], b"BONE1234")})
            new_fc = b"\x11\x22\x33\x44\x55\x66\x77\x88"
            new_norm = b"\x99\x00\xaa\xbb"
            _make_safetensors(r2, {
                "mtp.fc.weight": ("BF16", [4], new_fc),
                "mtp.norm.weight": ("BF16", [2], new_norm),
            })
            r2_sha = hashlib.sha256(r2.read_bytes()).hexdigest()
            remote_index = {
                "weight_map": {
                    "model.layers.0.weight": "model-00001-of-00002.safetensors",
                    "mtp.fc.weight": "model-00002-of-00002.safetensors",
                    "mtp.norm.weight": "model-00002-of-00002.safetensors",
                }
            }
            (remote_dir / "model.safetensors.index.json").write_text(json.dumps(remote_index), encoding="utf-8")

            plan = self.mod.plan_mtp_swap(remote_index, local_index)
            self.assertEqual(plan["required_remote_shards"], ["model-00002-of-00002.safetensors"])

            local_hashes = self.mod.compute_mtp_tensor_hashes(
                {"model-00001-of-00001.safetensors": str(base_shard)},
                plan["local_mtp_key_to_shard"],
            )
            remote_hashes = self.mod.compute_mtp_tensor_hashes(
                {"model-00002-of-00002.safetensors": str(r2)},
                plan["remote_mtp_key_to_shard"],
            )
            cmp_diff = self.mod.compare_mtp_tensor_hashes(local_hashes, remote_hashes)
            self.assertFalse(cmp_diff["all_identical"])
            self.assertEqual([c["key"] for c in cmp_diff["changed_keys"]], ["mtp.fc.weight"])

            # Dry-run CLI leaves local index untouched
            rc = self.mod.main([
                "--model-dir", str(model_dir),
                "--local-source-dir", str(remote_dir),
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            self.assertIn("mtp.old_only", json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"])

            # Real CLI swap installs standalone shard & writes downloaded_shard_sha256 receipt
            rc = self.mod.main([
                "--model-dir", str(model_dir),
                "--local-source-dir", str(remote_dir),
            ])
            self.assertEqual(rc, 0)
            self.assertEqual(base_shard.read_bytes(), orig_base_bytes)
            receipt_path = model_dir / self.mod.BACKUP_DIRNAME / self.mod.RECEIPT_NAME
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            self.assertEqual(receipt["source_revision"], self.mod.DEFAULT_REVISION)
            self.assertEqual(receipt["downloaded_shard_sha256"]["model-00002-of-00002.safetensors"], r2_sha)
            new_shard_path = model_dir / self.mod.DEFAULT_SHARD_NAME
            self.assertEqual(receipt["new_shard_sha256"], hashlib.sha256(new_shard_path.read_bytes()).hexdigest())

            # Running a second time when local == remote must compare hashes, see all_identical=True, and SKIP cleanly
            local_hashes_after = self.mod.compute_mtp_tensor_hashes(
                {self.mod.DEFAULT_SHARD_NAME: str(new_shard_path)},
                {k: self.mod.DEFAULT_SHARD_NAME for k in ("mtp.fc.weight", "mtp.norm.weight")},
            )
            cmp_same = self.mod.compare_mtp_tensor_hashes(local_hashes_after, remote_hashes)
            self.assertTrue(cmp_same["all_identical"])
            rc = self.mod.main([
                "--model-dir", str(model_dir),
                "--local-source-dir", str(remote_dir),
            ])
            self.assertEqual(rc, 0)

            # Rollback restores exact pre-swap index and deletes standalone shard
            rb = self.mod.rollback_mtp_swap(str(model_dir))
            self.assertTrue(rb["rolled_back"])
            self.assertFalse(new_shard_path.exists())
            restored_wmap = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
            self.assertEqual(restored_wmap, local_index["weight_map"])

    def test_identical_local_and_remote_skips_swap_without_touching_model_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            model_dir = tpath / "local_model"
            remote_dir = tpath / "remote_same"
            model_dir.mkdir()
            remote_dir.mkdir()

            payload_fc = b"\x11\x22\x33\x44\x55\x66\x77\x88"
            local_shard = model_dir / "model-00001-of-00001.safetensors"
            remote_shard = remote_dir / "model-00033-of-00033.safetensors"
            _make_safetensors(local_shard, {
                "model.layers.0.weight": ("INT8", [4], b"ABCD"),
                "mtp.fc.weight": ("BF16", [4], payload_fc),
            })
            _make_safetensors(remote_shard, {
                "mtp.fc.weight": ("BF16", [4], payload_fc),
            })
            idx_local = {"weight_map": {
                "model.layers.0.weight": "model-00001-of-00001.safetensors",
                "mtp.fc.weight": "model-00001-of-00001.safetensors",
            }}
            idx_remote = {"weight_map": {
                "mtp.fc.weight": "model-00033-of-00033.safetensors",
            }}
            (model_dir / "model.safetensors.index.json").write_text(json.dumps(idx_local), encoding="utf-8")
            (remote_dir / "model.safetensors.index.json").write_text(json.dumps(idx_remote), encoding="utf-8")

            rc = self.mod.main(["--model-dir", str(model_dir), "--local-source-dir", str(remote_dir)])
            self.assertEqual(rc, 0)
            self.assertFalse((model_dir / self.mod.BACKUP_DIRNAME).exists())
            self.assertFalse((model_dir / self.mod.DEFAULT_SHARD_NAME).exists())
            self.assertEqual(json.loads((model_dir / "model.safetensors.index.json").read_text()), idx_local)


class V111QsaWideDraftAndRingTests(unittest.TestCase):
    def test_require_chain_speculation_wide_draft_gate(self):
        path = _find_qsa_backend_path()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        fn_node = None
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name == "_require_chain_speculation":
                fn_node = node
                break
        self.assertIsNotNone(fn_node)
        fn_node.decorator_list = []
        env = {"os": os}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(path), "exec"), env)
        req_fn = env["_require_chain_speculation"]

        fmode = types.SimpleNamespace(is_target_verify=lambda: True)
        backend_ring16 = types.SimpleNamespace(
            compress_ratio=4,
            token_to_kv_pool=types.SimpleNamespace(qsa_pending_ring_size=16),
        )
        backend_ring4 = types.SimpleNamespace(
            compress_ratio=4,
            token_to_kv_pool=types.SimpleNamespace(qsa_pending_ring_size=4),
        )

        os.environ.pop("QWEN4_QSA_ALLOW_WIDE_DRAFT", None)
        with self.assertRaises(NotImplementedError):
            req_fn(backend_ring16, fmode, types.SimpleNamespace(topk=1, draft_token_num=5))

        os.environ["QWEN4_QSA_ALLOW_WIDE_DRAFT"] = "1"
        try:
            req_fn(backend_ring16, fmode, types.SimpleNamespace(topk=1, draft_token_num=5))
            req_fn(backend_ring16, fmode, types.SimpleNamespace(topk=1, draft_token_num=6))
            with self.assertRaises(NotImplementedError):
                req_fn(backend_ring16, fmode, types.SimpleNamespace(topk=1, draft_token_num=13))
            with self.assertRaises(NotImplementedError):
                req_fn(backend_ring4, fmode, types.SimpleNamespace(topk=1, draft_token_num=5))
        finally:
            os.environ.pop("QWEN4_QSA_ALLOW_WIDE_DRAFT", None)

    def test_patch_ring_v10_five_file_verifier(self):
        p = SCRIPTS_DIR / "patch_ring_v10.py"
        tree = ast.parse(p.read_text(encoding="utf-8"))
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "verify_all_five_files")
        env = {"sys": sys, "FILES": {}}
        exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(p), "exec"), env)
        verify_fn = env["verify_all_five_files"]

        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp)
            fmap = {}
            contents = {
                "metadata": "ring_size: int = 0\nrs = int(ring_size or compress_ratio)\n",
                "pool": "self.qsa_pending_ring_size = max(16, 10)\n",
                "indexer": "ring_size=metadata.token_to_kv_pool.qsa_pending_ring_size\n",
                "backend": "ring_size=self.token_to_kv_pool.qsa_pending_ring_size\nring_size=pool.qsa_pending_ring_size\n",
                "graph": "RING_SIZE: tl.constexpr,\nRING_SIZE=pool.qsa_pending_ring_size,\n",
            }
            for k, txt in contents.items():
                fp = tp / f"{k}.py"
                fp.write_text(txt, encoding="utf-8")
                fmap[k] = str(fp)
            self.assertTrue(verify_fn(fmap))
            (tp / "graph.py").write_text("# incomplete\n", encoding="utf-8")
            self.assertFalse(verify_fn(fmap))


class V111ScriptsAndHygieneTests(unittest.TestCase):
    def test_k2r_v11_safety_guards_and_zero_secrets(self):
        k2r = (SCRIPTS_DIR / "k2r_v11.sh").read_text(encoding="utf-8")
        self.assertIn("Auto-setting --linear-attn-verify-backend triton", k2r)
        self.assertIn("--linear-attn-verify-backend", k2r)
        self.assertIn("/data/.sglang_admin_key", k2r)
        self.assertTrue((SCRIPTS_DIR / "profile_nsys_v11_1.sh").is_file())
        nsys_sh = (SCRIPTS_DIR / "profile_nsys_v11_1.sh").read_text(encoding="utf-8")
        self.assertIn("--cuda-graph-trace=node", nsys_sh)

        forbidden = [
            "prof" + "key123",
            "587" + ".lol",
            "ssh-" + "ed25519",
            "sk-" + "qapi",
        ]
        check_files = [
            SCRIPTS_DIR / "k2r_v11.sh",
            SCRIPTS_DIR / "serve_v11_humming_prod.sh",
            SCRIPTS_DIR / "serve_v11_humming_det.sh",
            SCRIPTS_DIR / "serve_v11_peak_w4_or_fp4.sh",
            SCRIPTS_DIR / "serve_v10_fp8_baseline.sh",
            SCRIPTS_DIR / "serve_v10_peak_fp4.sh",
            SCRIPTS_DIR / "start_a100_named_tunnel.sh",
            SCRIPTS_DIR / "verify_qapi_public.py",
            SCRIPTS_DIR / "docs" / "09_new_agent_access_and_ops.md",
        ]
        if ROOT_DIR is not None:
            check_files.extend([
                ROOT_DIR / "00_MISSION_BRIEF_V11_1.md",
                ROOT_DIR / "01_NEW_AGENT_ACCESS_AND_OPS.md",
            ])
        for fp in check_files:
            txt = fp.read_text(encoding="utf-8")
            for tok in forbidden:
                self.assertNotIn(tok, txt, msg=f"Secret/domain leak {tok!r} found in {fp}")


if __name__ == "__main__":
    unittest.main()
