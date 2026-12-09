#!/usr/bin/env python3
"""Hot-swap ONLY `mtp.*` weights from official Qwen/Qwen4-35B-A3B revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`.

`Qwen/Qwen4-35B-A3B` main HEAD commit `c93e56b88723044caa5fb44d752795e41f7a0cc8`
(2026-12-08 06:25 UTC) supersedes `e45bb95` in the same repository.

Pure Python stdlib (no torch/safetensors dependency) so it runs offline in CPU
verification AND streams shards cleanly inside the 16 GiB RAM cgroup Pod using
`os.posix_fadvise(..., POSIX_FADV_DONTNEED)` without buffering target shards.

Safety guarantees:
  - Target INT8/PLE/ViT/LoopUS shards are NEVER modified.
  - Only remote shards containing `mtp.*` keys in `model.safetensors.index.json`
    are fetched.
  - Computes streaming SHA256 for every downloaded shard AND compares local vs
    remote `mtp.*` per-tensor SHA256s; if byte-identical, skips the swap & A/B!
  - Original `model.safetensors.index.json` is backed up before first swap,
    all downloaded shard SHA256s are recorded in `mtp_swap_receipt.json`, and
    `--rollback` restores the exact pre-swap state atomically.
  - HF_TOKEN (if needed) is read from env or `/data/.hf_token` and never logged.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import struct
import sys
import tempfile
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_MODEL_DIR = "/opt/models/qwen4-int8-loop2"
DEFAULT_REPO = "Qwen/Qwen4-35B-A3B"
DEFAULT_REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
DEFAULT_MTP_PREFIX = "mtp."
DEFAULT_SHARD_NAME = "model-mtp-c93e56b.safetensors"
BACKUP_DIRNAME = ".mtp_backup_pre_c93e56b"
RECEIPT_NAME = "mtp_swap_receipt.json"
CHUNK_BYTES = 4 * 1024 * 1024  # 4 MiB streaming chunks for 16 GiB container


def _fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> None:
    fn = getattr(os, "posix_fadvise", None)
    flag = getattr(os, "POSIX_FADV_DONTNEED", None)
    if fn is not None and flag is not None:
        try:
            fn(fd, offset, length, flag)
        except OSError:
            pass


def _read_hf_token() -> str:
    tok = os.environ.get("HF_TOKEN", "").strip() or os.environ.get("HUGGING_FACE_HUB_TOKEN", "").strip()
    if tok:
        return tok
    token_file = "/data/.hf_token"
    if os.path.isfile(token_file):
        try:
            with open(token_file, "r", encoding="utf-8") as fh:
                return fh.read().strip()
        except OSError:
            return ""
    return ""


def _atomic_write_json(path: str, data: Dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(data, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def sha256_file_stream(path: str) -> str:
    """Compute SHA256 of a file using fixed 4 MiB chunks + POSIX_FADV_DONTNEED."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
        _fadvise_dontneed(fh.fileno())
    return h.hexdigest()


def read_safetensors_header(path: str) -> Tuple[Dict[str, Any], int]:
    """Read safetensors header dict and byte offset where tensor payload begins."""
    with open(path, "rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors file (missing 8-byte header size): {path}")
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if hdr_len <= 0 or hdr_len > 256 * 1024 * 1024:
            raise ValueError(f"Invalid safetensors header length {hdr_len} in {path}")
        raw_hdr = fh.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"Truncated safetensors header JSON in {path}")
        header = json.loads(raw_hdr.decode("utf-8"))
        return header, 8 + hdr_len


def _stream_hash_range(fh, offset: int, nbytes: int) -> str:
    h = hashlib.sha256()
    fh.seek(offset)
    remaining = nbytes
    while remaining > 0:
        to_read = CHUNK_BYTES if remaining > CHUNK_BYTES else remaining
        buf = fh.read(to_read)
        if not buf:
            raise EOFError(f"Unexpected EOF hashing safetensors slice at offset={offset}, remaining={remaining}")
        h.update(buf)
        remaining -= len(buf)
    return h.hexdigest()


def _stream_copy_range(src_fh, dst_fh, offset: int, nbytes: int) -> None:
    src_fh.seek(offset)
    remaining = nbytes
    while remaining > 0:
        to_read = CHUNK_BYTES if remaining > CHUNK_BYTES else remaining
        buf = src_fh.read(to_read)
        if not buf:
            raise EOFError(f"Unexpected EOF copying safetensors slice at offset={offset}, remaining={remaining}")
        dst_fh.write(buf)
        remaining -= len(buf)


def compute_mtp_tensor_hashes(
    shard_paths: Dict[str, str],
    key_to_shard: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """Compute per-tensor {dtype, shape, nbytes, sha256} for all `key_to_shard` entries."""
    out: Dict[str, Dict[str, Any]] = {}
    if not key_to_shard:
        return out

    by_shard: Dict[str, List[str]] = {}
    for k in sorted(key_to_shard.keys()):
        sname = key_to_shard[k]
        if sname not in shard_paths or not os.path.isfile(shard_paths[sname]):
            raise FileNotFoundError(f"Missing shard file for {k}: {shard_paths.get(sname, sname)}")
        by_shard.setdefault(sname, []).append(k)

    for sname, keys in by_shard.items():
        spath = shard_paths[sname]
        hdr, data_start = read_safetensors_header(spath)
        with open(spath, "rb") as fh:
            for key in keys:
                if key not in hdr or key == "__metadata__":
                    raise KeyError(f"Tensor {key!r} missing in shard {sname}")
                meta = hdr[key]
                s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
                size = s1 - s0
                if size < 0:
                    raise ValueError(f"Negative tensor byte span for {key!r} in {sname}: {meta['data_offsets']}")
                digest = _stream_hash_range(fh, data_start + s0, size)
                out[key] = {
                    "dtype": meta["dtype"],
                    "shape": list(meta["shape"]),
                    "nbytes": size,
                    "sha256": digest,
                }
            _fadvise_dontneed(fh.fileno())
    return out


def compare_mtp_tensor_hashes(
    local_hashes: Dict[str, Dict[str, Any]],
    remote_hashes: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compare local vs remote `mtp.*` tensor hashes; `all_identical=True` means skip swap/A-B."""
    l_keys = set(local_hashes.keys())
    r_keys = set(remote_hashes.keys())
    added = sorted(r_keys - l_keys)
    removed = sorted(l_keys - r_keys)
    identical: List[str] = []
    changed: List[Dict[str, Any]] = []
    for k in sorted(l_keys & r_keys):
        lh = local_hashes[k]
        rh = remote_hashes[k]
        same = (
            lh.get("dtype") == rh.get("dtype")
            and lh.get("shape") == rh.get("shape")
            and lh.get("nbytes") == rh.get("nbytes")
            and lh.get("sha256") == rh.get("sha256")
        )
        if same:
            identical.append(k)
        else:
            changed.append({
                "key": k,
                "local_dtype": lh.get("dtype"),
                "remote_dtype": rh.get("dtype"),
                "local_sha256": lh.get("sha256"),
                "remote_sha256": rh.get("sha256"),
            })
    all_identical = (len(added) == 0 and len(removed) == 0 and len(changed) == 0 and len(r_keys) > 0)
    return {
        "all_identical": all_identical,
        "local_key_count": len(l_keys),
        "remote_key_count": len(r_keys),
        "identical_keys": identical,
        "changed_keys": changed,
        "added_keys": added,
        "removed_keys": removed,
    }


def extract_mtp_tensors_to_shard(
    shard_paths: Dict[str, str],
    mtp_key_to_shard: Dict[str, str],
    out_shard_path: str,
    *,
    metadata: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Stream ONLY `mtp_key_to_shard` tensors from source shards into a single standalone safetensors file."""
    if not mtp_key_to_shard:
        raise ValueError("No MTP tensor keys specified to extract")

    sorted_keys = sorted(mtp_key_to_shard.keys())
    loaded_headers: Dict[str, Tuple[Dict[str, Any], int]] = {}
    for key in sorted_keys:
        shard_name = mtp_key_to_shard[key]
        if shard_name not in shard_paths:
            raise FileNotFoundError(f"Missing downloaded shard path for {shard_name}")
        if shard_name not in loaded_headers:
            loaded_headers[shard_name] = read_safetensors_header(shard_paths[shard_name])

    out_header: Dict[str, Any] = {}
    if metadata:
        out_header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    else:
        out_header["__metadata__"] = {}

    copy_plan: List[Tuple[str, str, int, int]] = []
    cur_offset = 0
    for key in sorted_keys:
        shard_name = mtp_key_to_shard[key]
        src_hdr, data_start = loaded_headers[shard_name]
        if key not in src_hdr or key == "__metadata__":
            raise KeyError(f"Tensor {key!r} missing in shard {shard_name}")
        meta = src_hdr[key]
        s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        size = s1 - s0
        if size < 0:
            raise ValueError(f"Negative tensor byte span for {key!r} in {shard_name}: {meta['data_offsets']}")
        out_header[key] = {
            "dtype": meta["dtype"],
            "shape": list(meta["shape"]),
            "data_offsets": [cur_offset, cur_offset + size],
        }
        copy_plan.append((key, shard_paths[shard_name], data_start + s0, size))
        cur_offset += size

    hdr_bytes = json.dumps(out_header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    if pad:
        hdr_bytes += b" " * pad

    out_dir = os.path.dirname(os.path.abspath(out_shard_path))
    os.makedirs(out_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_mtp_", suffix=".safetensors", dir=out_dir)
    try:
        with os.fdopen(fd, "wb") as dst_fh:
            dst_fh.write(struct.pack("<Q", len(hdr_bytes)))
            dst_fh.write(hdr_bytes)
            open_srcs: Dict[str, Any] = {}
            try:
                for _key, src_path, abs_off, size in copy_plan:
                    src_fh = open_srcs.get(src_path)
                    if src_fh is None:
                        src_fh = open(src_path, "rb")
                        open_srcs[src_path] = src_fh
                    if size > 0:
                        _stream_copy_range(src_fh, dst_fh, abs_off, size)
            finally:
                for src_fh in open_srcs.values():
                    try:
                        _fadvise_dontneed(src_fh.fileno())
                        src_fh.close()
                    except OSError:
                        pass
            dst_fh.flush()
            os.fsync(dst_fh.fileno())
            _fadvise_dontneed(dst_fh.fileno())
        os.replace(tmp_path, out_shard_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise

    return sorted_keys


def plan_mtp_swap(
    remote_index: Dict[str, Any],
    local_index: Dict[str, Any],
    *,
    prefix: str = DEFAULT_MTP_PREFIX,
) -> Dict[str, Any]:
    """Compute minimal shards to fetch from remote index & exact key diff against local index."""
    remote_wmap = remote_index.get("weight_map")
    local_wmap = local_index.get("weight_map")
    if not isinstance(remote_wmap, dict) or not remote_wmap:
        raise ValueError("Remote index missing non-empty 'weight_map'")
    if not isinstance(local_wmap, dict) or not local_wmap:
        raise ValueError("Local index missing non-empty 'weight_map'")

    remote_mtp_map = {k: v for k, v in remote_wmap.items() if k.startswith(prefix)}
    if not remote_mtp_map:
        raise ValueError(f"Remote index has no keys starting with {prefix!r}")

    local_mtp_map = {k: v for k, v in local_wmap.items() if k.startswith(prefix)}
    local_mtp_keys = set(local_mtp_map.keys())
    remote_mtp_keys = set(remote_mtp_map.keys())

    return {
        "prefix": prefix,
        "local_mtp_key_to_shard": local_mtp_map,
        "remote_mtp_key_to_shard": remote_mtp_map,
        "required_local_shards": sorted(set(local_mtp_map.values())),
        "required_remote_shards": sorted(set(remote_mtp_map.values())),
        "local_mtp_keys": sorted(local_mtp_keys),
        "remote_mtp_keys": sorted(remote_mtp_keys),
        "matched_keys": sorted(local_mtp_keys & remote_mtp_keys),
        "added_keys": sorted(remote_mtp_keys - local_mtp_keys),
        "removed_keys": sorted(local_mtp_keys - remote_mtp_keys),
    }


def apply_mtp_swap(
    model_dir: str,
    new_shard_src: str,
    new_shard_name: str,
    mtp_keys: List[str],
    *,
    prefix: str = DEFAULT_MTP_PREFIX,
    backup_dir: Optional[str] = None,
    source_repo: str = DEFAULT_REPO,
    source_revision: str = DEFAULT_REVISION,
    downloaded_shard_sha256: Optional[Dict[str, str]] = None,
    tensor_hash_comparison: Optional[Dict[str, Any]] = None,
    remote_tensor_hashes: Optional[Dict[str, Dict[str, Any]]] = None,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Atomically install standalone MTP shard & update `model.safetensors.index.json`."""
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        raise FileNotFoundError(f"Missing local index: {index_path}")
    if not os.path.isfile(new_shard_src):
        raise FileNotFoundError(f"Missing extracted MTP shard: {new_shard_src}")
    if not mtp_keys:
        raise ValueError("mtp_keys must be non-empty")

    hdr, _ = read_safetensors_header(new_shard_src)
    missing_in_shard = [k for k in mtp_keys if k not in hdr]
    if missing_in_shard:
        raise ValueError(f"Extracted shard missing expected keys: {missing_in_shard[:5]}")

    with open(index_path, "r", encoding="utf-8") as fh:
        local_index = json.load(fh)
    wmap = dict(local_index.get("weight_map") or {})
    old_mtp_entries = {k: v for k, v in wmap.items() if k.startswith(prefix)}
    non_mtp_entries = {k: v for k, v in wmap.items() if not k.startswith(prefix)}

    updated_wmap = dict(non_mtp_entries)
    for k in sorted(mtp_keys):
        updated_wmap[k] = new_shard_name
    updated_index = dict(local_index)
    updated_index["weight_map"] = updated_wmap

    bdir = backup_dir or os.path.join(model_dir, BACKUP_DIRNAME)
    target_shard_path = os.path.join(model_dir, new_shard_name)
    new_shard_sha = sha256_file_stream(new_shard_src)
    receipt = {
        "source_repo": source_repo,
        "source_revision": source_revision,
        "prefix": prefix,
        "new_shard_name": new_shard_name,
        "new_shard_bytes": os.path.getsize(new_shard_src),
        "new_shard_sha256": new_shard_sha,
        "downloaded_shard_sha256": dict(downloaded_shard_sha256 or {}),
        "tensor_hash_comparison": tensor_hash_comparison or {},
        "remote_tensor_hashes": remote_tensor_hashes or {},
        "installed_mtp_keys": sorted(mtp_keys),
        "replaced_old_mtp_key_count": len(old_mtp_entries),
        "untouched_base_key_count": len(non_mtp_entries),
        "backup_dir": bdir,
        "post_swap_mandatory_checks": [
            "Measure accept_length on new MTP weights",
            "Measure A2 throughput against pre-swap baseline",
            "Run verify_mtp_equiv.py strict token-ID equivalence gate",
        ],
        "updated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
    }

    if dry_run:
        receipt["dry_run"] = True
        return receipt

    os.makedirs(bdir, exist_ok=True)
    backup_index_path = os.path.join(bdir, "model.safetensors.index.json")
    if not os.path.exists(backup_index_path):
        shutil.copy2(index_path, backup_index_path)

    if os.path.abspath(new_shard_src) != os.path.abspath(target_shard_path):
        fd, tmp_shard = tempfile.mkstemp(prefix=".tmp_install_", suffix=".safetensors", dir=model_dir)
        try:
            with os.fdopen(fd, "wb") as out_fh, open(new_shard_src, "rb") as in_fh:
                while True:
                    chunk = in_fh.read(CHUNK_BYTES)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                out_fh.flush()
                os.fsync(out_fh.fileno())
                _fadvise_dontneed(out_fh.fileno())
                _fadvise_dontneed(in_fh.fileno())
            os.replace(tmp_shard, target_shard_path)
        except Exception:
            if os.path.exists(tmp_shard):
                try:
                    os.remove(tmp_shard)
                except OSError:
                    pass
            raise

    _atomic_write_json(index_path, updated_index)
    _atomic_write_json(os.path.join(bdir, RECEIPT_NAME), receipt)
    receipt["dry_run"] = False
    return receipt


def rollback_mtp_swap(model_dir: str, *, backup_dir: Optional[str] = None) -> Dict[str, Any]:
    """Restore original pre-swap index JSON and remove the standalone MTP shard."""
    bdir = backup_dir or os.path.join(model_dir, BACKUP_DIRNAME)
    backup_index_path = os.path.join(bdir, "model.safetensors.index.json")
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(backup_index_path):
        raise FileNotFoundError(f"Cannot rollback; missing backup index: {backup_index_path}")

    receipt_path = os.path.join(bdir, RECEIPT_NAME)
    removed_shard = None
    if os.path.isfile(receipt_path):
        try:
            with open(receipt_path, "r", encoding="utf-8") as fh:
                rec = json.load(fh)
            sname = rec.get("new_shard_name")
            if sname:
                sp = os.path.join(model_dir, sname)
                if os.path.isfile(sp):
                    os.remove(sp)
                    removed_shard = sp
        except OSError:
            pass

    fd, tmp_idx = tempfile.mkstemp(prefix=".tmp_restore_", suffix=".json", dir=model_dir)
    try:
        with os.fdopen(fd, "wb") as out_fh, open(backup_index_path, "rb") as in_fh:
            out_fh.write(in_fh.read())
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_idx, index_path)
    except Exception:
        if os.path.exists(tmp_idx):
            try:
                os.remove(tmp_idx)
            except OSError:
                pass
        raise

    return {
        "rolled_back": True,
        "restored_index": index_path,
        "removed_shard": removed_shard,
    }


def _hf_resolve_url(mirror: str, repo: str, revision: str, filename: str) -> str:
    base = mirror.rstrip("/")
    rel = urllib.parse.quote(filename.lstrip("/"), safe="/")
    rev = urllib.parse.quote(revision, safe="")
    return f"{base}/{repo}/resolve/{rev}/{rel}"


def _download_file(url: str, dst_path: str, token: str = "") -> str:
    req = urllib.request.Request(url)
    req.add_header("User-Agent", "qwen4-mtp-swap/1.0")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    dst_dir = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(dst_dir, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=".tmp_dl_", dir=dst_dir)
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp, os.fdopen(fd, "wb") as out_fh:
            while True:
                buf = resp.read(CHUNK_BYTES)
                if not buf:
                    break
                h.update(buf)
                out_fh.write(buf)
            out_fh.flush()
            os.fsync(out_fh.fileno())
            _fadvise_dontneed(out_fh.fileno())
        os.replace(tmp_path, dst_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise
    return h.hexdigest()


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Hot-swap Qwen4 `mtp.*` weights to official main HEAD commit")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    ap.add_argument("--mirror", default=os.environ.get("QWEN4_HF_MIRROR", "https://hf-mirror.com"))
    ap.add_argument("--prefix", default=DEFAULT_MTP_PREFIX)
    ap.add_argument("--shard-name", default=DEFAULT_SHARD_NAME)
    ap.add_argument("--local-source-dir", default="", help="Optional local folder with remote index & shards")
    ap.add_argument("--dry-run", action="store_true", help="Fetch MTP shard(s), compare per-tensor SHA256s vs local, print report")
    ap.add_argument("--index-only", action="store_true", help="With --dry-run, inspect only index JSON without downloading shards")
    ap.add_argument("--force", action="store_true", help="Apply swap even if local and remote mtp.* hashes are identical")
    ap.add_argument("--rollback", action="store_true")
    args = ap.parse_args(argv)

    if args.rollback:
        res = rollback_mtp_swap(args.model_dir)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    local_index_path = os.path.join(args.model_dir, "model.safetensors.index.json")
    if not os.path.isfile(local_index_path):
        print(f"ERROR: local index not found: {local_index_path}", file=sys.stderr)
        return 2
    with open(local_index_path, "r", encoding="utf-8") as fh:
        local_index = json.load(fh)

    token = _read_hf_token()
    with tempfile.TemporaryDirectory(prefix="mtp_swap_") as work:
        if args.local_source_dir:
            remote_idx_path = os.path.join(args.local_source_dir, "model.safetensors.index.json")
            if not os.path.isfile(remote_idx_path):
                print(f"ERROR: local-source-dir missing index: {remote_idx_path}", file=sys.stderr)
                return 2
        else:
            remote_idx_path = os.path.join(work, "remote_index.json")
            url = _hf_resolve_url(args.mirror, args.repo, args.revision, "model.safetensors.index.json")
            print(f"[mtp-swap] Fetching index from {url}")
            _download_file(url, remote_idx_path, token=token)

        with open(remote_idx_path, "r", encoding="utf-8") as fh:
            remote_index = json.load(fh)
        plan = plan_mtp_swap(remote_index, local_index, prefix=args.prefix)
        print(
            f"[mtp-swap] Plan: {len(plan['remote_mtp_keys'])} MTP tensors across "
            f"{len(plan['required_remote_shards'])} shard(s): {plan['required_remote_shards']}"
        )
        if args.dry_run and args.index_only:
            summary = {
                "dry_run": True,
                "index_only": True,
                "repo": args.repo,
                "revision": args.revision,
                "required_remote_shards": plan["required_remote_shards"],
                "remote_mtp_key_count": len(plan["remote_mtp_keys"]),
                "matched_keys": len(plan["matched_keys"]),
                "added_keys": plan["added_keys"],
                "removed_keys": plan["removed_keys"],
            }
            print(json.dumps(summary, indent=2, ensure_ascii=False))
            return 0

        shard_paths: Dict[str, str] = {}
        downloaded_sha256: Dict[str, str] = {}
        for sname in plan["required_remote_shards"]:
            if args.local_source_dir:
                sp = os.path.join(args.local_source_dir, sname)
                if not os.path.isfile(sp):
                    print(f"ERROR: missing local source shard {sp}", file=sys.stderr)
                    return 2
                shard_paths[sname] = sp
                downloaded_sha256[sname] = sha256_file_stream(sp)
            else:
                sp = os.path.join(work, os.path.basename(sname))
                url = _hf_resolve_url(args.mirror, args.repo, args.revision, sname)
                print(f"[mtp-swap] Streaming download shard {sname} ...")
                dl_sha = _download_file(url, sp, token=token)
                shard_paths[sname] = sp
                downloaded_sha256[sname] = dl_sha

        local_shard_paths = {
            sname: os.path.join(args.model_dir, sname)
            for sname in plan["required_local_shards"]
        }
        local_hashes = (
            compute_mtp_tensor_hashes(local_shard_paths, plan["local_mtp_key_to_shard"])
            if plan["local_mtp_key_to_shard"]
            else {}
        )
        remote_hashes = compute_mtp_tensor_hashes(shard_paths, plan["remote_mtp_key_to_shard"])
        cmp_res = compare_mtp_tensor_hashes(local_hashes, remote_hashes)

        if args.dry_run:
            report = {
                "dry_run": True,
                "repo": args.repo,
                "revision": args.revision,
                "required_remote_shards": plan["required_remote_shards"],
                "downloaded_shard_sha256": downloaded_sha256,
                "all_identical": cmp_res["all_identical"],
                "local_key_count": cmp_res["local_key_count"],
                "remote_key_count": cmp_res["remote_key_count"],
                "identical_key_count": len(cmp_res["identical_keys"]),
                "changed_key_count": len(cmp_res["changed_keys"]),
                "changed_keys": cmp_res["changed_keys"],
                "added_keys": cmp_res["added_keys"],
                "removed_keys": cmp_res["removed_keys"],
                "recommendation": (
                    "SKIP_AB_IDENTICAL"
                    if cmp_res["all_identical"]
                    else "PROCEED_SWAP_THEN_MEASURE_ACCEPT_A2_AND_VERIFY_EQUIV"
                ),
            }
            print(json.dumps(report, indent=2, ensure_ascii=False))
            return 0

        if cmp_res["all_identical"] and not args.force:
            skip_res = {
                "skipped": True,
                "reason": "local_and_remote_mtp_tensors_byte_identical",
                "repo": args.repo,
                "revision": args.revision,
                "downloaded_shard_sha256": downloaded_sha256,
                "identical_key_count": len(cmp_res["identical_keys"]),
                "recommendation": "SKIP_AB_IDENTICAL",
            }
            print(json.dumps(skip_res, indent=2, ensure_ascii=False))
            return 0

        extracted_path = os.path.join(work, args.shard_name)
        keys = extract_mtp_tensors_to_shard(
            shard_paths,
            plan["remote_mtp_key_to_shard"],
            extracted_path,
            metadata={
                "source_repo": args.repo,
                "source_revision": args.revision,
                "updated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            },
        )
        receipt = apply_mtp_swap(
            args.model_dir,
            extracted_path,
            args.shard_name,
            keys,
            prefix=args.prefix,
            source_repo=args.repo,
            source_revision=args.revision,
            downloaded_shard_sha256=downloaded_sha256,
            tensor_hash_comparison=cmp_res,
            remote_tensor_hashes=remote_hashes,
            dry_run=False,
        )
        print(json.dumps(receipt, indent=2, ensure_ascii=False))
        print(
            "[mtp-swap] MANDATORY NEXT STEPS: measure accept_length + A2 throughput, "
            "and pass verify_mtp_equiv.py before keeping!"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
