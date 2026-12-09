#!/usr/bin/env python3
"""Idempotent pending-ring capacity patch (SGLang #51009/#54413, V10).

Ensures qsa_pending_ring_size >= max(16, 2 * compress_ratio + 8) across all 5
QSA metadata/pool/backend files, supporting MTP STEPS=3, 4, and 5 safely.
"""
import sys

ROOT = "/opt/sglang-venv/lib/python3.11/site-packages/sglang"
FILES = {
    "metadata": f"{ROOT}/srt/layers/attention/qsa/metadata.py",
    "indexer": f"{ROOT}/srt/layers/attention/qsa/qsa_indexer.py",
    "graph": f"{ROOT}/srt/layers/attention/qsa/graph_metadata.py",
    "backend": f"{ROOT}/srt/layers/attention/qwen_sparse_attn_backend.py",
    "pool": f"{ROOT}/srt/mem_cache/qsa_kv_pool.py",
}


def sub_once(s, old, new, name):
    c = s.count(old)
    if c != 1:
        print(f"ANCHOR_FAIL {name}: count={c}", file=sys.stderr)
        sys.exit(2)
    return s.replace(old, new, 1), 1


changed = 0

# 1) metadata.py
p = FILES["metadata"]
s = open(p, encoding="utf-8").read()
if "ring_size: int = 0" not in s:
    s, u = sub_once(
        s,
        '    compress_ratio: int,\n'
        '    is_extend: bool,\n'
        ') -> torch.Tensor:\n'
        '    """Pending-ring slot ``req_pool_idx * ratio + position % ratio`` per token.',
        '    compress_ratio: int,\n'
        '    is_extend: bool,\n'
        '    ring_size: int = 0,\n'
        ') -> torch.Tensor:\n'
        '    """Pending-ring slot ``req_pool_idx * ring_size + position % ring_size`` per token.',
        "metadata.sig",
    )
    changed += u
    s, u = sub_once(
        s,
        "    slots = requests * compress_ratio + positions % compress_ratio\n",
        "    rs = int(ring_size or compress_ratio)\n    slots = requests * rs + positions % rs\n",
        "metadata.slots",
    )
    changed += u
    s, u = sub_once(
        s,
        "        slots = torch.where(pending, slots, positions % compress_ratio)\n",
        "        slots = torch.where(pending, slots, positions % rs)\n",
        "metadata.slots_extend",
    )
    changed += u
    s, u = sub_once(
        s,
        '    compress_ratio: int,\n'
        ') -> torch.Tensor:\n'
        '    """Ring slots of a planned group\'s members, oldest first."""',
        '    compress_ratio: int,\n'
        '    ring_size: int = 0,\n'
        ') -> torch.Tensor:\n'
        '    """Ring slots of a planned group\'s members, oldest first."""',
        "metadata.group_sig",
    )
    changed += u
    s, u = sub_once(
        s,
        "    return requests[:, None] * compress_ratio + positions % compress_ratio\n",
        "    rs = int(ring_size or compress_ratio)\n    return requests[:, None] * rs + positions % rs\n",
        "metadata.group_body",
    )
    changed += u
    open(p, "w", encoding="utf-8", newline="\n").write(s)

# 2) qsa_kv_pool.py
p = FILES["pool"]
s = open(p, encoding="utf-8").read()
if "self.qsa_pending_ring_size = max(16," not in s:
    if "self.qsa_pending_ring_size = max(8, 2 * self.qsa_compress_ratio)" in s:
        s = s.replace(
            "self.qsa_pending_ring_size = max(8, 2 * self.qsa_compress_ratio)",
            "self.qsa_pending_ring_size = max(16, 2 * self.qsa_compress_ratio + 8)",
            1,
        )
        changed += 1
    elif "self.qsa_pending_ring_size" not in s:
        s, u = sub_once(
            s,
            "        self.qsa_compress_ratio = int(qsa_compress_ratio)\n",
            "        self.qsa_compress_ratio = int(qsa_compress_ratio)\n"
            "        # Verify window can span compression group + DRAFT=4..6 tokens.\n"
            "        self.qsa_pending_ring_size = max(16, 2 * self.qsa_compress_ratio + 8)\n",
            "pool.attr",
        )
        changed += u
        s, u = sub_once(
            s,
            "        ring_slots = self.qsa_num_request_slots * self.qsa_compress_ratio\n",
            "        ring_slots = self.qsa_num_request_slots * self.qsa_pending_ring_size\n",
            "pool.ring_slots",
        )
        changed += u
        s, u = sub_once(
            s,
            "        return self._get_paged_state_buf_infos(\n            tensors,\n            self.qsa_compress_ratio,\n        )",
            "        return self._get_paged_state_buf_infos(\n            tensors,\n            self.qsa_pending_ring_size,\n        )",
            "pool.buf_infos",
        )
        changed += u
    open(p, "w", encoding="utf-8", newline="\n").write(s)

# 3) qsa_indexer.py
p = FILES["indexer"]
s = open(p, encoding="utf-8").read()
if "ring_size=metadata.token_to_kv_pool.qsa_pending_ring_size" not in s:
    s, u = sub_once(
        s,
        "            logical_positions=logical_positions,\n            compress_ratio=self.compress_ratio,\n            is_extend=is_extend,\n        )",
        "            logical_positions=logical_positions,\n            compress_ratio=self.compress_ratio,\n            ring_size=metadata.token_to_kv_pool.qsa_pending_ring_size,\n            is_extend=is_extend,\n        )",
        "indexer.pending",
    )
    changed += u
    s, u = sub_once(
        s,
        "            sequence_ids=sequence_ids,\n            compress_ratio=self.compress_ratio,\n        )",
        "            sequence_ids=sequence_ids,\n            compress_ratio=self.compress_ratio,\n            ring_size=metadata.token_to_kv_pool.qsa_pending_ring_size,\n        )",
        "indexer.group",
    )
    changed += u
    open(p, "w", encoding="utf-8", newline="\n").write(s)

# 4) qwen_sparse_attn_backend.py
p = FILES["backend"]
s = open(p, encoding="utf-8").read()
if "ring_size=self.token_to_kv_pool.qsa_pending_ring_size" not in s:
    s, u = sub_once(
        s,
        "                logical_positions=ring_logical_positions,\n                compress_ratio=self.compress_ratio,\n                is_extend=group_member_rows is not None,\n            )",
        "                logical_positions=ring_logical_positions,\n                compress_ratio=self.compress_ratio,\n                ring_size=self.token_to_kv_pool.qsa_pending_ring_size,\n                is_extend=group_member_rows is not None,\n            )",
        "backend.pending",
    )
    changed += u
    s, u = sub_once(
        s,
        "                        group_end_positions=group_positions.long(),\n                        sequence_ids=group_sequence_ids.long(),\n                        compress_ratio=self.compress_ratio,\n                    )",
        "                        group_end_positions=group_positions.long(),\n                        sequence_ids=group_sequence_ids.long(),\n                        compress_ratio=self.compress_ratio,\n                        ring_size=self.token_to_kv_pool.qsa_pending_ring_size,\n                    )",
        "backend.group",
    )
    changed += u
    s, u = sub_once(
        s,
        "                logical_positions=current_positions,\n                compress_ratio=ratio,\n                is_extend=False,\n            )",
        "                logical_positions=current_positions,\n                compress_ratio=ratio,\n                ring_size=pool.qsa_pending_ring_size,\n                is_extend=False,\n            )",
        "backend.graph_pending",
    )
    changed += u
    s, u = sub_once(
        s,
        "                sequence_ids=metadata.token_to_batch_idx.long(),\n                compress_ratio=ratio,\n            ).to(torch.int32)",
        "                sequence_ids=metadata.token_to_batch_idx.long(),\n                compress_ratio=ratio,\n                ring_size=pool.qsa_pending_ring_size,\n            ).to(torch.int32)",
        "backend.graph_group",
    )
    changed += u
    open(p, "w", encoding="utf-8", newline="\n").write(s)

# 5) graph_metadata.py
p = FILES["graph"]
s = open(p, encoding="utf-8").read()
if "RING_SIZE: tl.constexpr," not in s:
    s, u = sub_once(
        s,
        "    RATIO: tl.constexpr,\n    FULL_PAGE: tl.constexpr,  # full-KV tokens per page",
        "    RATIO: tl.constexpr,\n    RING_SIZE: tl.constexpr,\n    FULL_PAGE: tl.constexpr,  # full-KV tokens per page",
        "graph.sig",
    )
    changed += u
    s, u = sub_once(
        s,
        "        tl.store(state_slots_ptr + row, req * RATIO + (current % RATIO).to(tl.int64))\n",
        "        tl.store(state_slots_ptr + row, req * RING_SIZE + (current % RING_SIZE).to(tl.int64))\n",
        "graph.state",
    )
    changed += u
    s, u = sub_once(
        s,
        "            slot = req * RATIO + (member % RATIO).to(tl.int64)\n",
        "            slot = req * RING_SIZE + (member % RING_SIZE).to(tl.int64)\n",
        "graph.ring",
    )
    changed += u
    s, u = sub_once(
        s,
        "        RATIO=indexer.compress_ratio,\n        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,",
        "        RATIO=indexer.compress_ratio,\n        RING_SIZE=pool.qsa_pending_ring_size,\n        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,",
        "graph.launch",
    )
    changed += u
    s, u = sub_once(
        s,
        "    RATIO: tl.constexpr,\n    FULL_PAGE: tl.constexpr,\n):",
        "    RATIO: tl.constexpr,\n    RING_SIZE: tl.constexpr,\n    FULL_PAGE: tl.constexpr,\n):",
        "graph.draft_sig",
    )
    changed += u
    s, u = sub_once(
        s,
        "                MAX_PAGES,\n                RATIO,\n                FULL_PAGE,",
        "                MAX_PAGES,\n                RATIO,\n                RING_SIZE,\n                FULL_PAGE,",
        "graph.draft_call",
    )
    changed += u
    s, u = sub_once(
        s,
        "        pool.qsa_compress_ratio,\n        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,",
        "        pool.qsa_compress_ratio,\n        pool.qsa_pending_ring_size,\n        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,",
        "graph.draft_return",
    )
    changed += u
    s, u = sub_once(
        s,
        "    buffers, req_to_token, row_stride, max_pages, ratio, full_page = args\n",
        "    buffers, req_to_token, row_stride, max_pages, ratio, ring_size, full_page = args\n",
        "graph.draft_unpack",
    )
    changed += u
    s, u = sub_once(
        s,
        "        max_pages,\n        ratio,\n        full_page,\n        num_warps=1,",
        "        max_pages,\n        ratio,\n        ring_size,\n        full_page,\n        num_warps=1,",
        "graph.draft_launch",
    )
    changed += u
    open(p, "w", encoding="utf-8", newline="\n").write(s)

def verify_all_five_files(files_map=None):
    """Verify all 5 QSA ring files carry every required #51009/#54413 patch marker."""
    fmap = files_map or FILES
    required = {
        "metadata": [
            "ring_size: int = 0",
            "int(ring_size or compress_ratio)",
        ],
        "pool": [
            "self.qsa_pending_ring_size = max(16,",
            "self.qsa_pending_ring_size",
        ],
        "indexer": [
            "ring_size=metadata.token_to_kv_pool.qsa_pending_ring_size",
        ],
        "backend": [
            "ring_size=self.token_to_kv_pool.qsa_pending_ring_size",
            "ring_size=pool.qsa_pending_ring_size",
        ],
        "graph": [
            "RING_SIZE: tl.constexpr,",
            "RING_SIZE=pool.qsa_pending_ring_size,",
        ],
    }
    missing = []
    for key, markers in required.items():
        path = fmap[key]
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except OSError as exc:
            missing.append(f"{key}({path}): {exc}")
            continue
        for m in markers:
            if m not in text:
                missing.append(f"{key}({path}) missing marker: {m!r}")
    if missing:
        for item in missing:
            print(f"RING_VERIFY_FAIL: {item}", file=sys.stderr)
        return False
    return True


if not verify_all_five_files(FILES):
    sys.exit(3)

print("PATCH_RING_V10_OK" if changed > 0 else "ALREADY_PATCHED")
