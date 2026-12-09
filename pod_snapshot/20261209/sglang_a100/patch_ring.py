#!/usr/bin/env python3
"""Boot 0 pending-ring capacity patch (v8 protocol #51009/#54413).

Ring stride becomes qsa_pending_ring_size (>= 8), not compress_ratio.
Compression grouping still uses compress_ratio.
"""
import os, shutil, sys

ROOT = "/opt/sglang-venv/lib/python3.11/site-packages/sglang"
FILES = {
    "metadata": f"{ROOT}/srt/layers/attention/qsa/metadata.py",
    "indexer": f"{ROOT}/srt/layers/attention/qsa/qsa_indexer.py",
    "graph": f"{ROOT}/srt/layers/attention/qsa/graph_metadata.py",
    "backend": f"{ROOT}/srt/layers/attention/qwen_sparse_attn_backend.py",
    "pool": f"{ROOT}/srt/mem_cache/qsa_kv_pool.py",
}

def sub(s, old, new, name):
    if s.count(old) != 1:
        print(f"ANCHOR_FAIL {name}: count={s.count(old)}: {old[:80]}", file=sys.stderr)
        sys.exit(2)
    return s.replace(old, new, 1)

# metadata.py
p = FILES["metadata"]
s = open(p).read()
s = sub(s,
"""    compress_ratio: int,
    is_extend: bool,
) -> torch.Tensor:
    \"\"\"Pending-ring slot ``req_pool_idx * ratio + position % ratio`` per token.""",
"""    compress_ratio: int,
    is_extend: bool,
    ring_size: int = 0,
) -> torch.Tensor:
    \"\"\"Pending-ring slot ``req_pool_idx * ring_size + position % ring_size`` per token.""", "metadata.sig")
s = sub(s,
"""    slots = requests * compress_ratio + positions % compress_ratio
""",
"""    rs = int(ring_size or compress_ratio)
    slots = requests * rs + positions % rs
""", "metadata.slots")
s = sub(s,
"""        slots = torch.where(pending, slots, positions % compress_ratio)
""",
"""        slots = torch.where(pending, slots, positions % rs)
""", "metadata.slots_extend")
s = sub(s,
"""    compress_ratio: int,
) -> torch.Tensor:
    \"\"\"Ring slots of a planned group's members, oldest first.\"\"\"""",
"""    compress_ratio: int,
    ring_size: int = 0,
) -> torch.Tensor:
    \"\"\"Ring slots of a planned group's members, oldest first.\"\"\"""", "metadata.group_sig")
s = sub(s,
"""    return requests[:, None] * compress_ratio + positions % compress_ratio
""",
"""    rs = int(ring_size or compress_ratio)
    return requests[:, None] * rs + positions % rs
""", "metadata.group_body")
open(p, "w").write(s)

# qsa_kv_pool.py
p = FILES["pool"]
s = open(p).read()
s = sub(s,
"""        self.qsa_compress_ratio = int(qsa_compress_ratio)
""",
"""        self.qsa_compress_ratio = int(qsa_compress_ratio)
        # One verify window can span a whole compression group plus a draft token.
        # Keep at least 8 slots per request so DRAFT=4 / STEPS=3 cannot wrap.
        self.qsa_pending_ring_size = max(8, 2 * self.qsa_compress_ratio)
""", "pool.attr")
s = sub(s,
"""        ring_slots = self.qsa_num_request_slots * self.qsa_compress_ratio
""",
"""        ring_slots = self.qsa_num_request_slots * self.qsa_pending_ring_size
""", "pool.ring_slots")
s = sub(s,
"""        return self._get_paged_state_buf_infos(
            tensors,
            self.qsa_compress_ratio,
        )
""",
"""        return self._get_paged_state_buf_infos(
            tensors,
            self.qsa_pending_ring_size,
        )
""", "pool.buf_infos")
open(p, "w").write(s)

# qsa_indexer.py
p = FILES["indexer"]
s = open(p).read()
s = sub(s,
"""            logical_positions=logical_positions,
            compress_ratio=self.compress_ratio,
            is_extend=is_extend,
        )
""",
"""            logical_positions=logical_positions,
            compress_ratio=self.compress_ratio,
            ring_size=metadata.token_to_kv_pool.qsa_pending_ring_size,
            is_extend=is_extend,
        )
""", "indexer.pending")
s = sub(s,
"""            seq_ids=sequence_ids,
            compress_ratio=self.compress_ratio,
        )
""".replace("seq_ids", "sequence_ids"),
"""            sequence_ids=sequence_ids,
            compress_ratio=self.compress_ratio,
            ring_size=metadata.token_to_kv_pool.qsa_pending_ring_size,
        )
""", "indexer.group")
open(p, "w").write(s)

# qwen_sparse_attn_backend.py
p = FILES["backend"]
s = open(p).read()
s = sub(s,
"""                logical_positions=ring_logical_positions,
                compress_ratio=self.compress_ratio,
                is_extend=group_member_rows is not None,
            )
""",
"""                logical_positions=ring_logical_positions,
                compress_ratio=self.compress_ratio,
                ring_size=self.token_to_kv_pool.qsa_pending_ring_size,
                is_extend=group_member_rows is not None,
            )
""", "backend.pending")
s = sub(s,
"""                        group_end_positions=group_positions.long(),
                        sequence_ids=group_sequence_ids.long(),
                        compress_ratio=self.compress_ratio,
                    )
""",
"""                        group_end_positions=group_positions.long(),
                        sequence_ids=group_sequence_ids.long(),
                        compress_ratio=self.compress_ratio,
                        ring_size=self.token_to_kv_pool.qsa_pending_ring_size,
                    )
""", "backend.group")
s = sub(s,
"""                logical_positions=current_positions,
                compress_ratio=ratio,
                is_extend=False,
            )
""",
"""                logical_positions=current_positions,
                compress_ratio=ratio,
                ring_size=pool.qsa_pending_ring_size,
                is_extend=False,
            )
""", "backend.graph_pending")
s = sub(s,
"""            group_end_positions=current_positions,
                sequence_ids=metadata.token_to_batch_idx.long(),
                compress_ratio=ratio,
            ).to(torch.int32)
""",
"""            group_end_positions=current_positions,
                sequence_ids=metadata.token_to_batch_idx.long(),
                compress_ratio=ratio,
                ring_size=pool.qsa_pending_ring_size,
            ).to(torch.int32)
""", "backend.graph_group")
open(p, "w").write(s)

# graph_metadata.py
p = FILES["graph"]
s = open(p).read()
s = sub(s,
"""    RATIO: tl.constexpr,
    FULL_PAGE: tl.constexpr,  # full-KV tokens per page
""",
"""    RATIO: tl.constexpr,
    RING_SIZE: tl.constexpr,
    FULL_PAGE: tl.constexpr,  # full-KV tokens per page
""", "graph.sig")
s = sub(s,
"""        tl.store(state_slots_ptr + row, req * RATIO + (current % RATIO).to(tl.int64))
""",
"""        tl.store(state_slots_ptr + row, req * RING_SIZE + (current % RING_SIZE).to(tl.int64))
""", "graph.state")
s = sub(s,
"""            slot = req * RATIO + (member % RATIO).to(tl.int64)
""",
"""            slot = req * RING_SIZE + (member % RING_SIZE).to(tl.int64)
""", "graph.ring")
s = sub(s,
"""        RATIO=indexer.compress_ratio,
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
""",
"""        RATIO=indexer.compress_ratio,
        RING_SIZE=pool.qsa_pending_ring_size,
        FULL_PAGE=pool.qsa_compressed_page_size * indexer.compress_ratio,
""", "graph.launch")
s = sub(s,
"""    RATIO: tl.constexpr,
    FULL_PAGE: tl.constexpr,
):
""",
"""    RATIO: tl.constexpr,
    RING_SIZE: tl.constexpr,
    FULL_PAGE: tl.constexpr,
):
""", "graph.draft_sig")
s = sub(s,
"""                MAX_PAGES,
                RATIO,
                FULL_PAGE,
""",
"""                MAX_PAGES,
                RATIO,
                RING_SIZE,
                FULL_PAGE,
""", "graph.draft_call")
s = sub(s,
"""        pool.qsa_compress_ratio,
        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,
""",
"""        pool.qsa_compress_ratio,
        pool.qsa_pending_ring_size,
        pool.qsa_compressed_page_size * pool.qsa_compress_ratio,
""", "graph.draft_return")
s = sub(s,
"""    buffers, req_to_token, row_stride, max_pages, ratio, full_page = args
""",
"""    buffers, req_to_token, row_stride, max_pages, ratio, ring_size, full_page = args
""", "graph.draft_unpack")
s = sub(s,
"""        max_pages,
        ratio,
        full_page,
        num_warps=1,
""",
"""        max_pages,
        ratio,
        ring_size,
        full_page,
        num_warps=1,
""", "graph.draft_launch")
open(p, "w").write(s)

print("PATCH_RING_OK")
