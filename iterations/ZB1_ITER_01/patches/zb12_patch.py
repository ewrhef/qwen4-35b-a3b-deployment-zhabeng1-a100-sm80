#!/usr/bin/env python3
"""ZB1 v1.2 源码修复（基于 12/09 从生产 Pod 拉回的真实文件逐行核对后写的精确替换）。

用法:  python zb12_patch.py <ring|tokmaphead|humming|plefp8|check> [--revert]
  ring        修 QSA pending ring 步长不一致（生产 bug）+ 放开 draft>4（需 QWEN4_QSA_ALLOW_WIDE_DRAFT=1）
  tokmaphead  修 FR-Spec 词表裁剪时 TIER>=1 INT8 lm_head 的 scale 不跟着裁（tokmap16k/32k 起不来）
  humming     humming-kernels 0.1.20 要求 MoE GEMM 前向带 gemm_type（T15 SMOKE FAIL）
  check       只检查三处补丁当前是否已打、源文件是否与预期一致，不改任何东西

规则：
- 每处替换都断言“原文恰好出现 1 次”，不符就整项放弃（不做模糊匹配，不改错地方）
- 改前备份为 <文件>.bak.zb12_<名>；改后 py_compile，失败自动还原
- 幂等：已打过（找到 ZB12 标记）直接跳过
- --revert 用备份还原
"""
import os
import py_compile
import shutil
import sys

SP = os.environ.get("ZB12_SGLANG_DIR", "/opt/sglang-venv/lib/python3.11/site-packages/sglang")
BACKEND = f"{SP}/srt/layers/attention/qwen_sparse_attn_backend.py"
EAGLE = f"{SP}/srt/speculative/eagle_worker_v2.py"
HUMMING = f"{SP}/srt/models/qwen4_humming_moe.py"


def _fail(msg):
    print(f"[ZB12-FAIL] {msg}", flush=True)
    sys.exit(2)


def _apply(path, tag, edits, footer=""):
    """edits: [(old, new), ...]，每个 old 必须恰好出现 1 次。"""
    if not os.path.exists(path):
        _fail(f"{tag}: 找不到 {path}")
    src = open(path, encoding="utf-8").read()
    mark = f"ZB12_{tag.upper()}"
    if mark in src:
        print(f"[ZB12] {tag}: 已打过（找到 {mark}），跳过", flush=True)
        return
    out = src
    for i, (old, new) in enumerate(edits):
        n = out.count(old)
        if n != 1:
            _fail(f"{tag}: 第 {i + 1} 处原文出现 {n} 次（应为 1），源码与 12/09 生产版本不一致，整项放弃，未改任何文件")
        out = out.replace(old, new)
    out += f"\n# >>> {mark}\n{footer}# <<< {mark}\n"
    bak = f"{path}.bak.zb12_{tag}"
    shutil.copyfile(path, bak)
    open(path, "w", encoding="utf-8").write(out)
    try:
        py_compile.compile(path, doraise=True)
    except Exception as e:
        shutil.copyfile(bak, path)
        _fail(f"{tag}: 语法检查失败，已还原：{e}")
    print(f"[ZB12] {tag}: OK，{len(edits)} 处替换，备份 {bak}", flush=True)


def _revert(path, tag):
    bak = f"{path}.bak.zb12_{tag}"
    if not os.path.exists(bak):
        print(f"[ZB12] {tag}: 无备份，无需还原", flush=True)
        return
    shutil.copyfile(bak, path)
    print(f"[ZB12] {tag}: 已还原 {path}", flush=True)


# ---------------------------------------------------------------------------
# 1) ring：生产 bug。qsa_kv_pool / metadata / qsa_indexer / graph_metadata 已经是
#    V10 ring 版（ring_size=16，buffer 按 16 步长分配），而 qwen_sparse_attn_backend.py
#    被 V6 补丁覆盖回旧版，4 个调用点没传 ring_size → 走默认 rs=compress_ratio=4。
#    结果：eager 路径（prefill/extend、部分 decode 元数据）按步长 4 写/读 pending ring，
#    CUDA graph 路径按步长 16 读/写 → 每次 prefill 后第一个压缩组的 index key 用了错的成员，
#    并发时请求 r 的步长 4 槽位与请求 r//4 的步长 16 区域重叠，互相覆盖。
#    修法与 V10 原版一致：4 处都传 self.token_to_kv_pool.qsa_pending_ring_size。
#    另把 V11.1 的 wide-draft 闸门搬过来（默认关；QWEN4_QSA_ALLOW_WIDE_DRAFT=1 且 ring>=draft+ratio 才放行）。
# ---------------------------------------------------------------------------
RS = "ring_size=self.token_to_kv_pool.qsa_pending_ring_size,  # ZB12_RING"
RING_EDITS = [
    (
        "                logical_positions=ring_logical_positions,\n"
        "                compress_ratio=self.compress_ratio,\n"
        "                is_extend=group_member_rows is not None,\n",
        "                logical_positions=ring_logical_positions,\n"
        "                compress_ratio=self.compress_ratio,\n"
        f"                {RS}\n"
        "                is_extend=group_member_rows is not None,\n",
    ),
    (
        "                        sequence_ids=group_sequence_ids.long(),\n"
        "                        compress_ratio=self.compress_ratio,\n"
        "                    )\n",
        "                        sequence_ids=group_sequence_ids.long(),\n"
        "                        compress_ratio=self.compress_ratio,\n"
        f"                        {RS}\n"
        "                    )\n",
    ),
    (
        "                logical_positions=current_positions,\n"
        "                compress_ratio=ratio,\n"
        "                is_extend=False,\n",
        "                logical_positions=current_positions,\n"
        "                compress_ratio=ratio,\n"
        f"                {RS}\n"
        "                is_extend=False,\n",
    ),
    (
        "                sequence_ids=metadata.token_to_batch_idx.long(),\n"
        "                compress_ratio=ratio,\n"
        "            ).to(torch.int32)\n",
        "                sequence_ids=metadata.token_to_batch_idx.long(),\n"
        "                compress_ratio=ratio,\n"
        f"                {RS}\n"
        "            ).to(torch.int32)\n",
    ),
    (
        "        draft_tokens = int(getattr(spec_info, \"draft_token_num\", 0) or 0)\n"
        "        if draft_tokens > self.compress_ratio:\n",
        "        draft_tokens = int(getattr(spec_info, \"draft_token_num\", 0) or 0)\n"
        "        _zb12_rs = int(getattr(getattr(self, \"token_to_kv_pool\", None), \"qsa_pending_ring_size\", 0) or 0)\n"
        "        _zb12_wide = os.environ.get(\"QWEN4_QSA_ALLOW_WIDE_DRAFT\", \"0\") == \"1\" and _zb12_rs >= draft_tokens + self.compress_ratio\n"
        "        if draft_tokens > self.compress_ratio and not _zb12_wide:  # ZB12_RING wide-draft gate\n",
    ),
]
RING_FOOTER = (
    "print('[ZB1-ACTIVE] zb12ring ring_size passed at 4 sites; wide_draft=' + "
    "os.environ.get('QWEN4_QSA_ALLOW_WIDE_DRAFT', '0'), flush=True)\n"
)

# ---------------------------------------------------------------------------
# 2) tokmaphead：TIER>=1 时 fast_int8 把 target lm_head 原地量化成 INT8（每行一个 fp32 scale，
#    存在 module._ws_f32，248320 行）。FR-Spec 只把 weight 按 hot_token_id 裁成 16K/32K 行，
#    scale 没跟着裁 → int8_scaled_mm 报 “size of scales_b is not matched”。
#    修法：target head 是 INT8 时，按 hot 行把 weight 和 scale 一起取出，反量化成 BF16 交给草稿
#    （64MB/128MB，草稿 head 走普通 BF16 路径，不再有 INT8 状态要同步；反量化 = INT8 本身表示的值，不损精度）。
#    草稿 lm_head 若和 target 是同一个 module 对象，直接报错（继续会把 target 词表也裁掉）。
# ---------------------------------------------------------------------------
TOK_OLD = (
    "            if self.hot_token_id is not None and head is not None:\n"
    "                head = head.clone()\n"
    "                self.hot_token_id = self.hot_token_id.to(head.device)\n"
    "                head.data = head.data[self.hot_token_id]\n"
    "\n"
    "            # Share the embedding and lm_head\n"
    "            self.draft_runner.model.set_embed_and_head(embed, head)\n"
    "            maybe_share_target_lm_head()\n"
)
TOK_NEW = (
    "            _zb12_dequant = False  # ZB12_TOKMAPHEAD\n"
    "            if self.hot_token_id is not None and head is not None:\n"
    "                self.hot_token_id = self.hot_token_id.to(head.device)\n"
    "                _zb12_ws = getattr(target_lm_head, \"_ws_f32\", None) if target_lm_head is not None else None\n"
    "                if (\n"
    "                    head.dtype == torch.int8\n"
    "                    and _zb12_ws is not None\n"
    "                    and _zb12_ws.dim() == 1\n"
    "                    and _zb12_ws.numel() == head.shape[0]\n"
    "                ):\n"
    "                    _zb12_rows = head.data.index_select(0, self.hot_token_id).float()\n"
    "                    _zb12_rows.mul_(_zb12_ws.index_select(0, self.hot_token_id).float().unsqueeze(1))\n"
    "                    head = torch.nn.Parameter(_zb12_rows.to(torch.bfloat16).contiguous(), requires_grad=False)\n"
    "                    del _zb12_rows\n"
    "                    _zb12_dequant = True\n"
    "                elif head.dtype == torch.int8:\n"
    "                    raise RuntimeError(\n"
    "                        \"[ZB12] target lm_head is int8 but its row scales are missing/mismatched; \"\n"
    "                        \"cannot slice for --speculative-token-map\"\n"
    "                    )\n"
    "                else:\n"
    "                    head = head.clone()\n"
    "                    head.data = head.data[self.hot_token_id]\n"
    "\n"
    "            # Share the embedding and lm_head\n"
    "            self.draft_runner.model.set_embed_and_head(embed, head)\n"
    "            maybe_share_target_lm_head()\n"
    "            if _zb12_dequant:\n"
    "                _zb12_dl = getattr(self.draft_runner.model, \"lm_head\", None)\n"
    "                if _zb12_dl is not None and _zb12_dl is target_lm_head:\n"
    "                    raise RuntimeError(\"[ZB12] draft lm_head is the target lm_head module; slicing would corrupt the target\")\n"
    "                if _zb12_dl is not None:\n"
    "                    if getattr(_zb12_dl, \"_q4_int8\", False):\n"
    "                        _zb12_dl._q4_int8 = False\n"
    "                    for _zb12_a in (\"_q4_buf\", \"_q4_buf_f32\", \"_ws_f32\", \"_ws_bf16\"):\n"
    "                        if hasattr(_zb12_dl, _zb12_a):\n"
    "                            delattr(_zb12_dl, _zb12_a)\n"
    "                    _zb12_w = getattr(_zb12_dl, \"weight\", None)\n"
    "                    if _zb12_w is not None and (\n"
    "                        _zb12_w.dtype != torch.bfloat16 or _zb12_w.shape[0] != self.hot_token_id.numel()\n"
    "                    ):\n"
    "                        raise RuntimeError(\n"
    "                            f\"[ZB12] draft lm_head after set_embed_and_head is {_zb12_w.dtype} {tuple(_zb12_w.shape)}, \"\n"
    "                            f\"expected bf16 [{self.hot_token_id.numel()}, K]\"\n"
    "                        )\n"
    "                print(\n"
    "                    f\"[ZB1-ACTIVE] tokmaphead dequant int8 lm_head -> bf16 hot vocab {self.hot_token_id.numel()}\",\n"
    "                    flush=True,\n"
    "                )\n"
)

# ---------------------------------------------------------------------------
# 3) humming：0.1.20 的 MoE HummingLayer 前向要求 gemm_type（报 “gemm_type must be specify
#    for MoE GEMM”）。init 那边已经按签名传了；前向这边原代码没传。
#    修法：前向签名里有 gemm_type 就直接传 "indexed"；签名里没有（**kwargs 形式）就先按原样调，
#    若报错信息提到 gemm_type 再带上重试一次，并记住，之后每次都带。同时把真实签名打进日志，
#    还不过的话证据就在 patches_applied/humming.txt 里。
# ---------------------------------------------------------------------------
HUM_OLD = (
    "    if \"top_k\" in pnames:\n"
    "        kw[\"top_k\"] = top_k\n"
    "    return hl(x, **kw)\n"
)
HUM_NEW = (
    "    if \"top_k\" in pnames:\n"
    "        kw[\"top_k\"] = top_k\n"
    "    if \"gemm_type\" in pnames or getattr(hl, \"_zb12_need_gemm_type\", False):  # ZB12_HUMMING\n"
    "        kw[\"gemm_type\"] = \"indexed\"\n"
    "    if not getattr(hl, \"_zb12_sig_logged\", False):\n"
    "        hl._zb12_sig_logged = True\n"
    "        logger.info(\"[ZB12-HUMMING] forward%s init%s kw=%s\", sig, inspect.signature(type(hl).__init__), sorted(kw))\n"
    "    try:\n"
    "        return hl(x, **kw)\n"
    "    except Exception as _zb12_e:\n"
    "        if \"gemm_type\" in str(_zb12_e) and \"gemm_type\" not in kw:\n"
    "            kw[\"gemm_type\"] = \"indexed\"\n"
    "            _zb12_out = hl(x, **kw)\n"
    "            hl._zb12_need_gemm_type = True\n"
    "            logger.info(\"[ZB12-HUMMING] retried with gemm_type=indexed: OK\")\n"
    "            return _zb12_out\n"
    "        raise\n"
)

# ---------------------------------------------------------------------------
# 4) plefp8：PLE file 后端在 A100 起不来的真正原因（取证：GPU 属性 88=1、开源驱动 HMM，硬件支持；
#    报错 “type fp8e4nv not supported in this architecture”）。qwen4_exp.py 的 PLE gather kernel 把
#    表指针转成 tl.float8e4nv，Triton 在 sm_80 上不支持这个类型。修法：按 uint8 读，用位运算把 e4m3fn
#    精确还原成 fp32 再转 bf16（与原 .to(bf16) 数值完全相同，不加 scale，语义不变）。只在 is_fp8 分支生效。
# ---------------------------------------------------------------------------
PLE_OLD = (
    "    if is_fp8:\n"
    "        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))\n"
    "    else:\n"
    "        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))\n"
    "    values = tl.load(\n"
    "        weight_ptr + local_idx * embedding_dim + offsets,\n"
    "        mask=mask,\n"
    "        other=0.0,\n"
    "    ).to(tl.bfloat16)\n"
)
PLE_NEW = (
    "    if is_fp8:  # ZB12_PLEFP8: sm_80 has no fp8e4nv in Triton; decode e4m3fn bits exactly\n"
    "        u8_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))\n"
    "        b = tl.load(u8_ptr + local_idx * embedding_dim + offsets, mask=mask, other=0).to(tl.int32)\n"
    "        sign = (b >> 7) & 1\n"
    "        expo = (b >> 3) & 15\n"
    "        mant = b & 7\n"
    "        normal = ((sign << 31) | ((expo + 120) << 23) | (mant << 20)).to(tl.float32, bitcast=True)\n"
    "        sub = mant.to(tl.float32) * 0.001953125\n"
    "        sub = tl.where(sign == 1, -sub, sub)\n"
    "        values = tl.where(expo == 0, sub, normal).to(tl.bfloat16)\n"
    "    else:\n"
    "        weight_ptr = weight_ptr.to(tl.int64).to(tl.pointer_type(tl.bfloat16))\n"
    "        values = tl.load(\n"
    "            weight_ptr + local_idx * embedding_dim + offsets,\n"
    "            mask=mask,\n"
    "            other=0.0,\n"
    "        ).to(tl.bfloat16)\n"
)
QWEN4 = f"{SP}/srt/models/qwen4_exp.py"


def main():
    if len(sys.argv) < 2:
        _fail("用法: zb12_patch.py <ring|tokmaphead|humming|plefp8|check> [--revert]")
    what, revert = sys.argv[1], "--revert" in sys.argv
    table = {
        "ring": (BACKEND, RING_EDITS, RING_FOOTER),
        "tokmaphead": (EAGLE, [(TOK_OLD, TOK_NEW)], ""),
        "humming": (HUMMING, [(HUM_OLD, HUM_NEW)], ""),
        "plefp8": (QWEN4, [(PLE_OLD, PLE_NEW)], "print('[ZB1-ACTIVE] plefp8 uint8 e4m3 decode', flush=True)\n"),
    }
    if what == "check":
        for tag, (path, edits, _) in table.items():
            s = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
            applied = f"ZB12_{tag.upper()}" in s
            ok = applied or all(s.count(o) == 1 for o, _ in edits)
            print(f"[ZB12-CHECK] {tag}: {'APPLIED' if applied else ('APPLICABLE' if ok else 'MISMATCH')}  {path}")
        return
    if what not in table:
        _fail(f"未知项 {what}")
    path, edits, footer = table[what]
    if revert:
        _revert(path, what)
    else:
        _apply(path, what, edits, footer)


if __name__ == "__main__":
    main()
