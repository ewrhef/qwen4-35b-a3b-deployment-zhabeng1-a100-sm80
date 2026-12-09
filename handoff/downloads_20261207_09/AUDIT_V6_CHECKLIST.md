# Qwen4 Loop K=2 / A100 — 从强 AI v6 指令到 2026-12-08 04:30 的逐条审计

## 0. 一句话结论

**没有全部严格实现。** 已落地的是一套可运行的 v6 融合核 + FP8 终版配置 + 部分 FP4/Paged Prefill/Draft 共享；未闭环的是真 FA2 下的 FP4、1M Prefill、HC INT8 质量、Draft +2.2 GB、残余 BF16 清零，以及 A2/C16/8K 三条红线。

本清单只按“代码是否存在 / 是否实际接过 / 是否有实测 / 是否有 bug”四件事记账，不用“理论上应该”替代实测。

---

## 1. 七大发现逐条对账

### 发现 1：FP4 KV + SM80 解压核 + 保留 FA2

| 项 | 实际状态 |
|---|---|
| 代码 | `qwen4_sm80_ops_v6.cu`：`k_qsa_compact_slots`、`k_qsa_gather_fp4_to_bf16`、导出 `qsa_extract_fp4_to_bf16`；`qwen_sparse_attn_backend.py`：`_forward_paged_attention` 中 `float4_e2m1fn_x2` 分支，调用 `_v6_lib().qsa_extract_fp4_to_bf16`（约 L2185–2217）；`kv_cache_hook.py`：`QWEN4_SM80_FP4_FA2=1` 时跳过 `KV4 MHA expects ...` 断言（约 L357–367） |
| 已做的测试 | FP4 Boot：`health=200`、`available_gpu_mem=5.35 GB`、`max_total_num_tokens=1048576`、CPP=16384 成立；`A2=16.7 t/s`；`C16=218.5 wall / 218.9 stream`；历史 `fp4_boot2` 质量 16/16 |
| 关键缺陷 | 这次 16.7 t/s **不是真 FA2 成绩**：当时 `flash_attn` 还是 SDPA shim，服务端 `attention_backend` 日志是 `triton`；真 FA2 是 2026-12-07 20:15 才编译安装成功，**装好后没有起过一次 FP4 引擎**。`scale_mode` 在 Python 分支里硬编码为 `0`、`k_gscale/v_gscale=1.0`，**没有按你的要求做 MXFP4/NVFP4 scale 布局对拍**；`max_diff==0.0` 的离线验证未执行 |
| 状态 | **◐ 部分实现，未闭环**。16.7 t/s 不能用来判 FP4 死刑，也不能用来证明零惩罚 |

### 发现 2：单卡 forward_extend 接 `sparse_gqa_paged_prefill_triton`，干掉 `pack_qsa_prefill_kv`

| 项 | 实际状态 |
|---|---|
| 代码 | `qwen_sparse_attn_backend.py` L1710 起：`QWEN4_QSA_PAGED_PREFILL=1` 时调用 `sparse_gqa_paged_prefill_triton(q, k_pool, v_pool, slot_table, topk_indices, cu_seqlens_q, sequence_lens_tensor, scaling, max_q=...)`，然后 `_pad_extend_output` 返回 |
| 已做的测试 | 8K Prefill: `12,429.9 tok/s`（TTFT 0.659 s 口径来自报告）；未达 18K |
| 关键缺陷 | 1M 单请求仍未跑通：提交后调度线程 CPU 95% 自旋、GPU 0–3%、请求不入队；200K 文本触发 `kill_process_tree`；`CPP=16384` 单请求 OOM 79.44 GiB。**没有 32K `QWEN4_QSA_PAGED_PREFILL=1 vs 0` 的 logits 对拍，也没有四档双冷启 0/0** |
| 状态 | **◐ 部分实现，1M 未闭环**。8K 数字有，但 8K 不是 1M，不能拿 8K 代替 |

### 发现 3：`k_qsa_det_topk_v6` 2-pass BF16 / 早停 FP32 / `__syncthreads_or`

| 项 | 实际状态 |
|---|---|
| 代码 | `qwen4_sm80_ops_v6.cu`：`k_qsa_det_topk_bf16_v6`、`k_qsa_det_topk_f32_v6`；导出 `qsa_det_topk_bf16` / `qsa_det_topk_f32` |
| 已做的测试 | 离线 `v6_kernel_test_group.out`：TopK 250K `eq=True diff=0`；最终 `ALL_OK`；MoE M1/4/8 cos 0.999986/0.999987/0.999985 且 bit=True；Dense M1/M4 cos 0.999999；FP4 exact maxdiff=0；HC M1 cos 0.999977、M4 cos 0.999975 |
| 关键缺陷 | **没有 1M 端到端 TopK 计时**；没有你要求的 BS=1 Decode 0.87→0.28 ms 实测；1M 失败发生在调度线程，不等于 TopK 已过 |
| 状态 | **✅ 核实现并离线过；◐ 端到端未验** |

### 发现 4：`serve_mtp_1m.sh` 漏 `MOE_DP4A_M1=1` 与 `LD_LIBRARY_PATH`

| 项 | 实际状态 |
|---|---|
| 原始代码 | `serve_mtp_1m.sh` 只有 `QSA_TOPK_TORCH_MAX_ROWS/QSA_DECODE_TOPK_TORCH/SGLANG_*`，**没有** `MOE_DP4A_M1=1`，**没有** `LD_LIBRARY_PATH=/opt/conda/lib`；`CPP=4096`、`mamba=16` |
| 已做修复 | 2026-12-08：已在该脚本加入 `LD_LIBRARY_PATH`、`MOE_DP4A_M1=1`、`MOE_DP4A_SO=/opt/qwen4_sm80_ops_v6.so`、`QSA_DET_TOPK=1`、`QSA_DET_TOPK_SO=...v6.so`、`QWEN4_FAST_INT8_SO=...v6.so`、`QWEN4_HC_SO=...v4.so`、`QWEN4_HC_INT8_SO=...v6.so`、`QWEN4_OPS_SO=...v6.so`、`QWEN4_HC_INT8=0`、`QWEN4_QSA_PAGED_PREFILL=1`；`bash -n` 通过 |
| 关键缺陷 | **没有重新 Boot 验证**；`CPP=4096`、`mamba=16` 仍是旧值，不是强 AI 要的 `CPP=16384 + mamba=24`；`perf_mtp1m` 的 274 vs 246.7 统计假象没有重跑复现 |
| 状态 | **✅ 漏项已修（脚本级）；◐ 未 Boot 验证** |

### 发现 5：HC 宽投影无损每行 INT8

| 项 | 实际状态 |
|---|---|
| 代码 | `qwen4_fast_int8.py::quantize_hc_modules`；`qwen4_fast_int8.py` HC 入口；`hc_mix.py` `fused_hc_mix`；`hyperconnection.py` `QWEN4_HC_INT8` 分支；`qwen4_sm80_ops_v6.cu` `k_hc_down_int8` / `k_hc_up_int8_lr256` |
| 已做的测试 | 离线 HC M1 cos 0.999977、M4 cos 0.999975；端到端 `QWEN4_HC_INT8=1` 质量 **5/16**，工具调用空 `content`；`QWEN4_HC_INT8=0` + v4 BF16 质量 16/16 |
| 关键缺陷 | 你要的是“无损 INT8 + 16/16”；实际是 **HC INT8 端到端质量崩，终版被迫 HC BF16**。这是规范与实测冲突，当前没有解决，只能关闭 |
| 状态 | **❌ 未达要求（已实现但被质量门否决）** |

### 发现 6：Draft 3.40 GB 瘦身 + 共享 Target INT8 `lm_head`/`embed_tokens`

| 项 | 实际状态 |
|---|---|
| 代码 | `eagle_worker_v2.py::_share_draft_io()`：把 draft `embed_tokens`/`lm_head` 指向 target；`qwen4_fast_int8.py::_hook_mtp_cls` 对 Draft 调 `apply_all(self, allow_lm_head=False)`；`_want` 覆盖 `eh_proj`/`fc`/`fc_embedding`/`fc_hidden`；Draft 1 层 `qkv_proj/o_proj/shared_expert` 进 INT8 |
| 已做的测试 | `sglang_v6_fp8.log`：`[mtp-share] embed_tokens shared shape=(248320, 2048)`、`lm_head shared shape=(248320, 2048) q4=True`、`freed 0.96 GiB (free 19.45 -> 20.40 GiB)`；Draft load 3.40 GB；Draft 量化日志 **6 modules** |
| 关键缺陷 | 只省 **0.96 GiB**，不是 +2.2 GB；Draft 量化日志里没有 `eh_proj` 行，只有 `fc_embedding`/`fc_hidden` + 1 层的 `qkv/o/shared_expert` 4 个，**`eh_proj` 是否真正进 INT8 没有证据**；`allow_lm_head=False` 仍保留，只是随后被指针共享覆盖 |
| 状态 | **◐ 部分实现**。共享已落地；+2.2 GB 与 `eh_proj` 未闭环 |

### 发现 7：残余 `triton_poi` / `cublasLt::splitKreduce` 清零

| 项 | 实际状态 |
|---|---|
| 代码 | `qwen4_fast_int8.py::patch_mm` 拦截 `torch.mm`，覆盖 `1<=M<=4, K<=8192, N<=2048`；`qwen4_sm80_ops_v6.cu::k_bf16_linear_smallm`；`_debug_dump_bf16` 可打印剩余 BF16 2D 权重 |
| 已做的测试 | 只做了 kernel 级 cos；**没有终版 8K Prefill profiler top-15**；没有 `QWEN4_FAST_INT8_DEBUG=1` 的完整清单；没有 0.5–0.7 ms/步的实测 |
| 关键缺陷 | `patch_mm` 只覆盖 `torch.mm` 的 2D BF16，不覆盖 `cublasLt` 其他入口；`triton_poi` 是 Triton 融合层，不在 `patch_mm` 范围；残余未清零 |
| 状态 | **◐ 部分实现，未做终版 profiling** |

---

## 2. 五处 Python 改造逐条对账

| # | 强 AI 要求 | 实际代码 | 状态/缺陷 |
|---|---|---|---|
| 1 | 单卡 Paged Prefill 零打包 | `qwen_sparse_attn_backend.py` L1710–1730 | ◐ 8K 有；1M 未通 |
| 2 | SM80 FP4→BF16 + FA2，跳过 KV4 断言 | `kv_cache_hook.py` bypass；`qwen_sparse_attn_backend.py` FP4 分支；`qsa_extract_fp4_to_bf16` | ◐ 代码在；真 FA2 未 Boot；scale_mode 未对拍 |
| 3 | HC 每行 INT8，M<=8 走 v6，M>8 走 `int8_scaled_mm` | `qwen4_fast_int8.py::quantize_hc_modules`；`hc_mix.py`；`hyperconnection.py` | ❌ 质量 5/16，终版关闭 |
| 4 | Draft 瘦身/共享，残余 BF16 清零，全链路 v6.so | `eagle_worker_v2.py`；`qwen4_fast_int8.py`；`serve_v6_fp8.sh` | ◐ 共享 0.96 GiB；`eh_proj`/MoE 未全证；HC 仍 v4；残余未清零 |
| 5 | Prefill 18K–24K，MFU 35–42%，1M 7.5K–10K | 仅 8K 12,429.9；无 8K profiler；无 1M 成功 | ❌ 未达 |

---

## 3. Phase 1–4 实际执行账

### Phase 1：离线核验证

- 编译：`/opt/sglang_a100/qwen4_sm80_ops_v6.cu` → `/opt/qwen4_sm80_ops_v6.so`，CUDA 12.8 / sm_80。
- 离线测试：`v6_kernel_test_group.out` 最终 `ALL_OK`。
- TopK 250K：`eq=True diff=0`。
- MoE M1/M4/M8：cos 0.999986/0.999987/0.999985，两次调用 bit 一致。
- Dense M1/M4：cos 0.999999；FP32 lm_head cos 1.000000。
- FP4：`exact=True maxdiff=0`。
- HC M1/M4：cos 0.999977/0.999975。
- **没做**：`qsa_extract_fp4_to_bf16` 对 SGLang 官方 FP4 写入的 `max_diff==0.0`；`topk=2048` 单层 <10 µs 计时；1M TopK 计时；`perf_probe2.py` 预热修正。

### Phase 2：FP8 Boot + 计算/融合/Paged Prefill/Draft

- 启动：`serve_v6_fp8.sh`，实际用 `QWEN4_HC_INT8=0 CPP=8192 MPT=8192`。
- 结果：A2 224.4/224.5；C16 899.3 wall / 1,169.9 stream-best；8K 12,429.9；A1 156.1/161.1。
- 质量：`QWEN4_HC_INT8=0` 16/16；`QWEN4_HC_INT8=1` 5/16。
- Draft 共享：0.96 GiB。
- **没做**：`CPP=16384` 的 FP8 稳定 Boot（2.49 GB 余量不足）；`QSA_TOPK_TORCH_MAX_ROWS/QSA_DECODE_TOPK_TORCH` 的完整 A/B；四档双冷启 0/0；图文/视频双模态终版全复测；8K profiler；MFU/功耗核算。
- **脚本 bug 已修**：`serve_v6_fp8.sh` 默认 `HC_INT8=1/CPP=16384` 与实测 quality 配置不一致，已改为 `0/8192`（仍可 env 覆盖）。

### Phase 3：FP4 Boot + A/B

- 启动：`serve_v6_fp4_new.sh`，`KV=fp4_mx_block16`、`QWEN4_HC_INT8=0`、`QWEN4_SM80_FP4_FA2=1`、`CPP=16384`。
- 结果：`health=200`，`available_gpu_mem=5.35 GB`，1M+CPP=16384 启动成立；A2 **16.7**；C16 **218.5/218.9**。
- 质量：历史 `fp4_boot2` 16/16；**本轮没有在真 FA2 下复测**。
- A/B：按 98% 规则被 FP8 淘汰，但 **FP4 的 16.7 是 shim/triton 路径，不是真 FA2 路径**；这个淘汰结论不成立，需要真 FA2 重测。
- **脚本 bug 已修**：`serve_v6_fp4.sh` 原本 `HC_INT8=1 + QWEN4_HC_SO=...v6.so`，会踩 HC INT8 质量崩；已改为 `HC_INT8=0 + HC_SO=v4.so`。`serve_v6_fp4_new.sh` 本来就是 `0 + v4`。

### Phase 4：最终账本 + QAPI + DFlash2

- QAPI 曾经 `readyz=200`、公网 chat 可用；**当前引擎未运行，QAPI=503**。
- DFlash2：HF `RadixArk/Qwen4-35B-A3B-Dflash2` 真实存在；NVIDIA TensorRT Edge-LLM 表确实列了该 draft；`radixark/sglang-day0-qwen4` GitHub API 404，`c19e9c7d...` 公开 SGLang 查不到；A100 SM80 无原生 NVFP4，target 是 56 虚拟层 INT8 Loop K=2，不是官方 40 层 NVFP4。block-8 被 `_require_chain_speculation()` 拒绝，block-4 在 `qwen3_vl.py:1640` 报 `too many values to unpack`。**结论：A100 上不能照模型卡复现，不是换参数能接**。
- 其他 draft：HF 搜 `Qwen4-35B-A3B-EAGLE3/DSpark/DFlux` 均空；`-DFlash` 只返回 DFlash2 系列及衍生仓。

---

## 4. 当前代码里已知的 bug / 风险

| 编号 | 文件/位置 | 问题 | 当前处置 |
|---|---|---|---|
| B1 | `serve_mtp_1m.sh` | 原本缺 `MOE_DP4A_M1=1`、`LD_LIBRARY_PATH` | 已修，`bash -n` 过；未 Boot |
| B2 | `serve_v6_fp8.sh` | 默认 `HC_INT8=1`、`CPP=16384`，与实测 16/16 配置 `0/8192` 不一致 | 已改为 `0/8192`；未重新 Boot |
| B3 | `serve_v6_fp4.sh` | 旧脚本 `HC_INT8=1 + HC_SO=v6.so` | 已改为 `0 + v4.so`；未 Boot |
| B4 | `qwen_sparse_attn_backend.py` FP4 分支 | `scale_mode=0`、`gscale=1.0` 硬编码；未对 MXFP4/NVFP4 scale 布局对拍 | 未修；这是 FP4 真 FA2 复测前必须验的 |
| B5 | `flash_attn/__init__.py` | 旧增量包会把 SDPA shim 覆盖到真 FA2 安装上；现在真 FA2 已装，不能再覆盖 | 新包不把该文件放 payload，只放 `reference/flash_attn_sdpa_shim.py` |
| B6 | `eagle_worker_v2.py` | 共享只省 0.96 GiB，不是 +2.2 GB；Draft 量化日志 6 modules，没有 `eh_proj` 行 | 未修；需要 `QWEN4_FAST_INT8_DEBUG=1` 逐模块核对 |
| B7 | `qwen4_fast_int8.py` | `_hook_mtp_cls` 用 `allow_lm_head=False`，Draft `lm_head` 先 BF16 分配后被共享覆盖；不等于“Draft 不加载 lm_head” | 未修；需要改成加载时跳过或直接绑定 |
| B8 | `qwen4_sm80_ops_v6.cu` / HC | `k_hc_up_int8_lr256` 假设 `HC=4, HS=2048, LR=256`；wrapper 未校验 HC/HS | 未修；当前 Qwen4 固定值可用，换模型会踩 |
| B9 | 报告 | 旧报告写“Draft lm_head 共享未落地”，实际已落地 0.96 GiB | 已在本地报告修正；新包带修正版 |
| B10 | `serve_mtp_1m.sh` | `CPP=4096/mamba=16` 仍是旧值，不是 `16384/24` | 未改；改前必须确认 1M+MTP 显存 |

---

## 5. 当前实测总账

| 指标 | 目标 | 实测 | 结论 |
|---|---|---|---|
| A1 无 MTP | ≥150 | 156.1 / 161.1 | 过线 |
| A2 MTP BS=1 | ≥300 | 224.4 / 224.5 | 未达 |
| C16 | ≥1,400 | 899.3 wall / 1,169.9 stream | 未达 |
| 8K Prefill | 18K–24K | 12,429.9 | 未达 |
| 1M Prefill | 7.5K–10K | 未跑通（CPU 自旋/200K kill） | 未达 |
| 质量 | 16/16 | HC off 16/16；HC INT8 5/16 | HC INT8 未达 |
| 四档双冷启 | 0/0 | 未做终版 | 未达 |
| 图文视频 | 全通 | 未做终版全复测 | 未证 |
| QAPI | 公网 200 | 引擎未运行，503 | 当前不可用 |

---

## 6. 真 FA2 的现状（必须单列）

- 2026-12-07 20:15：`flash_attn 2.8.3` 编译成功，wheel 57,111,804 B，sha256 `1e91d1e4...b56825`。
- 已安装：`flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so`；`import flash_attn` 成功；A100 识别 `(8,0)`。
- **但是**：装好后没有重新启动过引擎；旧 FP8 日志 `attention_backend='triton'`，旧 FP4 16.7 t/s 也是 shim/triton 路径。真 FA2 的 A2/C16/8K/1M 全部是空白。
- 因此任何“FP4 在 A100 不行”“A2 封顶 224”的结论，都不能引用旧数字。

---

## 7. 结论

- 强 AI 的 7 条，**没有一条可以标“完全闭环”**：3 条只到离线核，2 条只到代码/部分 Boot，1 条被质量门否决，1 条只省 0.96 GiB。
- 真 FA2 是当前唯一还没被真正试过的大杠杆；在它上面重跑 FP4/FP8 之前，旧 A2/C16/8K 数字都不是最终结论。
- 这份清单不替任何未完成项背书。

> （注：部分内容由豆包 AI 生成）