# Qwen4-35B-A3B 单卡 A100-SXM4-80GB 部署与性能优化交接包（已去敏）

> 本交接包用于第三方 AI 代码审计、瓶颈定位与性能/显存优化验证。所有个人域名、密钥、UUID、主机名、SSH 公钥、私网 IP、网关程序标识及个人路径均已清洗或排除。

---

## 一、核心目标与硬性约束（不可妥协）

在一张 **NVIDIA A100-SXM4-80GB (SM80)** 上，用单一冻结配置实现 **Qwen4-35B-A3B** 满血生产部署，满足：

1. **Loop K=2 权重共享架构**：`SGLANG_QWEN4_LOOP_K=2`，40 个物理层展开为 56 个虚拟层（`14 QSA + 42 GDN`），LoRA 增量合并至 L12..L27。
2. **PLE 20B N-gram 表全常驻显存**：`--no-ple-offload-embedding`（`20.48 GB` FP8 常驻，不走主机内存/SSD 换页）。
3. **真实 1M 上下文 + 通过 1M Prefill**：`max_total_num_tokens >= 1,048,576` 且真实 `1,000,000` token 请求跑通。
4. **MTP 投机解码正确性**：启用 `#51009/#54413` QSA `pending ring` 修复（`RING_SIZE >= 16`），通过「MTP 贪婪 vs 无 MTP 贪婪」逐 token 等价门。
5. **质量与多模态**：`16/16` 质量测试通过（默认 thinking 与 no-think 均验）；真实图像（JPG）与视频（MP4）双模态端到端通过。
6. **四档双冷启逐位确定性**：`455 / 1797 / 4056 / 8500` token prompt，连续 48 步 `max|Δlogp| = 0`。
7. **容器安全**：cgroup v2 限制 **`memory.max = 16 GiB`, `swap.max = 0`**，要求 `oom_kill == 0`、`anon < 15 GiB`；确认运行真实 `flash_attn 2.8.3`（严禁 SDPA/Triton 假 shim）。
8. **性能冲顶目标（单配置口径）**：
   - 无 MTP 单流 `A1 >= 168 t/s`；
   - 开 MTP (3,4) 单流 `A2`：真实 prompt `285–340+ t/s`（合成 `340–390+ t/s`）；
   - 高并发聚合：`C16 >= 1,500 t/s`（若开启 SM80 FP4 KV + 稀疏 CUDA Graph：`C32/C48` 冲 `2,500–3,800 t/s` 或开 `2M` KV 池）；
   - `8K Prefill >= 16,000–25,000 tok/s`，`1M Prefill` 压缩至 `95–155 s`。

---

## 二、当前权重与运行时各模块真实精度（W8A8 满血版）

- **底座模型**：`Avesed/Qwen4-35B-A3B-INT8-W8A8`（磁盘约 `61.02 GB`）+ LoopUS K=2 适配器（`126 MB`）。
- **正常加载后的 GPU 运行精度与显存**：
  - 路由 MoE 专家（40 物理层 × 256 专家，top-8）：**INT8 W8A8**（per-channel 对称 + 每 token 动态 INT8），`32.21 GB`；
  - PLE N-gram 查找表（Layer 2）：**FP8 (`float8_e4m3fn`)** 常驻，`20.48 GB`；
  - 161 个稠密投影（GDN/QSA/Shared）+ `lm_head` + MTP 稠密：**加载期原地量化为 INT8 W8A8**（`M<=8` 走自研确定性 Group-64 `__dp4a` GEMV，`M>8` 走 `sgl_kernel.int8_scaled_mm`）；
  - HyperConnection（112 块）：**无损 BF16**（`0.68 GB`）；
  - MTP Draft 1 层 MoE：**加载期原地量化为 INT8** + `moe_dp4a`（V10 新增，从 1.61 GB 降到 ~0.81 GB）；
  - 视觉塔（27 层 ViT）+ `embed_tokens` + Router/Norm/Indexer：**BF16**。
- **V10 实测总显存**：主模型 **`55.93 GB`**（Boot 已实测通过），成功塞下 **`1,048,576` FP8 KV 池**。

---

## 三、项目完整历史与实测进度表（严格区分不同阶段口径）

| 阶段 / 版本 | 关键变量与配置状态 | 已实测真实数据 | 关键结论 / 教训 |
|---|---|---|---|
| **初始 K=2 基线** (`01_workbench_baseline_sanitized.md`) | 无 MTP、稠密 BF16、无 dp4a、`KV=699,520` | `A1=75.2 -> 78.6 t/s`，`C16=265.4 t/s`，`8K=8,833–9,195` | 带宽只吃到 28%，`fused_moe_kernel` + BF16 GEMM + HC 占主导 |
| **v6 阶段** (`02_v6_final_report_sanitized.md`) | W8A8 + `fast_int8 tier=3` + `moe_dp4a(M<=8)` + MTP(3,4) + `pack_qsa_prefill_kv` 直打 FP8 | **首次实现 `1M KV=1,048,576` + `1M Prefill 263.51s`**、`16/16` 质量、**四档 `0/0` 确定性**、`C16=1,455.7 t/s`、`A1(无MTP)=121–122`、`A2=246.7–274.0 t/s` | 证实 **W8A8 可以放进 1M KV**，但当时无真 FA2（走 shim） |
| **v7 阶段** (`03_v7_final_report_sanitized.md`, `04_postmortem_fa2_sanitized.md`) | `serve_v6_fp8.sh`，实查确认当轮为 shim/Triton，真 `flash_attn 2.8.3`（forward-only `num_splits=1`）装完后尚未重启复测 | `HC_INT8=0` 时：**`A1(无MTP)=156.1 / 161.1 t/s`**、`A2=224.5 t/s`、`C16=899.3 wall / 1,169.9 stream`、`8K=12,429.9`、`16/16 PASS`；**`HC_INT8=1` 时质量崩成 `5/16`**；FP4 KV 走 shim `16.7 t/s` | **永久禁用 `HC_INT8`**；没有真 FA2 时 FP4 KV 解压开销无法回收 |
| **V9 Boot1b 异常复盘** (`05_boot1b_index_sanitized.md`) | 容器重置后漏跑 `apply_loopus_port.py`（`LoopUS` 与 `fast_int8` 未生效），但真 `flash_attn 2.8.3` 首次实际跑通 | 主模型虚胖到 **`69.80 GB`**、`KV=185,024`，`41%` GPU 退回 BF16 GEMM；但 `prof_v8_bs1` 证实真 FA2 14 层 QSA 仅 **`0.18 ms/轮` (0.9%)**，`moe_dp4a` `M=4` 实测 **`1,302 GB/s` (`3.25 ms/轮`)** | 破除“W8A8 放不下 1M”的误判，定位 69.80 GB 源于漏钩 `qwen4_exp.py` |
| **V10 + V10.4 最新状态（当前真实进度）** | Pod 已实测部分：V10.1 热补丁下 `LoopUS` + `fast_int8` 生效，主模型恢复 **`55.93 GB`**、**`KV=1,048,576`**、`READY 95s`、`CONTRACT_ALL_PASS`；`ALG=none` 下 `1M Prefill PASS (177.2s)`、**`A1=109.4–115.2 t/s`**、`C16=580.7`、`C32=570.1`、`8K=12,831`；MTP 下 `thinking 16/16 PASS`、`no-think 15/16` | 本包全部源码已更新至 **V10.4**（尚未全量在 Pod 复测）：修复 Draft MoE `_modules` 半量化回滚（释放 `+0.76 GiB` 显存）、`hyperconnection` B 件 `group_size=None` 旁路与 `mix()` assert、`ALG=none` 摘 3 个投机 flag、`_MM_W_CACHE` 禁清空、`visual.` 保护、离线 `get_exec()` 兜底，以及全 4 项验真脚本漏洞（`verify_mtp_equiv` 假阳性/server_info 校验/flush 报错、`test_v10_kernels` MoE FP32 参考对拍、`bench_v10_all` 禁缺失 TTFT 伪造 decode 口径、`probe_fp4_kv_sm80` 10 行 GPU 对拍）；**A1 2.5ms 差异、`C16 64 vs 8`、Draft INT8 实测 1M+MTP、#51009 ring 远端闭环仍待 Pod 真实 trace 与复测定案** |

---

## 四、已证伪 / 严禁回退的死路

- **永久禁用 `QWEN4_HC_INT8=1`**：单层 cos 达 0.99998，但 56 层累计后将端到端工具调用质量从 `16/16` 打崩至 `5/16`。
- **禁用手写慢速 `qwen4_w4a8.py`**：实测 `A1=117.3 t/s`、`C16=742.9`，只省显存不提速。
- **禁用 `DFlash2`**：社区仓仅适配 40 层 NVFP4/GB300 且 QSA `pending ring` 仅支持 `draft<=4`。
- **禁止 `--enable-unified-memory`、禁止 Prefill CUDA Graph、禁止 GDN 状态压 INT8、禁止回退 Strata 路线**。

---

## 五、请校验 AI 重点审查与给出的代码级优化清单

本交接包已将全部关键 CUDA 与 Python 源码整理在 `code_to_review_and_optimize/` 下，请重点帮我们审查并给出可直接落地的优化补丁：

1. **首要诊断（尚未定案，需 Pod trace）：为什么无 MTP 单流 `A1` 在 V10.1 实测只有 `109.4–115.2 t/s` vs `v7` 的 `156.1–161.1 t/s`？（差约 `2.5–2.9 ms/step`）**
   - 已确认：`nvcc -Xptxas -v` 显示 up 核 0 spill、down`<1>` 45 regs 0 spill（H4 寄存器 spill 假说已排除）；
   - 待远端对比审查：`ALG=none` 下摘掉 3 个 spec flag 的 A/B（已在 V10.4 `k2r_v10.sh` 中修复）、V10 `hc_down/up` 核与旧核指令级耗时对比、以及 `diag_v10_ground_truth.py --profile` 实测 trace（`model_runner.py` 实际 `can_run_graph` 分支与 kernel 净时间）。
2. **SM80 CUDA Kernel 极限压榨（`code_to_review_and_optimize/cuda/qwen4_sm80_ops_v10.cu`）**
   - 审查 `M=1`、`M=4`（MTP verify）、`M=16..64`（C16/C32）下的 `moe_dp4a_smallm_forward`、`dense_dp4a_g64_fused_forward`、`k_hc_down_*`、`k_hc_up_*`、`k_hc_combine_rmsnorm_*`、`qsa_extract_fp4_to_bf16`：
     - 寄存器压力与 Occupancy、是否发生 local memory spill、`float` ↔ `bfloat16` 往返转换、向量化读写（`int4` / `uint4` / `cp.async`）、以及 C 件（`HC_GATE_FUSE=1`）的数据流安全性（`x == nrm` 假设与 `sa` 计算时机）。
3. **`humming-kernels 0.1.18`（已装在环境内）真正可落地的 SM80 W8A8 / W4A8 MoE 接法**
   - 审查 `code_to_review_and_optimize/sglang_patches/qwen4_humming_moe.py` 与 `scripts/probe_humming_sm80.py`：
   - SGLang 1.0 自带 `sglang.srt.layers.moe.moe_runner.humming` 极可能只面向 FP4/W4A16 而不是我们的 INT8 `per-channel` 权重；请分析 `humming 0.1.18` 原生 `ops` 在 SM80 上支持哪些量化格式（W8A8 / W4A8），给出兼容 `Loop K=2` 指针共享与 `0/0` 确定性的最小可跑接法，对比 Triton MoE（8K Prefill 与 C16/C32/C48）是否真有收益。
4. **SM80 FP4 KV 路线（`qsa_extract_fp4_to_bf16` + 真 `flash_attn 2.8.3` / `flashinfer 0.7.4` `qsa_sparse_paged_attention`）**
   - 审查 `code_to_review_and_optimize/sglang_patches/kv_cache_hook.py` 与 `qwen_sparse_attn_backend.py` 中 FP4 量化/解包分支及 `scale_mode` 语义，确认能否在真 `flash_attn 2.8.3` 下以近零开销把 KV 池从 1M 翻倍（用于 `1M + C32/C48` 或 `2M`），并保持 `16/16` 质量与 `0/0` 确定性。
5. **正确性与确定性漏洞排查**
   - 重点查验 `scripts/patch_ring_v10.py`、`sglang_patches/qwen_sparse_attn_backend.py`、`sglang_patches/qsa_indexer.py` 对上游 `#51009/#54413` QSA `pending ring` 的修补是否完全闭环（尤其 `STEPS=3/4/5`、`DRAFT=4/5/6` 与长上下文 cross-group boundary）。

---

## 六、目录索引

- `00_HANDOFF_BRIEF.md`：本总览与审查问题清单
- `01_ENV_AND_MODEL_SPECS.md`：去敏后的硬件、软件栈版本与模型结构参数
- `REDACTION_AUDIT.txt`：去敏规则清单与零泄漏自动校验报告
- `history_reports/`：历次版本实测台账、v6/v7 终报、FA2 复盘、Boot1b 尸检及模型 `config.json`
- `code_to_review_and_optimize/`：
  - `cuda/`：`qwen4_sm80_ops_v10.cu`（含全部算子的完整源码）
  - `sglang_patches/`：13 个核心 SGLang Python 补丁模块
  - `moe_configs/`：Triton MoE A100 JSON 配置样例
  - `scripts/`：启动脚本、Ring/LoopUS 补丁器、探针、Autotune、质量/等价性/基准测试脚本
