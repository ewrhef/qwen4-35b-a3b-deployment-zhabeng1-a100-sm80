# Qwen4-35B-A3B 单卡 A100-SXM4-80GB · V11.1 实事求是极致调优作战手册

> **新接手执行 Agent 必读顺序**：先看 [01_NEW_AGENT_ACCESS_AND_OPS.md](01_NEW_AGENT_ACCESS_AND_OPS.md) 拿齐**全部端点规范 / 持久化凭证文件路径 / 隧道恢复 / 模型镜像 / `c93e56b` MTP 热替换命令**；再按本手册 **Step 1 → Step 5 真实测量纪律** 推进。
> 本包为 **V11.1 修订包 (`DELTA_V11_1_20261208`)**：完全继承 V10.4 + V10.5（Codex 独立验真与事务回滚）+ V11（蚂蚁 Humming SM80 接入），并在两轮严格技术交叉审计与 2026-12-08/09 实时全网核查后，**清零全部事实/口径/脱敏瑕疵**，新增 **A2 四连击加速工具（含官方 `main` 最新 `c93e56b88723044caa5fb44d752795e41f7a0cc8` MTP 权重流式热替换）** 与 **节点级 `nsys --cuda-graph-trace=node` + `--enable-profile-cuda-graph` 诊断链**。

---

## 零、硬件、容器约束、软件栈与真实架构规格

### 1. 计算硬件与容器约束（来自 `docs/01_ENV_AND_MODEL_SPECS.md`）

| 项 | 精确规格 | 工程硬约束 |
|---|---|---|
| **GPU** | 单卡 `NVIDIA A100-SXM4-80GB` (`sm_80`, Compute Capability `8.0`) | **无原生 FP8/FP4 Tensor Core，也无 Hopper/Blackwell (`sm_90+`) 的 PDL 硬件特性** |
| **显存与带宽** | `80 GiB` (`81,920 MiB`) HBM2e，理论带宽 `2,039 GB/s` | Decode BS=1 受限于 **HBM 带宽 + 56 层约 700 次 kernel 发射固定延迟** |
| **算力与频率** | FP16/BF16 Tensor Core `312 TFLOPS`；INT8 Tensor Core `624 TOPS`；SM 锁频 `1410 MHz` | 624 TOPS INT8 主要服务于 **大 M Prefill 与高并发 C16/C32**，不改善 BS=1 |
| **容器内存 cgroup v2** | **`memory.max = 16 GiB`, `swap.max = 0`** | 主机匿名页 `anon` 超 16 GiB 立即被 OOM-Kill → **20.48 GB PLE 绝不可卸载到 CPU RAM！** |
| **存储挂载与网关** | `/opt` 为临时容器层（重置会清空）；`/data` 为 30 GB 持久化卷；公网网关 `/opt/qapi_zh.new` + Cloudflare Tunnel | 所有凭证文件、快照、JIT 缓存、路由表必须落 `/data` 防重置（严禁脚本内硬编码明文密钥/域名） |

### 2. 软件栈与 ABI 风险说明（Pod 实测快照）

- Driver `595.91.07` | Runtime CUDA `13.2` | `nvcc 12.8 (V12.8.61)` | Python `3.11` (`/opt/sglang-venv`)
- `torch==2.14.1` | `triton==3.8.0` | `sglang==1.0.0` | `sglang-kernel==0.4.11` | `flashinfer-python==0.7.4`
- `flash_attn==2.8.3`（源码裁剪编译 forward-only，`num_splits=1`，后向 stub） | **`humming-kernels==0.1.18`**（可按需升级） | `transformers==5.19.0` | `sgl-flash-mla==1.0.5`
- **已知 ABI 工程妥协说明（复现必读）**：当前镜像 `torch` 编译依赖的 Runtime CUDA 主版本与主机 `nvcc 12.8` 不一致，`payload/sp/torch/utils/cpp_extension.py` 将 `_check_cuda_version()` 的主版本校验从 `RuntimeError` 降级为 `logger.warning` 以打通 FlashInfer / FA2 / Humming 编译。这在当前容器环境下已验证可用，但**属于非标准 ABI 兼容性妥协**；若迁移到新环境重建，优先对齐 CUDA Runtime 与 `nvcc` 版本，并在升级驱动/PyTorch 后重跑全部 CUDA 契约测试。

### 3. Loop K=2 物理拓扑与显存账（已修正物理层数！）

- **精确层拓扑**（源自 `docs/07_model_config.json` 与 `qwen4_loopus_port.py`）：
  - **40 个物理层**：`12 前缀层 (L0..L11)` + `16 核心层 (L12..L27)` + `12 尾随层 (L28..L39)`；
  - **Loop K=2 展开为 56 个虚拟层**：`12 + 2×16 + 12 = 56` 虚拟层（含 **`14 QSA` + `42 GDN`**，42 层 GDN 占虚拟层深度的 75%），每轮循环的 KV 与 GDN 状态各自独立互不覆写。
  - Core LoRA（`loopus_adapter.pt`, `126 MB`）仅合入核心 L12..L27 的 `shared_expert` / `linear_attn` / `self_attn`，**不触碰 256 个路由 MoE 专家**。

| 组件 | 精度与结构 | 显存 / 单步访存说明 |
|---|---|---|
| **路由 MoE 专家 (256 专家, topk=8, I=512)** | INT8 per-channel | W8A8 物理 `32.275 GB`，K=2 展开 56 pass 单步仅占 **`1.41 GB` (`~31%`)**；切 4-bit 只省单步总字节 `~15%`，**主要价值是省 `~16 GB` 显存做扩容** |
| **FP8 PLE N-gram Embedding** | `F8_E4M3` (`ple_layer_ids=[2]`, `base=10,000,000`, `dim=2048`) | **常驻 VRAM `20.48 GB`**（`--no-ple-offload-embedding`，已无 8-bit 压缩空间） |
| **Dense 骨干 + `lm_head`** | 161 个 Dense 线性层（42 GDN + 14 QSA + shared，共约 `~3.16 GB/步` 含状态/HC）+ `lm_head` | `fast_int8 tier=3` 原地 INT8 后主模型整体 **`55.93 GB`**，单步总搬运从 `7.58 GB` 降至 `~4.57 GB` |
| **HC 超连接 (`hc_count=4, lr=256`)** | **必须保持 BF16 无损 (`0.686 GB`)** | 开 `HC_INT8=1` 会让 16 题质量门跌至 `5/16`（永久禁用） |
| **ViT 视觉塔 (27 层)** | **保持 BF16** | 支持真实 JPG + MP4 多模态，`_want("visual.") == False` |
| **1M KV Pool + Mamba SSM + Draft** | 14 QSA (`fp8_e5m2` 或备选 `fp4_e2m1`) + 42 GDN (`bfloat16`) + 1 层 MTP | FP8 1M KV `~15 GB`；Draft BF16 `3.40 GB` / Draft INT8 `~2.64 GB`（省 `~0.76 GiB`） |

---

## 一、明确的任务目标、架构裁决点与非虚标预期指标

### 1. Tier 1 硬红线（任一项 FAIL 禁止宣布完成；所有项必须在最终冻结配置下复测）
1. **架构死守 Loop K=2**：`SGLANG_QWEN4_LOOP_K=2`，`40` 物理层展开 `56` 虚拟层（`14 QSA + 42 GDN`），`[LoopUS] installed: K=2` + `[fast_int8] tier=3 quantized`。
2. **PLE 常驻显存**：`20.48 GB` FP8 PLE 禁止卸载到 CPU 内存（`--no-ple-offload-embedding`）。
3. **1M 上下文 + 真 1,000,000 Prefill PASS**：`max_total_num_tokens >= 1,048,576` 且真实 1M token 请求端到端无 OOM 通过。
4. **`#51009/#54413` QSA Ring 5 文件闭环 + 严格 MTP 等价门**：
   - 经 `patch_ring_v10.py` 的 `verify_all_five_files()` 验证全部 5 个 SGLang QSA 文件均生效；
   - 无 MTP 参考服务与带 MTP 候选服务均经 `/get_server_info` 身份核实；
   - `verify_mtp_equiv.py` 必须拿到**非空完整 output token IDs** 且 `exact_text == True` 且 `first_diff is None`。
5. **全量质量与多模态**：`run_quality_16.py`（thinking `16/16`）+ `run_quality_16_nothink.py`（保留原始记录）+ `multimodal_verify.py`（真实 JPG + MP4）。
6. **确定性审计与配置模式拍板**：
   - **架构拍板点（需由项目负责人拍板）**：线上采用 **双档分治**（生产档 `serve_v11_humming_prod.sh` 开 `RADIX_CACHE=1` 降多轮 TTFT；确定性审计档 `serve_v11_humming_det.sh` 关 Radix + 开 `--enable-deterministic-inference` 验证 `455 / 1797 / 4056 / 8500` 四档双冷启逐位 `0/0`），还是要求 **单一冻结配置** 下全线满足所有门禁（若需单一冻结配置同时过 0/0，需统一设为 `RADIX_CACHE=0` + `DET` 或实测 FlashInfer/Triton 确定性）。
7. **资源、真算子与安全规范**：`oom_kill == 0`、`anon < 15 GiB`、确认真 `flash_attn 2.8.3`（禁 shim）、公网 QAPI (`verify_qapi_public.py`) 全通、全脚本零硬编码密钥/公钥/域名。

### 2. Tier 2 优化目标（明确区分“历史已测 vs 待真机验证目标”，绝不虚标）

| 指标 | 同口径历史最高 / V10.1 现状 | V11.1 待测冲刺目标（**非保底承诺，以 Pod 实测为准**） | 核心决定因素 |
|---|---|---|---|
| **A1（无 MTP 512）** | v7 `156–161` / V10.1 `109.4–115.2` | **查明 3ms 回归后追平 `156–168+ t/s`** | **优先看 `nsys` 抓回的回归点 + 减 launch 融合**（不是 MoE 换核或 4-bit） |
| **A2（MTP 线上主指标）** | v6 `246.7–274.0` / v7 `224.5` | **先用 `c93e56b` 新 MTP + Graph/IndexShare 冲 `280–340+ t/s`** | **新 MTP 接受率 + Draft/PostVerify Graph + 放开 `DRAFT=5/6` A/B** |
| **C16（16 并发）** | v6 MTP `1,455.7` / Boot1b MTP `935.0` / V10.1 无 MTP `580.7` | **同口径 A/B 测清 `MAX_M` 拐点 + Humming 大 M 实测上限** | 严格区分有/无 MTP 口径，禁止跨口径误判 |
| **8K Prefill（无 MTP）** | v7 `12,430` / V10.1 `12,831` | **`16,000–20,000+ tok/s`** | Prefill 43.2% 在 MoE → **Humming SM80 主场** |
| **1M Prefill** | v6(MTP) `263.51s (3,795)` / v6(no-MTP) `~233.6s (4,280)` / V10.1(no-MTP) `177.2s (5,642)` | **同口径（均 no-MTP 或均 MTP）再压 15%–30%** | 严禁 MTP 与 no-MTP 混比；先测 Humming 大 M |
| **Peak 显存扩容 (`W4A8` / `FP4 KV`)** | 80 GiB 刀锋线（`56.69 MiB` 余） | **解锁 `MRR=32` 高并发或 `2M` 上下文** | 仅作**显存扩容路线**，不作为 A1 提速路线 |

---

## 二、真实执行优先级（V11.1 五步纪律流程 — 彻底放弃拍脑袋改路线）

> **核心教训（来自 V10.1 复盘）**：Day 1 与 V10.1 五组 A/B 全部钉在 `105–110 t/s`、`700 launches/step`、字节砍 40% 耗时不变——证明 **BS=1 的主矛盾是每步固定延迟（回归 + ~700 次发射），不是路由 MoE 字节**；同时 v6 (`A1=122, A2=274`) vs v7 (`A1=161, A2=224`) 证明 **A1 和 A2 并不同步涨跌**。因此严格按下面 5 步走，**用真机实测决定留谁砍谁**：

### Step 1（最高优先级，先抓证据）：节点级 `nsys` + `--enable-profile-cuda-graph`
- **为什么不能只看 `cudaGraphLaunch` 计数**：`diag_v10_ground_truth.py` / `diag_v11_profiler.py` 抓到的 PyTorch Profiler 默认不穿透展开 Graph 内部节点，因此 Day 1 留下的“Graph 有没有真正回放、2.5–3ms 回归出在哪个核、Draft/Verify 间有多少间隙”必须用 **`nsys --cuda-graph-trace=node`** 定罪。
- **执行命令**：
  ```bash
  # 1) 节点级 nsys 分别抓 无MTP(BS=1) 与 有MTP(A2)
  TAG=a1_nomtp ALG=none MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh
  TAG=a2_mtp   ALG=NEXTN MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh
  # 2) 同时服务侧开启 SGLang Graph capture profiler + 模块 10 桶拆分
  PROFILE_CUDA_GRAPH=1 bash /opt/sglang_a100/serve_v11_humming_prod.sh
  /opt/sglang-venv/bin/python /opt/sglang_a100/diag_v11_profiler.py --profile --bs 1 --steps 5
  ```

### Step 2（线上主指标 A2 性价比第一梯队，全部排在 4-bit 之前）：A2 四连击
1. **热替换官方 `main` 最新 `c93e56b88723044caa5fb44d752795e41f7a0cc8` 新版 MTP 权重（零损主模型、仅换 `mtp.*`）**：
   - 上游事实：Hugging Face `Qwen/Qwen4-35B-A3B` 当前 `main` HEAD 为 **`c93e56b88723044caa5fb44d752795e41f7a0cc8`**（`2026-12-08 06:25 UTC`，前一提交为同仓库 `e45bb95`），主模型权重不动、只更新 MTP 模块以提升投机解码接受率与生成速度。
   - **安全校验与流式机制**：`--dry-run` 会做本地 vs 远端 `mtp.*` 逐张量 SHA256 比对——**若完全一致则自动跳过该项 A/B**（`SKIP_AB_IDENTICAL`）；若不一致则流式拉取含 `mtp.*` 的分片并将每个下载分片的 SHA256 记录进回执 `mtp_swap_receipt.json`，原 INT8 分片零改动、可 `--rollback`。
   - **换权重后硬要求**：由于官方 MTP 训在 40 层（K=1）而非 Loop K=2，换完后**必须实测 accept length、A2 吞吐，并严格通过 `verify_mtp_equiv.py`**！
     ```bash
     /opt/sglang-venv/bin/python /opt/sglang_a100/update_mtp_weights_v11_1.py --dry-run
     /opt/sglang-venv/bin/python /opt/sglang_a100/update_mtp_weights_v11_1.py
     ```
2. **开启 SGLang 1.0.0 内建 `EaglePostVerifyGraphs` 与 `QSAMTPSharedSparseIndices`**：
   - 在 `k2r_v11.sh` 中已做好环境变量直通：
     - `EAGLE_POST_VERIFY_GRAPH=1`（设置 `SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH=1`，见 `eagle_worker_v2.py:1545`）；
     - `MTP_INDEX_SHARE=1`（`TOPK=1` 下注入 `--json-model-override-args '{"index_share_for_mtp_iteration":true}'`，跨 MTP 步复用 QSA 索引器选块，见 `eagle_worker_v2.py:163/515`）。
   - **逐项单独 A/B**：开一项、测 A2 与 `verify_mtp_equiv.py`，更快且严格等价就保留！
3. **测试解禁 `DRAFT=5/6, STEPS=4/5`（需同步校验 QSA 跨组语义）**：
   - 我方 `patch_ring_v10.py` 已将底层 `qsa_pending_ring_size` 扩到 `>=16`；V11.1 在 `qwen_sparse_attn_backend.py:380` 加入受控开关 `ALLOW_WIDE_DRAFT=1`（仅在 `ring_size >= draft_tokens + compress_ratio` 时放行 `draft_tokens > 4`）。
   - **强约束**：任何启用 `ALLOW_WIDE_DRAFT=1` + `STEPS=4/5, DRAFT=5/6` 的档位，必须先严格通过 `verify_mtp_equiv.py` 长/短双用例全相等门，否则立刻退回 `STEPS=3, DRAFT=4`。
4. **结合 `nsys` 审查 Draft 多步单图融合与 Verify 并行采样间隙**：对照 `a2_mtp` 的 `nsys` 报告排查 `eagle_worker_v2.py` 是否有可消除的 Host Sync / 小步发射间隙。

### Step 3（纯 A/B 实测裁定 C16 / Prefill / GDN / Parser — 零先验偏见）
1. **升级 `humming-kernels` 并在 Prefill / C16 主场真机 PK**：
   - `UPGRADE_HUMMING=1 bash /opt/sglang_a100/upgrade_humming_sm80.sh`（从 `0.1.18` 升级后，跑 `probe_humming_sm80.py` 实测 A100 真机表现，写入 `/data/control/v11_moe_routing.json`；**实测更快就留，不如 DP4A/Triton 就关**）。
2. **中性 A/B `MOE_DP4A_MAX_M=8` vs `64`**：
   - 注意 Boot1b 历史上曾实测 `M<=64` 将 MTP C16 从 `605.1` 提至 `935.0`，因此 V11.1 只是**拆掉了 `w8a8_int8.py` 的 `max(8,...)` 硬钳制**让 `8` 和 `64` 都真能跑到，**谁更快由 `ab_c16_and_a1_v11.py` 同配置三轮中位数说了算**。
3. **测试原生 Qwen4 Parser**：
   - `REASONING_PARSER=qwen4 TOOL_CALL_PARSER=qwen4 bash /opt/sglang_a100/serve_v11_humming_prod.sh`，对比是否同时解决 `run_quality_16_nothink.py` 的第 16 题。
4. **谨慎验证 GDN FlashInfer 后端（带 SM80 + BF16 Verify 强制保护）**：
   - 社区在 Hopper 上遇到 `--mamba-ssm-dtype bfloat16` 下 FlashInfer verify 断言失败，需同时设 `--linear-attn-verify-backend triton`；且 Ampere SM80 未必支持 FlashInfer 全部 GDN 核。`k2r_v11.sh` 已内置防呆保护：测 `LIN_DECODE_BACKEND=flashinfer` 时若未指定 `LIN_VERIFY_BACKEND` 会自动设为 `triton`。SM80 报错或变慢即切回默认 Triton。

### Step 4（A1 深度突破 — 仅当 `nsys` 确认无外部回归且仍受制于 ~700 次发射地板）
- 依据 `nsys` Top 热点（大概率在 **42 层 GDN** 与 **HC** 串行小核），通过多算子融合（如 `RMSNorm + in_proj`、`conv1d + delta_update + gated_norm`、`combine + rmsnorm`）**直接压低每步 kernel 发射总数**，而非靠 4-bit 权重去赌无 PDL 下的带宽边际。

### Step 5（4-bit `Humming W4A8` / `AWQ` 与 `FP4 KV` 的唯一定位：显存扩容）
- 仅在需要 **`MRR=32` 高并发** 或 **2M 上下文** 时启用 `serve_v11_peak_w4_or_fp4.sh`，且必须重过 `16/16` 质量与等价门。

### 明确从 A100 清单剔除/禁用的项（踩坑红榜）
1. **彻底移除 `QSA_INDEXER_DTYPE=fp8_e4m3`**：Ampere SM80 下不可用（`k2r_v11.sh` 已删除该变量）。
2. **永久禁止 `QWEN4_HC_INT8=1`**：已实测将质量门跌至 `5/16`。
3. **禁止修改 `k_hc_down/up` 的 `__launch_bounds__(256, 4)`**：`ptxas` 实证 `0 spill`。
4. **禁止把 `20.48 GB` PLE 卸载到 CPU RAM**：必触发 `memory.max = 16 GiB` OOM-Kill。
5. **禁止 `--enable-unified-memory`、Prefill CUDA Graph、GDN state INT8、`DFlash2`**。

---

## 三、完整项目历史账本（严格同口径对照）

> 原始阶段报告全部随包安装至 `/opt/sglang_a100/docs/`（`01..08`）。

1. **同卡历史参照**：
   - `Strata IQ3 (Loop K=2)`：16 并发退到 `180K` ctx、`A1=110–145`（C2 `48–53`）、C16 聚合 `~180–200`、992K prefill `451s (~2,200 t/s)`、Q4 `14/16`、无视频、无 `0/0`。
   - `SGLang Day 1 (2026-12-06)`：`KV=699K→1.08M`、`A1=75.2→78.6`、C16 `265.4→763.1`、`455/1797` `0/0`（全局钩子 `17.3 t/s` → 优化后 `61.1`）；BS1 ~700 次发射，砍字节 40% 耗时未变；8K prefill `fused_moe_kernel` 占 `43.2%`。
2. **v6 终版（迄今唯一多项同框全绿稳态，走 shim FA2）**：
   - `A1(no MTP)=121–122`、`W4A8=117.3`（只省显存 `1.57M` 不提速）、**`A2(MTP 3/4)=246.7–274.0`**、**`C16(MTP)=1,415.9–1,455.7`**、`1M(MTP)=263.51s (3,795 t/s)`（同代无 MTP 1M 为 `4,280 t/s`）、`16/16`、四档 `455/1797/4056/8500` 全 `0/0`。
3. **v7 & V9 Boot1b**：
   - `v7`：`A1(no MTP)=156.1/161.1`、`A2(MTP)=224.5`、`C16(MTP)=899.3`、`8K=12,429.9`、`HC_INT8=1 -> 5/16`、`_share_draft_io` 省 `0.96 GiB`、`fp4` 无真 FA2 跌至 `16.7 t/s`。
   - `V9 Boot1b`：真 `flash_attn 2.8.3`（14 QSA `0.18 ms/轮`）、`moe_dp4a M=4 = 1,302 GB/s`、MTP `M<=64` 把 C16 从 `605.1` 提至 `935.0`；容器重置漏 `apply_loopus_port.py` 导致 `69.80 GB`。
4. **V10.1 / V10.2 / V10.4 / V10.5**：
   - `V10.1 (ALG=none)`：主模型 `55.93 GB`、`KV=1,048,576`、`A1=109.4–115.2`、`C4=299.3`、`C8=407.7`、`C16=580.7`、`C32=570.1`、`8K=12,831`、**`1M(no-MTP)=177.2s (5,642 t/s)`**（对比 v6 同无 MTP `4,280` 实涨 `+31.8%`）、`anon=4.71 GiB`、`oom_kill=0`；`ptxas` 实测 `0 spill` 证伪 H4。
   - `V10.2 (MTP)`：`thinking 16/16`、`no-think 15/16`；暴露 Draft 半量化 `tl.dot(BF16, INT8)` 与 `CPP=8192, DRAFT_INT8=0` `64 MiB` OOM。
   - `V10.4 + V10.5`：修 27 `argtypes`、HC B 件 `group_size=None` 旁路、`_want("visual.")`、事务级 Draft INT8 回滚、`verify_mtp_equiv.py` 缺 ID 假 PASS 漏洞、真实 GPU `probe_fp4_kv_sm80.py`、真实 `tps_decode` 基准口径、`diag` 脱敏与拒读旧 trace。

---

## 四、14 项全量验收门（G1–G14）

| # | 验收项 | 执行命令 | 硬性 PASS 标准 |
|---|---|---|---|
| **G1** | 包完整性 | `bash VERIFY_SHA256.sh` | 全部文件 SHA256 OK，无缺失 |
| **G2** | 安装与离线单测 | `bash APPLY_V11_1.sh` | 编译 `/opt/qwen4_sm80_ops_v11.so`、`py_compile` 全过、CPU 回归全 PASS |
| **G3** | 5 文件 Ring + 核契约 | `python /opt/sglang_a100/patch_ring_v10.py` + `python /opt/sglang_a100/test_v11_kernels.py /opt/qwen4_sm80_ops_v11.so --require-wrapper` | 5 文件 ring marker 全部验证通过 + `PASS_SELECTED_CONTRACTS` |
| **G4** | `nsys` 节点级摸底 | `TAG=a1_nomtp ALG=none MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh` 等 | 拿齐有/无 MTP 两张真机 `cuda-graph-trace=node` 与 `diag_v11_profiler` 报告 |
| **G5** | `c93e56b` MTP 升级 A/B | `python /opt/sglang_a100/update_mtp_weights_v11_1.py --dry-run` → 按需换权重 | `--dry-run` 逐张量 SHA256 比对（一致则跳过 A/B）；换权重后记录下载分片 SHA256 回执，且**必测 accept length、A2 并过 `verify_mtp_equiv.py`** |
| **G6** | Humming 5 路 SM80 PK | `UPGRADE_HUMMING=1 bash /opt/sglang_a100/upgrade_humming_sm80.sh` → `python /opt/sglang_a100/probe_humming_sm80.py` | 生成 `/data/control/v11_moe_routing.json`（只让真测更快的区间进路由） |
| **G7** | C16 `MAX_M` & A2 特性 A/B | `python /opt/sglang_a100/ab_c16_and_a1_v11.py` + `EAGLE_POST_VERIFY_GRAPH=1`/`MTP_INDEX_SHARE=1`/`ALLOW_WIDE_DRAFT=1` 逐项 A/B | 同口径三次中位数记录真实增益 |
| **G8** | 启动硬契约 + Draft INT8 | `bash /opt/sglang_a100/serve_v11_humming_prod.sh` | `[LoopUS] installed: K=2`、`[fast_int8] tier=3`、Draft 5 项契约日志、`KV>=1,048,576`、`oom_kill==0` |
| **G9** | 无 MTP/有 MTP 严格等价门 | `ALG=none` 录 `mtp_equiv_gold.json` → 切 MTP 跑 `verify_mtp_equiv.py --mode check` | `/get_server_info` 身份正确、完整 `output_ids` 非空且 100% 相等 |
| **G10** | 全量 16 题质量门 | `python /opt/sglang_a100/run_quality_16.py` + `run_quality_16_nothink.py`（另可 A/B `REASONING_PARSER=qwen4 TOOL_CALL_PARSER=qwen4`） | thinking `16/16`，no-think 完整保留原始记录 |
| **G11** | JPG + MP4 双模态 | `python /opt/sglang_a100/multimodal_verify.py` | 真图片 + 真视频准确理解且 `oom_kill == 0` |
| **G12** | 4 档双冷启 `0/0` 确定性 | `bash /opt/sglang_a100/serve_v11_humming_det.sh` 双冷启 | `455/1797/4056/8500` 48 步全 `max|Δlogp|==0` |
| **G13** | 终版基准 + 1M Prefill | `python /opt/sglang_a100/bench_v11_all.py --concurrencies 4,8,16 --out /opt/logs/bench_v11_1_final.json` | 同口径 A1/A2/C4/C8/C16/1K..1M Prefill 全记录 + 稳态功耗 + GPU-only `tps_decode` |
| **G14** | 公网 QAPI + `/data` 快照 | `bash /opt/sglang_a100/start_qapi.sh` → `python /opt/sglang_a100/verify_qapi_public.py` → `bash /opt/sglang_a100/snapshot_to_data.sh` | `/readyz >= 1M`、图文视频工具公网全通、持久化快照落 `/data` |

---

## 五、V11.1 故障与风险处置预案（F1–F16）

1. **F1 (`humming-kernels 0.1.18` SM80 NaN / API 不匹配，Issue #217)**：首层冒烟自动回退 `dp4a/triton`（原权重不删），运行 `UPGRADE_HUMMING=1 bash upgrade_humming_sm80.sh`。
2. **F2 (首次 JIT 撑爆 16 GiB RAM)**：`MAX_JOBS=2`、`enable_multithread_load: false`，先离线跑 `probe_humming_sm80.py` 预编进 `/data/humming_cache`。
3. **F3 (Loop K=2 双倍 pack)**：已用 `id(Parameter)` + `data_ptr()` 去重；异常查 `[humming-v11]` 日志。
4. **F4 (`MAX_M=8` vs `64` 与 Humming 收益倒挂)**：以 `ab_c16_and_a1_v11.py` 与 `probe_humming_sm80.py` 实测为准改 `/data/control/v11_moe_routing.json`，慢的路线直接关掉。
5. **F5 (`A1` 未恢复 `156–161` / Graph 断裂)**：看 `nsys --cuda-graph-trace=node` 输出的 `cudaGraphLaunch` vs `cudaLaunchKernel` 比值及逐节点延迟，禁止盲猜。
6. **F6 (`c93e56b` 热替换异常或等价门/接受率未过)**：一键回滚 `/opt/sglang-venv/bin/python /opt/sglang_a100/update_mtp_weights_v11_1.py --rollback`，原 INT8 分片分毫未动；同时核对 `mtp_swap_receipt.json` 中每个下载分片 SHA256。
7. **F7 (`ALLOW_WIDE_DRAFT=1` 下 `DRAFT=5/6` 不通过 `verify_mtp_equiv.py`)**：立刻设 `ALLOW_WIDE_DRAFT=0 STEPS=3 DRAFT=4` 退回单压缩组安全窗口。
8. **F8 (`LIN_DECODE_BACKEND=flashinfer` 在 bf16 GDN + MTP 下报错/断言)**：`k2r_v11.sh` 已默认自动补 `--linear-attn-verify-backend triton`；若 SM80 仍不支持 FlashInfer GDN，清空 `LIN_DECODE_BACKEND` / `LIN_PREFILL_BACKEND` 回默认 Triton。
9. **F9 (1M + MTP 差 64 MiB OOM)**：确认 `[fast_int8] Draft contract verified` 已生效（省 0.76 GB），`CPP=4096`，需要 `MRR=32` 再启 `serve_v11_peak_w4_or_fp4.sh`。
10. **F10 (4-bit 质量掉破 `16/16`)**：调小 `QWEN4_HUMMING_W4_GROUP_SIZE=64`；仍掉分则坚持无损 `W8A8` + `fp4_kv`（或社区一步校准 AWQ 测完 16/16 再留，Loop+AWQ 有精度风险不可盲信）。
11. **F11 (Det 档 Humming 出现 `1e-4` 漂移)**：在路由表 `w8a8_lossless_det` 中把对应 M 档改回 `dp4a`（已实证 0/0）。
12. **F12 (`CUDA Graph` 捕获冲突 `cudaErrorStreamCaptureUnsupported`)**：提前在 `probe_humming_sm80.py` 预热全部 `CGBS` 和 `CPP`。
13. **F13 (`RADIX_CACHE=1` + `ReplaySSM` 缓存命中低/冲突)**：在 `k2r_v11.sh` A/B `MAMBA_RADIX_STRATEGY=extra_buffer` 与 `REPLAYSSM=0`。
14. **F14 (`verify_qapi_public.py` 或 `start_a100_named_tunnel.sh` 缺凭证报错)**：按 `01_NEW_AGENT_ACCESS_AND_OPS.md` 把真实 URL / Key / SSH 公钥写入 `/data/.qapi_public_url`、`/data/.qapi_api_key`、`/data/.ssh_authorized_keys`。
15. **F15 (多模态 16 GiB RAM OOM-Kill)**：确认 `_want("visual.") == False`、`SGLANG_VLM_CACHE_SIZE_MB=64`、`--enable-multimodal`。
16. **F16 (容器被重置 `/opt` 清空)**：执行 `bash /data/a100_qwen4_snapshot/bootstrap_from_data.sh`，`<60s` 全量自愈。
