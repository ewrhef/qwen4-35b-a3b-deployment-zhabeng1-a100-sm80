# Qwen4-35B-A3B 单卡 A100-SXM4-80GB · V11 蚂蚁 Humming (SM80) 极致性能全量作战手册

> **新接手执行 Agent 必读顺序**：先看 [01_NEW_AGENT_ACCESS_AND_OPS.md](01_NEW_AGENT_ACCESS_AND_OPS.md) 拿齐**全部地址 / 端口 / 密钥文件路径 / 隧道 / 模型镜像 / 一键恢复命令**；再读本手册执行。
> 本包为 **V11 全量交付包 (`DELTA_V11_HUMMING_SM80_20261208`)**：整合 V10.4 全量工程底座 + V10.5 严格验真/回滚/契约补丁 + 蚂蚁集团与 vLLM 联合开源的 **`humming-kernels` SM80 (A100) 全面切换实现** + 最新 2026-12 社区前沿优化开关 + 从 Day 1 起全部完整历史档案（装于 `/opt/sglang_a100/docs/`）。

---

## 零、硬件、容器约束、软件栈与权重底座规格

### 1. 计算硬件与容器约束（来自 `docs/01_ENV_AND_MODEL_SPECS.md`）

| 项 | 精确规格 | 工程硬约束 |
|---|---|---|
| **GPU** | 单卡 `NVIDIA A100-SXM4-80GB` (`sm_80`, Compute Capability `8.0`) | 无原生 FP8/FP4 Tensor Core |
| **显存与带宽** | `80 GiB` (`81,920 MiB`) HBM2e，理论带宽 `2,039 GB/s` | 单步 56 层访存决定了 BS=1 物理上限 |
| **算力与频率** | FP16/BF16 Tensor Core `312 TFLOPS`；INT8 Tensor Core `624 TOPS`；SM 锁频 `1410 MHz` | 大 M Prefill/并发必须吃满 624 TOPS INT8 |
| **容器内存 cgroup v2** | **`memory.max = 16 GiB`, `swap.max = 0`** | 主机匿名页 `anon` 超 16 GiB 立即被 OOM-Kill → **20.48 GB PLE 绝不可卸载到 CPU RAM！** |
| **存储挂载与网关** | `/opt` 为临时容器层（重置会清空）；`/data` 为 30 GB 持久化卷；公网网关 `/opt/qapi_zh.new` + Cloudflare Tunnel → `https://<GATEWAY_HOST>` | 所有关键脚本、快照、JIT 缓存、路由表必须落 `/data` 防重置 |

### 2. 软件栈版本（Pod 实测快照）
- Driver `595.91.07` | Runtime CUDA `13.2` | `nvcc 12.8 (V12.8.61)` | Python `3.11` (`/opt/sglang-venv`)
- `torch==2.14.1` | `triton==3.8.0` | `sglang==1.0.0` | `sglang-kernel==0.4.11` | `flashinfer-python==0.7.4`
- `flash_attn==2.8.3`（源码裁剪编译 forward-only，`num_splits=1`，后向 stub） | **`humming-kernels==0.1.18`**（可按需升级） | `transformers==5.19.0` | `sgl-flash-mla==1.0.5`

### 3. 底座权重与显存账（`Avesed/Qwen4-35B-A3B-INT8-W8A8` + LoopUS K=2 适配器 `126 MB`）

| 组件 | 精度与结构 | 显存 / 单步访存说明 |
|---|---|---|
| **路由 MoE 专家 (256 专家, topk=8, I=512)** | INT8 per-channel（V11 Peak `w4a8` 可原地压 sym-INT4） | W8A8 物理 `32.275 GB` (`~32.21 GB`)，K=2 展开 56 pass 单步 `1.41 GB`；切 4-bit 可省 `~16 GB` |
| **FP8 PLE N-gram Embedding** | `F8_E4M3` (`ple_layer_ids=[2]`, `base=10,000,000`, `dim=2048`) | **常驻 VRAM `20.48 GB`**（`--no-ple-offload-embedding`，已无 8-bit 压缩空间） |
| **Dense 骨干 + `lm_head`** | 161 个 Dense 线性层（GDN+QSA+shared）+ `lm_head` | 原 BF16 ~`5.0 GB`；`fast_int8 tier=3` 原地 INT8 后整体主模型 **`55.93 GB`**（单步搬运合计从 `7.58 GB` 降至 `~4.57 GB`） |
| **HC 超连接 (`hc_count=4, lr=256`)** | **必须保持 BF16 无损 (`0.686 GB`)** | 开 `HC_INT8=1` 会让 16 题质量门跌至 `5/16` |
| **ViT 视觉塔 (27 层)** | **保持 BF16** | 支持真实 JPG + MP4 多模态，`_want()` 已显式排除 `visual.` |
| **1M KV Pool + Mamba SSM + Draft** | 14 QSA (`fp8_e5m2` / `fp4_e2m1`) + 42 GDN (`bfloat16`) + 1 层 MTP | FP8 1M KV `~15 GB`（FP4 可减半）；Draft BF16 `3.40 GB` / Draft INT8 `~2.64 GB`（省 `~0.76 GiB`） |

---

## 一、最详细的任务目标

### 1. Tier 1 硬红线（任一项 FAIL 禁止宣布完成；所有项必须在最终冻结配置下复测）
1. **架构死守 Loop K=2**：`SGLANG_QWEN4_LOOP_K=2`，56 虚拟层（`14 QSA + 42 GDN`），`[LoopUS] installed: K=2` + `[fast_int8] tier=3 quantized`。
2. **PLE 常驻显存**：20.48 GB FP8 PLE 禁止卸载到主机内存（`--no-ple-offload-embedding`，因容器 `cgroup v2 memory.max = 16 GiB, swap.max = 0`）。
3. **1M 上下文 + 真 1,000,000 Prefill PASS**：`max_total_num_tokens >= 1,048,576` 且真实 1M token 请求端到端无 OOM 通过。
4. **`#51009/#54413` QSA Ring 修复 + 严格 MTP 等价门**：
   - 无 MTP 参考服务与带 MTP 候选服务均经 `/get_server_info` 身份核实；
   - `verify_mtp_equiv.py` 必须拿到**非空完整 output token IDs** 且 `exact_text == True` 且 `first_diff is None`；禁止缺 ID 假 PASS。
5. **全量质量与多模态**：`run_quality_16.py`（thinking `16/16`）+ `run_quality_16_nothink.py`（基线全记录）+ `multimodal_verify.py`（真实 JPG + MP4）。
6. **确定性审计模式全绿**：`serve_v11_humming_det.sh` 下四档双冷启（`455 / 1797 / 4056 / 8500`，48 步）逐位 `0/0` (`max|Δlogp|=0`)。
7. **资源与真算子约束**：`oom_kill == 0`、`anon < 15 GiB`、确认真 `flash_attn 2.8.3`（禁 shim）、公网 QAPI (`verify_qapi_public.py`) 全链路 PASS。

### 2. Tier 2 双档极致冲刺目标（以单卡 A100 真实物理约束校准）

| 指标 | V10.1/10.2 当前实测基线 | **V11 Humming 生产主档 (`serve_v11_humming_prod.sh`)** | **V11 极限扩容档 (`serve_v11_peak_w4_or_fp4.sh`)** | 物理真实性说明 |
|---|---|---|---|---|
| **Loop 深度 / 上下文** | `K=2` / `1M` | `K=2` / `1M` (`RADIX_CACHE=1`) | `K=2` / `1M`（可测 `2M`） | W4A8 再省 `~16 GB`，FP4 KV 省 `+7 GB` |
| **A1（无 MTP 512）** | `109.4–115.2` | **追平/超越 v7 历史 `156–168+ t/s`** | **W4A8 下冲 `170–210+ t/s`** | 先通过 `diag_v11_profiler.py` 消除 2.5ms 回归 |
| **A2（MTP 3/4）** | 待重测（v6 曾达 `274`） | **真实 `260–320+` / 合成 `300–360+ t/s`** | **W4A8 下冲 `310–380 t/s`** | 依赖 Draft INT8 + 恢复 A1 基座 |
| **C16（16 并发）** | 无 MTP `580.7`（受 `MAX_M=64` 拖累）；v6 MTP `1,455.7` | **先靠 `MAX_M=8` + Humming 恢复 `1,500–1,800+ t/s`** | **`MRR=32/48` 冲 `2,000–3,000+ t/s`** | 解除 `MAX_M` 错路由后看 Humming 实测上限 |
| **8K Prefill** | `12,831 tok/s` | **`16,000–20,000+ tok/s`** | **`18,000–24,000 tok/s`** | 吃 A100 624 TOPS INT8 + Humming Stream-K |
| **1M Prefill** | **`177.2 s / 5,642 tok/s`** | **`125–155 s`** | **`115–150 s`** | MoE 大 M 提速直接压缩 1M 耗时 |
| **多轮 Agent 首字延迟** | 禁用 Radix Cache | **TTFT 实际快 3×–10×**（默认开 Radix Prefix Cache） | **TTFT 快 3×–10×** | 生产档默认开 Radix；确定性独立跑 `serve_v11_humming_det.sh` |

> **诚实边界声明**：单卡 A100-SXM4-80GB（`2,039 GB/s`，无原生 FP8/FP4 Tensor Core）在 56 虚拟层 Loop K=2 + BF16 HC 下存在真实硬件天花板；任何档位最终以 Pod 实测 + Profiler 为准，V11 绝不虚标“必达 390/3800”。

### 3. 终极目标与预期指标总对账表（一眼看清起步、现状、底线与冲顶）

| 指标 | Day 1 起点 | V10.1/10.2 现状 | **V11 稳态交付底线（W8A8+Humming Auto）** | **V11 冲顶预期（+W4A8 / 前沿 A/B 全开）** | 硬件真实上限参考 |
|---|---|---|---|---|---|
| **KV 上下文池** | `699K` | `1,048,576` (无 MTP 过；MTP 等 V10.4/V11 修 Draft INT8) | **`>= 1,048,576`**（含 MTP + Draft INT8） | **`1M + C32/C48`** 或 **`2M`**（W4A8 省 16G / FP4 KV 省 7G） | 80 GiB 物理极限 |
| **A1（无 MTP 512）** | `75.2` | `109.4–115.2`（缺 Profile 定位） | **`156–168+ t/s`**（查明 2.5ms 回归并修掉） | **`170–210+ t/s`**（若 `W4A8` 实测更快） | `~220 t/s` (W4)/`~175` (W8) |
| **A2（MTP 3/4）** | 无 | 待测（v6 曾 `246.7–274`） | **`260–320+ t/s`** | **`310–370 t/s`** | 取决于真实 accept len (`2.5–3.1`) |
| **C16（16 并发）** | `265.4` | 无 MTP `580.7`（`MAX_M=64` 错路由） | **`1,500–1,800+ t/s`** | **`1,800–2,400+ t/s`** | `MRR=32/48` 可更高 |
| **8K Prefill** | `8,833` | `12,831` | **`16,000–20,000 tok/s`** | **`18,000–24,000 tok/s`** | 吃满 624 TOPS INT8 |
| **1M Prefill** | 未通 | **`177.2 s / 5,642 t/s`** | **`125–155 s`** | **`115–150 s`** | MoE 大 M 降耗主导 |
| **多轮 Agent 首字** | 无缓存 | 强制关 Radix | **快 `3×–10×`（生产默认 `RADIX_CACHE=1`）** | **快 `3×–10×`** | 依赖前缀复用率 |
| **质量/确定/多模态** | 缺视频 | `16/16` (think), `15/16` (nothink) | **16/16 + JPG+MP4 + Det 档 4 档 `0/0` + 严格等价门 + QAPI 全通** | 同左 | Tier 1 零妥协 |

### 4. 2026-12 最新社区前沿 A/B 提速清单（全部已在 `k2r_v11.sh` 预留环境变量，60 秒 A/B 实测择优）
1. **蚂蚁 Humming SM80 主路径 + 升级新版**：先跑 `UPGRADE_HUMMING=1 bash /opt/sglang_a100/upgrade_humming_sm80.sh` 拿 SM80 PR #244/#248，再跑 `probe_humming_sm80.py` 生成 `/data/control/v11_moe_routing.json`；**热点零系统调用路由**（已修 `select_backend_for_m_fast`）+ **首层 NaN 熔断**。
2. **修复 `MOE_DP4A_MAX_M=8`（拆掉旧 `max(8,...)` 钳制）**：`ab_c16_and_a1_v11.py` 同配置三次回测 `MAX_M=8` vs `64`。
3. **SGLang 1.0 Qwen4 官方 42 层 GDN 后端 A/B**（42 层占总虚拟层 75%！）：
   - `LIN_PREFILL_BACKEND=flashinfer LIN_DECODE_BACKEND=flashinfer bash /opt/sglang_a100/serve_v11_humming_prod.sh` 与默认后端同台对比 A1 与 8K Prefill！
4. **SGLang 1.0 QSA Indexer FP8 A/B**：`QSA_INDEXER_DTYPE=fp8_e4m3`（14 层 QSA 索引降带宽与延迟；需过 16/16 与等价门才保留）。
5. **Radix Prefix Cache × ReplaySSM 兼容策略**：SGLang 官方 Issue 显示 `--enable-linear-replayssm-spec` 若默认强制 `--mamba-radix-cache-strategy no_buffer` 可能降低前缀复用；V11 已在 `k2r_v11.sh` 暴露 `REPLAYSSM=1|0` 与 `MAMBA_RADIX_STRATEGY=extra_buffer|no_buffer`，多轮/TTFT A/B 时优先测 `MAMBA_RADIX_STRATEGY=extra_buffer`。
6. **公网 QAPI 并发槽位放开**：`start_qapi.sh` 默认已从 `-max-slots 1` 升级为 `${QAPI_MAX_SLOTS:-16}`，对齐引擎 16 并发。

---

## 二、完整项目历史账本（从 Day 1 最原始数据到 V11，严格区分实测与待测）

> 全部原始阶段报告文本均已随包打包至 `/opt/sglang_a100/docs/`（`01..08`），执行 Agent 可直接读取核对细节。

### 1. 同卡历史基线：Strata IQ3 vs SGLang Day 1（为什么选 SGLang 而非 Strata）

| 维度 | 同卡 Strata IQ3 (Loop K=2) 历史实测 | SGLang Day 1 接管原始基线 (`2026-12-06`) | Day 1 调优后 (`d8 / 分档 MoE / finaldetB`) |
|---|---|---|---|
| **KV 上限** | 上下文缩到 `180K`（多并发下） | **`699,520` (699K)** (`9.34 GB`) | **`1,081,664`**（去 MTP + mamba16） |
| **单流 decode (`A1`, 无 MTP)** | `110–145 t/s`（2 并发跌到 `48–53`） | **`75.2 -> 78.6 t/s`** | `77.7 t/s`（确定性 `17.3 -> 61.1 t/s`） |
| **并发聚合吞吐** | 16 并发每流 `10.2–13.6 t/s`（聚合 `~180–200`） | `C4=154.9` / **`C16=265.4 t/s`** | 分档静态 JSON 后 **`C4=251.6 / C8=455.8 / C16=763.1 t/s`** |
| **Prefill 吞吐** | `992K` 耗时 **`451 s (~2,200 tok/s)`** | `1.1K=4,410` / `4.6K=9,195` / `9.1K=8,833` | `4K=8,930` / `8K=7,963–8,386` / `30K(17,107 tok)=1,802` |
| **质量 / 多模态 / 确定性 / 内存** | Q4 质量 **`14/16`**；16G RAM 触发 mmap/SSD；无视频、无 `0/0` | `455/1797` 双冷启 `0/0` 已通；多模态当时不通（`prompt_tokens=30–32`，缺 ViT） | 功耗 `311 W`，`anon 4.79–4.85 GB`，`oom_kill=0` |

*Day 1 关键负结论（不要重踩）*：C5 仅靠修改 Triton tile 对 `M=1` 无效（`78.2–78.6`）；C8 仅离线 INT8 骨干无自定义小 M 核，因 `per_token_quant_int8` launch 开销把收益吃光。

### 2. v6 → v7 → V9 Boot1b → V10.1/10.2 逐代全量实测记录

- **v6 (`docs/03_v6_final_report.md`，当时走 shim FA2)**：
  - 首次实现 **Loop K=2 + 1M + MTP 同框** (`max_total_num_tokens=1,048,576`, `MF=0.96, CPP=4096, mamba=16`)；
  - **`1M Prefill = 263.51 s (3,795 tok/s)`**（关键改动：`pack_qsa_prefill_kv` 直接按 `fp8_e5m2` 打包省 ~1 GB 峰值）；
  - `A1(no MTP)=121–122`（旧手写 `W4A8` 仅 `117.3`、C16 仅 `742.9` 并触发 KV `1.57M` 后被淘汰）、**`A2(MTP 3/4)=246.7–274.0`**、**`C16(MTP)=1,455.7 t/s`**、`16/16` 质量、四档双冷启 `455/1797/4056/8500` **全 `0/0` (`QSA_TOPK_TORCH_MAX_ROWS` 提至 `16384`)**。
- **v7 (`docs/04_v7_final_report.md`)**：
  - `HC_INT8=0` 下无 MTP 轮次实测 **`A1=156.1 / 161.1 t/s`**、`8K=12,429.9 tok/s`、`16/16 PASS`；
  - `HC_INT8=1` 单层 `cos=0.999977–0.999996`，但 56 层累积后 **16 题质量跌至 `5/16`**（工具调用空 `content`）→ **永久禁用 `QWEN4_HC_INT8=1`**；
  - `eagle_worker_v2._share_draft_io()` 共享 `embed_tokens/lm_head` 释放 `0.96 GiB`；但当时 `fp4` 无真 FA2 走 SDPA shim 把 A2 打回 `16.7 t/s` 被淘汰。
- **V9 Boot1b (`docs/06_v9_boot1b_profiler.md`)**：
  - 源码裁剪编译出 **真 `flash_attn 2.8.3`**，Profiler 实测 14 层 QSA 合计仅 **`0.18 ms/轮` (`0.9%`, 单层 `10.6 us`)**；
  - 自研 `moe_dp4a` 在 `M=4` 实测有效带宽 **`1,302 GB/s` (`3.25 ms/轮`)**，且 `M<=64` 调度在 Boot1b 将 C16 从 `605.1` 拉至 `935.0`；
  - 容器重置漏跑 `apply_loopus_port.py` 导致 `[LoopUS]/[fast_int8]` 未生效、主模型暴涨至 **`69.80 GB`**、`KV=185,024`，成为随后打造 `APPLY_V10/V11.sh` 与 `/data` 快照机制的直接原因。

- **V10.1 / V10.2 Pod 全量实测（已应用 V10 原始包 SHA256 `303ae77e...` + V10.1 hotfix `2dbe3542...`）**：
  - 默认 `HC_NORM_FUSE=1` 启动 `READY 95s`，主模型 **`55.93 GB`**，`KV=1,048,576`，`[CONTRACT_ALL_PASS]`，`anon 4.71 GiB`，`oom_kill=0`，功耗 `104–134 W`；`test_v10_kernels.py` 原自测 `ALL_V10_KERNELS_PASS`（`hc_mix_bf16_v10 M=4 = 29.95 us`）。
  - **`ALG=none`（无 MTP）全量实测表**：

| 测试项 | `A1` 合成 512 | `A1` 真实中文 | `A1` 真实代码 | `C4` | `C8` | `C16` | `C32` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **实测中位数** | **109.4 t/s** | 115.0 t/s | 115.2 t/s | 299.3 t/s | 407.7 t/s | **580.7 t/s** | 570.1 t/s |
| **Prefill 实测** | `1K`: **4,036** | `4K`: **12,081** | `8K`: **12,831** | `32K`: **11,848** | `90K`: **11,195** | `176K`: **10,600** | **`1M`: 177.2 s / 5,642 t/s** |

  - **A1 `109` A/B 与 `ptxas` 证据**：默认 BF16 HC `109.4` / 去 det `109.7` / `HC_MODE=fp8` `108.5` / `HC_INT8=1` `105.7` / `MOE_DP4A_MAX_M=1` `109.8`（注意：`w8a8_int8.py` 当时有 `max(8, ...)` 钳制，实际跑阈值 `8`，对 BS1 与 C16 含义不同）；`nvcc -Xptxas -v` 实测 `k_hc_up` `32–47 regs, 0 spill`，`k_hc_down<1..3>` `45–64 regs, 0 spill`（`<4>` `16B spill`），**彻底证伪 H4（禁止修改 `launch_bounds(256,4)`）**。
  - **V10.2 MTP Step B**：`thinking` 质量 **`16/16 PASS`**、`no-think` **`15/16`**；开启 Draft MoE INT8 时因 `mod._modules['quant_method']` 报 `TypeError` 留下半量化状态崩 `tl.dot(BF16, INT8)`；闭掉并用 `CPP=8192, MF=0.9503, DRAFT_MOE_INT8=0` 跑 1M 时在申请 `64 MiB` 处 OOM（当时全卡余 **`56.69 MiB`**）。

- **V10.4 + V10.5 (`DELTA_V10_5_CODEX_GPT61_SOL_20261208.zip`, SHA256 `fe9352ac...`) 本地强化**：
  - V10.4 修 27 个 CUDA `argtypes`、HC B 件 `group_size=None` 旁路、`_want("visual.")`、脚本 env 同名覆盖、`ALG=none` 净旗；
  - V10.5（`docs/08_v10_5_independent_review.md`）修事务级 Draft INT8 回滚、`verify_mtp_equiv.py` 缺 ID 假 PASS 漏洞、`bench_v10_all.py` 伪造 `tps_decode`、`probe_fp4_kv_sm80.py` 真实 10 行 GPU 对拍、`diag` 脱敏与禁止复用旧 trace，并附 `75` 项 CPU 单测全绿。

### 3. 永久放弃与已证伪路线红榜（禁止执行 Agent 浪费时间重试）
1. **禁止开 `QWEN4_HC_INT8=1`**：已实测将端到端质量门打跌至 `5/16`。
2. **禁止复用旧手写 `qwen4_w4a8.py`**：历史上反降速至 `A1=117.3 / C16=742.9`（V11 4-bit 路线改由蚂蚁 Humming 统一接管并先过 `probe_humming_sm80.py` 验货）。
3. **禁止更改 `k_hc_down/up` 的 `__launch_bounds__(256, 4)`**：`ptxas` 已证伪 H4。
4. **禁止把 20.48 GB PLE 卸载到 CPU 内存**：容器 `memory.max = 16 GiB, swap = 0`，必触发 OOM-Kill。
5. **禁止使用 `--enable-unified-memory`、Prefill CUDA Graph、GDN state INT8、`DFlash2`、以及回退 `Strata` 作为公网 API 主线**。

### 4. 随包嵌入的完整原始历史档案索引（安装后位于 `/opt/sglang_a100/docs/`）
- `/opt/sglang_a100/docs/01_ENV_AND_MODEL_SPECS.md` — 硬件/容器/软件栈/模型结构全规格
- `/opt/sglang_a100/docs/02_day1_workbench_baseline.md` — Day 1 最原始接管台账（699K/75.2/265.4/字节账/确定性突破）
- `/opt/sglang_a100/docs/03_v6_final_report.md` — v6 终版实测报告（1M=263.51s / A2=274 / C16=1,455.7 / 16/16 / 0/0）
- `/opt/sglang_a100/docs/04_v7_final_report.md` — v7 终版与裁定（A1=161.1 / FP8 vs FP4 / HC_INT8 5/16）
- `/opt/sglang_a100/docs/05_postmortem_fa2.md` — FA2 与带宽物理复盘
- `/opt/sglang_a100/docs/06_v9_boot1b_profiler.md` — V9 Boot1b 全量证据与 69.80 GB OOM 尸检
- `/opt/sglang_a100/docs/07_model_config.json` — Qwen4-35B-A3B Loop K=2 完整模型配置 JSON
- `/opt/sglang_a100/docs/08_v10_5_independent_review.md` — V10.5 独立审计复核报告（假 PASS 与半量化故障实证）
- `/opt/sglang_a100/docs/09_new_agent_access_and_ops.md` — **新执行 Agent 现场入口、公网/SSH/隧道/凭证路径/模型镜像与恢复速查**

---

## 三、当前精确任务进度

1. **已完成底座（可 100% 复用）**：Loop K=2 虚拟层架构、真 FA2 2.8.3、`#51009` ring 补丁源码、`moe_dp4a`（小 M 1,302 GB/s）、HC BF16 + V10.4 B 件融合、V10.5 严格等价门/基准脚本/事务级回滚、QAPI 网关。
2. **V11 本包已写完（待 Pod 上机执行与 GPU 验真）**：
   - `qwen4_humming_moe.py` 全量升级：支持 `auto / w8a8 / w4a8 / w4a16 / off`、`/data/humming_cache` 持久化、Loop K=2 `id(Parameter)` 去重防双倍打包、GPU 分块 INT8→symINT4 转换、SM80 Issue #217 NaN 首层熔断自检、3 档自适应 Humming 绑定、Dense Humming 可选支持；
   - `w8a8_int8.py` 拆掉 `max(8, ...)` 钳制，按 `/data/control/v11_moe_routing.json` 精准按 M 路由；
   - `qwen4_fast_int8.py` 保留 V10.5 事务回滚 + 增加 Draft 5 项硬契约检查 + 导出 `fused_rmsnorm_per_token_int8`；
   - `qwen4_loopus_port.py` 支持 AWQ-INT4 权重下的 `_OnlineLoRAHook` 残差旁路；
   - `probe_humming_sm80.py`（5 路同台 PK + 自动生成路由表）、`diag_v11_profiler.py`（分模块占比 + CPU 间隙）、`ab_c16_and_a1_v11.py`、V11 三档启动脚本、V11 CPU 单测套件。
3. **待执行阶段（在 A100 Pod 上按序推进）**：
   - **Phase 0**：装 V11 → 离线核验 → 可选升级 `humming-kernels` → 跑 `probe_humming_sm80.py` 生成最优路由表 → 存 `/data` 快照；
   - **Phase 1**：`MOE_DP4A_MAX_M=8` vs `64` C16 同配置 A/B + BS1 Profiler 钉死 `109 vs 161` 2.5ms 真因；
   - **Phase 2**：生产主档 `serve_v11_humming_prod.sh`（Loop K=2 + Humming W8A8/Auto + Draft INT8 + MTP + Radix）全量跑通 Tier 1 + 成绩单；
   - **Phase 3**：确定性档 `serve_v11_humming_det.sh` 验 `0/0` + 等价门；
   - **Phase 4**：冲顶档 `serve_v11_peak_w4_or_fp4.sh`（实测 Humming `W4A8` 省 16GB 或 `FP4 KV` 省 7GB），重过 `16/16` 质量与等价门。

---

## 四、V11 蚂蚁 Humming (SM80) 架构与环境变量总表

### 核心文件清单（均已内置于本包 `FILES.tsv`）
- `sp/sglang/srt/models/qwen4_humming_moe.py`：SM80 Humming MoE/Dense 引擎、分块 W4 转换、Loop K=2 物理参数去重缓存、首层 NaN/Parity 冒烟闸门。
- `sp/sglang/srt/layers/quantization/w8a8_int8.py`：无钳制 `MOE_DP4A_MAX_M`（默认 8）、`select_backend_for_m` 动态分发。
- `sp/sglang/srt/models/qwen4_fast_int8.py`：V10.5 事务式 Draft INT8 回滚 + 5 项硬契约断言 + `fused_rmsnorm_per_token_int8`。
- `sp/sglang/srt/models/qwen4_loopus_port.py`：Loop K=2 56 虚拟层 + 4-bit 在线 LoRA hook 兼容。
- `opt/sglang_a100/upgrade_humming_sm80.sh` / `probe_humming_sm80.py` / `diag_v11_profiler.py` / `ab_c16_and_a1_v11.py` / `serve_v11_*.sh`。

### 环境变量总表（V11 已修复前缀覆盖：支持 `QWEN4_*` 或短别名，优先认显式 `QWEN4_*`）

| 变量名 | 默认值（生产档 / Peak 档） | 作用与注意事项 |
|---|---|---|
| `QWEN4_MOE_HUMMING` (`HUMMING`) | `auto`（Peak `w4a8`） | `auto` 读 `/data/control/v11_moe_routing.json`；`w8a8` / `w4a8` / `w4a16` / `off` |
| `MOE_DP4A_MAX_M` | **`8`**（V11 已去钳制！） | C16 痛点修复：`1..8` 走 `moe_dp4a`，`>8` 交回 Humming 或 Triton |
| `QWEN4_HUMMING_BATCH_INVARIANT` | `0`（Det 档 `1`） | 传给 Humming `ComputeConfig.use_batch_invariant`；确定性审计必开 |
| `QWEN4_HUMMING_W4_GROUP_SIZE` | `128` | GPU 分块 INT8→symINT4 组大小（可选 64/128） |
| `QWEN4_HUMMING_FREE_ORIG` | `1` | W4A8/W4A16 通过首层冒烟检查后就地释放原 INT8 权重（省 ~16 GB） |
| `QWEN4_DRAFT_MOE_INT8` (`DRAFT_MOE_INT8`) | `1` | 事务级量化 Draft MoE（省 ~0.76 GB）；配合 `QWEN4_DRAFT_MOE_INT8_STRICT=1` |
| `RADIX_CACHE` | 生产 `1` / 确定性 `0` | 生产默认开 Radix Prefix Cache 提速多轮 TTFT；确定性档自动关 |
| `HUMMING_CACHE_DIR` / `MAX_JOBS` | `/data/humming_cache` / `2` | JIT 编译产物持久化 + 限 2 并发保护 16 GiB 容器内存 |
| `QWEN4_DENSE_HUMMING` | `off` | 可选把 Dense 线性层也切 Humming（需先在 probe 验证大 M 确实更快） |
| `QWEN4_HC_MODE` / `QWEN4_HC_COMBINE_NORM_FUSE` | `bf16` / `1` | 禁止开 `QWEN4_HC_INT8=1`（历史质量暴跌 `5/16`） |

---

## 五、14 项全量验收门清单（精确命令与 PASS 标准）

| # | 验收项 | 执行命令 | 硬性 PASS 标准 |
|---|---|---|---|
| **G1** | 包完整性校验 | `bash VERIFY_SHA256.sh` | 全部文件 SHA256 OK，无缺失 |
| **G2** | 安装与离线单测 | `bash APPLY_V11.sh` | 编译 `/opt/qwen4_sm80_ops_v11.so`、`py_compile` 全过、CPU 回归测试全 PASS |
| **G3** | Humming 5 路 SM80 验货 | `/opt/sglang-venv/bin/python /opt/sglang_a100/probe_humming_sm80.py` | 生成 `/data/control/v11_moe_routing.json`；每路检查 `finite=True`、`cos>=0.99(W8)/0.96(W4)` |
| **G4** | CUDA 核与 Graph 契约 | `/opt/sglang-venv/bin/python /opt/sglang_a100/test_v11_kernels.py /opt/qwen4_sm80_ops_v11.so --require-wrapper` | `PASS_SELECTED_CONTRACTS`（`0` NaN、数值 Parity PASS、Graph 重放 PASS） |
| **G5** | FP4 KV SM80 对拍 | `/opt/sglang-venv/bin/python /opt/sglang_a100/probe_fp4_kv_sm80.py` | 若启用 `fp4_e2m1`，10 行 E8M0/E4M3FN GPU 对拍通过；否则明确标 `NOT_USED` |
| **G6** | 启动硬契约 + Draft INT8 | `bash /opt/sglang_a100/serve_v11_humming_prod.sh` | `[LoopUS] installed: K=2`、`[fast_int8] tier=3`、Draft 5 项契约日志、`KV>=1,048,576`、`oom_kill==0` |
| **G7** | C16 MAX_M A/B + A1 Profiler | `/opt/sglang-venv/bin/python /opt/sglang_a100/ab_c16_and_a1_v11.py` + `diag_v11_profiler.py --profile` | 同一 Build 测 `MAX_M=8` vs `64` 三次中位数；拿到新 Trace 与 10 模块耗时分解 |
| **G8** | 无 MTP 金标录制 | `ALG=none TAG=v11_nomtp bash /opt/sglang_a100/serve_v11_humming_prod.sh` → `verify_mtp_equiv.py --mode record --out /opt/logs/mtp_equiv_gold.json` | `/get_server_info` 确认无 MTP；录完短文与长文(>2048) 真实 IDs |
| **G9** | MTP 等价门（零假 PASS） | 切回 MTP 服务 → `verify_mtp_equiv.py --mode check --gold /opt/logs/mtp_equiv_gold.json` | 全部用例完整 `output_ids` 非空且 100% 相等，`/flush_cache` 零报错 |
| **G10** | 全量 16 题质量门 | `/opt/sglang-venv/bin/python /opt/sglang_a100/run_quality_16.py` + `run_quality_16_nothink.py` | thinking `16/16`，no-think 完整保留原始输出（不可擅改判据） |
| **G11** | JPG + MP4 双模态 | `/opt/sglang-venv/bin/python /opt/sglang_a100/multimodal_verify.py` | 真实图像与真实视频均正确理解且 `oom_kill == 0` |
| **G12** | 4 档双冷启 `0/0` 确定性 | 启动 `bash /opt/sglang_a100/serve_v11_humming_det.sh` 跑双冷启对比 | `455/1797/4056/8500` 48 步全 `max|Δlogp|==0`、`BITWISE_IDENTICAL` |
| **G13** | 终版全量基准 + 1M Prefill | `/opt/sglang-venv/bin/python /opt/sglang_a100/bench_v11_all.py --concurrencies 4,8,16 --out /opt/logs/bench_v11_final.json` | A1/A2/C4/C8/C16/1K..1M Prefill 全记录，含稳态功耗与 GPU-only `tps_decode` |
| **G14** | QAPI 公网 + `/data` 快照 | `bash /opt/sglang_a100/start_qapi.sh` → `verify_qapi_public.py` → `bash /opt/sglang_a100/snapshot_to_data.sh` | `/readyz` >= 1M、公网图文视频工具全通、持久化备份 `/data` 落盘 |

---

## 六、12 大故障与性能问题精准对策预案（Fault Playbook）

1. **F1：`humming-kernels 0.1.18` API 不匹配或 SM80 报 `NaN/Inf`（GitHub Issue #217）**
   - *现象*：`_verify_humming_ctx` 打出 `[humming-v11] SMOKE FAIL: non-finite output`。
   - *对策*：先跑 `UPGRADE_HUMMING=1 bash /opt/sglang_a100/upgrade_humming_sm80.sh` 升级 `humming-kernels`；若仍有个别 mode 不稳，自动熔断回退 `dp4a`/`triton`（原权重未被释放，零崩溃），直接切更稳的 `w8a8` 或 `off`。
2. **F2：首次启动 JIT 编译超时或容器 16 GiB RAM OOM-Kill**
   - *现象*：`nvcc/NVRTC` 多线程编译撑爆 `memory.max=16GiB`。
   - *对策*：保持 `MAX_JOBS=2`、`enable_multithread_load: false`；先单独跑一次离线 `probe_humming_sm80.py` 把所有常用 `(M, N, K)` 预编译进 `/data/humming_cache`，再起 `launch_server` 就秒过健康检查。
3. **F3：Humming `w4a8`/`w4a16` 显存反而变大（Loop K=2 双倍打包）**
   - *现象*：56 层模型里核心 L12..L27 被重复 pack 两遍。
   - *对策*：V11 已在 `_HUMMING_PACK_CACHE` 用 `id(w13)` 物理指针强去重，并在首层自检后执行 `QWEN4_HUMMING_FREE_ORIG=1` 原地释放旧 INT8；若出现异常，查日志是否出现了 `Virtual layer` 物理 `id` 不一致。
4. **F4：`C16` 调成 `MOE_DP4A_MAX_M=8` 后仍不够快**
   - *现象*：`ab_c16_and_a1_v11.py` 测得 C16 提升不足预期。
   - *对策*：检查 `probe_humming_sm80.py` 输出的 `M=16/32/64/128` 实测曲线，确定真实拐点并写入 `/data/control/v11_moe_routing.json`；若 Humming > Triton，改由 Humming 接管 `M>=9`。
5. **F5：`A1` 依然低于 `150 t/s`（2.5ms 回归未消）**
   - *现象*：切换后 A1 仍停在 `110–125 t/s`。
   - *对策*：跑 `diag_v11_profiler.py --profile --bs 1` 看 `by_category`：若 `cpu_gap_pct > 25%` 查 CUDA Graph 捕获是否断裂（`cudaLaunchKernel` 过高）；若 `HC` 高查 `HC_NORM_FUSE` 日志是否真命中；若 `GDN` 高查是否误开启 `speculative-attention-mode`。
6. **F6：MTP 启用后 1M Prefill OOM (`64 MiB` / `free VRAM` 见底)**
   - *现象*：`CPP=8192, MF=0.96` 下 1M chunk OOM。
   - *对策*：首选切 `serve_v11_peak_w4_or_fp4.sh`（`EXPANSION_MODE=humming_w4` 直省 **~16 GB** 或 `fp4_kv` 省 **+7 GB**）；若留 W8A8+FP8 KV，确保 `DRAFT_MOE_INT8=1`（省 `+0.76 GB`）+ `CPP=4096` + 检查 `kv_tok >= 1,048,576`。
7. **F7：W4A8 / W4A16 质量门未达 `16/16`（工具调用或数学降智）**
   - *现象*：`run_quality_16.py` 在 `w4a8` 下跌破 16/16。
   - *对策*：先调小 `QWEN4_HUMMING_W4_GROUP_SIZE=64` 再试一次；若仍跌分，说明 `INT8 -> INT4` 二次无校准有损，改下社区一步校准 `Brian6145/Qwen4-35B-A3B-AWQ-INT4`（先 `df -h` 确认盘够 45 GB），或切回无损 `HUMMING=w8a8` + `fp4_kv`。
8. **F8：下载社区 AWQ-INT4 时发现 `shared_expert` / `qkv_proj` 是 INT4，LoopUS LoRA 合并报错**
   - *现象*：旧代码会抛 `LoopUS merge unsupported weight dtype=int32`。
   - *对策*：V11 已在 `qwen4_loopus_port.py` 实现 `_OnlineLoRAHook`，自动对 packed 4-bit 线性层挂 CUDA-Graph-safe 在线残差 LoRA。
9. **F9：MTP 等价门 (`verify_mtp_equiv.py`) 报 ID 不一致或 Accept Length 极低**
   - *现象*：Draft 5 项契约过了但 `first_diff != None`。
   - *对策*：立即跑 `python patch_ring_v10.py` 并核实 `qsa_indexer.py`、`qwen_sparse_attn_backend.py`、`model_runner.py` 五文件 ring 修复均生效且 `RING_SIZE >= 16`；切勿靠回退脚本放行。
10. **F10：`batch_invariant=1` 下 Humming 某档不满足 `0/0` 确定性**
    - *现象*：确定性双冷启出现 `1e-4` 漂移。
    - *对策*：`serve_v11_humming_det.sh` 中对不满足 `det==0` 的 M 档，直接在路由表 `w8a8_lossless_det` 中把该档设为 `dp4a`（已证实 0/0）或带 `--enable-deterministic-inference` 的 Triton。
11. **F11：`Humming` 与 `CUDA Graph` 捕获冲突（`cudaErrorStreamCaptureUnsupported`）**
    - *现象*：首次请求或捕获阶段报 stream capture 错误。
    - *对策*：Humming JIT 必须在非捕获路径预热完成（`k2r_v11.sh` `/health` 前 SGLang warmup 会触发），若特殊 shape 运行时触发重编，先在 `probe_humming_sm80.py` 把该 `M` 提前编进 `/data/humming_cache`。
12. **F12：容器再次被平台重置（`/opt` 清空）**
    - *现象*：重启后找不到 `/opt/sglang-venv` 或 `ops_v11.so`。
    - *对策*：在 Pod 执行 1 行恢复：`bash /data/a100_qwen4_snapshot/bootstrap_from_data.sh`，`<60s` 恢复真实 FA2、LoopUS、V11 全部补丁与 `/data/control/v11_moe_routing.json`。
13. **F13：`RADIX_CACHE=1` + `--enable-linear-replayssm-spec` 同时开启导致前缀命中低或报策略冲突**
    - *现象*：多轮 TTFT 没快多少，或日志报 `mamba radix cache strategy` 与 ReplaySSM 冲突。
    - *对策*：按需用 `MAMBA_RADIX_STRATEGY=extra_buffer`（占少量 extra state 换完整分支缓存），或用 `REPLAYSSM=0 RADIX_CACHE=1` 做 1 轮 A/B 比较，取实测最优且等价门全绿的组合。
