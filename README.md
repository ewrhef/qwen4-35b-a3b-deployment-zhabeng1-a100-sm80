&lt;div align=&quot;center&quot;&gt;

```text
 ███████╗██╗  ██╗ █████╗ ██████╗ ███████╗███╗   ██╗ ██████╗      █████╗  ██╗ ██████╗  ██████╗
 ╚══███╔╝██║  ██║██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝     ██╔══██╗███║██╔═████╗██╔═████╗
   ███╔╝ ███████║███████║██████╔╝█████╗  ██╔██╗ ██║██║  ███╗    ███████║╚██║██║██╔██║██║██╔██║
  ███╔╝  ██╔══██║██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██║   ██║    ██╔══██║ ██║████╔╝██║████╔╝██║
 ███████╗██║  ██║██║  ██║██████╔╝███████╗██║ ╚████║╚██████╔╝    ██║  ██║ ██║╚██████╔╝╚██████╔╝
 ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝     ╚═╝  ╚═╝ ╚═╝ ╚═════╝  ╚═════╝
       ⚡ ZHABENG OPEN INFERENCE LAB · 单卡算力极限魔改与社区共创开源项目 ⚡
```

🌐 **简体中文** | [English](README.en.md) | [Русский](README.ru.md)

### 🚀 面向全球推理极客的开源魔改实验室：把单卡 A100-80GB 推向 94.4% 物理 HBM 带宽

**Qwen4-35B-A3B · Loop2 (56 虚拟层) · INT8 W8A8 · QSA Triton 加速 · MTP 投机解码 · 自研 `sm_80` CUDA 算子 · 800K→2M 上下文 · C16+ 并发 · Go 生产网关**

[](#-社区共创与开放路线图)
[](ENV.md)
[Engine](https://www.google.com/search?q=code/V11_1_current_base/)
[Release](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md)
[](README.en.md)
[License](https://www.google.com/search?q=LICENSE)

<br/>

[**🎢 社区共创路线**](#-社区共创与开放路线图) · [**🔬 核心魔改技术深析**](#-核心魔改技术深度解析) · [**📊 真口径基准**](#-真实口径性能基准loop2--56-虚拟层全开) · [**🏗️ 全栈架构**](#️-全栈技术架构) · [**🛠️ 二次魔改指南**](#️-开发者二次魔改指南modders-playbook) · [**🗺️ 全仓文件详解**](#️-仓库全文件结构详解) · [**🚀 快速上手**](#-5-分钟快速上手) · [**⚖️ 25条技术复审**](#-25-条技术方向复审判决) · [**📜 演进里程碑**](#-项目技术演进里程碑)

&lt;/div&gt;

---


> [!IMPORTANT]
> **🔥 特别提醒：本仓库所有性能基准与魔改优化均建立在 `Loop2`（56 虚拟层）之上，而非普通 `Loop1`（40 物理层）！**
>
> `Loop2` 每生成一个 token 要多跑 **+40% 的前向层数与 HyperConnection 访存**，以换取复杂推理与代码能力的质变飞跃。因此，在 **Loop2 全开** 条件下于单卡 A100-80GB 跑出 **单流 `200.8 tok/s`、C16 `1,048.8–1,086.7 tok/s`、单样本峰值 `318.0 tok/s`（94.4% HBM 物理带宽）**，其含金量与真实优化幅度远高于普通 Loop1 基线——**按等效层计算，单流稳态已相当于 Loop1 的 `~280+ tok/s`、峰值相当于 `~445+ tok/s`！**

## 🎢 社区共创与开放路线图

**ZHABENG** 是一个长期演进的**单卡大模型极致推理开源项目与技术社区**。项目聚焦于在无原生 FP8/FP4 Tensor Core 的 **NVIDIA A100-80GB (`sm_80`)**（以及任意可移植的 Ampere/Ada/Hopper GPU）上，通过底层 **CUDA/Triton 算子、SGLang 引擎魔改、Loop2 虚拟层推理、投机解码与高性能 Go 网关** 的全栈协同，探索单卡高智商、高并发、超长上下文的物理极限。

在这里，**每一位开发者都是平等的共建者**——你可以自由 Fork、魔改任意模块、移植到其他显卡、提交新纪录，或认领开放 RFC 一起推进项目：

| 参与方式 | 适合人群 | 立即切入 |
|---|---|---|
| **🏆 提交新纪录（Leaderboard）** | 调优极客 / 算子玩家 / 极限压榨党 | 使用统一真口径脚本 [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py) 跑分，只要在真实生产口径下刷新单流、C16 或 Prefill 纪录，欢迎提 PR 写入社区榜单！ |
| **🔥 认领开放 RFC（Open Frontiers）** | CUDA / Triton / SGLang / vLLM / 蒸馏开发者 | 从下方 6 大社区核心攻坚方向任选一项，开 Issue 讨论方案或直接提交模块化 PR！ |
| **🧪 贡献负向实验与排雷报告** | 所有一线实战开发者 | **带完整日志的失败实验与提速 PR 同等重要！** 帮助社区证伪无效路线、节省算力成本，欢迎直接提 PR 补充进 [`VERDICTS.md`](VERDICTS.md)！ |
| **🃏 跨卡移植与生态扩展** | 3090 / 4090 / A800 / L40S / H100 / vLLM 玩家 | 将 QSA Triton 加速、Loop2 虚拟层脚本、PLE NVMe 卸载或 Go 网关 QAPI 移植到你的硬件/引擎上，欢迎发 PR 或 Discussion 共享配置！ |

### 🚀 下一步核心突破点（从 Loop2 现状迈向物理极限）

既然我们在 **Loop2（56 层）** 上已经把单卡 A100 推到 `200.8 tok/s` / C16 `1,048.8 tok/s`，下一阶段谁能拿下下面这 **6 个硬核突破点**，就能直接把 Loop2 单卡性能再翻一倍：

1. **💣 核弹级突破 · Loop2 自蒸馏草稿模型（MTP / DFlash2）**：现有草稿头均训在 Loop1（40 层）上，与 Loop2（56 层）分布错位导致接受长度卡在 `2.7–3.0`。用 Loop2 自产轨迹做自蒸馏微调，将接受长度推上 **`≥ 4.0`**，单流稳态直冲 **`320+ tok/s`**！
2. **⚡ 算子级突破 · HyperConnection 单核融合（`combine + norm + down`）**：Loop2 放大了 HC 调用次数（每 token 112 次，吃掉 `3.35 ms` = **decode 总耗时的 36%**！）。融合成单 CUDA/Triton 核打进 **`< 1 ms`**，单流与 C16 吞吐将无损暴涨 **20–30%+**。
3. **🚀 并发与预填突破 · MoE M16/M32 CUDA Graph + Triton Autotune + Humming PK**：修复 M16 CUDA Graph capture 形状错、补全 `sm_80` MoE Triton Autotune 并打通 Humming 路由，C16 直冲 **`2,000+ tok/s`**，8K Prefill 直冲 **`18,000+ tok/s`**。
4. **🧠 智商满贯突破 · Strata 官方 `Loop.safetensors` 精确移植**：解决 V-01，在 SGLang 高并发底座上实现与 Strata 官方 Loop 逐 token 对齐，兼得最强 Loop2 智商与 C16/C32 暴力吞吐。
5. **💾 显存倍增突破 · 真 FA2 重测 FP4 KV + `plefp8` NVMe 并发调优**：把已验证释放 **+20.5 GB VRAM** 的 `plefp8` 与真 FA2 下的 FP4 KV（预计再省 **+6.5 GB**）叠加，单卡 80GB 稳稳跑通 **Loop2 + 2M 上下文 + C32/C48**。
6. **🎯 宽草稿与亚秒首字突破 · `zb12ring` 宽草稿（`DRAFT > 4`）+ QAPI Radix 零改写**：基于 v1.2 已修通的 `zb12ring` 探索 `s4d5`/`s5d6`/`k2s3d6` 宽草稿极限，同时消除代理层前缀改写，把多轮对话 TTFT 压进 **`< 1s`**。

### 🎯 社区开放 RFC 与长期靶心（Open Frontiers）

**社区长期目标**：单卡 80GB · Loop2 全开 · 单流 **`≥ 320 tok/s`** · C16 **`≥ 2,000 tok/s`** · C32 **`≥ 3,000 tok/s`** · **`1M → 2M`** 上下文 · 多轮首字 **`< 1s`**。

| 优先级 | 开放 RFC 方向 | 核心技术瓶颈与预期收益 | 代码与文档入口 |
|:-:|---|---|---|
| **🔥🔥🔥 P0** | **Loop2 自蒸馏草稿模型（MTP / DFlash2）** | 现有开源草稿头均在无 Loop 模型上训练，导致 Loop2 下接受长度（AL）被限制在 2.7–3.0；基于 Loop2 分布自蒸馏微调草稿头，有望直冲 **AL ≥ 4.0、单流 320+ tok/s**。 | [`GOAL.md`](GOAL.md) §3.0 · [`VERDICTS.md`](VERDICTS.md) V-21 |
| **🔥🔥🔥 P0** | **Strata 官方 Loop 架构移植与逐 Token 对齐** | 解决 V-01 核心悬念：在 SGLang 高并发底座上实现与 Strata 官方 `Loop.safetensors` 逐 token 对齐，兼得顶级推理智商与 C16+ 并发吞吐。 | [`VERDICTS.md`](VERDICTS.md) V-01 · [code/rebuild\_scripts/qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py) |
| **🔥🔥 P1** | **HyperConnection 融合 CUDA 算子 (`combine + norm + down`)** | Profiler 实测每 token 112 次 HC mix 消耗 `3.35 ms`（占 decode 总耗时 **36%**）；融合成单核压进 `< 1 ms`，单流与并发将同步跃升。 | [code/V11\_1\_current\_base/payload/sp/sglang/srt/layers/hyperconnection.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/hyperconnection.py) · `hc_mix.py` |
| **🔥🔥 P1** | **MoE M16/M32 CUDA Graph + Triton Autotune + Humming** | 修复 M16 capture 形状错、完成 `sm_80` MoE Triton autotune 并验证 Humming 路由，推动 C16 冲刺 **2,000+**、8K Prefill 冲刺 **18K+**。 | [`VERDICTS.md`](VERDICTS.md) V-08/10/11 · `qwen4_humming_moe.py` |
| **⚡ P2** | **真 FA2 下重测 FP4 KV + PLE NVMe 并发调优** | 叠加 FP4 KV（+6.5 GB）与 PLE 卸载（+20.5 GB）两大显存杠杆，在单卡 80GB 上稳态支持 **2M 上下文 + C32/C48**。 | [iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/) |
| **🌐 P2** | **QAPI Radix 前缀零改写 + vLLM 同口径横评** | 彻底消除代理层前缀扰动把多轮 TTFT 压进 `< 1s`，并建立与 vLLM 的持续自动化同口径横评基准。 | [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) |

---

## 🔬 核心魔改技术深度解析

本项目的核心竞争力不在于“调几个启动参数”，而在于对 **SGLang 1.0.0 引擎、Ampere (`sm_80`) CUDA/Triton 算子、显存拓扑与网关层** 进行了 6 大模块化深度重构：

### 1. ⚡ QSA Triton Decode 加速 (`qsatriton`) 与 Pending Ring 步长根治 (`zb12ring`)
- **瓶颈剖析**：Qwen4 的稀疏注意力（QSA）在原生 decode 路径上存在较高的 kernel 启动与访存开销，成为 `sm_80` 单流与中高并发下的核心瓶颈。
- **魔改实现**：通过 [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py) 将 QSA decode 路径切换至自优化 Triton 实现（联动 `qwen_sparse_attn_backend.py` 与 `qsa/kernel.py`），在**真实生产口径**（`/v1/chat/completions` + 开思考 + 真实文本）下实现：
  - 单流短文 Decode：`164.4 → 200.8 tok/s`（**+22.17%**）
  - C16 并发总吞吐：`782.1 → 1,048.8 tok/s`（**+34.10%**）
  - 质量与显存：**`dnll_vs_base = 0.0000`**、**`top1 = 0.0pp`**，可用显存反增 **`+0.2 GB`**。
- **隐藏 Bug 根治 (`zb12ring`)**：源码级排查发现 SGLang QSA pending ring 存在步长分裂——backend 按步长 `4` 索引，而 pool、metadata、indexer、CUDA Graph 4 处按步长 `16` 索引。`zb12ring` 补丁统一了全部 5 处步长，彻底消除越界隐患并解锁 `DRAFT > 4` 宽草稿探索。

### 2. 🔁 Loop2 虚拟层扩展（40 → 56 层）与 `fast_int8` 原地量化体系
- **推理增强机制**：[qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py) 与 [prepare\_loop\_model.py](https://www.google.com/search?q=code/rebuild_scripts/prepare_loop_model.py) 将 40 个物理层展开为 **56 个虚拟层（Loop K=2）**，在不增加主干权重显存的前提下，通过循环前向显著提升复杂推理与代码能力（控制变量实测确认 Loop2 为质变级增益）。
- **无损 INT8 加速 (`fast_int8 TIER=3`)**：[qwen4\_fast\_int8.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/models/qwen4_fast_int8.py) 与 [w8a8\_int8.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/quantization/w8a8_int8.py) 实现激活原地量化与算子融合；经 v1.2 T14 消融验证，TIER 0–3 各档 `dNLL` 均 `< 0.003`，洗清了额外量化导致掉智的嫌疑。

### 3. 🛠️ 自研 Ampere (`sm_80`) CUDA 算子栈 (`qwen4_sm80_ops` & `zb1_ops.cu`)
- **直击 `sm_80` 硬件特性**：A100 拥有 `624 TOPS INT8` 与 `2,039 GB/s HBM2e` 带宽，但缺乏 Hopper/Ada 的原生 FP8/FP4 Tensor Core。项目手写并迭代了 [qwen4\_sm80\_ops\_v5\~v11.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu) 与 [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu)：
  - **dp4a INT8 MoE 算子**：针对小 batch / decode 阶段的 E=256 稀疏专家计算优化；
  - **定制 MoE Triton Tile 配置**：为 `E=256, N=512/1024/2048` 生成专属 A100 INT8 W8A8 per-channel JSON 配置；
  - **QSA Top-K & RMSNorm+INT8 融合**：压缩逐层小算子启动延迟；
  - **HyperConnection 精准剖析**：明确证伪 HC INT8（质量崩至 5/16，只允许 BF16/FP8），并通过 nsys/profiler 锁定 112 次 HC mix 占 decode 36%（`3.35 ms/tok`），为社区 P1 融合算子攻关标出最精确靶心。

### 4. 💾 撕开单卡显存天花板：PLE FP8 NVMe 卸载 (`plefp8`) 与 Mamba 并发拓扑
- **`plefp8` 显存释放 +20.5 GB**：验证 A100 开源内核驱动原生支持 Linux HMM（属性 `88=1`），并在 Triton/CUDA 层手写 **`uint8` 位解码** 绕开 `sm_80` 不支持 `tl.float8e4nv` 指令的硬件限制，将 PLE 权重卸载至 NVMe 后，可用显存从 **`3.5 GB` 暴涨至 `24 GB`（+20.5 GB）**，为单卡 80GB 冲击 **1M→2M 上下文 + C32** 铺平道路。
- **Mamba 并发陷阱根治**：揭示 Loop2 模式下每条并发请求需占用 **5 个 Mamba 状态槽**；默认 `mamba=24` 会将 C16 并发静默钳制在 4 路，扩展至 **`mamba=80` + `fp8_e5m2` KV + Radix Cache** 后，C16 吞吐瞬间释放至 `1,048–1,087 tok/s`。

### 5. 🎯 MTP 投机解码 (`NEXTN 3/1/4`) 与反作弊「真尺子」评测体系
- **逼近物理带宽极限**：通过 [eagle\_worker\_v2.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/speculative/eagle_worker_v2.py) 接入 `c93e` MTP 草稿头（`NEXTN 3/1/4` + `replayssm 16`），单样本峰值实测飙到 **`318.0 tok/s`**（`accept 3.89`，估算 HBM 读带宽 **`1,925 GB/s`**，触达 A100 `2,039 GB/s` 物理极限的 **94.4%**）。
- **可信工程评测规范**：配套 [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py)（强制 `/v1/chat/completions` + 开思考 + 真实文本 + 预热后中位数）与 [kl\_drift.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/kl_drift.py)（逐 token KL/dNLL 漂移监控），并科学定标同配置复测噪声带（**c1 ±10%、C16 ±5%**），所有优化必须“质量红线全过 + 复测两次 WIN”。

### 6. 🌐 生产级 Go 网关 (`QAPI v1.2`)
- [zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go) 与 [warm.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/warm.go) 提供高并发 OpenAI/Anthropic 协议适配、并发槽管控、SSE+Gzip 流式加速：彻底修复 `effort:none` 400 报错与 Base64 视觉载荷问题，大请求体错误 **`8 → 0`**，C32 压测 **0 错**，实测 TTFT **`232.9 ms`**。

---

## 📊 真实口径性能基准（Loop2 · 56 虚拟层全开）

> **📐 统一评测口径（True Ruler）**：所有标 A 级成绩均严格满足 `/v1/chat/completions` + **开启思考模式（thinking ON）** + **真实文本输入** + **预热后多次中位数**。任何裸 `/generate`、不开思考或固定 token 换算数据均归为 C/D 级，不作有效基线（见 [`VERDICTS.md`](VERDICTS.md) V-03）。

### 1. ZB1 v1.2 核心实测数据（[history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/)）

| 指标 | v1.2 真口径基线 (`base` / `base0`) | v1.2 魔改突破 (`qsatriton` / `cpp8k` / `QAPI v1.2`) | 提升幅度 & 质量红线 | 社区长期靶心 ([`GOAL.md`](GOAL.md)) |
|---|---:|---:|---|---|
| **单流 Decode（短文 · 开思考）** | `164.4` – `181.2 tok/s` | **`200.8 tok/s`** (`qsatriton`) | **🚀 +22.17%** · `dNLL = 0.0000` | `≥ 320 tok/s` |
| **单流 Decode（30K 长文 · 思考 max）** | `152.8` – `164.2 tok/s` | **`157.3 tok/s`** (`final` 候选) | `dNLL = 0.0000` · `error = 0` | `≥ 220 tok/s` |
| **单流极限峰值（生产单样本）** | — | **`318.0 tok/s`** (`accept 3.89`) | 估算 HBM 读带宽 **`1,925 GB/s`**（物理极限 **94.4%**） | 冲刺稳态化 |
| **C16 并发总吞吐（开思考）** | `741.0` – `782.1 tok/s` | **`1,048.8 tok/s`** (`qsatriton`) | **🚀 +34.10%** · `dNLL = 0.0000` | `≥ 2,000 tok/s` |
| **C16 生产实测（V6 尺子）** | — | **`1,086.7 tok/s`** | A 级日志验证，无并发静默截断 | `≥ 2,000 tok/s` |
| **8K Prefill 吞吐** | `7,403.7 tok/s` | **`8,359.0 tok/s`** (`cpp8k`) | **⚡ +12.90%** · `dNLL = 0.0000` | `≥ 18,000 tok/s` |
| **32K / 128K Prefill 吞吐** | `9,128.8` / `8,877.7 tok/s` | **`9,142.7`** / **`8,874.9 tok/s`** | 稳态高吞吐，512K 耗时 `74.0s` | — |
| **1M Prefill（无 MTP）** | `177.2` – `187.7 s` (V10/V11) | — | 精确 `input_ids` 实测 | `≤ 130 s` |
| **多轮第 2 / 第 3 轮 TTFT** | `2.08 s` / `0.24 s` | **`1.89 s`** (`cpp8k`) / **`0.235 s`** | 缓存命中亚秒级首字 | `< 1.0 s` |
| **可用显存余量** | `3.51 GB`（800K KV） | **`3.71 GB`** (`qsatriton`) / **`24 GB`** (`plefp8`) | **💾 释放 +20.5 GB VRAM** | 冲 **1M → 2M** + C32 |
| **QAPI Go 网关（v1.2）** | `bigbody_errors=8`, `nothink=400` | **`bigbody_errors=0`**, **`c32_errors=0`**, **`TTFT 232.9ms`** | 思考/非思考/工具调用/Base64 视觉全过 | 0 卡死 + Radix 命中 |

### 2. 跨版本演进对照（口径全透明）

| 阶段 / 版本 | 核心技术栈 | 代表成绩 | 测量口径 | 等级 | 原始证据 |
|---|---|---|---|:-:|---|
| **Strata 基线** (12/04–12/06) | UD-Q4_K_XL + 官方 Loop2 + MTP spec3（单槽） | 180K Prefill `3,091` / Decode **`81.9 tok/s`**；1M Decode `58.4` | real / 单槽 | **A** | [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) |
| **SGLang Day 1 → v4** (12/06–12/07) | INT8 W8A8 + LoopUS K=2 + MoE Tile | A1 `77.2` / C16 `693.7` / 8K `12,151`；MTP bs1 `189.2` | gen syn | **B** | [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) |
| **SGLang v6 (R6)** (12/07) | dp4a MoE + fast_int8 + 1M + MTP | 1M+MTP `263.51s` (A)；A2 `246.7–274` / C16 `1,416–1,456`（旧合成口径） | gen syn / 固定 159 tok | **A / C** | [history/delta\_stage/](https://www.google.com/search?q=history/delta_stage/) |
| **SGLang v7** (12/07) | SDPA 假 FA2 shim | A2 `224.5` / C16 `899` / FP4 KV `16.7`（已作废） | shim | **D** | [code/DELTA\_V9\_FINAL\_20261208/](https://www.google.com/search?q=code/DELTA_V9_FINAL_20261208/) |
| **V10.1 / V10.3 / V11.1** (12/08) | 独立复核 + 真 FA2 + 定位 `MAMBA=24` | 1M `177.2–187.7s`；8K `10.5K–12.8K`；MTP `170–183` (AL 2.65–2.80) | 混合 / client batch | **A / B** | [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) |
| **V6best Prod** (12/09) | V11.1 底座 + V6 补丁 + c93e MTP + mamba 80 | 30K 思考 max **`147.3`**；C16 **`1,086.7`**；单样本峰值 **`318`** | chat real / V6 尺子 | **A** | [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) |
| **ZB1 v1.2 Final** (12/10) | `zb12ring` + `qsatriton` + `cpp8k` + QAPI v1.2 | 真口径单流 **`200.8` (+22.2%)** / C16 **`1,048.8` (+34.1%)** / 8K **`8,359`** | **chat real think** | **A** | [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) |

---

## 🏗️ 全栈技术架构

```text
   🧑‍💻 开发者 / Agent / OpenAI & Anthropic 客户端 (SSE + Gzip)
                              │
                              ▼
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  🌐 QAPI v1.2 (高性能 Go 生产网关 · zb1_fast.go / warm.go)            ║
  ║  · 并发槽管控 · effort:none 修复 · Base64 视觉 · bigbody 0 报错      ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼  127.0.0.1:30000
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ SGLang 1.0.0 深度魔改引擎 (V11.1 底座 + V6 补丁 + ZB1 v1.2)      ║
  ║  ├─ 🧠 模型拓扑 : Qwen4-35B-A3B (MoE E=256) · Avesed INT8 W8A8       ║
  ║  ├─ 🔁 推理增强 : Loop2 (K=2, 40→56 虚拟层) + fast_int8 TIER=3       ║
  ║  ├─ 🎯 投机解码 : MTP NEXTN 3/1/4 (c93e 头) + zb12ring 步长统一      ║
  ║  ├─ 🔦 注意力层 : QSA 稀疏注意力 + qsatriton (+22%/+34%) + Top-K     ║
  ║  ├─ 🛠️ 自研算子 : sm_80 CUDA (dp4a MoE / HC Mix / RMSNorm+INT8)      ║
  ║  └─ 💾 显存管理 : 800K fp8_e5m2 KV · Radix · mamba 80 · plefp8       ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │  🟢 NVIDIA A100-SXM4-80GB (sm_80 · 2,039 GB/s HBM · 624 TOPS INT8)   │
  │  🔧 模块化设计：欢迎移植至 RTX 3090 / 4090 / A800 / L40S / H100      │
  └──────────────────────────────────────────────────────────────────────┘
```

---

## 🛠️ 开发者二次魔改指南（Modder's Playbook）

想基于本仓库直接动手改算子、改引擎、调参数或移植到其他显卡？按下面 5 条模块化路径直接开干：

### 路径 1：魔改 CUDA / Triton 算子（冲刺极致单核）
- **核心入口**：[zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu)、[qwen4\_sm80\_ops\_v5.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu)、[qwen4\_sm80\_ops\_v11.cu](https://www.google.com/search?q=code/V11_1_current_base/payload/opt/sglang_a100/qwen4_sm80_ops_v11.cu)、[hyperconnection.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/hyperconnection.py)
- **工作流**：修改 `.cu` / Triton 核 → 运行 [build\_ext.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/build_ext.py) 编译扩展 → 跑 [selftest\_dp4a.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_dp4a.py) / [selftest\_hc2.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_hc2.py) / [selftest\_humming.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_humming.py) 单元测试 → 接入 `eval_profile.sh` 验真口径与 KL 漂移。

### 路径 2：魔改 SGLang 引擎、QSA 与投机解码
- **核心入口**：[zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py)（集中管理 v1.2 所有可逆热补丁）、[qwen\_sparse\_attn\_backend.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/layers/attention/qwen_sparse_attn_backend.py)、[eagle\_worker\_v2.py](https://www.google.com/search?q=code/V11_1_current_base/payload/sp/sglang/srt/speculative/eagle_worker_v2.py)、[qwen4\_loopus\_port.py](https://www.google.com/search?q=code/rebuild_scripts/qwen4_loopus_port.py)
- **工作流**：在 `zb12_patch.py` 新增补丁模块 → 通过 [patches/apply.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh) 应用并保留可回退路径 → 用 [bin/restore.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/restore.sh) 一键回滚。

### 路径 3：新增实验 Profile（零改代码调参打榜）
- **核心入口**：[iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/)（内置 39 份开箱即用 `.env` 配置）
- **工作流**：复制 `qsatriton.env` 或 `final.env` 改名新建你的配置（如调整 `CPP/MPT`、投机深度 `s4d5`/`s5d6`、`MRR`、`plefile`、`fp4kv`）→ 一行跑完评测与质量红线：`bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh <your_profile> quick`。

### 路径 4：二次开发 Go 网关（QAPI）
- **核心入口**：[iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/)（`zb1_fast.go`、`main_zh.go`、`warm.go`、`errors_zh.go`）
- **工作流**：修改路由/并发控制/Radix 前缀透传逻辑 → 运行 `go test ./...`（`zb1_fast_test.go` / `strip_test.go`）→ 用 [qapi/ab\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/ab_test.py) 做新旧 A/B 压测对比 → [qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh) 发布。

### 路径 5：跨卡移植（3090 / 4090 / A800 / L40S / H100）
- 替换或重新 autotune [code/V11\_1\_current\_base/payload/moe\_cfg/](https://www.google.com/search?q=code/V11_1_current_base/payload/moe_cfg/) 中的设备名称与 tile JSON（可用 [autotune\_moe\_v10.py](https://www.google.com/search?q=code/V11_1_current_base/payload/opt/sglang_a100/autotune_moe_v10.py)），按目标架构修改 `.cu` 编译目标（`sm_86`/`sm_89`/`sm_90`），即可复用整套 Loop2 + QSA Triton + QAPI 架构！

---

## 🗺️ 仓库全文件结构详解

本仓库所有脚本、补丁、配置、评测工具与文档均按模块清晰分层，以下是**逐文件说明**，方便你精准定位任意代码：

### 1. 根目录核心文档（项目总纲与导航）

| 文件 | 定位 | 详细说明 |
|---|---|---|
| [`00_START_HERE.md`](00_START_HERE.md) | 🧭 新人入口 | 开发者与 AI Agent 快速上手本仓库的 20 分钟导览路线图 |
| [`GOAL.md`](GOAL.md) | 🎯 长期路线图 | 性能终极靶心、功能红线、按收益排序的 8 大提速杠杆与演进规划 |
| [`PROGRESS.md`](PROGRESS.md) | 📡 最新进展 | 当前版本性能基线、v1.2 最新验证结论与待攻克的高杠杆项 |
| [`VERDICTS.md`](VERDICTS.md) | ⚖️ **技术判决书** | **25 条技术路线独立复审**（已成立 WIN / Bug 可修 / 测量无效 / 永久淘汰），避坑必读 |
| [`HISTORY.md`](HISTORY.md) | 📜 版本演进账 | 从 Strata 到 SGLang v4/v6/V10/V11/ZB1 的完整技术演进与 A/B/C/D 级成绩档案 |
| [`ENV.md`](ENV.md) | 🔧 软件栈字典 | GPU 架构、Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3 依赖说明 |
| [`RULES.md`](RULES.md) | 🛡️ 工程规范 | 实验可复现纪律、进程管理规范与评测口径红线 |
| [`REQUIREMENTS.md`](REQUIREMENTS.md) | 📌 架构红线 | 核心特性约束（Loop2 必开、C16+ 并发、多模态视觉、长上下文等） |
| [`PROTOCOL.md`](PROTOCOL.md) | 🤝 协作协议 | 多角色（架构设计 / 实验执行 / 独立审查）之间的任务交接与回执格式 |
| [`INDEX.md`](INDEX.md) | 🗂️ 目录清单 | 完整目录树与模块体积索引 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 🌟 贡献指南 | PR 流程、评测规范、提交前敏感信息自检要求与推荐认领方向 |
| [LICENSE](https://www.google.com/search?q=LICENSE) / [NOTICE](https://www.google.com/search?q=NOTICE) | 📜 开源协议 | 原创代码与文档采用 MIT 协议；第三方修改文件（SGLang/PyTorch/FlashInfer 等）版权声明 |

### 2. 最新主线迭代包：`iterations/ZB1_ITER_01_v1_2_final/`（⭐ 核心开发主目录）

#### 2.1 顶层说明与任务编排
| 文件 | 说明 |
|---|---|
| [FINAL\_HANDOFF\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md) | **v1.2 权威技术手册**：汇总全部核心补丁、配置、上线路径与实测结论 |
| [00\_README\_FIRST.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/00_README_FIRST.md) / [MISSION.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/MISSION.md) | v1.2 迭代包入口指南与核心技术目标 |
| [CHANGES\_1\_1.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_1.md) / [CHANGES\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_2.md) / [CHANGES\_1\_2\_1.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/CHANGES_1_2_1.md) | v1.1 → v1.2 → v1.2.1 逐版变更日志 |
| [TASKS.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/TASKS.md) / [tasks.json](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/tasks.json) | T00–T31 系统化实验矩阵定义（人类可读版 + 机器调度 JSON） |
| [MANIFEST.sha256](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/MANIFEST.sha256) / [PACKAGE\_PROVENANCE.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/PACKAGE_PROVENANCE.md) | 迭代包全文件 SHA256 校验清单与构建溯源说明 |

#### 2.2 核心算子与引擎补丁：`iterations/ZB1_ITER_01_v1_2_final/patches/`（11 个文件）
| 文件 | 说明 |
|---|---|
| [zb12\_patch.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb12_patch.py) | **⭐ 核心热补丁集**：统一实现 `zb12ring`（QSA pending ring 步长修复）、`qsatriton`（Triton QSA decode）、`plefp8`（`uint8` 位解码绕过 `fp8e4nv`）及宽草稿闸门 |
| [apply.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh) | 补丁一键应用入口脚本（支持按特性名叠加并备份原文件） |
| [zb1\_ops.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cu) / [zb1\_ops.cpp](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.cpp) / [zb1\_ops.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/zb1_ops.py) | ZB1 自定义 CUDA 扩展源码、PyBind11 C++ 绑定与 Python 调用封装 |
| [qwen4\_sm80\_ops\_v5.cu](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/qwen4_sm80_ops_v5.cu) | `sm_80` 专属 CUDA 算子内核（dp4a MoE / HC mix / RMSNorm+INT8） |
| [build\_ext.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/build_ext.py) | 自定义 CUDA 算子编译构建脚本 |
| [mtprefill\_profile.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/mtprefill_profile.py) | 多线程 Prefill 性能剖析工具 |
| [selftest\_dp4a.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_dp4a.py) / [selftest\_hc2.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_hc2.py) / [selftest\_humming.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/selftest_humming.py) | dp4a 算子、HC2 融合与 Humming MoE 独立数值等价性自测脚本 |

#### 2.3 评测、质检与运维工具链：`iterations/ZB1_ITER_01_v1_2_final/bin/`（29 个文件）
&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 点击展开全部 29 个工具脚本详解&lt;/b&gt;&lt;/summary&gt;

| 分类 | 文件 | 说明 |
|---|---|---|
| **真口径测速与汇总** | [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py) | 核心真口径基准脚本（短文/30K/C16/8K–128K Prefill/多轮 TTFT） |
| | [eval\_profile.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh) / [final\_driver.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/final_driver.sh) | 端到端实验驱动（启动服务 → 测速 → KL 质检 → 归档） |
| | [compose\_final.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/compose_final.py) / [summarize.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/summarize.py) / [zb1\_result.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/zb1_result.py) | 多项 WIN 组合验证与实验结果汇总生成器 |
| | [soak.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/soak.py) / [profile\_decode.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/profile_decode.py) | 长时间稳定性浸泡压测与 Decode 逐算子耗时剖析 |
| **质量与正确性防线** | [kl\_drift.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/kl_drift.py) / [rekl.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/rekl.sh) | 逐 token dNLL / Top-1 漂移质量红线校验 |
| | [parser\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/parser_test.py) / [audit.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/audit.py) / [zb1\_check.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/zb1_check.py) | 思考/工具调用解析器回归、静态审计与环境健康检查 |
| | [build\_corpus.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py) | 本地 >1.1M token 评测语料重建工具 |
| **服务启动与回滚** | [serve\_zb1.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/serve_zb1.sh) / [preflight.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/preflight.sh) / [watchdog.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/watchdog.py) | 引擎统一启动脚本、启动前自检与运行期守护进程 |
| | [snapshot.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/snapshot.sh) / [restore.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/restore.sh) / [pack\_result.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/pack_result.sh) | 补丁前快照、一键回滚与实验日志打包脚本 |
| **专项探测与工具链** | [build\_fa2.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_fa2.sh) / [install\_fa2.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/install_fa2.sh) / [fa2\_verify.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/fa2_verify.py) / [install\_nvcc.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/install_nvcc.sh) | 真 FlashAttention-2 编译安装、防伪校验与 NVCC 工具链安装 |
| | [ple\_probe.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/ple_probe.py) | HMM 属性探测与 PLE NVMe 卸载可行性验证 |
| | [draft\_moe\_cfg.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/draft_moe_cfg.py) / [moe\_cfg\_fix.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/moe_cfg_fix.py) | MoE Triton 配置文件生成与修复 |
| | [build\_tokmap.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/build_tokmap.py) / [tokfix.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/tokfix.py) | Tokenizer 映射构建与修复工具 |

&lt;/details&gt;

#### 2.4 39 份开箱即用调优配置：`iterations/ZB1_ITER_01_v1_2_final/profiles/`
&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 点击展开全部 39 份 `.env` 调优配置分类说明&lt;/b&gt;&lt;/summary&gt;

| 调优方向 | 包含配置文件 | 用途说明 |
|---|---|---|
| **核心基线与推荐组合** | `base.env`, `ref.env`, `qsatriton.env`, `final.env`, `prof.env` | 标准基线、参考对照、**Triton QSA 冠军档**、最终组合档与 Profiling 档 |
| **Prefill 与分块调优** | `cpp8k.env`, `cpp16k.env`, `mtprefill.env`, `mtr64.env`, `mtrlazy.env`, `fa2.env` | Chunked Prefill 8K/16K（**8K Prefill +12.9%**）、多线程预填与 FA2 开关 |
| **投机解码宽度探索** | `s2d3.env`, `s4d5.env`, `s5d6.env`, `s6d7.env`, `k2s3d6.env`, `draftcfg.env` | 不同 MTP 步数/草稿数（2/3 → 6/7）与 K=2 组合实验 |
| **超长上下文与显存杠杆** | `ctx1m.env`, `ctx1500k.env`, `ctx2m.env`, `fp4kv.env`, `plefile.env`, `mrr24.env`, `mrr32.env`, `mrr32ple.env` | 1M / 1.5M / 2M 上下文、FP4 KV、**PLE NVMe 卸载（+20.5 GB）** 与最大并发槽 MRR 24/32 |
| **量化与算子消融** | `tier0.env`, `tier1.env`, `tier2.env`, `dp4a.env`, `hc2.env`, `humming.env`, `moecfg.env`, `w4a8.env`, `pgraph.env` | `fast_int8` 0–2 档消融、dp4a MoE、HC2 融合、Humming、W4A8 与 Piecewise CUDA Graph |
| **解析器与词表实验** | `parser4.env`, `tokfix.env`, `tokmap16k.env`, `tokmap32k.env`, `sef.env` | Qwen4 解析器、Tokenizer 修复与小词表映射（16K/32K） |

&lt;/details&gt;

#### 2.5 高性能 Go 生产网关：`iterations/ZB1_ITER_01_v1_2_final/qapi/`
| 文件 | 说明 |
|---|---|
| [qapi/src/zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go) | **⭐ 网关核心**：高并发槽控制、SSE 流式转发、`effort:none` 修复、Base64 视觉与大请求体零报错 |
| [qapi/src/main\_zh.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/main_zh.go) / [warm.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/warm.go) / [errors\_zh.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/errors_zh.go) | 服务入口、连接预热模块与中文错误封装 |
| [qapi/src/zb1\_fast\_test.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast_test.go) / [strip\_test.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/strip_test.go) / [go.mod](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/go.mod) | Go 单元测试与模块依赖定义 |
| [qapi/ab\_test.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/ab_test.py) / [deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh) / [mkrun.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/mkrun.py) | 网关 A/B 自动化压测、编译部署与运行包装脚本 |

### 3. 引擎底座与历史算子库：`code/`

&lt;details&gt;
&lt;summary&gt;&lt;b&gt;📂 点击展开 `code/` 下全部核心 SGLang 魔改源码、CUDA 内核与回归测试&lt;/b&gt;&lt;/summary&gt;

| 目录 | 核心文件详解 |
|---|---|
| **[code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/)** | **生产底座全量包（V11.1）**：<br>• 部署校验：`APPLY_V11_1.sh`、`VERIFY_SHA256.sh`、`FILES.tsv`<br>• **SGLang 魔改核心源码** (`payload/sp/sglang/`)：`qwen_sparse_attn_backend.py`、`qsa/kernel.py`、`qsa/qsa_indexer.py`、`hyperconnection.py`、`hc_mix.py`、`w8a8_int8.py`、`qwen4_fast_int8.py`、`qwen4_humming_moe.py`、`qwen4_loopus_port.py`、`eagle_worker_v2.py`、`kv_cache_hook.py`、`model_runner.py`、`fused_moe_triton_config.py`<br>• 底层补丁：`flashinfer/data/include/flashinfer/sampling.cuh`、`torch/utils/cpp_extension.py`<br>• **A100 MoE Triton 配置** (`payload/moe_cfg/`)：6 份 `E=256, N=512/1024/2048` INT8 W8A8 调优 JSON<br>• **CUDA 内核与脚本** (`payload/opt/sglang_a100/`)：`qwen4_sm80_ops_v10.cu`、`qwen4_sm80_ops_v11.cu`、`autotune_moe_v10.py`、`update_mtp_weights_v11_1.py`、`verify_mtp_equiv.py`、`probe_fp4_kv_sm80.py`、`probe_humming_sm80.py`、`multimodal_verify.py`、`run_quality_16.py` 等 |
| **[code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/)** | 叠加在底座上的 **7 个生产补丁**（`hc_mix.py`、`hyperconnection.py`、`kv_cache_hook.py`、`qwen4_fast_int8.py`、`qwen_sparse_attn_backend.py`、`w8a8_int8.py`、`flash_attn/__init__.py`）+ `kernel/qwen4_sm80_ops_v6.cu` |
| **[code/rebuild\_scripts/](https://www.google.com/search?q=code/rebuild_scripts/)** | 模型权重构建工具链：`fetch_int8.sh`、`prepare_int8_model.py`、`prepare_loop_model.py`、`prepare_virtual_model.py`、`qwen4_loopus_port.py`、`k2r.sh` |
| **[code/V10\_5\_SANITIZED\_REVIEW/](https://www.google.com/search?q=code/V10_5_SANITIZED_REVIEW/)** | 独立技术评审报告 `INDEPENDENT_REVIEW_20261208.md` + 4 套核心回归测试（`test_bench_v105.py`、`test_equivalence_v105.py`、`test_kernel_contracts_v105.py`、`test_runtime_v105.py`） |
| **[code/V11\_2\_R1/](https://www.google.com/search?q=code/V11_2_R1/)** & **[code/DEPLOY\_V6BEST/](https://www.google.com/search?q=code/DEPLOY_V6BEST/)** | 同口径对比脚本 `perf_v6_same_ruler.py`、生产部署件与 Humming v112 路由实验 |
| **[code/DELTA\_V7\~V10\*](https://www.google.com/search?q=code/)** | v7 / v8 / v9 / v10 / v10.1 / v10.3 / v10.4 历史演进增量包 |

&lt;/details&gt;

### 4. 快照、证据链、文档与 CI：`pod_snapshot/` · `history/` · `docs/` · `scripts/`

| 目录 | 说明 |
|---|---|
| [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) | 生产环境精确代码对照：`sglang_original/` vs `sglang_changed/` diff、`pip_freeze.txt`、模型配置与运行参数 |
| [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) | **v1.2 全量原始证据（261 文件）**：T00–T30 JSON、30+ 档实验 `runs/*/summary.json`、`microbench/`、`qapi/ab.json`、`final/compose.json` |
| [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) | V11.1 交付日志、MTP 等价性金标准 `mtp_equiv_gold.json` 与 `g1–g14` 验收记录 |
| [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) | 早期多引擎调研（llama.cpp / ExLlamaV3 / vLLM / SGLang / 910B2）、Qwen4 架构分析与 Strata Loop2 实测档案 |
| [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) · [delta\_stage/](https://www.google.com/search?q=history/delta_stage/) · [work/](https://www.google.com/search?q=history/work/) | SGLang 早期排雷清单（P01–P41）、MFU 原始数据、R2–R6/V6/V9 完整日志与调试工具 |
| [docs/](https://www.google.com/search?q=docs/) & [handoff/](https://www.google.com/search?q=handoff/) | 迭代计划（`ITER_01_PLAN.md`）、诊断规范与验收报告（[docs/iteration/acceptance/](https://www.google.com/search?q=docs/iteration/acceptance/)） |
| [scripts/check\_secrets.py](https://www.google.com/search?q=scripts/check_secrets.py) | 自动化敏感信息扫描脚本（联动 GitHub Actions CI，供贡献者提交 PR 前自检） |

---

## 🚀 5 分钟快速上手

> **前置准备**：自备 **A100-80GB (`sm_80`)**（或其他拟魔改 GPU）、**Qwen4-35B-A3B INT8 W8A8 权重**（`Avesed/Qwen4-35B-A3B-INT8-W8A8`）与对应 **Loop adapter**。

### 路径 A：直接体验 ZB1 v1.2 Final（推荐 ⭐）

```bash
# 1. 阅读 v1.2 技术手册
cat iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md

# 2. 用本地文本生成 >1.1M token 评测语料
python3 iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py

# 3. 应用 v1.2 核心补丁（zb12ring 步长统一 + qsatriton Triton 加速）
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh zb12ring
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh qsatriton

# 4. 一键运行真口径测速 + KL 质量红线校验
bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh qsatriton quick
```

### 路径 B：从零构建完整底座

1. **配置环境**：参照 [`ENV.md`](ENV.md) 安装 Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3。
2. **叠加补丁**：执行 [code/V11\_1\_current\_base/APPLY\_V11\_1.sh](https://www.google.com/search?q=code/V11_1_current_base/APPLY_V11_1.sh) → 叠加 [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) 补丁 → 叠加 v1.2 `zb12ring` 与 `qsatriton`。
3. **准备模型**：运行 `prepare_int8_model.py` → `prepare_loop_model.py`（构建 56 虚拟层）→ `update_mtp_weights_v11_1.py`（挂载 `c93e` MTP 草稿头）。
4. **启动全栈**：使用 `serve_zb1.sh` 启动引擎（**`mamba=80` 槽位以释放 C16+ 并发**），再用 [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh) 启动 QAPI Go 网关。
5. **回归验证**：运行 `bin/bench_zb1.py` + `kl_drift.py` + `soak.py`。

---

## ⚖️ 25 条技术方向复审判决

以下精选自 [`VERDICTS.md`](VERDICTS.md) 的 25 条独立复审结论，帮助社区开发者快速区分**已验证增益、可修 Bug 与已证伪死路**：

| ID | 技术方向 | 复审判决 | 一句话核心依据 |
|---|---|---|---|
| **V-23** | **QSA Decode 走 Triton (`qsatriton`)** | **🏆 成立（WIN）** | 真口径 c1 **+22.2%（200.8 t/s）**、C16 **+34.1%（1,048.8 t/s）**，`dNLL = 0` |
| **V-22** | **QSA Pending Ring 步长统一 (`zb12ring`)** | **✅ Bug 已修** | 根治 backend 步长 4 vs 其余 4 处步长 16 的不匹配，解锁宽草稿探索 |
| **V-05/PLE** | **PLE 卸载至 NVMe (`plefp8`)** | **🔧 已跑通（待压测）** | 开源驱动支持 HMM（attr 88=1）；`uint8` 位解码绕过 `fp8e4nv`，可用显存 **3.5 → 24 GB** |
| **V-01** | **Loop Adapter 选型** | **⚠️ 核心 RFC** | 生产用 LoopUS，尚未与 Strata 官方 `Loop.safetensors` 完成逐 token 对齐 |
| **V-02** | **`fast_int8 TIER=3` 额外量化** | **✅ 洗清嫌疑** | v1.2 T14 实测 TIER 0–3 `dNLL` 均 `< 0.003`，无明显质量损伤 |
| **V-21** | **Loop2 下草稿接受率偏低** | **🚀 P0 头号杠杆** | 现成 MTP/DFlash2 均训在无 Loop 模型上；自蒸馏微调是冲刺 320+ tok/s 的关键 |
| **V-03** | **历史“274 / 1,455”合成跑分** | **❌ 口径无效（D）** | 裸 `/generate` + 不开思考 + 固定 159 token 换算，禁用作有效基线 |
| **V-05** | **FP4 KV “16.7 t/s 淘汰”** | **🔄 测量无效（待重测）** | 跑在假 FA2 shim 上，真 FA2 下尚未评测；理论可省 6.5 GB 显存 |
| **V-06/07** | **DFlash2 & `DRAFT > 4` 宽草稿** | **🔧 Bug 可修** | 受限于 QSA 链式约束与 loop aux 解包，v1.2 已移植宽草稿闸门 |
| **V-09** | **C16 并发异常掉速至 284** | **✅ 配置定位（A）** | `MAMBA=24` 下 Loop2 每请求占 5 槽导致并发被静默锁死在 4；改 `mamba=80` 恢复 1,087 |
| **V-12** | **HC INT8 量化** | **☠️ 永久淘汰（A）** | 质量崩至 5/16、工具调用失灵；HC 仅允许 BF16（FP8 待测） |
| **V-24** | **树形草稿 `topk=2`** | **☠️ 永久淘汰** | QSA target verify 与 `replayssm` 源码层面均只支持链式投机 |
| **V-25** | **同配置复测噪声带** | **📏 科学定标** | 实测 c1 ±10%、C16 ±5%，所有胜负判定均按噪声带校准 |

---

## 📜 项目技术演进里程碑

| 阶段 | 时间 | 核心技术突破 |
|---|---|---|
| **🌱 Phase 1 · 多引擎摸底** | `2026-10-25` – `11-07` | 横向评测 llama.cpp / ik_llama.cpp / ExLlamaV3 / vLLM / SGLang / 昇腾 910B2；搭建初代 Go 网关 QAPI；完成 Qwen4 Day-0 架构分析。 |
| **🔮 Phase 2 · Loop2 验证** | `12-04` – `12-06` | 在 Strata 上跑通 1M + 官方 Loop2 + MTP + GPU 视觉；控制变量实测确认 Loop2 显著提升推理质量，确立 Loop2 为核心架构基石。 |
| **⚡ Phase 3 · SGLang 算子栈** | `12-06` – `12-07` | 迁移至 SGLang 1.0.0 + INT8 W8A8 + LoopUS K=2（56 虚拟层）；开发 `qwen4_sm80_ops` v1→v6（dp4a MoE / `fast_int8` / HC mix / QSA top-k），首次单卡同时跑通 1M + Loop2 + MTP + C16。 |
| **🔥 Phase 4 · 独立审计与回归** | `12-08` | 引入独立对抗审查与 4 套单元测试；证伪 HC INT8 与假 FA2 shim；1M Prefill 压至 `177.2–187.7s`；定位 HC mix 36% 耗时占比与 `MAMBA=24` 并发锁死陷阱。 |
| **🎯 Phase 5 · 生产定型与真口径** | `12-09` | 换装 `c93e` MTP 头 + `mamba=80` + 800K KV + Radix Cache，C16 达 `1,086.7 tok/s`，单样本峰值 `318 tok/s`（94.4% HBM 带宽）；确立「chat + 开思考 + 真文本」统一评测尺子。 |
| **🚀 Phase 6 · ZB1 v1.2 开源社区** | `12-10` | 发布 ZB1 v1.2：`qsatriton`（+22.2% / +34.1%）、`cpp8k`（+12.9%）、`zb12ring` 步长修复、`plefp8`（+20.5 GB VRAM）、QAPI v1.2，全面开放社区共创。 |

---

## 🤝 参与贡献、协作说明与开源协议

欢迎提交任何形式的 **CUDA/Triton 算子 PR、SGLang 补丁、跨卡 Profile、Go 网关优化或负向实验复盘**（完整规范见 [`CONTRIBUTING.md`](CONTRIBUTING.md)）：

1. **🔒 提交前务必脱敏自检**：提 PR 前请运行 `python3 scripts/check_secrets.py`，确保你提交的日志、配置和脚本中不包含个人 API Key、Token、私钥、真实 IP 或本地私密路径。
2. **📏 遵循统一真口径**：提交性能数据时请注明 GPU/驱动/引擎版本、思考模式开关、输入输出长度、预热次数、原始日志与 A/B/C/D 可信度等级（**失败记录同样欢迎**）。
3. **↩️ 保持补丁可回退**：新特性请标明基线版本、修改文件以及 `APPLY` / `RESTORE` 方式；仓库不接收模型权重、闭源二进制或未授权第三方源码。
4. **🤖 AI 协同工程**：本项目广泛采用多模型 AI 协同完成算子编写、实验编排与对抗审查（Claude Opus 5.5 / GPT-6.1 Sol / Gemini 4 Neon / DeepSeek V4.11017 / Qwen4 Max / GLM-5.4 等），也欢迎社区开发者带着自己的 AI Coding Agent 一起来提交 PR！
5. **📜 开源许可与免责**：原创代码与文档遵循 **[MIT License](https://www.google.com/search?q=LICENSE)**；修改的第三方开源文件（SGLang / PyTorch / FlashInfer / Qwen 等）沿用各自原许可证，详见 [NOTICE](https://www.google.com/search?q=NOTICE)。本仓库不含模型权重或专有源码，与相关软硬件厂商无隶属关系。

&lt;div align=&quot;center&quot;&gt;

```text
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ ZHABENG OPEN LAB · 探索单卡算力的物理边界，开放给每一位极客！     ║
  ║  🌟 Star · 🍴 Fork 魔改 · 💬 认领 RFC · 🛠️ 提个 PR · 共创算力巅峰！  ║
  ╚══════════════════════════════════════════════════════════════════════╝
```

&lt;/div&gt;
