&lt;div align=&quot;center&quot;&gt;

```text
 ███████╗██╗  ██╗ █████╗ ██████╗ ███████╗███╗   ██╗ ██████╗      █████╗  ██╗ ██████╗  ██████╗
 ╚══███╔╝██║  ██║██╔══██╗██╔══██╗██╔════╝████╗  ██║██╔════╝     ██╔══██╗███║██╔═████╗██╔═████╗
   ███╔╝ ███████║███████║██████╔╝█████╗  ██╔██╗ ██║██║  ███╗    ███████║╚██║██║██╔██║██║██╔██║
  ███╔╝  ██╔══██║██╔══██║██╔══██╗██╔══╝  ██║╚██╗██║██║   ██║    ██╔══██║ ██║████╔╝██║████╔╝██║
 ███████╗██║  ██║██║  ██║██████╔╝███████╗██║ ╚████║╚██████╔╝    ██║  ██║ ██║╚██████╔╝╚██████╔╝
 ╚══════╝╚═╝  ╚═╝╚═╝  ╚═╝╚═════╝ ╚══════╝╚═╝  ╚═══╝ ╚═════╝     ╚═╝  ╚═╝ ╚═╝ ╚═════╝  ╚═════╝
       ⚡ 炸 绷 计 划 · 单卡 A100-80G (sm_80) 算力极限共创社区 · 100% AI 协作打磨 ⚡
```

### 🚀 把单卡 A100-80GB 炸到物理带宽的 94.4% —— 面向全网极客开放的「推理优化小社区」

**Qwen4-35B-A3B · Loop2 (56 虚拟层) · INT8 W8A8 · QSA Triton 加速 · MTP 投机解码 · 自研 `sm_80` CUDA 算子 · 800K→2M 上下文 · C16+ 并发 · Go 生产网关**

[](#-欢迎来到炸绷小社区这里随便你折腾)
[](ENV.md)
[Engine](https://www.google.com/search?q=code/V11_1_current_base/)
[Release](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md)
[](#-ai-协作军团100-ai-驱动的工程奇迹)
[](SANITIZATION.md)
[License](https://www.google.com/search?q=LICENSE)

<br/>

[**🎢 社区共创游乐场**](#-欢迎来到炸绷小社区这里随便你折腾) · [**🔥 六大王牌优势**](#-为什么炸绷-a100-领先社区) · [**📊 真口径战绩**](#-硬核战绩总览真实口径) · [**🏗️ 全栈架构**](#️-全栈技术架构) · [**📜 47天六大纪元**](#-项目全史47-天六大纪元极限征程) · [**🗺️ 开箱即用索引**](#️-开箱即用全仓库导航索引) · [**🚀 快速上手**](#-5-分钟上手与复现指南) · [**⚖️ 25条复审**](#-25-条技术方向复审判决精华)

&lt;/div&gt;

> **✨ English TL;DR** — Welcome to **ZHABENG A100**, an open, community-first inference hacking playground and 100% AI-engineered archive pushing **Qwen4-35B-A3B (MoE, E=256) + Loop2 (56 virtual layers)** to the physical edge of a **single NVIDIA A100-SXM4-80GB (`sm_80`)** inside a strict 16 GiB swap-free container. Highlights: **`qsatriton` (+22.2% single-stream `200.8 tok/s` / +34.1% C16 `1,048.8 tok/s` at 0.0000 dNLL)**, single-sample bursts up to **`318 tok/s` (`1,925 GB/s` estimated HBM bandwidth — 94.4% of A100's ceiling)**, **`plefp8` (+20.5 GB VRAM freed via NVMe PLE offload)**, **`zb12ring` (fixed hidden QSA pending-ring stride bug)**, **QAPI v1.2 Go gateway**, **25 adversarial technical verdicts**, and 47 days of full benchmarks, logs, and postmortems. **Fork it, hack it, break our records, and push single-GPU compute to the peak together!**

---

## 🎢 欢迎来到「炸绷小社区」：这里随便你折腾！

> **这不是一份高高在上的“结项归档”，而是一座为所有算力极客敞开大门的开源实验室！🧪**
>
> 我们已经靠 100% AI 协作把单卡 A100 推到了社区领先的高度，但**单卡算力的天花板远不止于此**。我们把 47 天的全部源码、CUDA/Triton 补丁、踩坑血泪、真尺子脚本和 3,239 个文件全部摊开在桌面上——**零藏私、零门槛、随便拿去改、随便来炸榜！**

### 🧭 在这个小社区里，你可以怎么玩？

| 玩法 | 适合谁？ | 怎么直接开干？ |
|---|---|---|
| **🏆 打榜破纪录** | 调参大师 / 算子玩家 / 极限压榨党 | 拉下真尺子 [bench\_zb1.py](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/bench_zb1.py)，只要你在**真实口径**下跑出更快的单流、C16 或 Prefill，欢迎直接提 PR 把你的方案和成绩刻进社区战报！ |
| **🔥 揭榜攻硬骨头** | CUDA / Triton / SGLang / vLLM / 蒸馏硬核玩家 | 从下面 6 大高悬赏方向里任挑一个最戳你的痛点，开 Issue 组队集思广益，或者直接甩代码 PR！ |
| **💥 晒翻车现场** | 所有实战踩坑的兄弟 | **在炸绷社区，一份带日志的失败实验和一份提速 30% 的 PR 一样值钱！** 帮社区少烧 500 块钱算力，你就是社区功臣！ |
| **🃏 跨卡魔改 / 抄作业** | 3090 / 4090 / A800 / L40S / H100 玩家 | 随便把我们的 QSA Triton 补丁、Loop2 虚拟层脚本、Go 网关 QAPI 移植到你的卡或引擎上，欢迎发 Discussion 分享你的实测战果！ |

### 🎯 社区高悬赏共创方向（Open Frontiers · 等你来领！）

我们的终极梦想：**单卡 A100-80GB · Loop2 全开 · 单流 `≥ 320 tok/s` · C16 `≥ 2,000 tok/s` · C32 `≥ 3,000 tok/s` · `1M → 2M` 上下文 · 多轮首字 `< 1s`！**

| 悬赏等级 | 攻坚方向 | 为什么香？（预期收益） | 切入点直达 |
|:-:|---|---|---|
| **🔥🔥🔥 P0** | **Loop2 自蒸馏草稿模型（MTP / DFlash2）** | **当前最大核弹杠杆！** 现成草稿都没见过 Loop2 分布，接受长度卡在 2.7–3.0；用 Loop2 自产数据自蒸馏微调，直冲 **AL ≥ 4.0、单流 320+ tok/s**！ | [`GOAL.md`](GOAL.md) §3.0 · [`VERDICTS.md`](VERDICTS.md) V-21 |
| **🔥🔥🔥 P0** | **Strata 官方 Loop 移植与逐 Token 对齐** | 解决 V-01 世纪悬念：兼得 Strata 官方 Loop 的顶级智商与 SGLang C16+ 的暴力吞吐！ | [`VERDICTS.md`](VERDICTS.md) V-01 · [`ENV.md`](ENV.md) §4 |
| **🔥🔥 P1** | **HC 融合 CUDA Kernel (`combine + norm + down`)** | 每 token 112 次 HC mix 吃掉 `3.35 ms`（占 decode **36%**！），融成单核打进 `< 1 ms`，单流并发双双起飞！ | [code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/) · `hyperconnection.py` |
| **🔥🔥 P1** | **MoE M16/M32 CUDA Graph + Triton Autotune + Humming PK** | 修掉 M16 capture 形状错、跑通 Triton autotune，C16 直冲 **2,000+**、8K Prefill 直冲 **18K+**！ | [`VERDICTS.md`](VERDICTS.md) V-08/10/11 |
| **⚡ P2** | **真 FA2 重测 FP4 KV + PLE NVMe 并发调优** | 把显存杠杆拉满（+6.5 GB / +20.5 GB），单卡 80G 稳稳拿下 **2M 上下文 + C32/C48**！ | [iterations/ZB1\_ITER\_01\_v1\_2\_final/profiles/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/profiles/) |
| **🌐 P2** | **QAPI Radix 前缀零改写 + 亚太反代 + vLLM 同口径横评** | 多轮首字压进 `< 1s`、彻底干掉跨洋卡顿，顺便跟 vLLM 来一场真刀真枪的同口径巅峰对决！ | [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) |

> 💬 **有奇思妙想？** 别犹豫，直接点右上角 **Star ⭐ / Fork 🍴 / Issues 💬 / Pull Requests 🛠️**！哪怕只是一个还没验证的脑洞，也欢迎发出来大家一起头脑风暴，把算力和性能推向极限！

---

## 🔥 为什么炸绷 A100 领先社区？

在一张**没有 FP8/FP4 Tensor Core**、宿主机只有 **16 GiB 内存且 swap=0** 的单卡 A100-80GB 上，我们没有走任何捷径，从 **CUDA 算子 → Triton 内核 → SGLang 引擎 → 投机解码 → 显存拓扑 → Go 网关** 全链路亲手打穿：

1. **💎 全特性单卡同时成立，拒绝“阉割换跑分”**
   一张 80GB 卡同时跑通 **Loop2（40 物理层 → 56 虚拟层）+ MTP 投机解码（NEXTN 3/1/4，c93e 头）+ QSA 稀疏注意力 + 800K（冲 1M–2M）上下文 + C16 并发 + 多模态视觉 + Go 生产网关**，全程 `oom_kill=0`、`error_count=0`。
2. **⚡ `qsatriton` 核弹级提速：真口径单流 +22.2%、C16 +34.1%、零掉智**
   v1.2 把 QSA decode 路径切到 Triton 后，**真实生产口径**（`/v1/chat/completions` + 开思考 + 真实文本）下：单流短文从 `164.4` 飙到 **`200.8 tok/s`（+22.17%）**，C16 总吞吐从 `782.1` 炸到 **`1,048.8 tok/s`（+34.10%）**，**`dnll_vs_base = 0.0000`、`top1 = 0.0pp`**，可用显存还反赚 `0.2 GB`！单样本峰值更冲到 **`318 tok/s`**（accept 3.89，估算 HBM 读带宽 **`1,925 GB/s`**，摸到 A100 `2,039 GB/s` 物理极限的 **94.4%**！）。
3. **🛠️ 抓出隐藏生产 Bug（`zb12ring`）+ 撕开显存天花板（`plefp8`）**
   - **`zb12ring`**：翻遍源码抓出 SGLang QSA pending ring 步长不统一（backend 按 4、其余 4 处按 16）的隐蔽大坑并根治，解锁 `DRAFT > 4` 宽草稿探索。
   - **`plefp8`**：实测确认 A100 开源驱动支持 HMM（属性 `88=1`），手写 `uint8` 位解码绕开 `sm_80` 不支持 `tl.float8e4nv` 的死结，PLE 离显存后可用显存 **`3.5 GB → 24 GB`（瞬间释放 +20.5 GB）**！
4. **📏 反作弊「真尺子」+ 25 条独立技术判决书**
   全网罕见的“自揭老底”精神：我们亲手把历史上在假 FA2 shim、不开思考裸 `/generate`、固定 159 token 算出的“274 / 1,455 tok/s”全标成 C/D 级作废。仓库里每个数字都有 **A/B/C/D 可信度 + 实测噪声带（c1 ±10%、C16 ±5%）+ 原始 JSON/日志**，配合 **25 条独立复审判决**（[`VERDICTS.md`](VERDICTS.md)），帮你直接避开 99% 的玄学坑。
5. **🌐 生产级 Go 网关 QAPI v1.2 开箱即用**
   自研高性能 Go 网关 [zb1\_fast.go](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/zb1_fast.go)：彻底根治 `effort:none` 400 报错与 Base64 视觉问题，大请求体错误 **`8 → 0`**，C32 压测 **0 错**，TTFT **`232.9 ms`**。
6. **🤖 100% AI 协同自治工程范式，3,239 个文件全量开源**
   人类只定目标、供机器、做验收；方案、代码、CUDA 核、自动化实验包、对抗复核全由多模型 AI 军团协同产出，完整证据链毫无保留交给社区。

---

## 📊 硬核战绩总览（真实口径）

> **📐 什么是「真尺子（True Ruler）」？**
> 必须同时满足：`/v1/chat/completions` 接口 + **开启思考模式（thinking ON）** + **真实文本输入** + **预热后** + **多次取中位数**。
> 任何不开思考、裸 `/generate`、固定 159 token 换算的数字均已打为 C/D 级，绝不拿来充基线（见 [`VERDICTS.md`](VERDICTS.md) V-03）。

### 1. ZB1 v1.2 最新实测战绩（[history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/)）

| 指标 | v1.2 真口径基线 (`base` / `base0`) | v1.2 最新突破 (`qsatriton` / `cpp8k` / `QAPI v1.2`) | 提升幅度 & 质量红线 | 炸绷社区终极靶心 ([`GOAL.md`](GOAL.md)) |
|---|---:|---:|---|---|
| **单流 Decode（短文 · 开思考）** | `164.4` – `181.2 tok/s` | **`200.8 tok/s`** (`qsatriton`) | **🚀 +22.17%** · `dNLL = 0.0000` | `≥ 320 tok/s` |
| **单流 Decode（30K 长文 · 思考 max）** | `152.8` – `164.2 tok/s` | **`157.3 tok/s`** (`final` 候选) | `dNLL = 0.0000` · `error = 0` | `≥ 220 tok/s` |
| **单流极限峰值（12/09 生产单样本）** | — | **`318.0 tok/s`** (`accept 3.89`) | 估算 HBM 读带宽 **`1,925 GB/s`**（物理极限 **94.4%**） | 冲刺稳态化 |
| **C16 并发总吞吐（开思考）** | `741.0` – `782.1 tok/s` | **`1,048.8 tok/s`** (`qsatriton`) | **🚀 +34.10%** · `dNLL = 0.0000` | `≥ 2,000 tok/s` |
| **C16 生产实测（12/09 V6 尺子）** | — | **`1,086.7 tok/s`** | A 级日志验证，无并发静默截断 | `≥ 2,000 tok/s` |
| **8K Prefill 吞吐** | `7,403.7 tok/s` | **`8,359.0 tok/s`** (`cpp8k`) | **⚡ +12.90%** · `dNLL = 0.0000` | `≥ 18,000 tok/s` |
| **32K / 128K Prefill 吞吐** | `9,128.8` / `8,877.7 tok/s` | **`9,142.7`** / **`8,874.9 tok/s`** | 稳态高吞吐，512K 耗时 `74.0s` | — |
| **1M Prefill（无 MTP）** | `177.2` – `187.7 s` (V10/V11) | — | 精确 `input_ids` 实测 | `≤ 130 s` |
| **多轮第 2 / 第 3 轮 TTFT** | `2.08 s` / `0.24 s` | **`1.89 s`** (`cpp8k`) / **`0.235 s`** | 缓存命中亚秒级首字 | `< 1.0 s` |
| **可用显存余量** | `3.51 GB`（800K KV） | **`3.71 GB`** (`qsatriton`) / **`24 GB`** (`plefp8`) | **💾 释放 +20.5 GB VRAM** | 冲 **1M → 2M** + C32 |
| **QAPI Go 网关（v1.2 优化版）** | `bigbody_errors=8`, `nothink=400` | **`bigbody_errors=0`**, **`c32_errors=0`**, **`TTFT 232.9ms`** | 思考/非思考/工具调用/Base64 图全过 | 0 卡死 + Radix 命中 |

> ✅ **v1.2 验收状态**：[iterations/ZB1\_ITER\_01\_v1\_2\_final/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/) 已通过包完整性、MANIFEST、语法与密钥静态验收（[ACCEPTANCE\_2026-12-10.md](https://www.google.com/search?q=docs/iteration/acceptance/ACCEPTANCE_2026-12-10.md)）。同配置实测噪声带已定标为 **c1 ±10%、C16 ±5%**，所有保留项均要求“质量红线全过 + 复测两次 WIN”。

### 2. 跨时代历史成绩对照（口径全透明，绝不混用）

| 时期 / 版本 | 代表配置 | 核心成绩 | 测量口径 | 等级 | 原始证据 |
|---|---|---|---|:-:|---|
| **Strata 时期** (12/04–12/06) | UD-Q4_K_XL + 官方 Loop2 + MTP spec3（单槽） | 180K Prefill `3,091` / Decode **`81.9 tok/s`**；1M Decode `58.4` | real / 单槽 | **A** | [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) |
| **SGLang Day 1 → v4** (12/06–12/07) | INT8 W8A8 + LoopUS K=2 + MoE Tile | A1 `77.2` / C16 `693.7` / 8K `12,151`；MTP bs1 `189.2` | gen syn | **B** | [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) |
| **SGLang v6 (R6)** (12/07) | dp4a MoE + fast_int8 + 1M + MTP | 1M+MTP `263.51s` (A)；A2 `246.7–274` / C16 `1,416–1,456` (**旧虚标口径**) | gen syn / 固定 159 tok | **A / C** | [history/delta\_stage/](https://www.google.com/search?q=history/delta_stage/) |
| **SGLang v7** (12/07 晚) | SDPA 假 FA2 shim | A2 `224.5` / C16 `899` / FP4 KV `16.7` (**全部作废**) | shim | **D** | [code/DELTA\_V9\_FINAL\_20261208/](https://www.google.com/search?q=code/DELTA_V9_FINAL_20261208/) |
| **V10.1 / V10.3 / V11.1** (12/08) | 独立审查 + 真 FA2 + 定位 `MAMBA=24` 锁并发 | 1M `177.2–187.7s`；8K `10.5K–12.8K`；MTP `170–183` (AL 2.65–2.80) | 混合 / client batch | **A / B** | [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) |
| **12/09 最终生产** (`v6c16_r800k_m80`) | V11.1 底座 + V6 补丁 + c93e MTP + mamba 80 | 30K 思考 max **`147.3`**；C16 **`1,086.7`**；单样本峰值 **`318`** | chat real / V6 尺子 | **A** | [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) |
| **ZB1 v1.2 Final** (12/10) | `zb12ring` + `qsatriton` + `cpp8k` + QAPI v1.2 | 真口径单流 **`200.8` (+22.2%)** / C16 **`1,048.8` (+34.1%)** / 8K **`8,359`** | **chat real think** | **A** | [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) |

---

## 🏗️ 全栈技术架构

```text
   🧑‍💻 开发者 / Agent / OpenAI & Anthropic 客户端 (SSE + Gzip)
                              │
                              ▼
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  🌐 QAPI v1.2 (Go 高性能生产网关 · zb1_fast.go)                       ║
  ║  · 并发槽管控 · effort:none 400 修复 · Base64 视觉 · bigbody 0 报错  ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼  127.0.0.1:30000
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ SGLang 1.0.0 深度魔改引擎 (V11.1 底座 + V6 补丁 + ZB1 v1.2)      ║
  ║  ├─ 🧠 模型拓扑 : Qwen4-35B-A3B (MoE E=256) · Avesed INT8 W8A8       ║
  ║  ├─ 🔁 推理增强 : Loop2 (K=2, 40→56 虚拟层) + fast_int8 TIER=3       ║
  ║  ├─ 🎯 投机解码 : MTP NEXTN 3/1/4 (c93e 头) + zb12ring 步长修复      ║
  ║  ├─ 🔦 注意力层 : QSA 稀疏注意力 + qsatriton (+22%/+34%) + Top-K     ║
  ║  ├─ 🛠️ 自研算子 : sm_80 CUDA (dp4a MoE / HC Mix / RMSNorm+INT8)      ║
  ║  └─ 💾 显存管理 : 800K fp8_e5m2 KV · Radix · mamba 80 · plefp8       ║
  ╚═══════════════════════════╤══════════════════════════════════════════╝
                              ▼
  ┌──────────────────────────────────────────────────────────────────────┐
  │  🟢 NVIDIA A100-SXM4-80GB (sm_80 · 2,039 GB/s HBM · 624 TOPS INT8)   │
  │  ⚠️ 极限宿主机：4 vCPU · 16 GiB cgroup · swap=0 · /opt 临时 /data 30G │
  └──────────────────────────────────────────────────────────────────────┘
```

**当前生产核心参数快照**：

```text
Engine:  SGLang 1.0.0 (Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / FA2 2.8.3)
Model:   Qwen4-35B-A3B INT8 W8A8 + Loop2 (56 virtual layers) + c93e MTP head + fast_int8 TIER=3
Runtime: CTX 800,000 · MF 0.96 · KV fp8_e5m2 · MRR 16 · mamba 80 (bf16) · CPP/MPT 4096→8192
Spec:    NEXTN 3/1/4 · replayssm 16 · radix ON · determinism OFF · parser qwen3/qwen3_coder
ZB1.2:   zb12ring (stride fix) + qsatriton (Triton QSA decode) + cpp8k + QAPI zb1_fast.go
```

---

## 📜 项目全史：47 天六大纪元极限征程

这不是三天拍脑袋凑出来的玩具，而是横跨 **2026 年 10 月 25 日 → 12 月 10 日**、历经 **10+ 次 OOM 整机重建、20+ 次架构大迁徙、数千份实验日志** 锻造出的完整工程史诗（更细的账本与事故记录见 [`HISTORY.md`](HISTORY.md)）：

| 纪元 | 时间（CST） | 时代主题 | 史诗里程碑与血泪转折 |
|---|---|---|---|
| **🌱 纪元一** | `2026-10-25` – `11-07` | **远古前史与全引擎摸底** | 从 `coder390` (Qwen3.8-27B INT8+DFLASH)、`Nanbeige4.3-33B` (NVFP4)、`Whittle-45B-A3B` 一路狂飙，横扫 llama.cpp / ik_llama.cpp / ExLlamaV3 / vLLM / SGLang / 昇腾 910B2；搭起初代 QAPI Go 网关与 Cloudflare 多协议隧道；沉淀全套 Qwen4 Day-0 深度架构情报（[history/strata\_era/zbs/research/](https://www.google.com/search?q=history/strata_era/zbs/research/)）。 |
| **🔮 纪元二** | `12-04` – `12-06` | **Strata 时期与 Loop2 启蒙** | 在 A100-80G 上跑通 Unsloth `UD-Q4_K_XL` + Strata 0.1.74 + **Strata 官方 Loop adapter**（`dual_coda`, `cd_thinking`），单槽拿下 1M + Loop2 + MTP spec3 + int8 KV + GPU 视觉（180K 预填 `3,091` / 解码 `81.9 tok/s`，质量 14/16）。**用户控制变量实测确认 Loop2 质变级强于原版**，立下“Loop2 必开”铁律；撞上 Strata `loop+batch` 架构死墙后，算术证明调参到顶，果断杀向引擎级魔改！ |
| **⚡ 纪元三** | `12-06 晚` – `12-07` | **SGLang 迁徙与算子狂飙** (`Day1 → v4 → v6`) | 迁至 **SGLang 1.0.0** + Avesed INT8 W8A8 + LoopUS K=2（56 虚拟层）。手写 `qwen4_sm80_ops` v1→v6（dp4a MoE、`fast_int8` 原地量化、HC mix、QSA top-k、MoE 静态 tile），修复多模态 `chat_template`。**单卡首次同时拿下 1M + Loop2 + MTP + C16**（v6 1M+MTP 263.51s，确定性四档 0/0）。 |
| **🔥 纪元四** | `12-07 晚` – `12-08` | **独立复审、OOM 浩劫与重生** (`v7 → V10.5 → V11.1`) | v7 证伪 HC INT8（质量崩至 5/16，永久判死）并撕破假 FA2 shim 陷阱；V10/V10.5 引入独立对抗审查与 4 套单元测试，将 1M prefill 压至 `177.2–187.7s`，精准定位 HC mix 吃掉 decode 36% 耗时（3.35 ms/tok）。**12/08 在 1.2 GB 余量下压测触发第 10 次 OOM，整机清空重生**——铸就 [`RULES.md`](RULES.md) 铁律；V11.1 抓出 `MAMBA=24` 静默把并发锁死在 4 的隐蔽大坑。 |
| **🎯 纪元五** | `12-09` | **生产定型与口径革命** (`V6best → c93e`) | 修复 QAPI 429 泄漏、换装 `c93e` MTP 头、扩 `mamba=80` + 800K KV + Radix Cache，C16 杀回 **`1,086.7 tok/s`**，单样本峰值飙出 **`318 tok/s`（1,925 GB/s 带宽）**；果断废除旧合成尺子，确立「chat + 开思考 + 真文本」铁口径，并定位 Cloudflare 全落洛杉矶的跨洋卡顿元凶。 |
| **🚀 纪元六** | `12-09 晚` – `12-10` | **炸绷计划 ZHABENG1** (`v1.0 → v1.2 Final`) | 多 AI 总控架构正式接管，输出 25 条独立复审判决与 T00–T31 系统化实验包。**`qsatriton` (+22.2% / +34.1%)、`cpp8k` (+12.9%)、`zb12ring` 根治生产 bug、`plefp8` 释放 20.5 GB 显存、QAPI v1.2 (bigbody 8→0)** 全面爆发，3,239 个文件全量脱敏开源，**炸绷小社区正式启航！** |

---

## 🗺️ 开箱即用：全仓库导航索引

### ⚡ 10 秒按需直达（想拿啥，直接点！）

| 你现在想干嘛？ | 一键直达 |
|---|---|
| 🚀 **直接上手最新 v1.2 Final 迭代包与上线手册** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/FINAL\_HANDOFF\_1\_2.md](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md) |
| 🧩 **直接抄 SGLang 补丁 & 自研 `sm_80` CUDA/Triton 算子** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/patches/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/patches/) · [code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/) · [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) |
| 🌐 **直接编译部署 Go OpenAI 兼容网关 QAPI v1.2** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/src/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/src/) |
| 📏 **直接用「真尺子」测速、KL 漂移检验与防 OOM 看门狗** | [iterations/ZB1\_ITER\_01\_v1\_2\_final/bin/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/bin/) |
| 🧠 **直接抄作业避坑：哪些方向真死、哪些能救** | [`VERDICTS.md`](VERDICTS.md) · [`RULES.md`](RULES.md) · [`GOAL.md`](GOAL.md) |
| 📈 **核查每一组实测原始 JSON 与日志证据链** | [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) · [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) |

### 📁 根目录核心文档（每个文件代表啥）

| 文件 | 角色定位 | 一句话说明 |
|---|---|---|
| [`00_START_HERE.md`](00_START_HERE.md) | 🧭 入口导览 | 新人或 AI Agent 接手本项目的 20 分钟必读路线图 |
| [`GOAL.md`](GOAL.md) | 🎯 作战蓝图 | 终极性能靶心、硬约束红线、按收益排序的 8 大提速杠杆与 8 轮路线 |
| [`PROGRESS.md`](PROGRESS.md) | 📡 实时战报 | 生产现状、v1.2 最新实测进展、未关闭问题与待定高杠杆项 |
| [`VERDICTS.md`](VERDICTS.md) | ⚖️ **技术判决书** | **25 条技术方向独立复审**（真死 / 测量无效 / bug 可修 / 已成立 WIN），防踩坑圣经 |
| [`HISTORY.md`](HISTORY.md) | 📜 历史总账 | 从 Strata 到 SGLang v4/v6/V10/V11/ZB1 的完整时间线、成绩账本（A/B/C/D 等级）与事故账 |
| [`RULES.md`](RULES.md) | 🛡️ **运维铁律** | 10 次 OOM 换来的 20 条死纪律（cgroup `anon` 监控、严禁并发编译、禁止 `pkill -f` 等） |
| [`ENV.md`](ENV.md) | 🔧 环境字典 | A100-80G 硬件规格、CUDA 12.8/Torch 2.14.1/SGLang 1.0.0 软件栈、模型路径与恢复方案 |
| [`REQUIREMENTS.md`](REQUIREMENTS.md) | 📌 需求红线 | 全部用户硬要求与偏好摘要（Loop2 必开、并发 ≥16、多模态视觉等） |
| [`PROTOCOL.md`](PROTOCOL.md) | 🤝 协作协议 | 总控 AI、执行 Agent、独立审查 AI 之间的交接与回执规范 |
| [`INDEX.md`](INDEX.md) | 🗂️ 原始地图 | 与原始 `ZB1_BASE_v1` 对齐的完整目录与体积清单 |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | 🌟 贡献指南 | 社区 PR 规范、脱敏自检命令、实验口径要求与推荐攻坚方向 |
| [`SANITIZATION.md`](SANITIZATION.md) | 🔒 脱敏报告 | 详细列出移除了什么、替换了什么、自动化复扫流程与安全提示 |
| [LICENSE](https://www.google.com/search?q=LICENSE) / [NOTICE](https://www.google.com/search?q=NOTICE) | 📜 许可声明 | 原创代码与文档 MIT 开源；第三方修改文件（SGLang/PyTorch/FlashInfer 等）归属声明 |

### 🗂️ 代码、迭代包与证据目录全览

| 目录 | 核心内容与怎么直接用 |
|---|---|
| [iterations/ZB1\_ITER\_01\_v1\_2\_final/](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/) | **⭐ 最新权威版本（v1.2 final）**：含交接书 `FINAL_HANDOFF_1_2.md`、T00–T31 任务表 `tasks.json`、38 份 `.env` 调优配置（`profiles/`）、补丁集（`zb12_patch.py` / `zb1_ops.cu` / `qwen4_sm80_ops_v5.cu`）、统一测速与守护工具（`bench_zb1.py` / `kl_drift.py` / `watchdog.py` / `compose_final.py` / `soak.py`）以及 **QAPI v1.2 完整 Go 源码**（`qapi/src/`）。 |
| [iterations/ZB1\_ITER\_01/](https://www.google.com/search?q=iterations/ZB1_ITER_01/) | ZB1 第一轮迭代初始基线包（v1.0），用于对照演进差异。 |
| [code/V11\_1\_current\_base/](https://www.google.com/search?q=code/V11_1_current_base/) | **生产底座全量包（V11.1）**：含 `APPLY_V11_1.sh`、`qwen4_sm80_ops_v10/v11.cu`、MoE Triton 配置、SGLang 核心魔改文件（`qwen_sparse_attn_backend.py` / `hyperconnection.py` / `w8a8_int8.py` / `qwen4_fast_int8.py` / `qwen4_humming_moe.py` / `qwen4_loopus_port.py` / `eagle_worker_v2.py`）、MTP 权重替换工具与单元测试。 |
| [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) | 叠加在 V11.1 底座上的 **7 个核心生产补丁**、`qwen4_sm80_ops_v6.cu`、启动与质量测试脚本。 |
| [code/V11\_2\_R1/](https://www.google.com/search?q=code/V11_2_R1/) & [code/DEPLOY\_V6BEST/](https://www.google.com/search?q=code/DEPLOY_V6BEST/) | V6best-on-V11 生产部署件、同口径对比脚本 `perf_v6_same_ruler.py` 与 Humming v112 路由实验。 |
| [code/V10\_5\_SANITIZED\_REVIEW/](https://www.google.com/search?q=code/V10_5_SANITIZED_REVIEW/) | 独立审查（GPT-6.1 Sol）产出：深度评审报告 + 4 套核心回归测试（`test_bench_v105.py` / `test_equivalence_v105.py` / `test_kernel_contracts_v105.py` / `test_runtime_v105.py`）。 |
| [code/DELTA\_V7\~V10\*](https://www.google.com/search?q=code/) & [code/rebuild\_scripts/](https://www.google.com/search?q=code/rebuild_scripts/) | 历史各代增量包（v7/v8/v9/v10/v10.1/v10.3/v10.4）、模型准备脚本（`prepare_int8_model.py` / `prepare_loop_model.py`）与取证收集脚本 `ZB12_COLLECT.sh`。 |
| [pod\_snapshot/20261209/](https://www.google.com/search?q=pod_snapshot/20261209/) | 从生产 A100 Pod 真实拉回的完整代码快照：`sglang_original/` vs `sglang_changed/` 精确对照、`pip_freeze.txt`、模型配置、`nvidia_smi` 拓扑与进程参数。 |
| [history/zb12\_evidence/](https://www.google.com/search?q=history/zb12_evidence/) | **⭐ v1.2 全量取证包（261 文件）**：T00–T30 JSON、30+ 档实验 `runs/*/summary.json`、`microbench/`、`qapi/ab.json`、`final/compose.json`、FA2/nvcc 工具链日志。 |
| [history/V11\_FINAL\_DELIVERY/](https://www.google.com/search?q=history/V11_FINAL_DELIVERY/) | V11.1 交付日志、GLM-5.4 咨询记录、MTP 等价性金标准 `mtp_equiv_gold.json` 与全套 `g1–g14` 验收日志。 |
| [history/strata\_era/](https://www.google.com/search?q=history/strata_era/) | **远古前史 + Strata 时期宝库**：10 月 Qwen3.8/Whittle 探索全史、A100 80G 模型横评调研、544KB 主文档、Strata Loop2 实测与交接手册。 |
| [history/bundle\_baseline/](https://www.google.com/search?q=history/bundle_baseline/) · [delta\_stage/](https://www.google.com/search?q=history/delta_stage/) · [pod\_logs\_20261208/](https://www.google.com/search?q=history/pod_logs_20261208/) · [work/](https://www.google.com/search?q=history/work/) | SGLang 早期踩坑清单（P01–P41）、MFU 原始数据、R2–R6/V6/V9 完整日志、OOM 现场记录与调试工具集。 |
| [docs/](https://www.google.com/search?q=docs/) & [handoff/](https://www.google.com/search?q=handoff/) | 迭代计划（`ITER_01_PLAN.md`）、总控锚点、诊断规范、v1.2 验收报告（[docs/iteration/acceptance/](https://www.google.com/search?q=docs/iteration/acceptance/)）及脱敏交接包。 |
| [scripts/](https://www.google.com/search?q=scripts/) | 自动化脱敏审计工具 [check\_secrets.py](https://www.google.com/search?q=scripts/check_secrets.py)（联动 GitHub Actions CI，零容忍凭据入库）。 |

---

## 🚀 5 分钟上手与复现指南

> **💡 前置准备**：仓库不含模型权重、LoRA/adapter 二进制或凭据。自备 **A100-80GB（`sm_80`）**（或其他你想魔改的 GPU）、**Qwen4-35B-A3B INT8 W8A8 权重**（`Avesed/Qwen4-35B-A3B-INT8-W8A8`）与对应 **Loop adapter** 即可开冲！

### 路径 A：直接上手最新 ZB1 v1.2 Final（推荐 ⭐）

```bash
# 1. 先翻一遍权威交接书，10 分钟摸清全部规则
cat iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md

# 2. 重建基准语料（公开镜像移除了第三方 corpus.txt，用你自己的文本生成 >1.1M token 语料）
python3 iterations/ZB1_ITER_01_v1_2_final/bin/build_corpus.py

# 3. 一键打上 v1.2 王牌补丁（zb12ring 步长修复 + qsatriton Triton 加速）
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh zb12ring
bash iterations/ZB1_ITER_01_v1_2_final/patches/apply.sh qsatriton

# 4. 启动防 OOM 看门狗 + 真口径测速 + KL 质量红线校验！
bash iterations/ZB1_ITER_01_v1_2_final/bin/eval_profile.sh qsatriton quick
```

### 路径 B：从零复现完整生产底座

1. **读铁律**：[`00_START_HERE.md`](00_START_HERE.md) → [`RULES.md`](RULES.md)（防 OOM 必读！）→ [`VERDICTS.md`](VERDICTS.md)。
2. **搭环境**：按 [`ENV.md`](ENV.md) 装 Python 3.11 / Torch 2.14.1 / CUDA 12.8 / Triton 3.8.0 / SGLang 1.0.0 / FA2 2.8.3（小内存容器编译请锁死 `MAX_JOBS=1`）。
3. **打补丁**：跑 [code/V11\_1\_current\_base/APPLY\_V11\_1.sh](https://www.google.com/search?q=code/V11_1_current_base/APPLY_V11_1.sh) → 叠加 [code/V6\_FINAL/](https://www.google.com/search?q=code/V6_FINAL/) 的 7 个生产补丁 → 叠加 v1.2 的 `zb12ring` 与 `qsatriton`。
4. **备模型**：`prepare_int8_model.py` → `prepare_loop_model.py` 构建 56 虚拟层并合并 LoopUS LoRA；按 `update_mtp_weights_v11_1.py` 换装 `c93e` MTP 草稿头。
5. **拉服务**：参考 `serve_zb1.sh` / `serve_v6_c16_loop2.sh` 启动引擎（**务必配足 `mamba=80` 槽**），用 [iterations/ZB1\_ITER\_01\_v1\_2\_final/qapi/deploy.sh](https://www.google.com/search?q=iterations/ZB1_ITER_01_v1_2_final/qapi/deploy.sh) 部署 QAPI Go 网关。
6. **验成色**：跑 `bin/bench_zb1.py`（真口径）+ `kl_drift.py`（KL 漂移）+ `soak.py`（30 分钟浸泡）。

---

## ⚖️ 25 条技术方向复审判决精华

历史日志里充斥着“跑不通”“已淘汰”的草率标签。我们做了**独立对抗复审**（完整 25 条见 [`VERDICTS.md`](VERDICTS.md)），直接告诉你哪些该冲、哪些别碰：

| ID | 技术方向 | 复审判决 | 一句话核心依据 |
|---|---|---|---|
| **V-23** | **QSA Decode 走 Triton (`qsatriton`)** | **🏆 成立（WIN）** | **v1.2 最大赢家**：真口径 c1 **+22.2%（200.8 t/s）**、C16 **+34.1%（1,048.8 t/s）**，dNLL=0 |
| **V-22** | **QSA Pending Ring 步长一致化 (`zb12ring`)** | **✅ 已修生产 Bug** | 抓出 backend 按 4、其余 4 处按 16 的隐蔽步长不匹配，已打补丁根治 |
| **V-05/PLE** | **PLE 放 NVMe (`plefp8`)** | **🔧 已修 Bug（待测速）** | 硬件支持 HMM（attr 88=1）；`uint8` 位解码解决 `fp8e4nv` 报错，可用显存 **3.5 → 24 GB** |
| **V-01** | **Loop Adapter 选型** | **⚠️ 核心悬念** | 生产用 LoopUS，而非 Strata 验证过的官方 `Loop.safetensors`，欢迎社区一起同口径对决 |
| **V-02** | **`fast_int8 TIER=3` 额外量化** | **✅ 洗清嫌疑** | v1.2 T14 实测 TIER 0–3 `dNLL` 均 `< 0.003`，降智并非由 TIER=3 引起 |
| **V-21** | **Loop2 下草稿接受率低** | **🚀 头号杠杆** | 现成 MTP/DFlash2 均训在无 Loop 模型上；Loop2 自蒸馏草稿是冲刺 320+ tok/s 的金钥匙 |
| **V-03** | **V6 历史“274 / 1,455”成绩** | **❌ 口径无效（D）** | 裸 `/generate` + 不开思考 + 固定 159 token 虚标，永久禁当基线 |
| **V-05** | **FP4 KV “16.7 t/s 淘汰”** | **🔄 测量无效（待重测）** | 跑在假 FA2 shim 上，真 FA2 下从未启测；可省 6.5 GB 显存 |
| **V-06/07** | **DFlash2 & `DRAFT > 4` 宽草稿** | **🔧 Bug 可修** | 卡在 QSA 链式限制与 loop aux 解包，v1.2 已移植宽草稿闸门 |
| **V-09** | **C16 掉到 284** | **✅ 配置错（A）** | `MAMBA=24` 下 Loop2 每请求占 5 槽导致并发被静默钳到 4；改 80 槽立刻回 1,087 |
| **V-12** | **HC INT8** | **☠️ 永久判死（A）** | 质量崩至 5/16、工具调用失灵；HC 只允许 BF16（FP8 待测） |
| **V-24** | **树形草稿 `topk=2`** | **☠️ 永久判死** | QSA target verify 与 `replayssm` 源码层面均只支持链式投机 |
| **V-25** | **同配置复测噪声** | **📏 科学定标** | 实测 c1 ±10%、C16 ±5%，1% 阈值纯属噪声，所有判定已按噪声带定标 |

---

## 💣 血泪避坑指南（10 次 OOM 换来的硬核忠告）

- **💀 16 GiB 无 Swap 容器里，OOM 一次 = 整机清空**：盯死 cgroup `anon` 和 `oom_kill`（别信含 page cache 的 `memory.current`），下载/编译/推理绝不并行，编译锁死 `MAX_JOBS=1`，加载关多线程，显存余量 `< 6 GB` 绝不跑全量并发压测。
- **🕳️ Mamba 槽是并发隐形杀手**：Loop2 每请求占 **5 个 mamba 槽**，`mamba=24` 会把 C16 静默 `capped to 4`，吞吐直接腰斩还悄无声息。
- **🎭 别信“历史最佳”，先验尺子**：裸 `/generate`、不开思考、混入首次 JIT 编译、假 FA2 SDPA shim——随便一个坑就能让跑分虚高或暴跌 2 倍。
- **🧊 Radix 命中率为 0？查网关！**：代理层如果在历史前缀里偷偷改写内容或注入提示，Radix 前缀复用会瞬间归零。
- **⚠️ 严禁在远程容器里敲 `pkill -f sglang`**：它会顺手把你自己的执行 shell 一起干掉，请按 `/proc/*/cmdline` 精准匹配 PID。

---

## 🤖 AI 协作军团（100% AI 驱动的工程奇迹）

本项目是一场真实落地的**多模型 AI 自治系统工程实验**——人类只负责设定目标、提供单卡 A100、把控预算与最终体验验收；所有架构设计、CUDA/Triton 算子编写、自动化实验编排、独立对抗审查与事故复盘均由以下 AI 模型协同完成：

- **Claude Opus 5.5** · **GPT-6.1 Sol** · **Gemini 4 Neon** · **Carbon** · **DeepSeek V4.11017** · **Qwen4 Max** · **百度 5.5 Flash** · **GLM-5.4** · **Qwen3.8 Flash**（及其他协作模型）

**四角色闭环**：`总控 AI（出方案 & 迭代包）` → `执行 Agent（Pod 上严格按 SOP 跑数）` → `独立审查 AI（对抗复核）` → `咨询模型（第二意见）`。

---

## 🤝 提交你的第一个 PR（3 条轻量约定）

欢迎一切形式的代码优化、算子 PR、脚本改进、跨卡实测与排雷复盘（详见 [`CONTRIBUTING.md`](CONTRIBUTING.md)）：

1. **🔒 安全红线**：提交前跑一遍 `python scripts/check_secrets.py`，严禁任何凭据、私钥、真实 IP 或个人路径入库。
2. **📏 真口径说话**：附上 GPU/驱动/引擎版本、是否开思考、输入输出长度、预热次数、脱敏日志与 A/B/C/D 可信度等级（**失败记录同样欢迎！**）。
3. **↩️ 可回退原则**：新补丁请说明基线版本、修改文件以及 `APPLY` / `RESTORE` 方式；不接收模型权重、厂商二进制与未授权第三方源码。

---

## 🔒 脱敏审计、许可与免责

- **全量脱敏验证**：已通过 [scripts/check\_secrets.py](https://www.google.com/search?q=scripts/check_secrets.py) 与全仓 **3,239 个文件**独立深度扫描，**API Key / Token / 私钥 / 个人邮箱 / 个人目录 / 非回环公网 IP 全部 0 命中**（详见 [`SANITIZATION.md`](SANITIZATION.md)）。
- **开源许可**：原创代码与文档以 **[MIT License](https://www.google.com/search?q=LICENSE)** 发布；涉及修改的第三方开源文件（SGLang / PyTorch / FlashInfer / Qwen 等）仍遵循各自原许可证，详见 [NOTICE](https://www.google.com/search?q=NOTICE)。
- **免责声明**：本仓库不含模型权重、LoRA/adapter 二进制、编译产物或 Strata 专有源码；历史日志性能数字受硬件/驱动/口径影响，不构成商业承诺；本项目与 Qwen、SGLang、Strata、NVIDIA、Cloudflare 等厂商无隶属关系。

&lt;div align=&quot;center&quot;&gt;

```text
  ╔══════════════════════════════════════════════════════════════════════╗
  ║  ⚡ 炸绷信条：把这张 A100 炸到物理极限，但绝不把机器炸没！            ║
  ║  🌟 点个 Star · 🍴 Fork 魔改 · 🛠️ 提个 PR · 一起冲击单卡算力之巅！  ║
  ╚══════════════════════════════════════════════════════════════════════╝
```

&lt;/div&gt;
