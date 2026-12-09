# 炸绷 A100 · ZHABENG A100

> **炸绷自部署 AI 优化系列 · A100 系列**
> 单卡 **A100-SXM4-80GB（sm_80）** 上，把 **Qwen4-35B-A3B** 的部署、量化、内核、投机解码、网关和并发一路推到极限的**全量工程档案**。

**English TL;DR** — A fully AI-driven, single-GPU A100-80G inference optimization project for Qwen4-35B-A3B: custom SGLang patches, INT8 W8A8 + Loop2, QSA sparse attention, MTP speculative decoding, hand-written sm80 CUDA kernels, a Go OpenAI-compatible gateway, and every benchmark/log/postmortem we produced. Everything is sanitized (no credentials, no weights, no personal data) and released for the community.

---

## 最新：v1.2 final（2026-12-10）

第 1 轮迭代的最终包已归档到 [`iterations/ZB1_ITER_01_v1_2_final/`](iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md)。

| 项 | 值 |
|---|---|
| 原包 | `ZB1_ITER_01_v1_2_final.tar.gz` |
| sha256 | `5bd5bd3858a46d609ce5eb63bbcf74af93c3ed77e2069880a88ca4ba4a88b84c` |
| 大小 / 文件 | 2,999,692 B / 101 个文件（`MANIFEST.sha256` 覆盖 100 个） |
| 任务表 | T00–T31 共 32 项（交接书 §0 仍写 T00–T29，属于文档滞后，以 `tasks.json` 为准） |
| 交接书 | [`FINAL_HANDOFF_1_2.md`](iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md) |
| 验收报告 | [`docs/iteration/acceptance/`](docs/iteration/acceptance/) |

**执行 agent 已确认的关键结果（T30；最终数字以结果包为准）：**

- `qsatriton`：c1 **+22%**（201 t/s）、C16 **+34%**（1,049 t/s），dNLL 不变；
- `zb12ring`：修复生产 QSA pending ring 步长 bug（backend 按 4，其他文件按 16）；
- PLE 放 NVMe：硬件支持（属性 88=1 / HMM），`plefp8` 修 sm_80 不支持的 `fp8e4nv`，可用显存 **3.5GB → 24GB**；
- 测量噪声：同配置 c1 **±10%**、C16 **±5%**，1% 阈值无效；
- 树形草稿 topk=2 判死；HC INT8 永久关闭；parser 用 `qwen3` / `qwen3_coder`。

> 这些是执行 agent 在 Pod 上的报告。公开仓库只做了包完整性、MANIFEST、语法和密钥验收；A100 运行时验收、T28 上线自查和 30 分钟浸泡仍须按 `FINAL_HANDOFF_1_2.md` 在 Pod 上执行。

公开镜像是脱敏版：移除了 `data/corpus.txt`（第三方语料），网关域名/个人路径替换为占位符，`MANIFEST.sha256` 已按镜像重新生成。需要逐字节原包时请向项目所有者索取。

---

## 这是什么

这不是一份“跑通教程”，而是一份**带完整证据链的工程档案**：

- 从 **Strata 时期**（llama.cpp/GGUF、官方 Loop adapter）到 **SGLang 时期**（v4 → v6 → V11.1 → ZHABENG1）的全部技术文档、补丁、脚本、日志、基准数据和事故复盘；
- 单卡 80GB 上同时做到 **800K 上下文 + Loop2 + MTP + C16 并发**的完整参数与代码；
- 自研 **sm80 CUDA 算子**（HC mix、dp4a MoE、RMSNorm+INT8、QSA top-k）、**QAPI** OpenAI 兼容网关源码，以及大量 A/B 实验记录；
- 21 条技术方向的**独立复审判决**：哪些是“真死”，哪些只是“测错了”，哪些是“能修的 bug”。

所有内容来自真实机器、真实日志。**成绩数字都标了可信度（A/B/C/D）和测量口径**，历史报告里“已证明有害”的结论不直接采信（见 [`VERDICTS.md`](VERDICTS.md)）。

> **本项目完全由 AI 优化完成。** 人类只负责设定目标、提供机器与验收；方案、代码、实验、复盘由多个 AI 模型协作产出。

---

## 成绩单（真实口径）

真实口径 = `/v1/chat/completions` + 开思考 + 真实文本 + 预热后 + 多次取中位数。
历史“不开思考 / 裸 `/generate` / 固定 159 token 计算”的成绩不能当基线（见 [`VERDICTS.md`](VERDICTS.md) V-03）。

| 指标 | 当前（A/B 级） | 炸绷目标 |
|---|---|---|
| 单流 decode，30K 输入 + 思考 max | **147.3 tok/s**（直连；QAPI 143.8） | ≥ 220 |
| 单流 decode，短上下文（V6 尺子） | 145–229（波动大） | ≥ 320 |
| C16 总吞吐 | **1,086.7 tok/s** | ≥ 2,000 |
| 8K prefill | 10.5K–13.5K tok/s | ≥ 18K |
| 1M prefill（无 MTP） | 177–188 s | ≤ 130 s |
| KV 池 | 800K（显存妥协） | ≥ 1M，冲 2M |
| 显存余量 | ≈ 3.5 GB | 不 OOM |

历史阶段成绩（口径与等级见 [`HISTORY.md`](HISTORY.md)）：

| 阶段 | 关键数字 | 等级 |
|---|---|---|
| Strata（UD-Q4_K_XL，单槽） | 180K Loop2 MTP spec3：prefill 3,091 tok/s，decode 81.9 tok/s | A |
| SGLang v4 | A1 77.2 / C16 693.7 / 8K 12,151 | B |
| SGLang v6 | A2 246.7–274 / C16 1,415.9–1,455.7（固定 159 token 口径，**不能当基线**） | C |
| V11.1 + V6 补丁（12/09 最终生产） | bs1 145–229 / C16 1,086.7 | A |
| 12/09 单样本 | bs1 318 tok/s，accept 3.89，估算读带宽 1,925 GB/s | A（单样本） |

---

## 技术栈

**硬件**：A100-SXM4-80GB（sm_80，2,039 GB/s HBM，BF16 312 TFLOPS，INT8 624 TOPS）
**平台**：单卡容器，4 vCPU / 16GiB cgroup（swap 0），`/opt` 临时、`/data` 持久 30GB
**引擎**：SGLang 1.0.0 深度魔改（Python 3.11 / torch 2.14.1 / CUDA 12.8 / triton 3.8.0）
**模型**：Qwen4-35B-A3B（MoE，E=256），Avesed INT8 W8A8 量化，56 虚拟层
**加速**：
- **Loop2**：LoopUS（yhfgyyf）LoRA 合并，`SGLANG_QWEN4_LOOP_K=2`，K=2 跑两遍
- **MTP**：NEXTN 3/1/4，c93e 草稿头，投机解码
- **QSA**：稀疏注意力 + top-k indexer，paged prefill，ring ≥16
- **自研算子**：HC（hyper-connection）mix、MoE dp4a、RMSNorm+INT8 融合、QSA top-k
- **量化**：INT8 W8A8 + `QWEN4_FAST_INT8_TIER=3` 额外行对称量化
- **KV**：fp8_e5m2，radix cache，mamba 槽 80
- **网关**：QAPI（Go）OpenAI 兼容层，gzip SSE、并发槽、公网隧道

**生产参数（12/09 收盘）**：

```
CTX 800,000 · MF 0.96 · KV fp8_e5m2 · MRR 16 · mamba 80 (bf16)
CPP/MPT 4096 · NEXTN 3/1/4 · replayssm 16 · radix on · 确定性 off
--no-ple-offload-embedding · parser qwen3/qwen3_coder
```

完整环境见 [`ENV.md`](ENV.md)，启动脚本见 [`code/`](code/) 与 [`iterations/`](iterations/)。

---

## 项目时间线

| 时间（CST） | 阶段 | 关键事件 |
|---|---|---|
| ~10 月 – 12/04 | 前史 | 同机部署 Qwen3.8 等模型，积累 Strata 使用经验 |
| 12/04–12/06 | **Strata 时期** | Unsloth UD-Q4_K_XL + Strata 0.1.74 + 官方 Loop adapter，`dual_coda`；用户实测 loop2 明显更强 |
| 12/06 晚 | 交接 | 全量 handoff 交给豆包 agent；约束：不碰 Strata、不再下载 GGUF |
| 12/06–12/07 | **SGLang Day1 → v4** | Avesed INT8 W8A8 + LoopUS K=2；MoE 静态 tile；确定性/多模态修复 |
| 12/07 | **v6（R6）** | dp4a MoE、fast_int8 原地量化、QSA topk、1M+MTP 同时跑通 |
| 12/08 | V8/V9 → V10 系列 | 容器重置漏装 loop；V10.3 1M 187.7s；**OOM 后整机重建** |
| 12/08 晚 | **V11 / V11.1** | Humming 接入失败回退；`MAMBA=24` 把并发钳到 4 |
| 12/09 | V6best → c93e → 最终生产 | 429 泄漏修复；c93e MTP 头；800K + mamba 80 + radix；C16 1,087 |
| 12/09 晚 | **ZHABENG1 启动** | 总控 AI 接管，生成基础包与路线图 |
| 12/10 | 本仓库 | 全量历史产出脱敏开源 |

更细的账本、事故账、测量事故见 [`HISTORY.md`](HISTORY.md)。

---

## 仓库地图

| 路径 | 内容 |
|---|---|
| [`00_START_HERE.md`](00_START_HERE.md) | 接手本项目先读这一页 |
| [`GOAL.md`](GOAL.md) | 目标、提速手段排序、8 轮迭代路线 |
| [`RULES.md`](RULES.md) | 硬纪律（OOM 一次整机重建） |
| [`PROGRESS.md`](PROGRESS.md) | 生产现状、真实数字、未关闭问题 |
| [`VERDICTS.md`](VERDICTS.md) | **21 条技术方向复审判决**（真死 / 测量无效 / bug 可修） |
| [`HISTORY.md`](HISTORY.md) | 时间线与成绩账本（A/B/C/D 可信度） |
| [`ENV.md`](ENV.md) | Pod 环境、路径、恢复流程 |
| [`REQUIREMENTS.md`](REQUIREMENTS.md) | 用户全部要求与偏好（摘要） |
| [`code/`](code/) | SGLang 补丁、CUDA 算子、启动/测速/质量脚本、QAPI 源码、各版本 DELTA 包 |
| [`iterations/ZB1_ITER_01/`](iterations/ZB1_ITER_01/) | ZB1 第一轮迭代包 v1.0：尺子、守护、快照、A/B、补丁 |
| [`iterations/ZB1_ITER_01_v1_2_final/`](iterations/ZB1_ITER_01_v1_2_final/) | **v1.2 final**：交接书、T00–T31、补丁、判定规则（脱敏镜像） |
| [`history/zb12_evidence/`](history/zb12_evidence/) | v1.2 取证包：PLE / FA2 / qsatriton / T00–T31 结果与 runs 数据 |
| [`pod_snapshot/20261209/`](pod_snapshot/20261209/) | 从生产 Pod 拉回的真实源码/配置/进程快照 |
| [`history/`](history/) | Strata/SGLang 全时期文档、日志、基准、事故复盘、验证证据 |
| [`handoff/`](handoff/) | 已脱敏的交接包与 Downloads 文档 |
| [`docs/`](docs/) | 迭代计划、历史文档归档、目录说明 |
| [`SANITIZATION.md`](SANITIZATION.md) | 脱敏清单：删了什么、替换了什么、为什么 |

> 目录结构刻意保持与原始 `ZB1_BASE_v1` 一致，文档里的相对路径可直接使用。

---

## 快速开始（给想复现的人）

> 没有模型权重、没有凭据、没有二进制。你需要自备 A100-80G、Qwen4-35B-A3B 权重和对应 adapter。
>
> **只想跑最新一轮**：直接从 [`iterations/ZB1_ITER_01_v1_2_final/`](iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md) 开始，先读 `FINAL_HANDOFF_1_2.md`。下面是从零复现的完整路径。

1. **先读** [`00_START_HERE.md`](00_START_HERE.md) → [`RULES.md`](RULES.md) → [`PROGRESS.md`](PROGRESS.md) → [`VERDICTS.md`](VERDICTS.md)。
2. **搭环境**：按 [`ENV.md`](ENV.md) 装 SGLang 1.0.0 / torch 2.14.1 / CUDA 12.8 / FA2 2.8.3。
3. **打补丁**：从 [`code/V11_1_current_base/`](code/V11_1_current_base/) 起，按 `APPLY_V11_1.sh` 安装；再叠加 [`code/V6_FINAL/`](code/V6_FINAL/) 的 7 个补丁（这是 12/09 生产底座）。
4. **准备模型**：`prepare_int8_model.py` → `prepare_loop_model.py` → 合并 LoopUS LoRA；MTP 头按 `update_mtp_weights_v11_1.py` 替换。
5. **启动**：参考 `code/.../serve_v6_c16_loop2.sh` / `k2r.sh`，注意 mamba 槽与 radix 的并发陷阱。
6. **测速**：用 `iterations/ZB1_ITER_01/bin/bench_zb1.py`（真实口径）和 `perf_v6_same_ruler.py`（历史 V6 尺子），两份都跑，别混口径。
7. **验收**：`run_quality_16.py`、`verify_mtp_equiv.py`、`kl_drift.py`。

**重要**：`iterations/ZB1_ITER_01/data/corpus.txt` 与 `iterations/ZB1_ITER_01_v1_2_final/data/corpus.txt` 均因包含第三方项目内容被移除；用 `bin/build_corpus.py` + 你自己的语料重建（需 >1.1M token）。

---

## 21 条技术判决（节选）

| ID | 方向 | 判决 | 一句话 |
|---|---|---|---|
| V-01 | Loop adapter 选型 | **问题项** | 生产用的 LoopUS 不是用户在 Strata 上验证过的官方 loop，二者从未同口径对比 |
| V-02 | fast_int8 TIER=3 | **嫌疑项** | 无校准的行对称 INT8 + LoRA 反量化重量化，是“降智”首要嫌疑 |
| V-03 | V6 的 274 / 1,455 | **口径无效（D）** | 裸 `/generate`、不开思考、固定 159 token 计算 |
| V-05 | FP4 KV“淘汰” | **测量无效** | 跑在 SDPA 假 FA2 上，真 FA2 下从未启动过 |
| V-06 | DFlash2“A100 跑不了” | **bug 可修** | QSA draft≤4 与 loop aux 解包两个代码问题 |
| V-09 | C16 掉到 284 | **配置错误（A）** | `MAMBA=24` 时每请求占 5 槽，并发被钳到 4 |
| V-12 | HC INT8 | **真死（A）** | 端到端质量 5/16，工具调用崩坏 |
| V-20 | 公网偶发卡顿 | **网络路径（A）** | CF 连接器全在 LAX，大 body 跨洋上传卡 20–35s，约占 10% |
| V-21 | 草稿接受率低 | **可解** | 现成草稿都训练在“不带 loop”的模型上；应用 loop2 自产数据自蒸馏 |

完整 21 条见 [`VERDICTS.md`](VERDICTS.md)。

---

## 踩过的坑（给后来者）

- **OOM 10 次以上**。第 10 次在 1M+MTP、余量 1.2GB 时跑并发压测，整机重建、`/opt` 全丢。OOM 一次 = 数小时 + 真金白银。
- **别信“历史最佳”**。口径不对，数字能差一倍。先定义尺子，再测。
- **mamba 槽**：loop2 每请求占 5 个槽；槽不够时并发会被静默 `capped to`，吞吐直接腰斩。
- **radix + 网关改写**：QAPI 在历史前缀里注入内容会导致 radix 命中率为 0。
- **假 FA2**：SDPA shim 上的 FP4/HC 成绩全部作废，重测。
- **二进制/权重不进 `/data` 快照**；恢复流程要演练，不要假设。
- **凭据不打印**：本项目所有公开文件已脱敏，见 [`SANITIZATION.md`](SANITIZATION.md)。

---

## 模型与分工

本项目**完全由 AI 优化完成**，使用的模型包括（按项目记录整理）：

- **Claude Opus 5.5**
- **GPT-6.1 Sol**
- **Gemini 4 Neon**
- **Carbon**
- **DeepSeek V4.11017**
- **Qwen4 Max**
- **百度 5.5 Flash**
- **GLM-5.4**
- **Qwen3.8 Flash**
- 以及等其它协作模型

分工大致是：总控 AI 出方案/写迭代包 → 执行 agent 在 Pod 上只执行不判断 → 独立审查 AI 做对抗性复核 → 咨询模型提供第二意见。人类负责目标、机器、预算和最终验收。

---

## 参与贡献

欢迎社区接着往下打。请先读 [`CONTRIBUTING.md`](CONTRIBUTING.md)：

- 提交前必须跑 `python scripts/check_secrets.py`，仓库不允许出现任何凭据、内网地址、个人路径；
- 实验请附带**口径、原始日志、可信度等级**，不要只贴一个最好看的数字；
- 新补丁请说明基线版本、适用 GPU、已知回退方式；
- 不接受模型权重、厂商二进制、未授权的第三方源码。

可以做的方向（来自 [`GOAL.md`](GOAL.md)）：Loop 定版与逐 token 对齐、DFlash2 适配 loop、HC 融合 kernel、MoE M16/M32 capture、Triton autotune、FP4 KV、PLE NVMe、1M prefill、QAPI radix/网络路径、vLLM 对比。

---

## 许可与免责

- 本项目**原创代码与文档**以 **MIT** 发布，见 [`LICENSE`](LICENSE)。
- 仓库中包含的 SGLang / PyTorch / FlashInfer / Qwen 等**修改文件**仍归其原作者，遵循各自许可证；详见 [`NOTICE`](NOTICE)。
- **不包含**模型权重、LoRA/adapter 二进制、编译产物、厂商二进制、Strata 上游源码、任何凭据。
- 历史日志中的性能数字受当时硬件、驱动、并发、测量口径影响，**不构成任何性能承诺**。
- 本项目与 Qwen、SGLang、Strata、NVIDIA、Cloudflare 等厂商无隶属关系。

> 炸绷的意思：把这张卡炸到极限，但别把机器炸没。
