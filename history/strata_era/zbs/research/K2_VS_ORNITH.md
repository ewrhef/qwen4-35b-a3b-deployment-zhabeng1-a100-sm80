# K2-Horizon vs Ornith-1.5（vs Clover）对比 · 1×A100-80GB 视角

> 数据来源见两份单模型报告；本页只做选型结论。

## 1. 一张表看完

| | **K2-Horizon-MoVA-36B-A4B** | **Ornith-1.5-35B-A3B** | Clover-35B-A3B（附） |
|---|---|---|---|
| 发布方/许可 | IFM / **Apache-2.0** | ornith-ai(DeepReinforce) / **MIT** | DiffuSpace / Apache-2.0 |
| 类型 | 自回归 MoE + **MoVA 注意力** | 自回归 MoE + **GDN 3:1 混合** | **扩散** MoE + GDN |
| 存储/激活 | 37.44B / **5.95B** | ~35B / **3B** | 35B / 3B |
| 上下文 | **512K 原生** | 262K（YaRN 4.0→1M） | 128K |
| 注意力 | 48 层全注意力（8 KV 头×128） | 10 层全注意力（2 KV 头×256） | 10 层全注意力 |
| KV/token | **96 KB**（fp8） | **10 KB**（fp8） | 10 KB |
| BF16 权重 | 74.92 GB | 71.93 GB | 69.32 GB |
| 低比特 | **FP8 48.39** / GGUF Q4 22.37 | **NVFP4 23.46** / GGUF | GGUF Q4 21.2 |
| vLLM | ✅ 原生 + 6 recipe | ✅ 原生 | ❌ |
| SGLang | ✅ 原生（PR 已合） | ✅ 原生 + MTP | ⚠️ PR #46927 未合 |
| llama.cpp | ✅ 原生 | ✅ 原生 | ⚠️ PR #31306 未合 |
| A100 单卡 | 512K ❌ / **256K 需 FP8 或 Q4** | BF16 差 1GB / **GGUF 或 2 卡** | **只有 llama.cpp 单路** |
| A100 单流（估） | FP8 ~170 / Q4 ~300 | GGUF 50–120（MTP 后 150–250） | **53（实测）** |
| Agent 分 | TB2.1 **58.6**、GPQA 80.8、τ³ 36B 级最强 | **SWE-bench 79**、TB2.1 **67.8**、Pro 59.6 | SWE 73.6、TB 51.7 |
| 国内镜像 | ModelScope ✅ | ModelScope ✅ | ModelScope ✅ |

## 2. 三个选择，对应三种目的

**① 要 Agent 能力最强、要能上生产 → Ornith-1.5-35B-A3B**
- SWE-bench Verified **79**、Terminal-Bench **67.8/68.5**，是这一档开源里最高的。
- 引擎三家全原生，MTP 头自带，官方直接给 vLLM/SGLang 命令。
- A100 上：想快 → 2×A100 FP8/BF16（官方 TP=2）；想单卡 → GGUF（选带 MTP 的版本，开投机）。

**② 要 512K 长上下文、要可复现研究 → K2-Horizon-MoVA-36B-A4B**
- 数据/训练代码全开源，checkpoint 分阶段发布，适合做研究复现。
- MoVA 是新的注意力形态（value 投影 64 专家 top-4），值得单独研究。
- 但 **KV 96KB/token** 是硬伤：A100 单卡 256K 就到顶，512K 必须双卡。

**③ 想要"扩散模型的速度" → 现阶段别选 Clover（在 A100 上）**
- llama.cpp 实测 53 tok/s（plain），投机路径 0.6 tok/s；
- SGLang 只支持 BF16（69.3GB），A100 只剩 4.3GB，且快核锁 SM90+。

## 3. 对我们当前项目的直接结论

- 我们手上的 coder390：INT4 + DFlash，**212 tok/s**、512K、16 并发。
- **Ornith-35B** 是唯一能在"能力明显更强"的同时，仍然用我们熟悉的 GDN 架构 + SGLang 栈的选项；建议作为下一个候选。
- **K2-36B** 的价值在 512K 与全开放训练链，但 KV 太贵，A100 上跑不出长上下文优势。
- **Clover** 只有在 H200/GB300 上才配谈速度，A100 上只能当"质量对照"。

## 4. 待补（诚实标注）

- K2 官方技术报告/博客：未找到独立文档，仅有 model card + vLLM recipe。
- Ornith 官方博客（deep-reinforce.com/ornith.html）：直连不通，未抓全文。
- 两者的第三方独立评测（非官方口径）：未覆盖。
- 社区讨论（Reddit/HN）：未覆盖。

---

## 5. 与 coder390 的正面对比（2026-10-31 补）

**先说证据基础**：coder390 = Qwen3.8-27B 的 SFT+RLOO 微调，**没有公开的 TB/SWE 成绩**；
只能用它基座 **[Qwen/Qwen3.8-27B](https://hf-mirror.com/Qwen/Qwen3.8-27B)** 的官方分数当上限锚点，
再加上 coder390 自己卡片里的 GPQA/MMLU/LCB 实评。

### 5.1 智能（同基准才能比）

| 基准 | **coder390（基座 Qwen3.8-27B）** | Ornith-1.5-35B | K2-Horizon-36B | Clover-35B |
|---|---|---|---|---|
| **Terminal-Bench 2.1 (Terminus)** | **73.0** | 67.8 | 58.6 | （未列，Claude Code 口径 51.7 传为 TB） |
| SWE-bench **Pro** | **61.7** | 59.6 | — | — |
| SWE-bench Verified | —（未公布） | **79.0** | — | 73.6 |
| DeepSWE 1.1 | **42.2** | 22 | — | — |
| NL2Repo | 42.3 | 46.2 | — | — |
| GPQA | **89.9%**（coder390 实评 178/198） | — | 80.8 | 83.8 |
| LCB | **90/100**（coder390 实评） | — | — | — |

**读法**：
1. 在唯一三方都有数的 **TB 2.1 Terminus** 上：**coder390 基座 73.0 > Ornith 67.8 > K2 58.6 > Qwen3.6-35B 52.5**。
2. SWE-bench 家族口径不同（Verified vs Pro），**不可直接比**；同口径（Pro）coder390 基座 61.7 仍高于 Ornith 59.6。
3. Ornith 唯一明显占优的是 NL2Repo（46.2 vs 42.3）。
4. 结论：**这两个 35B MoE 在可比基准上并没有超过我们手上的 Qwen3.8-27B 系**——它们赢的是"同尺寸里的性价比"，
   不是"绝对更强"。真正的差距在**上下文长度**（K2 512K）和 **KV 成本**（Ornith 10KB/token）。

### 5.2 Token 速度（A100-80GB 单卡）

| 模型 | 档位 | 单流 tok/s | 依据 |
|---|---|---|---|
| **coder390** | INT4 W4A16 + DFlash b12 | **212.5** | **本机实测**（steady, code512） |
| Ornith-35B | GGUF APEX-MTP-Quality 23.7GB + `draft-mtp` | 150–250 | 推算（llama.cpp 每步固定 ~15ms + 4 token/步） |
| Ornith-35B | BF16 + vLLM | 单卡放不下（71.9GB），需 2×A100 | 官方 TP=2 |
| K2-36B | FP8 48.4GB + vLLM | 120–170 | 推算（5.95B 激活，~7GB/步） |
| K2-36B | IQ4_XS GGUF 20.4GB | 55–80 | 推算（无 MTP，llama.cpp 单 token/步） |
| Clover-35B | Q4_K_M + llama.cpp | **53** | 第三方 A100 实测 |

### 5.3 一句话

> **在 A100 上，coder390 同时赢了速度和（可比口径的）智能**：212 tok/s vs 53–250，TB 73.0 vs 58.6–68.5。
> K2 换来的是 512K 上下文，Ornith 换来的是 SWE-bench Verified 79 这个口径 + 三引擎原生支持。
> 要换，只有两个理由：**需要 512K（K2）**，或**要用 SWE-bench Verified 那套评测说话（Ornith）**。


---

## 6. 第三轮修正（K2 深挖回来后，以此为准）

| 项 | 我先前写的 | 实际（已核实） |
|---|---|---|
| 出品方 | "IFM" | **MBZUAI 的 Institute of Foundation Models**，前身 **LLM360** |
| 基座 | 未明（暗示 Qwen 系） | **从零预训练 22.9T token，没有基座** |
| 激活参数 | 4B（按卡面） | **5.95B（含 embed）/ 4.665B（不含）**——"A4B"偏乐观 |
| MTP | 未提 | **没有**（config/源码零命中）→ 无法投机，社区 EAGLE-3 仅 1.17× |
| 模态 | 未提 | **纯文本**，无视觉 |
| KV | 96 KB/token（fp8） | **192 KiB/token（bf16）/ 96 KiB（fp8）** → **512K = 96 GiB** |
| 512K | "双卡可" | **官方：128K 级要 4×80GiB**；512K 单卡绝无可能 |
| 许可文件 | Apache-2.0 | 声明 Apache-2.0，但**主仓 62 个文件里没有 LICENSE** |

**两个必须记住的坑**：
1. **`attn_v_gate` 会被量化压坏**：它是 MoVA 路由器，llama.cpp 只认 `ffn_gate_inp` 做保护 → 落到通用规则被压到 **Q3_K**，**翻转专家选择**。Myric 的 APEX 把它钉成 F32 才对。
2. **vLLM 原生实现每次 forward 都 `torch.stack` 全部 64 个 value 专家**（bf16 下 335MB/层/次 ×45 层）——这是它的性能上限之一。

**独立测试打脸**：HF discussion #9（仍 open）实测 **>131K 上下文召回崩、编码任务屡败**；IFM 自己回应 "This is a 4B activated model… surprised if comparable to dense 27B"。**Artificial Analysis 至今未收录**，**LMArena 无条目** → 所有分数都是 provider-reported。

## 7. 最终对照（修正后）

| | K2-36B | Ornith-35B | Clover-35B |
|---|---|---|---|
| A100 单卡可行 | INT4 21.8 / FP8 48.4 | GGUF 14–24 / 2×A100 BF16 | GGUF 13–21 |
| A100 单流 | ~55–80（GGUF，无投机） | **202.5（2×A100 实测）/ 470.2（DFlash 实测）** | 53（llama.cpp）/ **200+（PolyStrata，待验）** |
| 上下文 | 512K 需 96GiB KV → 4 卡 | 262K（5.24GiB bf16） | 128K |
| 智能证据 | 官方 TB 58.6，但被独立测试质疑 + AA 未收录 | 官方 SWE 79/TB 67.8，但**第三方 MMLU 只 60.0** | SWE 73.6，DiffuSpace 官方口径 |
| 许可 | Apache-2.0（无 LICENSE 文件） | MIT（**也无 LICENSE 文件**） | Apache-2.0 |

**结论**：两个 35B 级 MoE 的"官方分数"都要打折看——K2 被独立测试质疑长上下文与编码，Ornith 第三方 MMLU 掉 20 分。**在 A100 上，唯一有硬实测支撑的是 Ornith（2×A100：202.5 base / 470.2 DFlash）**。

