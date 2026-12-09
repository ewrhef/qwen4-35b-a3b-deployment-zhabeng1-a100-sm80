# Ornith-1.5 深度调研（2026-10-31，重点 35B-A3B）

> 一句话：ornith-ai（DeepReinforce）基于 Qwen3.5 + Gemma4 的自改进系列，**MIT 许可**；
> 35B-A3B 是 **qwen3_5_moe**（40 层 3:1 GDN/全注意力 + 256 专家 + **MTP**），262K 上下文，
> **vLLM / SGLang / llama.cpp 全部原生支持**，官方还出 **NVFP4**。三个尺寸：9B / 35B-A3B / 122B。

## 1. 身份

| 项 | 值 | 来源 |
|---|---|---|
| 发布方 | **ornith-ai**（DeepReinforce；博客 deep-reinforce.com/ornith.html） | model card |
| 许可 | **MIT** | card front-matter + LICENSE |
| 血统 | Ornith-1.0 建于 **Qwen3.5 + Gemma4** 之上（续训+中训+后训）；1.5 把自改进循环扩展到"任务生成 + 脚手架构建 + rollout" | README 原文 |
| 尺寸 | **9B（19.33GB）/ 35B-A3B（71.93GB）/ 122B（250.2GB）** | HF tree 实测 |
| 形态 | 多模态（vision tower + image/video token）、推理模型（默认 `<think>`）、工具调用 | config/README |

## 2. 架构（35B-A3B，config 逐项）

```
architectures       Qwen3_5MoeForConditionalGeneration（model_type qwen3_5_moe）
layers              40 = 30 × linear_attention(GDN) + 10 × full_attention（3:1）
hidden              2048    moe_intermediate 512    shared_expert 512
experts             256 路由 top-8 + 1 共享
attention           16 Q 头 / 2 KV 头 / head_dim 256 / partial_rotary 0.25 / mrope
context             262,144（原生）；YaRN 4.0 可到 1M
vocab               248,320
MTP                 mtp_num_hidden_layers = 1   ← 自带投机头
vision              27 层 ViT（hidden 1152），image_token 248056
transformers        5.8.1
```

**KV 与状态账（同 Clover 家族结构）**：KV = 2×10×2×256×1B = **10 KB/token**（fp8）；
GDN 状态 = 30 层×32 V 头×128×128×4B = **62.9 MB/请求**（与上下文无关）。

## 3. 权重与量化

| 仓 | 体积 | 说明 |
|---|---|---|
| ornith-ai/Ornith-1.5-35B-A3B | **71.93 GB**（16 分片） | BF16 |
| ornith-ai/...-NVFP4 | **23.46 GB**（3 分片） | 官方 NVFP4（modelopt 格式，含 hf_quant_config.json） |
| ornith-ai/...-GGUF | 官方 GGUF（下载量 4M+） | llama.cpp |
| 社区 | unsloth（122B）、AtomicChat、**mudler/APEX-MTP**、gbuzhf Abliterated-MTP、SC117 Heretic-MTP、dealignai UNCENSORED | 注意带 **MTP** 的 GGUF = 带草稿头，可开投机 |

## 4. 基准（官方，35B-A3B）

| 项 | Ornith-1.5-35B | Ornith-1.0-35B | Qwen3.6-35B-A3B | Gemma-4-31B |
|---|---|---|---|---|
| **SWE-bench Verified** | **79.0** | 75.6 | 73.4 | 52 |
| SWE-bench Pro | **59.6** | 50.4 | 49.5 | 35.7 |
| SWE-bench Multilingual | 71.4 | 69.3 | 67.2 | 51.7 |
| Terminal-Bench 2.1 (Terminus-2) | **67.8** | 64.2 | 52.5 | 42.1 |
| Terminal-Bench 2.1 (Claude Code) | **68.5** | 62.8 | 49.2 | — |
| DeepSWE | 22 | 0 | 0 | — |
| HLE（无工具） | 25.6 | 20.8 | 21.4 | 19.5 |

评测设置（官方 footnote）：TB 用 128K 上下文、temp 1.0、5 次平均；SWE 用 OpenHands、256K 上下文、禁网、去 git 历史。
**这是目前开源 35B 级里 Agent 分数最高的一档**（对比 Clover-35B-A3B 的 SWE-bench 73.6 / TB 51.7，Ornith 明显更高）。

## 5. 引擎支持（源码级核实）

| 引擎 | 状态 | 证据 |
|---|---|---|
| **vLLM** | ✅ 原生 | `tests/models/qwen3_5/`、`test_qwen3_5_mtp_config.py`；官方给出 TP=2 起服命令 |
| **SGLang** | ✅ 原生 | `srt/models/qwen3_5.py` / `qwen3_5_text.py` / **`qwen3_5_mtp.py`**；官方 cookbook `docs/cookbook/autoregressive/DeepReinforce/Ornith-1.5.mdx` |
| **llama.cpp** | ✅ 原生 | `src/models/qwen35moe.cpp` |

官方 vLLM：
```bash
vllm serve ornith-ai/Ornith-1.5-35B-A3B --tensor-parallel-size 2 \
  --max-model-len 262144 --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3 --trust-remote-code
```
官方 SGLang：`--tp 2 --context-length 262144 --mem-fraction-static 0.85 --tool-call-parser qwen3_coder --reasoning-parser qwen3`
长上下文：`rope_scaling {yarn, factor 4.0}` + `SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1` / `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`。

## 6. 1×A100-80GB 显存账（预算 73.6GB）

| 方案 | 权重 | 262K KV | 结论 |
|---|---|---|---|
| BF16 | 71.93 | 2.6 | ❌ 74.5 > 73.6，**差 1GB**；降到 128K(1.3GB) 才能开 |
| NVFP4 | 23.46 | 2.6 | ⚠️ 显存够，但 **NVFP4 是 Blackwell 原生格式，A100 无 FP4 核**，vLLM 在 SM80 上大概率不支持/极慢 |
| GGUF Q4 | ~21 | 2.6 | ✅ llama.cpp，46GB 内很宽裕 |
| FP8 | 无官方 | — | 社区暂无 FP8 |

**结论：A100 单卡跑 Ornith 35B，现实路径是 llama.cpp GGUF（可开 MTP 投机）或 2×A100 跑 BF16/vLLM。**

## 7. 速度预估（推算）

- 激活 ~3B：BF16 每步读 ~6GB → 3.75ms → 理论 267 tok/s；实际 60–70% → **~160–190**。
- Q4 GGUF：~1.5–2GB/步 → 理论 800–1000；但 llama.cpp 对 GDN+MoE 的调度开销类似 Clover（每步固定 ~15ms），**实际单流 50–120**，开 MTP 投机可到 **150–250**（按 4 token/步）。
- 与 coder390（212 tok/s，INT4）对比：Ornith 在 A100 上不会更快，但 agent 分数高一档。

## 8. 坑

1. **MTP 头自带**（mtp_num_hidden_layers=1）→ SGLang/vLLM 可开投机；GGUF 要用带 MTP 的版本（mudler/gbuzhf/SC117 的 APEX-MTP）。
2. **NVFP4 不是给 A100 的**：SM80 无 FP4 张量核，别被 23.46GB 的体积骗了。
3. **BF16 71.93GB 卡在 80G 边缘**：vLLM 官方要求 `--gpu-memory-utilization 0.90` + TP=2，单卡要降到 128K 上下文。
4. **静态 YaRN**：开 rope_scaling 会影响所有请求质量，按官方建议只在真需要时开。
5. 推理模型默认开思考，客户端要给足 max_tokens；`reasoning_parser qwen3` 才能把思维链分离到 `reasoning_content`。

## 9. 国内可达性

- **ModelScope 有镜像**：`modelscope.cn/api/v1/models/ornith-ai/Ornith-1.5-35B-A3B` 返回 Code 200 ✅
- hf-mirror 完整；GGUF 生态丰富（unsloth/AtomicChat/mudler 等）

## 10. 覆盖矩阵

| 源 | 状态 |
|---|---|
| HF 35B 主仓 config/README/tree | ✅ |
| HF NVFP4 仓 | ✅（体积/分片） |
| HF 9B / 122B 体积 | ✅ |
| vLLM 主仓 qwen3_5 支持 | ✅ |
| SGLang 主仓 qwen3_5 + MTP + cookbook | ✅ |
| llama.cpp qwen35moe | ✅ |
| ModelScope | ✅ |
| 官方博客 | ⚠️ 未抓全文（deep-reinforce.com/ornith.html 直连不通，下轮走镜像） |
| 第三方评测/社区讨论 | ⚠️ 未覆盖 |

## 11. 补充（2026-10-31 第二轮，已核实）

**家族不止三个尺寸**——官方博客（ornith.ai/ornith_1_5.html，标题 "From Self-Scaffolding to Self-Improvement"）：
- **397B 旗舰**：Terminal-Bench 2.1 **86.1**、DeepSWE **56.0**，与 Claude Opus 4.8（85.0/59.0）持平，高于 GLM-5.2（82.7/46.2）与 DeepSeek-V4-Flash-0731（82.7/54.4）。
- **9B**：TB 2.1 **47.0**、SWE-bench Verified **70.6**，有 Mobile 量化版可跑 iPhone/Android。
- **35B-A3B**：TB 2.1 **68.5**（对比 Gemma 4-31B 43.4、Muse Glimmer-30B 51.7）、SWE-bench **79.0**（对比 52.0 / 76.0）。

**A100 最实用的 GGUF（关键）**：`mudler/Ornith-1.5-35B-A3B-APEX-MTP-GGUF` **把 MTP/NextN 草稿头打成 `blk.40`**，
可直接 `--spec-type draft-mtp` 开投机，无需额外 draft 文件：

| 文件 | 体积 |
|---|---|
| APEX-MTP-Quality | 23.72 GB |
| APEX-MTP-Balanced | 26.17 GB |
| APEX-MTP-Compact | 17.44 GB |
| APEX-MTP-I-Mini | 14.37 GB |
| mmproj.gguf（视觉） | 0.90 GB |

→ A100 单卡：23.72 + 0.90 + 262K KV(2.6GB) ≈ **27.2 GB**，显存毫无压力；这正是该模型在 A100 上最合理的跑法。


## 12. 深挖修正（第二轮调研员，2026-10-31）

**① 许可有瑕疵**：卡片写 MIT，但 **三个主仓都没有 LICENSE 文件**（`raw/main/LICENSE` 404），只有标签 + 指向 404 的链接。上游 Qwen 是 Apache-2.0（AtomicChat 122B 仓附了原文）。

**② 基座大概率是 Qwen3.6-35B-A3B，不是 3.5**：架构串是 `Qwen3_5MoeForConditionalGeneration`，但社区把 Qwen3.6 的 MTP 头**零训练直嫁**过去就能到 55–75% 接受率（cosine 0.2–1%）。官方从未点名。

**③ 参数量精确值**：**35.82B 总 / 3.37B 激活**（text 34.58 + MTP 0.83 + vision 0.41）。

**④ 首发 MTP 头是坏的**：785 个 `mtp.*` 张量是初始化态，实测接受率 **13%**、平均接受长 1.5；官方 2026-08-23 **无公告**替换了 `model-00016`，已下载的量化全继承坏头。社区替代：shisa-ai MTP-ONLY（KL 蒸馏，接受率 **69%**）、EryriLabs BigBang。官方另发 **DFlash** 草稿仓（block 16，0.77GB）。

**⑤ 第三方知识基准塌陷（重要）**：AnbaiMei 用 Q4_K_M/oQ4e 实测（thinking off、MTP off）——
| | Ornith-1.0-35B | **Ornith-1.5-35B** | Qwen3.6-35B |
|---|---|---|---|
| MMLU (1000) | 80.7% | **60.0%** | 80.8% |
| JMMLU (300) | 77.3% | **58.7%** | 78.7% |
| GSM8K (100) | 93.0% | **95.0%** | 90.0% |
| HumanEval | 82.3% | **87.2%** | 90.8% |
→ **知识掉 20 分、代码数学反涨**。官方从不公布 MMLU。且 BenchLM 明确写"无独立榜单覆盖"，所有分都是 provider-reported。

**⑥ A100 实测（关键，推翻我的推算）**：ultimatechris 在 **2×A100-80GB + SGLang 0.5.17** 上实测——
- base **202.5 tok/s**，DFlash(block16) **470.2 tok/s（2.32×）**
- 质量：GSM8K 93.3→90.0、HumanEval 87.5→90.0
→ 我之前说"Ornith 在 A100 上 160–190"低估了；2 卡 SGLang + DFlash 可到 **470**。

**⑦ FP8 在 A100 上没用**：vLLM #55008 —— SM80 的 dispatch 是 INT8-only，FP8 仓在 A100 不加速。NVFP4 更要 Blackwell。

**⑧ KV 与状态精确账**：KV **20 KiB/token（bf16）/ 10 KiB（fp8）**；GDN 状态 **66.8 MB/序列**。262K 单流 = 5.24GB（bf16）。

**⑨ 已知雷**：KV 量化会毁工具调用（多条独立报告）；DFlash 在 252K 时 **0.67×**（比不投机还慢）；思考爆炸/循环；拼写崩坏；9B 的 presence_penalty=1.5 套到 35B 会伤非英文。

**⑩ 国内**：ModelScope 官方镜像齐全（35B/9B/122B/GGUF/NVFP4/DFlash），下载量比 HF 低两个数量级但权重完整。

