# K2-Horizon-MoVA-36B-A4B 深度调研（2026-10-31）

> 一句话：IFM 的 36B MoE（**MoVA 注意力**：value 投影走 64 专家 top-4），512K 上下文，Apache-2.0，
> **vLLM / SGLang / llama.cpp 三家全部原生支持**，官方还有 FP8 与 GGUF。**A100-80G 上 512K 不可能，256K 有解。**

## 1. 身份

| 项 | 值 | 来源 |
|---|---|---|
| 发布方 | **IFM**（ifm-ai，GitHub 组织） | hf.co/IFM |
| 许可 | **Apache-2.0** | model card front-matter |
| 家族 | 0.9B / 3.7B / 7B / 32B / **MoVA-36B-A4B** / 375B-A23B | HF 搜索结果 |
| 训练数据 | 公开（IFM/K2-Horizon-Pretrain-Data、Midtrain-Data） | model card |
| 训练代码 | 公开（github.com/ifm-ai/RL360、DATA_NAVIGATOR、Eval360） | GitHub |

**参数量口径有冲突，必须先说清**：model card 写 **36B 存储 / 4B 激活**；vLLM 官方 recipe 写 **37.44B stored / 5.95B active**。后者是含 embedding 的实测值，做显存账要用 37.44B。

## 2. 架构（config.json 全文逐项）

```
architectures      K2HorizonForCausalLM（custom code，需 trust_remote_code）
num_hidden_layers  48
hidden_size        2560      intermediate_size 6144
num_experts        100       num_experts_per_tok 8    num_shared_experts 1
moe_intermediate   768       mlp_only_layers [0,1,2]（前 3 层是 dense）
attention          GQA：32 Q 头 / 8 KV 头 / head_dim 128
MoVA               mova_num_experts 64, mova_num_experts_per_tok 4
gate               attention_gate_func softplus；router_score_func sigmoid，scaling 2.5
context            524,288（512K，原生）
vocab              250,624
transformers       5.13.0
```

**MoVA 是什么（读源码确认）**：`modeling_k2_horizon.py:351` 的 `K2HorizonMoVAAttention`——
注释原文 "MoVA attention with routed value experts and optional post-attention gate"。
即：**value 投影不是一个大矩阵，而是 64 个 value 专家，按 token 路由 top-4 加权**。
所以它同时有"两层 MoE"：注意力的 value 层 + FFN 层。这也解释了 active 参数比 36B/48 层 × top-8 的直觉更高。

## 3. 权重与量化（全部实测体积）

| 仓 | 体积 | 说明 |
|---|---|---|
| IFM/K2-Horizon-MoVA-36B-A4B | **74.92 GB**（48 分片） | BF16 原版 |
| IFM/...-FP8 | **48.39 GB** | **只量化第 3–47 层的 routed experts**（W: static FP8 E4M3，1 scale/128×128；A: dynamic FP8，1 scale/1×128）；attention、shared experts、router、前 3 层、**MoVA value 专家**、norm、embedding、lm_head 全部保持 BF16 |
| IFM/...-GGUF（官方） | Q4_K_M **22.37** / Q5_0 25.88 / Q5_K_M 26.44 / Q6_K 30.77 / Q8_0 39.83 / BF16 74.92 GB | llama.cpp 直接可用 |
| 社区 | bartowski GGUF、Myric APEX GGUF、vcruz305 EXL3 | 均见 HF |

## 4. 基准（官方，对照 Artificial Analysis 口径）

| 项 | K2-36B-A4B | Nemotron 3 Ultra(550B) | Nemotron 3 Super(120B) | Qwen3.6-35B-A3B | Gemma 4 31B |
|---|---|---|---|---|---|
| Terminal-Bench 2.1 | **58.6** | 53.9 | 38.6 | 44.9 | 43.4 |
| τ³-Banking | **26.8** | 14.2 | 10.3 | 9.3 | 14.8 |
| GPQA-Diamond | 80.8 | 86.7 | 80.0 | 84.1 | 85.7 |
| HLE（无工具） | 25.2 | 28.4 | 20.8 | 22.2 | 23.6 |
| AA-LCR（长上下文） | 66.3 | 71.0 | 60.3 | 66.7 | 68.3 |
| SciCode | 38.9 | 39.9 | 36.0 | 35.8 | 43.4 |

强项是 **agent/terminal/工具调用**，弱项是纯知识（GPQA/HLE 不如 31B dense）。

## 5. 引擎支持（源码级核实）

| 引擎 | 状态 | 证据 |
|---|---|---|
| **vLLM** | ✅ **原生** | `vllm/model_executor/models/k2_horizon.py`；官方 6 个 recipe（含本模型）；reasoning/tool parser 都在主仓 |
| **SGLang** | ✅ **原生** | PR #37654「Add native IFM K2 Horizon serving support」已合并；`python/sglang/srt/configs/k2_horizon.py`；官方 cookbook |
| **llama.cpp** | ✅ **原生** | `src/models/k2-horizon.cpp` + `conversion/k2_horizon.py` + chat template |

官方 vLLM 起服（recipe 原文）：
```bash
vllm serve IFM/K2-Horizon-MoVA-36B-A4B --tensor-parallel-size 2 \
  --enable-expert-parallel --trust-remote-code --dtype bfloat16 \
  --reasoning-parser k2_horizon --tool-call-parser k2_horizon --enable-auto-tool-choice
```
官方 SGLang（**2×H200 验证**）用 `--attention-backend fa3` —— **FA3 只有 Hopper**，A100 上必须换成 `flashinfer`/`fa2`。

## 6. 1×A100-80GB 显存账（预算 73.6GB）

**KV 是这只模型最贵的地方**：48 层全注意力 × 8 KV 头 × 128 head_dim = **96 KB/token（fp8）/ 192 KB（bf16）**。

| 方案 | 权重 | 单请求 256K KV(fp8) | 结论 |
|---|---|---|---|
| BF16 | 74.92 | 24 GB | ❌ 权重就超预算 |
| FP8 | 48.39 | 24 GB | ⚠️ 72.4GB，刚好塞进 0.92 预算，无余量 |
| Q4_K_M GGUF | 22.37 | 24 GB | ✅ 46GB，留 27GB |
| 512K 上下文 | — | **48 GB**/请求 | ❌ FP8 下 96GB → 单卡不可能 |

**结论：A100 单卡上 K2 的现实配置是 Q4/Q5 GGUF + ≤256K 上下文；512K 要 2 张卡或 FP8 权重 + 极简 KV。**

## 7. 速度预估（推算，非实测）

- 激活 5.95B：BF16 每步读 ~12GB → A100 1.6TB/s ≈ 7.4ms/step → 理论 135 tok/s；FP8 权重(仅 experts) ≈ 6GB → 3.7ms → 270；Q4 ≈ 3GB → 1.9ms → 500。
- 实际按 60–70% 效率：**BF16 ~90、FP8 ~170、Q4 ~300 tok/s**（单流，估计）。
- 与本项目对照：coder390 = 212 tok/s（27B dense INT4）。

## 8. 坑

1. **`trust_remote_code` 必须开**（custom modeling 文件 1115 行）。
2. **FA3 是 Hopper 专属**，A100 要显式换 attention backend，别照抄 cookbook。
3. FP8 只量化 routed experts，**MoVA value 专家仍是 BF16**——别指望 FP8 版把显存砍半。
4. TP=1/2 才能整除 128 宽的量化块（官方 serving note），**TP=3/4 会掉进非整块路径**。
5. 512K 上下文在 80G 卡上别想；KV 96KB/token 是硬账。

## 9. 国内可达性

- **ModelScope 有镜像**：`modelscope.cn/api/v1/models/IFM/K2-Horizon-MoVA-36B-A4B` 返回 Code 200 ✅
- hf-mirror 完整（本文所有体积均从镜像 API 取）

## 10. 覆盖矩阵

| 源 | 状态 | 备注 |
|---|---|---|
| HF 主仓 + config + README + tree | ✅ | 已读原文 |
| HF FP8 仓 | ✅ | 已读 README 与 tree |
| 官方 GGUF 仓 | ✅ | 6 个量化体积 |
| vLLM 主仓（模型/recipe/parser） | ✅ | 源码文件确认 |
| SGLang 主仓 + PR #37654/#38033/#37825 | ✅ | PR 状态已查 |
| llama.cpp 主仓 | ✅ | 模型文件 + 转换脚本 |
| ModelScope | ✅ | 200 |
| 官方技术报告/博客 | ⚠️ 未找到独立 tech report | 仅有 model card + recipes |
| 社区讨论（Reddit/HN） | ⚠️ 未覆盖 | 下轮补 |

## 11. 补充：社区量化清单（bartowski，已实测体积）

| 文件 | 体积 |
|---|---|
| IQ2_XXS / IQ2_XS / IQ2_S / IQ2_M | 10.64 / 11.72 / 11.97 / 13.09 GB |
| Q2_K | 13.57 GB |
| IQ3_XXS / IQ3_XS / IQ3_M | 15.80 / 17.32 / 17.93 GB |
| IQ4_XS / IQ4_NL | 20.42 / 21.54 GB |

→ A100 单卡用 **IQ4_XS(20.4GB) + 256K KV(fp8 24GB) ≈ 44GB**，是最舒服的组合。
官方 GGUF（IFM 仓）另有 Q4_K_M 22.37 / Q5_K_M 26.44 / Q6_K 30.77 / Q8_0 39.83。


## 12. 深挖修正（第三轮调研员，2026-10-31）

**这节推翻/修正了前面若干处，以本节为准。**

**① IFM = MBZUAI 的 Institute of Foundation Models**，前身是 **LLM360** 谱系（32B 附录链到 LLM360/xllm、Eval360；W&B 项目 llm360/K2-Horizon-36B；旧组织名 MBZUAI-IFM）。不是随便一家小厂。

**② 发布日 2026-09-01**，**从零预训练 22.9T tokens，没有公开基座**（我前面按"Qwen 系"类推是错的）。内部代号 k2_aurora → 改名 k2_horizon，权重未重编码。

**③ 参数量要改口**：37.44B 存储，**激活 5.948B（含 embed）/ 4.665B（不含 embed）**——官方 vLLM recipe 自己写 **5.95B**，所以 **"A4B" 这个名字偏乐观**，真实是"5.95B 激活"。

**④ 无 MTP、无视觉、纯文本**：config 与源码 grep（mtp|speculat|draft|eagle|medusa）**零命中**；IFM 明确说 vision "正在做"。
→ 所以它和 Ornith/Clover 不同，**没有自带草稿头**，投机只能外挂（社区 EAGLE-3 约 1.17×）。

**⑤ KV 是 192 KiB/token（BF16）**，不是我前面写的"96KB fp8"当默认：
- BF16 192 KiB、FP8 96 KiB、INT4 48 KiB
- 8K=1.5 / 32K=6.0 / **128K=24.0** / **512K=96.0 GiB**
- 原因：48 层**全注意力**、8 KV 头、head_dim 128、**无 SWA 无 MLA**。官方自己也说 "attention layout … quite a bit memory for long generation"。

**⑥ A100 单卡的真实边界（官方口径 + 实测推算）**：
- 官方："2×80GiB 起做 BF16 分片；1×H200 141GiB 只够短请求验证；**128K 级要 4×80GiB**"
- **BF16 TP1 ❌**：74.89GB 权重只剩 ~2.6GB，上下文 <13K
- **官方 FP8 TP1 ✅**：48.39GB，剩 ~29GB → BF16 KV ≈150K / FP8 KV ≈300K
- **GPTQ-Int4 (21.77GB) ✅**：≈290K；**GGUF Q4_K_M (20.83GiB) ✅**
- 但 A100 **无 FP8 tensor core** → 走 dequant/Marlin 回退；**无 FA3**（SGLang cookbook 的 fa3 不能照抄）；**decode 是 compute-bound**（EAGLE-3 只 1.2×）；**512K 单卡不可能**（96GiB KV）。

**⑦ 独立测试公开打脸**（HF discussion #9，仍 open）：Luke's Dev Lab 实测 **>131K 上下文召回崩、编码任务屡败**；IFM 的 hunterhector 回应承认 "This is a 4B activated model… we will be surprised if comparable to dense 27B in FLOPS"。
**Artificial Analysis 至今未评测**（页面标 "No publicly available API"），**LMArena 无条目** → 所有分数都是 provider-reported。

**⑧ 三个引擎确认已合并（带日期）**：
- vLLM **PR #55063，2026-09-03 合并**（k2_horizon.py 1588 行 + parser + recipe，recipe 写 **vram_minimum_gb 90 / H200 verified**）
- SGLang **PR #37654，2026-09-03 合并**，但只验证 **H200+BF16+fa3**，且必须加 `--json-model-override-args '{"xllm_source_router_gemm_partitions":2}'`
- llama.cpp **release b11454** 起进主线

**⑨ 量化坑（最隐蔽）**：`attn_v_gate [2560,64]` 是 MoVA 路由器，llama.cpp 只按名字保护 `ffn_gate_inp`，不认识它 → 会被通用 `attn_*` 规则压到 **Q3_K**，**翻转离散的专家选择**。Myric 的 APEX 把 45 层 `attn_v_gate` **钉死 F32**（代价 24 MiB）。选量化时认准这一点。

**⑩ vLLM 原生实现有性能坑**：`compute_mova_v_sparse()` **每次 forward 都 torch.stack 全部 64 个专家权重**（bf16 下 335MB/层/次 × 45 层）。

**⑪ 其他**：训练数据仓 **401 gated**（与"数据全开放"矛盾）；32B 附录把 3.7B/7B/375B 写成 XllmForCausalLM（实际都是 K2HorizonForCausalLM）；ModelScope 镜像完整但**快照停在 2026-09-05**（HF 已到 10-14）。

