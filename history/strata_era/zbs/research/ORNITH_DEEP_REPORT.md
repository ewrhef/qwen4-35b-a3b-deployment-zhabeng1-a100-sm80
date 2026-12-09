# Ornith-1.5 系列（9B / 35B-A3B / 122B，重点 35B-A3B）穷尽调研

> 说明：文中 HF 链接均为规范域名 `huggingface.co`，把主机名换成 `hf-mirror.com` 即可直连（本次全部数据即经镜像取得）。GitHub 链接经 `gh-proxy.com` 前缀可达。
> 采集时间：2026-10-31。所有"我实测/我算"均标注。

---

## 1. 身份：ornith-ai 是谁、什么时候发的、什么许可、基座是什么

### 1.1 组织
| 项 | 值 | 来源 |
|---|---|---|
| HF 组织 | `ornith-ai`，fullname "Ornith"，org details "Artificial intelligence"，plan=team | https://huggingface.co/ornith-ai （API: https://huggingface.co/api/models?author=ornith-ai） |
| 公开仓数 | 36（含 1.0 系列 7 个、1.5 系列 29 个） | 同上（我逐条列举） |
| 官网/博客 | https://ornith.ai/ ，博客 https://ornith.ai/ornith_1_5.html （卡片里的 deep-reinforce.com/ornith.html 302 跳到 ornith.ai） | 实测 |
| 团队名 | 博客署名 "Ornith Team"；SGLang cookbook PR 里称 **DeepReinforce**（"Add DeepReinforce Ornith-1.5"） | https://github.com/sgl-project/sglang/pull/45455 |
| X | @ornith_ （博客 meta twitter:creator） | https://ornith.ai/ornith_1_5.html |
| 定位（社区共识） | 不是从零训练，是"在 Qwen3.5 / Gemma 4 上做 CPT+mid-training+post-training"的改训/微调厂 | 官方博客："Ornith-1.0, which was developed on top of Qwen3.5 and Gemma 4 with additional continued pretraining (CPT), mid-training, and post-training" |

### 1.2 发布日期（HF createdAt，UTC）
| 仓库 | createdAt | 备注 |
|---|---|---|
| Ornith-1.5-9B | 2026-08-18 06:20 | 首发 |
| Ornith-1.5-35B-A3B | 2026-08-18 06:24 | 首发主力 |
| 35B-A3B-FP8 / -NVFP4 / -GGUF / -MLX* | 2026-08-18 06:38–07:31 | 同日 |
| 9B-GGUF | 2026-08-19 00:02 | 晚一天 |
| 9B-NVFP4 | 2026-08-26 06:32 | |
| 9B/35B/397B -DFlash | 2026-09-20 02:26 | 官方草稿头补齐 |
| **Ornith-1.5-122B** | **2026-10-16 07:14** | **不在 8 月发布博客里**，博客只写 "spans three model scales: 397B MoE, 35B MoE, and 9B Dense" |
| 122B-FP8/NVFP4/GGUF/MLX | 2026-10-20 01:09–07:08 | |
| Ornith-1.5-397B | 2026-08-18 06:34 | |

来源：https://huggingface.co/api/models?author=ornith-ai ；博客 https://ornith.ai/ornith_1_5.html （页首日期 "Aug. 2026"）

### 1.3 许可证（重要：有坑）
- 卡片 frontmatter 与 HF tag 均为 **MIT**：`license: mit`，且写明 `license_link: .../blob/main/LICENSE`（https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B ）。
- **但仓库里没有 LICENSE 文件**：我实测 `raw/main/LICENSE`、`LICENSE.md`、`LICENSE.txt` 全部 **HTTP 404**（35B-A3B / 9B / 122B 皆然），`/tree/main` 也无该文件 → **拿不到 LICENSE 原文**。
- 相关争议帖：https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/36 （"Missing license declaration on ...-MLX-4bit"，MLX-4bit 仓连 `license` 字段都没有，官方未回）。
- 上游许可线索：AtomicChat 的 122B-Uncensored 仓附带 `LICENSE-Qwen3.5`＝**Apache-2.0** 原文（https://huggingface.co/AtomicChat/Ornith-1.5-122B-Uncensored-GGUF/blob/main/LICENSE-Qwen3.5 ）；shisa-ai 的 NOTICE 写 "ornith-ai/Ornith-1.5-35B-A3B ... Upstream license metadata: MIT"（https://huggingface.co/shisa-ai/Ornith-1.5-35B-A3B-MTP-ONLY/blob/main/NOTICE ）。即：**上游 Qwen 是 Apache-2.0，Ornith 自我声明 MIT 但未落文件**。

### 1.4 基座核实：是不是 Qwen3.5 家族？——架构是，权重来源更可能是 Qwen3.6-35B-A3B
**架构层面（硬证据，我逐字段比对 config.json）**：`architectures=["Qwen3_5MoeForConditionalGeneration"]`、`model_type=qwen3_5_moe`，且结构参数与 Qwen 官方仓**完全一致**：

| 仓 | 层 | hidden | experts / active | moe_inter | Q/KV heads | head_dim | vocab |
|---|---|---|---|---|---|---|---|
| Ornith-1.5-35B-A3B | 40 | 2048 | 256 / 8 | 512 | 16 / 2 | 256 | 248320 |
| Qwen/Qwen3.6-35B-A3B | 40 | 2048 | 256 / 8 | 512 | 16 / 2 | 256 | 248320 |
| Qwen/Qwen3.5-35B-A3B | 40 | 2048 | 256 / 8 | 512 | 16 / 2 | 256 | 248320 |
| Ornith-1.5-122B | 48 | 3072 | 256 / 8 | 1024 | 32 / 2 | 256 | 248320 |
| Qwen/Qwen3.5-122B-A10B | 48 | 3072 | 256 / 8 | 1024 | 32 / 2 | 256 | 248320 |
| Ornith-1.5-397B | 60 | 4096 | 512 / 10 | 1024 | 32 / 2 | 256 | 248320 |
| Qwen/Qwen3.5-397B-A17B | 60 | 4096 | 512 / 10 | 1024 | 32 / 2 | 256 | 248320 |
| Ornith-1.5-9B | 32 | 4096 | dense(12288) | – | 16 / 4 | 256 | 248320 |
| Qwen/Qwen3.5-9B | 32 | 4096 | dense | – | 16 / 4 | 256 | 248320 |

源：https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/raw/main/config.json 、https://huggingface.co/Qwen/Qwen3.6-35B-A3B/raw/main/config.json 、https://huggingface.co/Qwen/Qwen3.5-122B-A10B/raw/main/config.json 、https://huggingface.co/Qwen/Qwen3.5-397B-A17B/raw/main/config.json 、https://huggingface.co/Qwen/Qwen3.5-9B/raw/main/config.json

**权重来源层面（推断，非官方确认）**：
- 社区直接断言："the base model is just qwen 3.6 35b"（https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/19 ）。
- 更强证据：EryriLabs 探测称 "1.5 的塔与 Qwen3.6 的余弦距离只有 0.2–1%"，因此**直接把 Qwen3.6-35B-A3B 的 MTP 头搬过去、零训练**就能跑到 55–75% 接受率（https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/10 ）。
- shisa-ai 用 Qwen3.6 头初始化 + KL 蒸馏，也证实隐藏态高度对齐（https://huggingface.co/shisa-ai/Ornith-1.5-35B-A3B-MTP-ONLY ）。
- 官方只承认"1.0 建在 Qwen3.5 + Gemma4 上"，1.5 只说 "extends Ornith-1.0"，从未点名 3.5 还是 3.6 → **结论：架构属 Qwen3.5 家族（qwen3_5_moe / qwen3_5 双栈），但 35B 权重初始化大概率是 Qwen3.6-35B-A3B（2026-04-15 发布）**。

### 1.5 家族成员与参数量（我按 config 逐层算，与仓库实际字节数吻合）
| 成员 | 总参（含 vision+MTP） | 每 token 激活 | bf16 实际体积 |
|---|---|---|---|
| 9B (dense) | 9.43 B（text 8.82 + mtp 0.19 + vision 0.41） | 8.82 B | 19.33 GB（实仓） |
| **35B-A3B** | **35.82 B**（text 34.58 + mtp 0.83 + vision 0.41） | **3.37 B** | **71.93 GB**（实仓） |
| 122B | 124.70 B（text 121.81 + mtp 2.48 + vision 0.41） | 9.47 B | 250.20 GB（实仓） |
| 397B | 402.79 B（text 395.84 + mtp 6.53） | 16.85 B | 806.82 GB（实仓） |

校验：`model.safetensors.index.json` 的 `total_size` = 71,903,645,408 B（35B）→ /2 = 35.95 B；9B=19.31 GB→9.65 B；122B=250.17 GB→125.09 B。差异来自我未计 bias/norm 细节，量级一致。
注：官方 122B 命名对应 Qwen 的 A10B（我算 9.47B 激活），397B 对应 A17B（我算 16.85B）。

---

## 2. 架构：35B-A3B config.json 全文逐字段

原文：https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/raw/main/config.json

### 2.1 顶层
| 字段 | 值 | 含义 |
|---|---|---|
| architectures | Qwen3_5MoeForConditionalGeneration | 多模态 MoE 条件生成（VLM） |
| model_type | qwen3_5_moe | 混合注意力 MoE 家族 |
| dtype | bfloat16 | 原生精度 |
| hidden_size | 2048 | 塔宽（很窄，靠 256 专家撑容量） |
| tie_word_embeddings | false | 输入/输出 embedding 不共享 |
| transformers_version | 5.8.1 | 产出该 config 的 TF 版本（**≥5.8.1 才能加载**） |
| bos_token_id | null | 无 BOS |
| eos_token_id | 248046 | 生成终止（注意 text_config.eos 是 248044，**两套**） |
| pad_token_id | 248044 | |
| image_token_id / video_token_id | 248056 / 248057 | 视觉占位 |
| vision_start/end_token_id | 248053 / 248054 | |

### 2.2 text_config（核心）
| 字段 | 值 | 解释 |
|---|---|---|
| num_hidden_layers | **40** | 层数；layer_types 里 30 层 linear_attention + 10 层 full_attention（full_attention_interval=4，每 4 层插 1 层全注意力） |
| num_experts | **256** | 路由专家数 |
| num_experts_per_tok | **8** | 激活专家数（**top-8/256**） |
| moe_intermediate_size | **512** | 单专家 FFN 中间维（极小，3×2048×512≈3.15 M/专家） |
| shared_expert_intermediate_size | 512 | 共享专家（1 个） |
| router_aux_loss_coef | 0.0 | 无 aux loss（对比 122B/397B 是 0.001） |
| hidden_size | 2048 | |
| num_attention_heads / num_key_value_heads | 16 / 2 | GQA 8:1 |
| head_dim | **256** | 大 head_dim |
| attn_output_gate | true | 注意力输出门控 |
| attention_bias / attention_dropout | false / 0.0 | |
| partial_rotary_factor | **0.25** | 仅 1/4 维度做 RoPE（head_dim 256 → 64 维旋转） |
| rope_parameters | rope_theta=1e7, rope_type=default, mrope_interleaved=true, mrope_section=[11,11,10] | **M-RoPE**（多模态 3D 位置），θ=10M |
| max_position_embeddings | **262144** | 256K 原生上下文 |
| layer_types | 30×linear_attention + 10×full_attention | 线性注意力＝Gated DeltaNet（见下） |
| linear_num_key_heads / linear_num_value_heads | 16 / 32 | GDN 的 K/V 头（1:2） |
| linear_key_head_dim / linear_value_head_dim | 128 / 128 | |
| linear_conv_kernel_dim | 4 | short conv（因果卷积核 4） |
| mamba_ssm_dtype | float32 | SSM 状态用 fp32 |
| vocab_size | **248320** | 与 Qwen3.5 系一致 |
| mtp_num_hidden_layers | **1** | 仓内自带 1 层 MTP/NextN 草稿头 |
| mtp_use_dedicated_embeddings | false | MTP 复用主 embedding |
| use_cache | **false**（35B/9B）/ true（122B/397B） | 35B/9B 这一项写 false 是打包瑕疵，实际推理当然用 KV cache |
| tie_word_embeddings | false | |

**线性注意力是什么**：vLLM 侧实现类为 `QwenGatedDeltaNetAttention`（Gated DeltaNet，GDN），层内张量命名 `linear_attn.in_proj_qkv / in_proj_z / in_proj_b / in_proj_a / out_proj / conv1d` ——见 https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5.py 与 NVFP4 的量化清单（同名层）。llama.cpp 侧对应 `src/models/qwen35moe.cpp` 里的 `linear_attn_qkv_mixed`（https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35moe.cpp ）。

### 2.3 vision_config（真·视觉塔，不是摆设）
depth=27，hidden=1152，intermediate=4304，num_heads=16，patch=16，spatial_merge=2，temporal_patch=2，num_position_embeddings=2304，out_hidden_size=2048，deepstack_visual_indexes=[]（**没有 deepstack**）。
实证：权重里有 **333 个 `model.visual.*` 张量**（我数 index.json），官方 GGUF 也给 `mmproj-Ornith-1.5-35B-BF16.gguf` 0.903 GB。但社区有人以为"视觉被砍了"（https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/7 ），实际是 base 仓不带 mmproj、要用 GGUF 的 mmproj 或 Qwen3.6 的 mmproj。

### 2.4 MTP
1 层，`mtp_num_hidden_layers=1`；BF16 仓里 **785 个 `mtp.*` 张量**（我数 index.json，1811 总张量中）；9B 只有 **15 个**。DFlash 仓是**另一套**草稿模型（block-diffusion，见 §3.6）。

### 2.5 9B / 122B / 397B 的 config 差异
| 维度 | 9B | 35B-A3B | 122B | 397B |
|---|---|---|---|---|
| 架构类 | Qwen3_5ForConditionalGeneration（**dense**） | Qwen3_5Moe | Qwen3_5Moe | Qwen3_5Moe |
| 层数（full/lin） | 32（8/24） | 40（10/30） | 48（12/36） | 60（15/45） |
| hidden | 4096 | 2048 | 3072 | 4096 |
| FFN | dense 12288（mlp_only_layers=[]） | 256×512 + shared 512 | 256×1024 + shared 1024 | **512×1024**，top-**10** |
| heads Q/KV | 16 / 4 | 16 / 2 | 32 / 2 | 32 / 2 |
| linear value heads | 32 | 32 | 64 | 64 |
| router_aux_loss_coef | – | **0.0** | 0.001 | 0.001 |
| use_cache | false | false | true | true |
| transformers_version | 5.12.1 | 5.8.1 | 5.8.1 | 5.6.2 |
| pad_token_id（text） | 248044 | 248044 | **null** | **null** |
| 视觉 out_hidden | 4096 | 2048 | 3072 | 4096 |
| 共有 | M-RoPE θ=1e7、partial_rotary 0.25、262144 ctx、vocab 248320、MTP 1 层、mamba_ssm_dtype fp32 | | | |

---

## 3. 权重与量化

### 3.1 官方各仓 /tree/main 体积（API tree，LFS 实数）
| 仓 | 文件数 | 合计 | 分片 |
|---|---|---|---|
| Ornith-1.5-9B | 17 | **19.33 GB** | 4×~4.9 GB |
| Ornith-1.5-35B-A3B | 32 | **71.93 GB** | 16 shards（4.7/3.97/4.98/4.5 GB 循环） |
| Ornith-1.5-122B | 76 | **250.20 GB** | 62 shards |
| Ornith-1.5-397B | 136 | **806.82 GB** | 136 shards |
| 35B-A3B-FP8 | 30 | **39.39 GB** | 16 shards |
| 122B-FP8 | 75 | **132.98 GB** | |
| 397B-FP8 | 138 | **418.37 GB** | |
| 35B-A3B-NVFP4 | 21 | **23.46 GB** | 3 shards（10.0/10.0/3.4） |
| 122B-NVFP4 | 22 | **77.66 GB** | 8 shards（10 GB×7 + 7.6） |
| 397B-NVFP4 | 47 | **319.45 GB** | |
| 9B-NVFP4 | 15 | **8.84 GB** | 单文件 |
| 122B-MLX（bf16） | 63 | 245.16 GB；4bit/8bit 另有仓 | |
| 9B-MLX-4bit | 8 | 5.06 GB | |
| **35B-A3B-DFlash** | **5** | **0.77 GB** | 单 `model.safetensors`+config |

（源：`https://huggingface.co/api/models/ornith-ai/<repo>/tree/main`）

### 3.2 官方 GGUF（`ornith-ai/*-GGUF`）
| 仓 | 文件 | 体积 |
|---|---|---|
| 35B-A3B-GGUF（8 文件/186.04 GB） | BF16 71.067 / Q8_0 37.802 / Q6_K 29.209 / Q5_K_M 25.348 / **Q4_K_M 21.713** / mmproj 0.903 | 注意文件名写成 `Ornith-1.5-35B-*`（**没有 A3B**） |
| 9B-GGUF（49.10 GB） | BF16 18.407 / Q8 9.786 / Q6 7.559 / Q5 6.643 / Q4_K_M 5.780 / mmproj 0.922 | |
| 122B-GGUF（649.77 GB） | BF16 249.363 / Q8 132.556 / Q6 102.380 / Q5 88.710 / Q4 75.844 | |
| 397B-GGUF（1291.04 GB） | **无 BF16**；Q8 428.521 / Q6 330.966 / Q5 286.325 / Q4 244.310 | |

### 3.3 官方 NVFP4 到底是什么格式（不是"8-bit"，是 ModelOpt 混合精度）
证据：`hf_quant_config.json` + `.quant_summary.txt`
- producer：**nvidia-modelopt 0.45.0**，`quant_algo: MIXED_PRECISION`，`kv_cache_quant_algo: FP8`
- 路由专家 + 共享专家三层（gate/up/down）：**W4A16_NVFP4，group_size=16**（4-bit 权重、16 元素分组、FP8 组缩放）
- 线性注意力 `in_proj_qkv / in_proj_z / out_proj`：**FP8**（权重与激活都量化，per-tensor amax 校准 MaxCalibrator）
- conv1d / in_proj_a / in_proj_b / embed / lm_head：**不量化**（`.quant_summary.txt` 里 `TensorQuantizer(disabled)`）
- 张量数：94,393（含 785 mtp + 333 visual）；index total 23.41 GB
- 结论：**NVFP4 仓 = experts NVFP4(W4A16) + attention FP8 + KV cache FP8**，属 vLLM `modelopt_fp4` / TensorRT-LLM ModelOpt 路线，**需要 Blackwell（sm_100/sm_120）才有 FP4 tensor core**。122B-NVFP4 同构（同 producer）。
源：https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4/blob/main/hf_quant_config.json 、https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-NVFP4/blob/main/.quant_summary.txt

### 3.4 社区量化（体积/用途）
| 作者/仓 | 关键点 | 体积 |
|---|---|---|
| **mudler**/Ornith-1.5-35B-A3B-**APEX-MTP**-GGUF（dl 457k，likes 105） | LocalAI 团队 APEX 量化；**MTP 头内嵌为 blk.40**，`--spec-type draft-mtp` 直接自投机 | Quality 23.72 / Balanced 26.17 / Compact 17.44 / **I-Mini 14.37** + mmproj 0.90 |
| mudler/…-APEX-GGUF（无头版） | 同上不含 MTP | 22.82 / 25.27 / 16.54 / 13.47 |
| **AtomicChat**/35B-A3B-GGUF（21 文件/299.71 GB） | "Atomic Dynamic" AD 混合量化 + imatrix，含 IQ2/IQ3/IQ4/Q4_K/Q5/Q6/Q8 | Q4_K_M 21.17 / Q5_K_M 24.73 / Q6_K 28.51 / Q8 36.90 / AD-Q4_K-IQ4_XS 20.13 / AD-IQ2 13.67 |
| bartowski/35B-A3B-GGUF（32 文件/514 GB） | 全谱系 IQ1..Q8 | IQ2_XXS 10.26 … Q8 36.9 |
| **gbuzhf**（7 仓） | Abliterated / TIEL-Calibrated / Huihui-Sangreal / "MTPv2" 自训头 / ICE 重建 | Abliterated-MTPv2 UD-Q5_K_S 25.84 / Q6_K 30.21；APEX-I-Mini 14.37 |
| **SC117**（7 仓） | Heretic（去审查）+ APEX + MTP | Heretic-MTP-APEX-I-Quality 23.49 / Mini 14.27 |
| shisa-ai/**MTP-ONLY** | **只含替换 MTP 头**：844,640,768 参数 /19 张量 /1.689 GB，Qwen3.6 头 + 12K KL 蒸馏 | 1.69 GB |
| EryriLabs/BigBang-MTP(-GGUF) | Qwen3.6 头直接嫁接 + 合并版 | mtpdraft-Q8_0 1.99 GB；Q4_K_M 21.17 |
| jashepp/MXFP4_MOE_Hybrid-Imatrix | MXFP4 混合 + imatrix | – |
| unsloth/Ornith-1.5-**122B**-GGUF（dl 199k） | **unsloth 只做了 122B**，UD-IQ1_M 40.36 / IQ2_XXS 41.97 / IQ3_XXS 49.52 / Q2_K_XL 44.53 + imatrix 0.36 | 178.55 GB |
| mradermacher | 9B-uncensored（dl 1.71M）、Cyber-Ornith-9B-OBLITERATED、Huihui-9B-abliterated、KAT-Ornith-HERO-35B-A3B-Fusion | – |
| Avifenesh/Ornith-1.5-35B-A3B-NVFP4-MTP-GGUF | 自训 MTP + NVFP4 GGUF；llm-bench 有实测 197.5 tok/s@RTX5090 | – |
| Tariel/…-MTP-GGUF（**ModelScope**） | MTP 头 Q4_0 + APEX-MTP 合并 | 见 §8 |

### 3.5 MTP 草稿头是否随仓提供
- **BF16/FP8/NVFP4 三个官方仓都含 785 个 `mtp.*` 张量**（我数 index.json；NVFP4 也含，见 hf_quant_config 外的 index）。
- 官方 GGUF 也带 MTP（社区实测 Q6_K 里就是那个坏头：https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/10 ）。
- **但首发那版头是"未训练/初始化态"**：接受率 ~13%、平均接受长度 1.5；2026-08-23 官方**悄悄替换了 `model-00016-of-00016.safetensors`**（无公告，讨论帖 #25 https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/25 ），已下载的量化全部继承了坏头。
- 官方 2026-09-20 另发 **DFlash** 草稿仓（9B/35B/397B）：`DFlashDraftModel`，6 层（5 sliding+1 full，window 4096），hidden 2048，32 Q/8 KV，head_dim 128，**block_size=16**，`target_layer_ids=[1,6,11,16,22,27,32,37]`，`num_target_layers=40`，mask_token_id 248077，0.77 GB —— 它是**块扩散草稿**，不是 MTP 头。https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B-DFlash/blob/main/config.json

### 3.6 其它官方量化
FP8（W8 块/张量，63331 张量）、MLX（bf16/4bit/6bit/8bit，9B 与 35B 全，122B 有 bf16/4/8bit）、9B-NVFP4。

---

## 4. 基准

### 4.1 官方卡片（35B-A3B，五次平均，全部为 provider-reported）
| 基准 | **Ornith-1.5-35B-A3B** | Ornith-1.0-35B-A3B | Qwen3.6-35B-A3B | Gemma-4-31B | Muse-Glimmer-30B | Qwen3.5-397B |
|---|---|---|---|---|---|---|
| Terminal-Bench 2.1 (Terminus-2) | **67.8** | 64.2 | 52.5 | 42.1 | 51.7 | 53.5 |
| Terminal-Bench 2.1 (Claude Code) | **68.5** | 62.8 | 49.2 | – | – | 48.6 |
| SWE-bench Verified | **79.0** | 75.6 | 73.4 | 52.0 | 76.0 | 76.4 |
| SWE-bench Pro | **59.6** | 50.4 | 49.5 | 35.7 | 51.2 | 51.6 |
| SWE-bench Multilingual | **71.4** | 69.3 | 67.2 | 51.7 | – | 69.3 |
| DeepSWE | **22.0** | 0 | 0 | – | – | 1.0 |
| Frontier-Bench v0.1 | **5.1** | 1.4 | 1.4 | – | – | 1.4 |
| NL2Repo | **46.2** | 34.6 | 29.4 | 15.5 | – | 36.8 |
| SWE Atlas-QnA | **39.8** | 37.1 | 15.5 | – | – | 20.4 |
| HLE (no tools) | **25.6** | 20.8 | 21.4 | 19.5 | 22.0 | 28.7 |
| HLE (with tools) | **33.4** | 30.1 | 28.9 | 26.5 | – | 48.3 |
| GPQA Diamond | **89.2** | 86.2 | 86.0 | 84.3 | 83.5 | 88.4 |
| MCP-Atlas | **70.2** | 64.4 | 62.8 | 55.0 | 75.5 | 72.3 |
| Toolathlon-Verified | **48.7** | 42.4 | 41.7 | 40.8 | – | 38.3 |
| WideSearch | **67.8** | 63.4 | 60.1 | 54.2 | – | 74.0 |
| BrowseComp | **67.6** | 63.5 | 62.0 | – | – | 78.6 |
| ClawEval | **72.5** | 69.8 | 68.7 | 48.5 | – | 70.7 |
源：https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B

评测口径（官方脚注，关键）：Terminus-2 = Harbor 框架、temp 1.0、128K ctx、4h 超时、32 核 48GB；**"We adjust the Qwen chat template to ensure consistency between training and inference"——即官方改了 chat template**；SWE-bench 用 OpenHands、256K ctx、去 git 历史 + 断网；HLE 用 Claude 4.6 Opus 判分；MCP-Atlas 用 Claude 4.8 Opus 判分。这些都会抬高分数，跨表比较要小心。

### 4.2 9B / 122B 官方分数（择要）
- 9B：TB2.1 46.2/47.0、SWE-V 70.6、SWE-Pro 47.5、SWE-ML 54.4、GPQA-D 86.4、HLE 20.2/30.5、MCP-Atlas 54.2、Toolathlon 41.2、BrowseComp 56.4、ClawEval 66.5 —— https://huggingface.co/ornith-ai/Ornith-1.5-9B
- 122B：TB2.1 **81.2**、CyberGym 80.0、SWE-V 84.5、SWE-Pro **76.9**、SWE-ML 76.4、NL2Repo 51.2、HLE 48.0/37.68、SciCode 53.8、WideSearch 75.2、BrowseComp 78.5、MCP-Atlas 74.6、Toolathlon 70.8、ClawEval 79.4 —— https://huggingface.co/ornith-ai/Ornith-1.5-122B
- 397B（博客）：TB2.1 86.1、DeepSWE 56.0、SWE-V 86.0、SWE-Pro 65.1 —— https://ornith.ai/ornith_1_5.html

### 4.3 第三方
- **没有任何独立榜单收录**。BenchLM 明确写："The family remains unranked while independent benchmark-native coverage is unavailable"，18/782 槽位有证据，**全部标 "Provider exact"**；其合成分 36.07/100，全站第 161/216 名。https://benchlm.ai/models/ornith-1-5-35b-a3b
- 半独立复现（唯一一条正面）：dwidlee 用自建 LibrAgent harness 跑 Terminal-Bench 2.1 子集，称"Ornith 1.5 actually achieves the TB 2.1 scores claimed by the authors, even when validated independently"。https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/26
- **第三方知识类基准（打脸项）**：AnbaiMei 两轮实测（oMLX oQ4e 与官方 Q4_K_M/LM Studio，thinking off，MTP off，KV 不量化）：
  | | Ornith-1.0-35B | **Ornith-1.5-35B-A3B** | Qwen3.6-35B-A3B |
  |---|---|---|---|
  | MMLU (1000 抽样) | 80.7% | **60.0%（GGUF）/ 63.1%（oQ4e）** | 80.8% |
  | MMLU-Pro (300) | 65.0% | 58.0% | 59.0% |
  | JMMLU (300) | 77.3% | 58.7% | 78.7% |
  | GSM8K (100) | 93.0% | **95.0%** | 90.0% |
  | HumanEval (164) | 82.3% | **87.2%** | 90.8% |
  → **知识类掉 ~20 分，代码/数学反而涨**；官方从未公布 MMLU。源同上 #26。
- 另有 lm-bench.io 的"质量"评分（非标准基准）：NVFP4-MTP GGUF 在 RTX 5090、vLLM、65K ctx 下 197.5 tok/s，QUALITY 83.2 / Agent 81.0 / Code 73.8 / RP 90.7 / Research 87.5。https://llm-bench.io/benchmarks/cmt85jort008q01lcg2ynprbe
- **τ³ / τ²-bench：全库、全讨论、官方卡片、第三方聚合站均未出现**（见 §9）。

---

## 5. 引擎支持

### 5.1 transformers
- 卡片要求 **Transformers ≥ 5.8.1**（35B/9B/122B 三张卡一致）；config 由 5.8.1 / 5.12.1 / 5.6.2 / 5.7.0 生成。社区复现用 5.12.1（SGLang 配方明确 "keep transformers at 5.12.1 with SGLang 0.5.17"）。https://github.com/ultimatechris/ornith-dflash-sglang

### 5.2 vLLM
- 卡片要求 **vLLM ≥ 0.19.1**；DGX Spark 配方用 **vLLM 0.24.0**。
- **原生支持**：`vllm/model_executor/models/qwen3_5.py`（753 行，我拉下来读过）实现 `Qwen3_5MoeForConditionalGeneration`、`Qwen3_5MoeForCausalLM`、`Qwen3_5MTP`/`Qwen3_5MoeMTP`，线性层用 `QwenGatedDeltaNetAttention`。registry 里 6 个 Qwen3_5 条目（含 MTP）。https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5.py
- **注意**：该类对权重映射写了 `orig_to_new_prefix={"model.language_model.": "model.", "mtp.": None}` —— **`mtp.*` 在主模型加载时被丢弃**（走独立 MTP 模块路径）。
- 在 vLLM 仓内搜 "ornith"：issue 12 条 / PR 6 条，**没有一条是 Ornith 专属支持**，全是 b12x / hybrid GDN / SM120 / FP8 相关（Ornith 只是复现载体）。例：#54331（sm_120 hybrid-GDN NVFP4 在 CUDA graph 下崩）、#62320（b12x 不能服务 hybrid 模型）、#62984（b12x 1.5.1 fake_mode 崩）、#49476（NVFP4 Qwen3.6-35B-A3B 在 16GB Blackwell OOM）。
- **NVFP4 需要什么**：ModelOpt 的 `modelopt_fp4` 路线；FP4 tensor core 只有 Blackwell（sm_100/sm_120）有；NVFP4 在 Hopper 上要靠 Marlin 反量化，且 **TRT-LLM 有未修 bug**：#20965 "[Bug]: Marlin NVFP4 MoE applies the activation to the up projection (Qwen3.5-MoE NVFP4 returns garbage on Hopper)"，修 PR #20966 仍 open。https://github.com/NVIDIA/TensorRT-LLM/issues/20965
- **不需要 vLLM-FP4**：那是 GPTQ-FP4 的另一套（llm-compressor），与 ModelOpt NVFP4 无关。

### 5.3 SGLang
- 卡片要求 **SGLang ≥ 0.5.9**；DFlash 配方用 **0.5.17 + cu129 镜像**。
- 原生：`python/sglang/srt/models/qwen3_5.py`（Qwen3_5MoE/GDN 实现）。
- 官方 cookbook 已收录：PR **#45455 "[Doc] cookbook: Add DeepReinforce Ornith-1.5"**（closed/已合），覆盖 9B/35B-A3B/122B/397B + FP8 仓，H100/H200，**122B 用 TP=8**。https://github.com/sgl-project/sglang/pull/45455
- SGLang 侧已知 bug（影响 Ornith GGUF）：**#36864 open** "[GGUF] Fix qwen3_5 GGUF weight loading (conv1d / A_log / shared_expert_gate / lm_head qweight)" —— conv1d 被转置打乱、A_log 未取 log、shared_expert_gate 形状错、量化 lm_head 不加载。https://github.com/sgl-project/sglang/pull/36864
- 历史坑：#30178（Qwen3.5/Ornith hybrid 线性注意力在 FP16 下挂，因 SGLANG_MAMBA_CONV_DTYPE 默认 BF16）、#32426（v0.5.16 下 Ornith-1.0-35B-NVFP4 输出乱码）。

### 5.4 llama.cpp
- 原生模型实现：`src/models/qwen35.cpp`、`src/models/qwen35moe.cpp`（735 行，含 `load_block_mtp`：MTP 层按"全注意力 + MoE FFN"加载，张量 `nextn.eh_proj`、`nextn.embed_tokens`、`nextn.shared_head_head` 等）。https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35moe.cpp
- 转换器：`convert_hf_to_gguf.py` 支持 `--mtp`（**只导出 MTP 头成单独 GGUF**，输出加 `mtp-` 前缀）、`--no-nextn/--no-mtp`（排除 NextN）、`--dspark`，三者互斥。这正是社区做 MTP 草稿 GGUF 的官方入口。
- 相关 PR：#29763（mtp：单上下文 tape replay，替代 (1+n_rs_seq) 份循环状态快照；旧方案在 27B dense 上 **每多 1 个 draft token 多 149.62 MiB**）、#27694（drafter 概率化 + 拒绝采样验证）、#27342（DFlash2 支持）。
- 在 llama.cpp 搜 "ornith"：issue 60 / PR 29 条，**无 Ornith 专属 PR**，全是 qwen35moe/hybrid recurrent 的通用修复（如 #27931 hybrid+mmproj 栈溢出、#27894 每请求泄漏 ~126 MiB、#29092 GDN 状态跨请求污染）。
- 实测可用：b10507 起可跑（Q4_K_M 主模型 + Q8_0 草稿），但需注意 `cache-type-k/v q8_0` 会毁工具调用。

### 5.5 部署仓用的栈
| 仓 | 栈 |
|---|---|
| **Hitheshkaranth/Ornith-1.5_A3B_Model_DGX_Spark_Setup** | **vLLM 0.24.0 + 官方 NVFP4 + 内建 MTP + mmproj**；DGX Spark GB10（128GB 统一内存，SM121）；宣称 20 并发 / 262K ctx / 峰值 490 tok/s 聚合；强调"官方已预量化，无需本地量化" |
| MiaAI-Lab/Ornith-1.5-35B-A3B-DGX-Spark | vLLM + `--spec-method mtp --spec-tokens 1`（**1 层 MTP 只能 1 个投机 token**）、`--max-num-seqs 24`、256K ctx、**要为 GB10 b12x MoE + CUDA graph 打两个补丁** |
| sojufx / vcruz305 同名仓 | NVFP4 + vLLM；vcruz305 报 ~78 tok/s decode、sixcat 85.0 |
| **ultimatechris/ornith-dflash-sglang** | **SGLang 0.5.17 + z-lab Qwen3.5-9B-DFlash（9B）/ 官方 DFlash（35B）**；2×A100 80GB 实测 |
| MiaAI-Lab/Ornith-1.5-122B-TensorFold | **EXL3 (EAQ) 单 DGX Spark**，需给上游 TensorFold 打补丁才能读 EXL3 |

---

## 6. A100-80GB 可行性（我按 config 算，非实测）

### 6.1 权重
| 精度 | 35B 全量 | 单卡 80GB | 说明 |
|---|---|---|---|
| BF16 | **71.6–71.9 GB** | 塞得进但只剩 ~5 GB | 只剩 KV，实际只能短上下文 |
| FP8 | **35.8–39.4 GB** | 舒服 | **但 A100=SM80 无 FP8 tensor core**：vLLM #55008 明确 "CUTLASS FP8 linear kernel is selected on Ampere while the SM80 dispatch is INT8-only"（A100×32 实测）→ FP8 仓在 A100 上要么退回 BF16 计算、要么报错 |
| NVFP4 | 23.4 GB | 舒服 | **A100 跑不了**（FP4 需 Blackwell sm_100+） |
| INT4 GGUF/QPTQ | Q4_K_M 21.7 / APEX-Compact 17.4 / APEX-Mini 14.4 / AD-IQ2 13.7 | 最优解 | llama.cpp 或 vLLM+AWQ/GPTQ（Qwen 官方有 Qwen3.5-35B-A3B-GPTQ-Int4 可借道，Ornith 无官方 GPTQ） |

**结论：单张 A100-80GB 现实路线是 BF16（限短 ctx）或 Q4/Q5 GGUF；FP8 仓在 SM80 上没有加速收益。**

### 6.2 KV / 状态（我算，公式给出）
- 全注意力层只有 **10/40** 层；每层 KV = 2(KV heads) × 256(head_dim) × 2(K,V) × 2 B(bf16) = 2 KiB
- **KV = 20 KiB/token（bf16）→ 10 KiB/token（FP8 KV）**
  - 262,144 tok 单流 = **5.24 GB**（bf16）
  - 1M tok（YaRN×4）= 20.5 GB
- 线性注意力（GDN）**每序列固定状态**：卷积态 (2·16·128+32·128)×4 = 8,192×4 + 递归态 32×128×128 = 524,288 元素/层；30 层 × 4 B ≈ **66.8 MB/序列（fp32）**，与上下文长度无关
- 对比 9B：32 KiB/token（8/32 全注意力、4 KV 头）；122B：24 KiB/token、状态 158 MB/序列；397B：30 KiB/token、198 MB/序列
- 注：社区那条"32 KB/token"（RTX5090 帖 #31）应是按 9B 或按 f32 量的，按 config 精确算是 20 KiB/token。

### 6.3 单流与并发（2×A100-80GB，BF16 TP=2）
- 权重 71.9/2 ≈ 36 GB/卡；`gpu-mem-util 0.9`=72 GB → 每卡约 **32 GB 可给 KV** → 合计 64 GB → **≈ 3.2 M tokens 池** → **约 12 条 256K 满上下文并发**（或 24 条 128K）
- 单流 256K：KV 5.24 GB + 状态 66.8 MB + 激活 ≈ 6 GB，轻松
- **实测参照（同一硬件）**：ultimatechris 在 **2×A100 80GB + SGLang** 上测 35B-A3B：base **202.5 tok/s** decode，DFlash(block 16) **470.2 tok/s（2.32×）**，GSM8K 93.3→90.0、HumanEval 87.5→90.0（单请求、贪心、640 tok）。https://github.com/ultimatechris/ornith-dflash-sglang
- 理论校验（我算）：激活 3.37 B × 2 B = 6.7 GB/token 需读 → A100 2.0 TB/s ÷ 6.7 GB ≈ **305 tok/s 单流上限**，实测 202.5 → 约 66% 带宽效率，合理
- Prefill 估算（我算）：≈ 2×3.37 GFLOP = 6.7 GFLOP/token；A100 BF16 312 TFLOPS → 理论上限 46k tok/s，按 25–35% MFU 折 **11–16k tok/s**（MoE prefill 通常偏低）
- 若改 Q4_K_M + 单卡 llama.cpp：权重 21.7 GB → 80GB 里 55 GB 给 KV → 2.7 M tokens 池，但 decode 受限于单卡带宽（~100–150 tok/s 量级，参考 mudler/5090 数据）

**A100 落地建议**：2×A100-80GB + SGLang 0.5.17 + DFlash（已实测）；或单卡 A100 + Q5_K_M/APEX-Compact GGUF + 官方 mmproj；**不要指望 FP8 仓或 NVFP4 仓在 A100 上有加速**。

---

## 7. 已知坑 / 社区反馈（按严重度）

1. **MTP 头首发是坏的，且被"静默修复"**：785 个 `mtp.*` 张量统计像初始分布（std≈0.02=initializer_range），llama.cpp b10507 接受率仅 **13%**、平均接受长 1.5（≈随机）。官方 2026-08-23 只替换 `model-00016`，**无公告**；质疑帖被关。→ 已发布的量化（含官方 GGUF Q6_K、bartowski）都带坏头。https://huggingface.co/ornith-ai/Ornith-1.5-35B-A3B/discussions/10 、/discussions/25
2. **官方修复存疑**：qRoCq 提出真正原因是 **RMSNorm 增益 delta 编码没 +1.0**（"Qwen3.5 checkpoints store RMSNorm gains delta-encoded"），并给出反证：trunk 的 norm 也是负均值（-0.0798），MTP 头 -0.0950 同分布；且 24 个 MTP 线性层 max|w|/σ=43σ、kurtosis 503，**不可能是初始化**。→ 至今无官方定论。同上 #10。
3. **社区替代头（可用）**：shisa-ai MTP-ONLY（844.6 M 参数，KL 蒸馏，代码接受率 69.27%、整体 60.51%，对比原生 32.19%）；EryriLabs BigBang（Qwen3.6 头直嫁，55–75%）；Avifenesh NVFP4-MTP；Tariel GGUF（ModelScope）。https://huggingface.co/shisa-ai/Ornith-1.5-35B-A3B-MTP-ONLY
4. **DFlash 长上下文衰减**：8K 输出下 64K 开始掉；128K 时 1.03×（与 AR 持平）；252K 时 **0.67×（比不带投机还慢）**；vLLM 上 DFlash 的 token 池只有 1.3M（≈5 条满 256K），MTP 有 ~4M（15 条）。短请求/单用户选 DFlash，长跑/多用户选 MTP 或纯 AR。同上 #10（leonardlin）。
5. **KV cache 量化是雷**：多条独立报告"quantize KV → 工具调用全崩"，去掉 KV 量化即恢复（#8，hgeist/Kirin1997）。Qwen3.x/3.5 对 KV 量化极敏感。
6. **思考爆炸 / 工具误用**：#8（23 评论）"fails the most basic tool calls"；#18 "Constant looping"；#20 "Low quality and gaslighting"；#26 里 20k reasoning token、60k 的活干到 320k；#28 教程。也有反面证词（dandandelion/XteaK/dwidlee 说 Hermes、LibrAgent 下很稳）。
7. **知识面塌陷**：MMLU 80.7→60.0（见 §4.3）。官方从不公布 MMLU/GPQA 之外的通用知识项。
8. **视觉**：base 仓无 mmproj；官方 GGUF 才给；有人误以为砍了视觉（#7）。
9. **拼写/专名崩坏**：俄语地名、"christopher"→"christograph"，官方 Q4_K_M 与 APEX 都复现（#34）。
10. **采样参数坑**：9B 卡推荐 `presence_penalty=1.5`，套到 35B 上会**严重损伤非英文文本**，改回 1.0 即恢复（#31 ikavt）；35B 卡只写 temp/top_p/top_k（0.6/0.95/20 通用、1.0 复现基准）。
11. **许可瑕疵**：无 LICENSE 文件、MLX-4bit 无 license 字段（#36）。
12. **引擎坑**：SGLang GGUF 加载四个 bug（conv1d/A_log/shared_expert_gate/lm_head，PR #36864 未合）；llama.cpp hybrid+mmproj 崩（#27931）、每请求 ~126 MiB RSS 泄漏（#27894）、GDN 状态跨请求污染（#29092 open）、MTP rollback 每 draft token +149.62 MiB（#29763）；vLLM b12x 不能服务 hybrid（#62320）、sm_120 NVFP4+CUDA graph 崩（#54331）。
13. **单卡 OOM 幻觉**：官方 35B 卡明说 "2× 80GB GPUs"，122B 卡却说 "serves on a single 80GB GPU"（而 122B bf16 是 250 GB，只有 FP8 132.98 GB / NVFP4 77.66 GB 才勉强，卡片文案自相矛盾）——见 https://huggingface.co/ornith-ai/Ornith-1.5-122B 。
14. **变体说明**：Abliterated/uncensored 全部为社区产物，官方无去审查版：
   - AtomicChat 122B-Uncensored：拒绝率 93.8%→1.2%（EN，81 条中 1 条）、thinking 下 27/30→0/30、XSTest 误拒 2.8%→0%（卡面自述）。
   - gbuzhf：Abliterated-MTPv2 / TIEL-Calibrated / Huihui-Sangreal / ICE 重建版（自带 MEASUREMENTS-ICE-rebuild.md）。
   - SC117：Heretic-MTP-APEX（含中文 README_zh）。
   - mradermacher：9B-uncensored（dl 1.71 M，最热门变体）、Cyber-Ornith-9B-OBLITERATED、Huihui-9B-abliterated。
   - 都没说明对工具调用能力的影响，谨慎。

---

## 8. 国内可达性

- **HF 镜像全通**：`hf-mirror.com` 的 `/api/models`、`/api/models/<id>/tree/main`、`/<id>/raw/main/<file>` 本次全部 200（含 NVFP4 的 `.quant_summary.txt`、`hf_quant_config.json`）。
- **ModelScope 有官方镜像，且比 HF 更新略早**（我逐个 API 验证 `Code:200`）：
  | ModelScope 仓 | Downloads | Stars | License 字段 | 最后更新 |
  |---|---|---|---|---|
  | ornith-ai/Ornith-1.5-35B-A3B | 2,945 | 24 | mit | 2026-08-23 |
  | ornith-ai/Ornith-1.5-35B-A3B-GGUF | 32,616 | 158 | mit | 2026-08-24 |
  | ornith-ai/Ornith-1.5-35B-A3B-NVFP4 | 956 | 8 | mit | 2026-08-25 |
  | ornith-ai/Ornith-1.5-35B-A3B-DFlash | 121 | 1 | mit | 2026-09-29 |
  | ornith-ai/Ornith-1.5-9B | 547 | 7 | mit | 2026-08-23 |
  | ornith-ai/Ornith-1.5-122B | 338 | 4 | mit | 2026-10-21 |
  | **Tariel/Ornith-1.5-35B-A3B-MTP-GGUF**（社区 MTP 头，国内唯一分发点） | 908 | 0 | MIT | 2026-08-22 |
  接口：`https://modelscope.cn/api/v1/models/ornith-ai/Ornith-1.5-35B-A3B`；页面 https://modelscope.cn/models/ornith-ai/Ornith-1.5-35B-A3B
- 对比：HF 35B-A3B downloads **271,872** / likes 768；GGUF 3.98 M；ModelScope 量级低 2 个数量级，但**权重齐全（含 NVFP4/DFlash）**，够用。
- 国内拉社区量化：mudler/AtomicChat/bartowski 只在 HF（+镜像）；gbuzhf/SC117 未在 ModelScope 检到。

---

## 9. 未获取 / 不可达清单

| # | 项 | 状态 |
|---|---|---|
| 1 | **官方 LICENSE 原文** | ❌ 仓库内无 LICENSE 文件，`raw/main/LICENSE` = 404（三个主仓皆然）；只有 `license: mit` 标签 + 指向 404 的 license_link |
| 2 | **τ³ / τ²-bench（tau-bench）分数** | ❌ 官方卡片、博客、HF 讨论、BenchLM、llm-bench 全无；官方 agentic 用的是 MCP-Atlas / Toolathlon / ClawEval |
| 3 | **第三方独立 SWE-bench Verified / Terminal-Bench 复现** | ⚠️ 仅 dwidlee 单条定性复现（自建 harness，无数字）；BenchLM 明确"no independent coverage" |
| 4 | 第三方 GPQA / HLE 独立复现 | ❌ 无 |
| 5 | **9B-Mobile 权重** | ❌ 卡片与博客都宣称存在，但 36 个公开仓里没有（也无 4B 版，社区多次索要：#2/#14/9B#2） |
| 6 | 官方是否承认基座为 Qwen3.6-35B-A3B | ❌ 官方从未明说；仅社区推断（cosine 0.2–1%、MTP 头可直嫁） |
| 7 | A100 上 FP8 仓的实际可用性 | ⚠️ 只拿到 vLLM #55008 间接证据（SM80 dispatch INT8-only）；vLLM fp8 文档页抓取失败（docs.vllm.ai 该页无静态正文），未取得"compute capability ≥ 8.9"官方原文 |
| 8 | 122B NVFP4（77.66 GB）在单张 80GB 卡上的实测 | ❌ 无；官方 122B 卡"single 80GB GPU"说法与 bf16 250 GB 矛盾，未见实测贴 |
| 9 | `use_cache=false` 是否为打包瑕疵 | ⚠️ 35B/9B 卡写 false，122B/397B 写 true，官方无说明 |
| 10 | 官方 MTP 头"已修复"后的真实接受率 | ❌ 官方未公布；只有社区旧数据（13%）与新头数据（shisa 69%、Eryri 55–75%） |
| 11 | 397B GGUF 的 BF16 | ❌ 未发布（只有 Q4–Q8） |
| 12 | 397B/122B 的 DFlash 之外是否有官方 MTP GGUF | ❌ 官方只发 DFlash 草稿，未发单独 MTP GGUF；社区靠 `convert_hf_to_gguf.py --mtp` 自转 |
| 13 | ornith-ai 的 ModelScope 组织主页 | ⚠️ 单仓 API 通，但 `/api/v1/models?Name=ornith` 搜索接口返回非 JSON（404/页面），未列出组织全量仓 |
| 14 | 官方与 Qwen3.5-397B 的完整对比表（397B 那张表） | ✅ 博客有（Terminal-Bench/DeepSWE/SWE 等），但仅 6 列，未含 τ³ |
