# A100-SXM4-80GB 单卡模型调研（v4，进行中）

> 目标：80G 单卡能玩什么、每方向最优、显存/速度/许可/部署。子分支：小说创作。
> 机器已删，桌面调研；结论带来源，"估"为推算。

## 0. 卡片边界
- 80GB HBM2e；实测拷贝 1.77TB/s、解码 ~1.6TB/s；sm80 无原生 FP8/FP4。
- 适合：4/8bit 大模型、MoE 小激活、图像/视频/语音；不适合：bf16 超大 dense、FP8/FP4 专用模型。

## 1. Gemma 4（2026-04，Apache 2.0，全系多模态）
| 型号 | 参数 | 上下文 | A100 适配 |
|---|---|---|---|
| 31B Dense | 31B 全激活 | 256K | bf16 ~62GB；INT8 ~31GB；**INT4 ~19-20GB（推荐）** |
| 26B A4B MoE | 25.2B 总 / **3.8B 激活** | 128K | bf16 ~50GB；**INT4 ~13GB，极快** |
| E4B / E2B | 8B / 5.1B 总 | 128K | 轻松，带音频 |

- Arena 开源榜：31B 第 3、26B MoE 第 6。
- 26B MoE 参照：纯 CPU 124 tok/s；A100 上会显著更高。

## 2. 子分支：小说创作（重点）

### 2.1 横向对比（按 2026-10 公开信息）

| 模型 | 写作证据 | 显存(4bit/bf16) | A100 单流(估) | 许可 |
|---|---|---|---|---|
| **Gemma 4 31B** | **EQ-Bench CW v3：rubric 16.01 / Elo 1407.6**（该榜单唯一收录的本地写作强项模型）；XSCT 中文 88/86 分 | 19-20GB / 62GB | 150-220 tok/s | Apache 2.0 |
| **Gemma 4 31B + Storymaxxed3/Novelist 微调** | 社区小说向微调 | ~19GB | 同上 | Gemma 许可 |
| Qwen3.8-27B | 无公开 CW 分；我们实测通用强、写作一般 | ~18GB / 54GB | 190-230 | Apache 2.0 |
| Qwen3-VL-32B | EQ CW v3 0.856（榜上开源前列） | ~18GB | 150-200 | Apache 2.0 |
| Mistral Small 3 24B | 16GB 档推荐 | 14GB / 48GB | 250+ | Apache 2.0 |
| Llama 3.3 70B | 48GB+ 档推荐；写作口碑好但慢 | 40GB / 140GB | 40-70 | Llama 许可 |
| Hermes 4.3 36B | 低拒答（虚构场景） | 22GB | 140-180 | Apache 2.0 |
| **LongWriter-Zero-32B** | RL 专攻超长文（万字级） | ~18GB | 150-200 | 开源 |

来源：PromptQuorum 2026-10-27 评测（Gemma 4 31B 为 prose pick，唯一有 EQ-CW v3 分；24GB 档：Gemma 4 31B / Qwen3.8-27B；48GB+：Llama 3.3 70B）；EQ-Bench 榜（Qwen3 系领先）。

### 2.2 推荐（A100 单卡）
1. **主写手：Gemma 4 31B**（INT4 ~19GB）——有公开写作分、256K 上下文、Apache 2.0；
2. **风格微调：Storymaxxed3 / Novelist-Eclipse**（同基座，换权重即可）；
3. **超长章节：LongWriter-Zero-32B**（万字级续写/单章）；
4. **低拒答场景：Hermes 4.3 36B**；
5. **快而省：Gemma 4 26B-A4B MoE**（13GB，3.8B 激活，适合大纲/多方案快速迭代）。

### 2.3 提示词与参数（起步）
- 采样：**temp 0.9-1.1、top-p 0.95、重复惩罚 1.05-1.1**（写作别用 0.2-0.4 的代码温度）。
- 结构：先"世界观/人物卡/大纲"→ 逐章生成 → 每章后摘要进记忆；31B 256K 可一次吃下多章设定。
- 视角/文风：系统提示固定"叙事人称+时态+文风样例 200 字"，比形容词堆砌有效。
- 中文：Gemma 4 中文可用（XSCT 中文题 88 分），但中文网文语感建议同题对比 Qwen3-VL-32B 后再定。
- 避免：一次性要求"写 10 万字"；用章节循环 + 一致性检查表。

## 3. 其他方向

### 3.1 多模态理解
- Qwen3-VL-32B（EQ 写作 0.856，32B 级）；Gemma 4 31B（视觉+视频，256K）；InternVL 系备用。

### 3.2 图像生成
| 模型 | 参数 | 许可 | A100（估） |
|---|---|---|---|
| **HiDream-O1-Image-Dev** | 8B | MIT | bf16 ~16GB，1024² 数秒，2K 原生（28 步 CFG0） |
| **Qwen-Image** | 20B | 开源 | bf16 ~40GB，中文文字渲染强 |
| FLUX.1-dev | 12B | 非商用 | bf16 ~24GB；Nunchaku INT4 加速 |
| FLUX.2 | 56B | 开源 | bf16 112GB 放不下；需 FP8/INT4，A100 吃力 |
| SD3.5 Large | 8B | 社区 | 轻松 |

### 3.3 视频生成
| 模型 | 参数 | 说明 | A100（估） |
|---|---|---|---|
| **HunyuanVideo-1.5** | 8.3B | 480p/720p，t2v+i2v，diffusers 原生 | bf16 ~17GB；480p 5s 分钟级；720p 需 tiling/offload |
| Wan 2.5 | ~14B（FP8/FP16 权重流通） | t2v/i2v | FP8 需反量化；720p 吃力 |
| CogVideoX / LTX-Video | 5B/2B | 轻量快速 | 轻松，质量次之 |

### 3.4 语音
- Fun-CosyVoice 3.0（0.5B TTS，多语言/音色克隆）；Whisper large-v3（ASR）；F5-TTS / IndexTTS；Index-Echo-S2ST-9B（语音翻译）；MOSS-TTS 家族。
- A100：全部实时，显存 <10GB。

### 3.5 代码/通用/推理
- Gemma 4 31B（Codeforces 2150、LiveCodeBench 80%）；Qwen3.8-Coder；DeepSeek 蒸馏 32B 级。

### 3.6 RAG/Agent
- Embedding：bge-m3、Qwen3-Embedding；Rerank：bge-reranker-v2-m3；框架：SGLang/vLLM/llama.cpp/ComfyUI/diffusers。

## 4. 结论
1. 好玩首选：Gemma 4 26B-A4B MoE（13GB，3.8B 激活）。
2. 写小说：**Gemma 4 31B（有 EQ-CW v3 分）± 小说微调**，超长章用 LongWriter-Zero-32B，低拒答用 Hermes 4.3 36B。
3. 图像：HiDream-O1（8B/MIT/2K）与 Qwen-Image（20B/中文强）。
4. 视频：HunyuanVideo-1.5（8.3B）先玩 480p。
5. 语音：CosyVoice 3 + Whisper 实时。

## 5. 来源
- PromptQuorum 创意写作 2026-10：https://www.promptquorum.com/power-local-llm/best-local-llm-creative-writing
- XSCT Gemma 4 31B 88 分：https://www.xsctbench.com/testcase/l_creative_011/google/gemma-4-31b-it
- XSCT 86 分：https://www.xsctbench.com/testcase/l_creative_015/google/gemma-4-31b-it
- EQ-Bench CW v3：https://llm-stats.com/benchmarks/creative-writing-v3
- LongWriter-Zero 论文：https://browse-export.arxiv.org/abs/2506.18841
- Gemma 4 规格：https://m.mydrivers.com/newsview/1113469.html
- Gemma 4 Apache 2.0：https://www.infoq.cn/article/ry64GrNLAEEf1qdZABb0
- HiDream-O1：https://wavespeed.ai/blog/zh-CN/posts/hidream-o1-image-dev-pixel-unified-transformer/
- Qwen-Image 20B：https://qwenimages.com/zh/blog/qwen-image-release
- HunyuanVideo-1.5：https://github.com/huggingface/diffusers/blob/main/docs/source/en/api/pipelines/hunyuan_video15.md
- CosyVoice 3：https://github.com/FunAudioLLM/CosyVoice
- Wan 2.5 FP8：https://huggingface.co/wangkanai/wan25-fp8-i2v
- 26B MoE CPU 124 tok/s：https://github.com/arun-prasath2005/gemma4-cpu-moe
- Storymaxxed3：https://huggingface.co/MRockatansky/Gemma-4-31B-Storymaxxed3-GGUF
- Novelist-Eclipse：https://huggingface.co/Ateron/Gemma-4-Novelist-Eclipse-31B

## 6. 速度参考与推算（v5 补充，2026-10-29）

### 6.1 交叉验证（DGX Spark，GB10，vLLM + MTP）
Gemma 4 26B-A4B NVFP4，vLLM，MTP 投机开启，max_tokens 1500：
| 并发 | 累计 gen tok/s | 单会话 gen tok/s |
|---|---|---|
| 1 | 29.8 | 29.8 |
| 4 | 108.9 | 27.2 |
| 8 | 182.0 | 22.8 |
| 18 | 271.6 | 15.1 |

来源：MiaAI-Lab 的 vLLM 启动脚本 README（DGX Spark）。

### 6.2 推到 A100（按带宽比约 6.5 倍，仅当带宽受限时成立）
- 26B-A4B（3.8B 激活）：单会话估 150-300 tok/s；18 并发估 800-1500 tok/s（需实测）。
- 31B Dense（INT4 约 19GB）：无投机 AR 估 70-90 tok/s；开 MTP/投机（accept 2.5-3）估 150-220 tok/s。
- 依据：A100 实测拷贝 1.77TB/s、解码约 1.6TB/s；DGX Spark 带宽约 273GB/s。

### 6.3 A100 上的量化与工具注意
- NVFP4/FP8 权重在 A100 上没有原生算力：NVFP4 checkpoint 不能直接用；FP8 需反量化（更慢）。
- A100 优先：INT4 AWQ/GPTQ/compressed-tensors（有张量核）或 bf16（放得下时）。
- Gemma 4 投机：vLLM 已合入 Gemma4 MTP spec decode（PR #41745 / docs spec_decode/gemma4/speculator）；SGLang 支持待查。
- 所以 A100 跑 Gemma 4 首选 vLLM（MTP 可用），SGLang 待验证。

来源补充：
- vLLM Gemma4 MTP PR：https://app.semanticdiff.com/gh/vllm-project/vllm/pull/41745/overview
- vLLM speculator 文档：https://docs.vllm.ai/en/latest/api/vllm/v1/worker/gpu/spec_decode/gemma4/speculator/
- MiaAI 26B 并发基准：https://github.com/MiaAI-Lab/Gemma-4-26B-A4B-DGX-Spark-18-concurrencies

## 7. A100 真实基准与修正（v6，2026-10-29）

### 7.1 尺寸修正
Gemma 4 真实阵容（官方）：**E2B、E4B、12B、26B-A4B（MoE ~4B 激活）、31B Dense**；**没有 27B 版本**。
（此前 v1-v5 的表格漏了 12B，已在此更正；26B-A4B 激活参数官方口径 ~4B。）

### 7.2 真实 A100 数据（第三方 vLLM 基准）
2×A100 80GB（TP=2），Gemma 4 31B Instruct，vLLM：
| 负载 | 饱和输出吞吐 | TPOT |
|---|---|---|
| 1024 in / 256 out | **740 tok/s** | 114.8 ms |
| 4096 in / 512 out | **430 tok/s** | 153.1 ms |
| 8000 in / 1000 out | **380 tok/s** | 129.4 ms |

单卡 A100 近似一半（粗估）：~370 / 215 / 190 tok/s 聚合；单请求解码受带宽限制，INT4 约 70-90 tok/s（AR），MTP 投机后估 150-220。

重要坑：**vLLM 的 Gemma 4 attention 在 A100 上强制 bf16 KV cache（不能用 fp8）**，这是它相对 TPU 的劣势来源之一；长上下文显存要按 bf16 KV 算。

### 7.3 量化与工具（A100 可用）
- **cyankiwi/gemma-4-31B-it-qat-AWQ-INT4**（4bit AWQ，QAT 基座）
- **cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4**（MoE 版；HF 页面标注支持 SGLang）
- 另有 4bit AWQ 非 QAT 版：cyankiwi/gemma-4-31B-it-AWQ-4bit
- vLLM 要求：**≥0.19 + transformers ≥5.5.0** 才能加载 gemma4 架构
- SGLang：已有 Gemma4 MoE NVFP4 支持 PR（#25054）与 MLX E2B PR（#32102），int4 AWQ 可直接跑；MTP 投机在 vLLM 侧更成熟
- A100 注意：NVFP4/FP8 权重无原生算力，选 **AWQ INT4 / compressed-tensors** 或 bf16

来源补充：
- 2×A100 基准：https://markaicode.com/benchmarks/cuda-gemma-4-a100-80gb-latency-benchmark/
- 单卡 vLLM 指南：https://markaicode.com/benchmarks/vllm-gemma-4-a100-80gb-latency-benchmark/
- AWQ INT4 31B：https://huggingface.co/cyankiwi/gemma-4-31B-it-qat-AWQ-INT4
- AWQ INT4 26B-A4B：https://huggingface.co/cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4
- SGLang Gemma4 MoE PR：https://github.com/sgl-project/sglang/pull/25054

## 8. 图像/视频/语音/Agent 细节与许可（v7，2026-10-29）

### 8.1 图像生成（A100 80G）
| 模型 | 参数 | 许可 | A100 显存/速度（估） | 备注 |
|---|---|---|---|---|
| HiDream-O1-Image-Dev | 8B | MIT | bf16 ~16-20GB；1024² 数十秒/张（28 步） | 像素原生、无 VAE/独立文本编码器；有 FP8/FP16 社区量化 |
| Qwen-Image | 20B MMDiT | 开源（阿里） | bf16 ~40-50GB；1024² 1-3 分钟 | 中英文文字渲染商用水准；DFloat11+CPU offload 可上 3090 |
| FLUX.1-dev | 12B | 非商用许可 | bf16 ~24GB；Nunchaku INT4 加速 | 生态最全（ComfyUI/LoRA） |
| FLUX.2 | 56B | 开源 | bf16 112GB 放不下，需 FP8/INT4，A100 吃力 | 不建议 A100 单卡 |
| SD3.5 Large | 8B | 社区许可 | 轻松 | 通用备选 |

### 8.2 视频生成
| 模型 | 参数 | 许可 | A100（估） | 备注 |
|---|---|---|---|---|
| **HunyuanVideo-1.5** | 8.3B | 腾讯混元社区许可 | bf16 ~17GB+；480p 5s 约 2-5 分钟 | 2025-11 开源，官方称 RTX 4090 可跑；diffusers 原生 |
| Wan 2.5 | ~14B | **有许可摩擦（需复核），非纯 Apache** | FP8 权重流通；720p 吃力 | 社区权重多，商用前务必看许可 |
| Wan 3.0 | 2026 | 开源与否有争议 | 未知 | 观望 |
| CogVideoX / LTX-Video | 5B/2B | Apache/开放 | 轻松，质量次之 | 快速原型 |

### 8.3 语音
| 用途 | 模型 | 规模 | 许可 | A100 |
|---|---|---|---|---|
| TTS | Fun-CosyVoice 3.0 | 0.5B | Apache 2.0（FunAudioLLM） | 实时，<10GB |
| TTS | F5-TTS / IndexTTS | ~0.3-1B | 开源 | 实时 |
| ASR | Whisper large-v3 | 1.5B | MIT | 实时数倍 |
| 语音翻译 | Index-Echo-S2ST-9B | 9B | 开源 | 可跑 |
| 声音生成 | MOSS-TTS 家族 | 2026 | 开源 | 可跑 |

### 8.4 RAG / Agent
- Embedding：**bge-m3**（多语言/长文）、**Qwen3-Embedding 0.6B/4B/8B**（Apache 2.0）。
- Rerank：**bge-reranker-v2-m3**、Qwen3-Reranker。
- Agent：vLLM/SGLang 的 function calling + 结构化输出；框架侧 LangChain/LlamaIndex 均可。
- A100：这些模型都很小，可与主模型共卡（注意显存余量）。

### 8.5 部署工具矩阵
| 场景 | 首选 | 备选 |
|---|---|---|
| LLM 服务 | vLLM（Gemma4 MTP 已支持） | SGLang（Gemma4 MoE 支持中）、llama.cpp |
| 写作/长文 | vLLM + Gemma 4 31B AWQ INT4 | SGLang |
| 图像 | ComfyUI | diffusers |
| 视频 | diffusers（HunyuanVideo-1.5 原生） | ComfyUI 工作流 |
| 语音 | 官方仓库 + FastAPI | — |

### 8.6 待复核项
- Wan 2.5 的确切许可（商用限制）。
- HunyuanVideo-1.5 的 720p 显存/时长实测。
- HiDream-O1 的 A100 单卡实际每张耗时。
- Qwen-Image 在 A100 上的实际每张耗时。

## 9. A100 落地购物清单（按优先级，2026-10-29）

> 下载统一走镜像：export HF_ENDPOINT=https://hf-mirror.com，然后 hf download <repo>。
> 磁盘预算：约 90-120GB（模型+量化+缓存）。

| 优先级 | 模型/仓库 | 用途 | 大小(约) | 工具 |
|---|---|---|---|---|
| P0 | cyankiwi/gemma-4-31B-it-qat-AWQ-INT4 | 通用+写作主力 | ~19GB | vLLM ≥0.19 |
| P0 | MRockatansky/Gemma-4-31B-Storymaxxed3-GGUF（或 AWQ） | 小说微调 | ~19GB | vLLM/llama.cpp |
| P1 | cyankiwi/gemma-4-26B-A4B-it-qat-AWQ-INT4 | 快问快答/MoE | ~13GB | SGLang/vLLM |
| P1 | HiDream-O1-Image-Dev（FP16/FP8） | 图像 | ~16GB | diffusers/ComfyUI |
| P2 | HunyuanVideo-1.5 480p（bf16/FP8） | 视频 | ~17GB | diffusers |
| P2 | Fun-CosyVoice3-0.5B-2512 + Whisper large-v3 | 语音 | ~4GB | 官方仓库 |
| P3 | Qwen3-Embedding-0.6B + bge-reranker-v2-m3 | RAG | ~2GB | vLLM/FlagEmbedding |

## 10. 小说写作模板（可直接用）

### 10.1 系统提示结构
1) 身份：你是长篇虚构小说作者，只输出正文，不解释。
2) 世界观/人物卡：3-5 条硬设定（姓名、动机、禁忌）。
3) 文风样例：贴 200 字你满意的段落，要求"保持同等语感"。
4) 本章目标：场景、冲突、结尾钩子各一句。
5) 禁止：总结、旁白解释、跳出角色。

### 10.2 采样参数（起步）
- temperature 0.9–1.1；top_p 0.95；top_k 40（或 0）；repetition_penalty 1.05–1.1；min_p 0.02。
- 单章 max_tokens 2000–4000；不要一次要求万字，用章节循环。
- 中文网文：可把 temperature 降到 0.85、重复惩罚 1.08，减少车轱辘话。

### 10.3 章节循环
1) 大纲（3 句）→ 2) 场景节拍（5 条）→ 3) 写 2000–3000 字 → 4) 200 字摘要 → 5) 一致性检查（人物/时间/伏笔）→ 6) 下一章（摘要+最近两章全文进上下文）。

### 10.4 长上下文用法
- Gemma 4 31B 原生 256K：设定集+多章可一次放入；
- A100 上 vLLM 的 Gemma4 强制 bf16 KV，长上下文吃显存，建议窗口控制在 32K–64K + 摘要记忆；
- 超长单章（万字）交给 LongWriter-Zero-32B。

## 11. 风险与未决
- Wan 2.5 许可需复核（商用限制）；Wan 3.0 开源状态有争议。
- HiDream-O1 / Qwen-Image / HunyuanVideo 在 A100 上的实际每张/每段耗时未实测（当前为估算）。
- Gemma 4 在 A100 上：NVFP4/FP8 权重不可直接用；vLLM 强制 bf16 KV。
- SGLang 对 Gemma 4 的 MTP 支持落后于 vLLM，优先 vLLM。
