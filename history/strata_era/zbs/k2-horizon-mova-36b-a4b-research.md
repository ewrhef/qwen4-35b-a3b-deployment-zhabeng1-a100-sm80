# IFM / K2-Horizon-MoVA-36B-A4B 深度调研报告

> 调研时间：2026-10-31（Asia/Shanghai）｜ 网络路径：hf-mirror.com + gh-proxy.com（huggingface.co 直连 HTTP 000 不可达）
> 所有数字均来自实时抓取。每条结论后附来源。

---

## 1. 身份（发布方 / 日期 / 许可证 / 基座 / 家族）

### 1.1 IFM 是什么
- **IFM = Institute of Foundation Models**，MBZUAI（穆罕默德·本·扎耶德人工智能大学，阿布扎比）下属实验室。
  - GitHub 组织 `ifm-ai`：name="Institute of Foundation Models"，blog=`https://ifm.ai/`，Twitter=@IFM_AI，**建于 2026-09-02**，24 个公开仓库，134 followers。
    来源：https://api.github.com/orgs/ifm-ai （经 https://gh-proxy.com/https://api.github.com/orgs/ifm-ai）
  - 三处独立证据把 IFM 与 MBZUAI 绑定：
    1. vLLM 插件作者 README 原文："by **MBZUAI's** Institute of Foundation Models" → https://github.com/stefanskiasan/k2-horizon-vllm
    2. 量化者 Myric："MBZUAI's Institute of Foundation Models (**the LLM360/K2 lineage**), released 2026-09-01" → https://hf-mirror.com/Myric/K2-Horizon-MoVA-36B-A4B-APEX-GGUF/raw/main/README.md
    3. vLLM 模型源码版权头："Copyright 2026 **MBZUAI-IFM**." → https://gh-proxy.com/https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/k2_horizon.py
  - **前身 = LLM360 谱系**（K2-65B, 2024）。32B 技术附录源码链接直指 `github.com/LLM360/xllm` 与 `LLM360/Eval360-V2`；W&B 项目名 `llm360/K2-Horizon-36B`；数据集 `IFM/TxT360-v2`。
    → https://hf-mirror.com/IFM/K2-Horizon-32B/raw/8395542bf746336ec697127cba5010a9f430470b/APPENDIX.md
  - 组织曾用名 **MBZUAI-IFM**：`github.com/MBZUAI-IFM/llama.cpp` 现 301 重定向到 `ifm-ai/llama.cpp`（gh-proxy 取 API 返回 full_name=ifm-ai/llama.cpp）。

### 1.2 时间线（精确）

| 事件 | 时间 (UTC) | 来源 |
|---|---|---|
| vLLM recipe 收录日期 | 2026-08-31 | https://gh-proxy.com/https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/IFM/K2-Horizon-MoVA-36B-A4B.yaml |
| 权重迁移 k2_aurora → k2_horizon 完成 | **2026-09-01T05:28:08Z** | https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/validation.json |
| HF 仓库 createdAt | **2026-09-01T23:01:25Z** | https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B |
| vLLM 原生支持 PR #55063 合并 | 2026-09-03 | https://gh-proxy.com/https://api.github.com/repos/vllm-project/vllm/issues/55512/comments |
| SGLang PR #37654 合并 | 2026-09-03T08:39:44Z | https://gh-proxy.com/https://api.github.com/repos/sgl-project/sglang/pulls/37654 |
| 仓库最后修改 | 2026-10-14T10:29:44Z | 同上 HF API |
| 模型卡 "Last updated" 字样 | 2026-09-28 | README.md |

### 1.3 许可证 —— **关键缺陷**
- 模型卡 front-matter / HF tag 均为 `license: apache-2.0`，ModelScope 也标 `License = apache-2.0`。
  → https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B （tags 含 license:apache-2.0）
  → https://modelscope.cn/api/v1/models/IFM/K2-Horizon-MoVA-36B-A4B （Data.License）
- **但主仓库 62 个文件里没有 LICENSE / LICENSE.md / NOTICE 文件**（已逐条枚举 tree）。
  → https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B/tree/main
- 代码侧 license 明确：训练代码仓 `ifm-ai/xllm` 有真正 Apache-2.0 LICENSE（11,357 B）。
  → https://gh-proxy.com/https://raw.githubusercontent.com/ifm-ai/xllm/main/LICENSE
- 结论：**权重许可只在 metadata 层声明，无 LICENSE 原文可引用**；商用前建议留存 HF metadata 截图 + xllm LICENSE。

### 1.4 基座模型
- **没有公开基座**——IFM 从零预训练（22.9T tokens，见 §4），不是任何开源模型的微调/蒸馏。
- 唯一"祖先"是内部代号 `k2_aurora`：`migration_manifest.json` 记录 source_model_type=`k2_aurora` → target=`k2_horizon`，且 `weights_reencoded: false`（纯改名，权重字节未变），转换脚本 `convert_k2aurora_to_k2horizon.py`。
  → https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/migration_manifest.json
- 附带内部路径泄露训练细节（`validation.json` / `index.json` metadata）：`k2mova-36B_mid5_decay_50B_jais250k_bsz20M_seq512k_lr4e-5_linear_wd0.06_rope128_dot_te`
  即：mid-stage5、decay 50B、**jais250k 词表**、batch 20M tokens、seq 512K、lr 4e-5、linear decay、wd 0.06、rope128、dot-product attn、TE(transformer engine)。用户目录名 `shicheng.wen` / `bbqbyte`。

### 1.5 家族成员（逐一实测 config）

| 模型 | 类型 | hidden | layers | heads/kv | head_dim | 专家 | 存储参数 | 激活/token | 上下文 | 词表 | 仓库体积 |
|---|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|
| K2-Horizon-0.9B | dense | 1536 | 28 | 32/8 | 64 | 0 | 0.9B | 0.9B | **131,072** | **64,256** | — |
| K2-Horizon-3.7B | dense | 2560 | 36 | 32/8 | 128 | 0 | **5.06B** | 5.06B | 524,288 | 250,624 | — |
| K2-Horizon-7B | dense | 4096 | 36 | 32/8 | 128 | 0 | **9.00B** | 9.00B | 524,288 | 250,624 | — |
| K2-Horizon-32B | dense | 5120 | 64 | 64/8 | 128 | 0 | **34.78B**（核心 32.21B） | 34.78B | 524,288 | 250,624 | 64×1.006GB = **64.4 GB** |
| K2-Horizon-375B-A23B | MoE | 6144 | 61 | 48/8 | 128 (rope 64) | **192/8 + 1 shared**，moe_ffn 1792 | **379.17B** | **26.67B** | 524,288 | 250,624 | — |
| **MoVA-36B-A4B** | MoE+MoVA | 2560 | 48 | 32/8 | 128 | **100/8 + 1 shared**；**MoVA 64/4** | **37.44B** | **5.95B** | 524,288 | 250,624 | **74.92 GB** |

来源：各 `config.json` 实抓 + 官方家族表 → https://hf-mirror.com/IFM/K2-Horizon-32B/raw/8395542bf746336ec697127cba5010a9f430470b/APPENDIX.md

**命名陷阱**：0.9B/3.7B/7B/32B/36B 的 "B 数" 是**非嵌入参数**；含 embedding 的真实参数量为 0.9/5.06/9.00/34.78/37.44B。0.9B 是唯一用 64,256 词表 + config dtype=float32 + 131,072 上下文的异类（"IFM Mobile line"）。

## 2. 架构（config.json 全文逐字段 + MoVA 到底是什么）

### 2.1 config.json 原文（1,509 B，已全量抓取）

```json
{
  "architectures": ["K2HorizonForCausalLM"],
  "attention_bias": false, "attention_dropout": 0.0,
  "attention_gate_func": "softplus",
  "auto_map": { "AutoConfig": "configuration_k2_horizon.K2HorizonConfig",
                "AutoModel": "modeling_k2_horizon.K2HorizonModel",
                "AutoModelForCausalLM": "modeling_k2_horizon.K2HorizonForCausalLM" },
  "bos_token_id": 0, "eos_token_id": 1,
  "decoder_sparse_step": 1, "dtype": "bfloat16",
  "head_dim": 128, "hidden_act": "silu", "hidden_size": 2560,
  "initializer_range": 0.02, "intermediate_size": 6144,
  "layernorm_num_groups": 2, "max_position_embeddings": 524288,
  "mlp_only_layers": [0,1,2], "model_type": "k2_horizon",
  "moe_gate_bias": true, "moe_intermediate_size": 768,
  "mova_num_experts": 64, "mova_num_experts_per_tok": 4,
  "norm_topk_prob": true, "num_attention_heads": 32,
  "num_experts": 100, "num_experts_per_tok": 8, "num_hidden_layers": 48,
  "num_key_value_heads": 8, "num_shared_experts": 1,
  "output_router_logits": false, "pad_token_id": null,
  "query_key_norm": false, "rms_norm_eps": 1e-06,
  "rope_head_dim": 128,
  "rope_parameters": {"rope_theta": 10000000.0, "rope_type": "default"},
  "router_aux_loss_coef": 0.0001, "router_scaling_factor": 2.5,
  "router_score_func": "sigmoid", "sliding_window": null,
  "tie_word_embeddings": false, "transformers_version": "5.13.0",
  "use_cache": true, "use_sliding_window": false, "vocab_size": 250624
}
```
来源：https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/config.json

### 2.2 逐字段解释

| 字段 | 值 | 含义 / 影响 |
|---|---|---|
| `hidden_size` | 2560 | 主干宽度。48 层 × 2560 是很"瘦高"的配置 |
| `num_hidden_layers` | 48 | 总层数；**0-2 层是 dense**（`mlp_only_layers`），3-47 层 sparse（45 层） |
| `mlp_only_layers` | [0,1,2] | 前 3 层用 `K2HorizonMLP(intermediate_size=6144)`，不用 MoE |
| `decoder_sparse_step` | 1 | 非 mlp_only 层全部稀疏（步长 1） |
| `intermediate_size` | 6144 | dense 层 FFN 宽度 |
| `num_experts` | **100** | FFN 专家数。**非 128/256 的常规值**，100 是 4 的倍数便于 TP |
| `num_experts_per_tok` | 8 | 每 token 选 8 个 FFN 专家 |
| `moe_intermediate_size` | 768 | 每个 FFN 专家的中间维（很小，所以专家多） |
| `num_shared_experts` | **1** | 1 个共享专家，宽度 768×1（DeepSeek-V3 风格） |
| `moe_gate_bias` | true | router **带 bias**，且 bias **只影响选择不影响权重**（见 §2.3） |
| `router_score_func` | sigmoid | sigmoid 打分（非 softmax） |
| `norm_topk_prob` | true | top-k 权重再归一化 |
| `router_scaling_factor` | 2.5 | 归一化后再乘 2.5 |
| `router_aux_loss_coef` | 1e-4 | 负载均衡辅助损失（极低） |
| `num_attention_heads` | 32 | Q 头数 → q_dim = 32×128 = 4096 |
| `num_key_value_heads` | 8 | GQA 8 KV 头 → kv_dim = 1024（4:1 分组） |
| `head_dim` | 128 | 显式给定（不是 hidden/heads = 80） |
| `rope_head_dim` | 128 | **= head_dim ⇒ 全 RoPE，无 partial-RoPE 拼接** |
| `rope_parameters` | theta=1e7, default | 10M base，为 512K 上下文服务 |
| `query_key_norm` | **false** | 本模型**没有** q_norm/k_norm（375B 也没有） |
| `layernorm_num_groups` | **2** | **分组 RMSNorm**：hidden 2560 拆 2 组 × 1280 各自归一化（T5 风格变体，非常见） |
| `attention_gate_func` | **softplus** | 注意力输出乘 `softplus(gate_proj(x), beta=ln2)` —— 门控注意力 |
| `mova_num_experts` | **64** | **MoVA 的 value 专家数**（只作用于 45 个 sparse 层） |
| `mova_num_experts_per_tok` | **4** | 每 token 选 4 个 value 专家 |
| `num_shared_experts`+MoVA | — | MoVA 复用同一套 sigmoid 归一化 + 2.5 缩放 |
| `max_position_embeddings` | **524288** | 512K 原生上下文 |
| `sliding_window` / `use_sliding_window` | null / false | **无 SWA，全注意力** ⇒ 长上下文 KV 成本高（见 §6） |
| `vocab_size` | **250,624** | Jais 250k 词表（MBZUAI 自家 Jais 系列），与 Qwen 151k / Llama 128k 均不同 |
| `tie_word_embeddings` | false | embed 与 lm_head 分离 → 多 6.4 亿参数 |
| `bos/eos` | 0 / 1 | `<|ifm|begin_of_text|>` / `<|ifm|endoftext|>`；generation_config 里 eos 还有 250019 |
| `use_cache` | true | 标准 KV cache |
| `dtype` | bfloat16 | 权重精度 |
| `transformers_version` | 5.13.0 | 但 README 验证的是 **5.15.0**（见 §5.1） |
| **MTP / 投机头** | — | **config 里没有**；模型源码 grep `mtp|speculat|draft|eagle|medusa` **0 命中** ⇒ 官方不发 MTP 头 |

### 2.3 MoVA = Mixture-of-**Values** attention（核心创新）

源码：https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/modeling_k2_horizon.py （49,535 B / 1,105 行）

普通注意力是 `V = W_v · x`（单个线性层）。**MoVA 把 V 投影换成一个 64 专家的路由 bank**：

```python
class K2HorizonMoVAAttention(nn.Module):
    # __init__:
    self.v_router  = nn.Linear(2560, 64, bias=True)                  # 64 个 logits
    self.v_experts = nn.ModuleList([
        nn.Linear(2560, 1024, bias=False) for _ in range(64)])       # 单投影，无 gate/up/down
    self.gate_proj = nn.Linear(2560, 4096, bias=False)               # 注意力后置门控

    # forward:
    router_logits = F.linear(x, self.v_router.weight)                # 用 weight-only linear
    w, idx = calc_router_weights(router_logits, self.v_router.bias,
                                "sigmoid", top_k=4, scaling=2.5)
    V = combine_routed_experts(x, w, idx, self.v_experts, activation=F.silu)
    # V = Σ_k w_k · silu(W_k · x)
    attn_out = attn(Q, K, V) * F.softplus(self.gate_proj(x), beta=log(2))
```

- **每个 value 专家只有一个投影**（2560→1024，无 gate/up/down 三段），激活是 SiLU ⇒ "单投影 MoE"，
  和常规 FFN-MoE 拓扑不同，导致 vLLM / llama.cpp 都得单独写 kernel（见 §5、§7）。
- 参数代价：64 × 2560 × 1024 = **167,772,160（1.678 亿）/层** × 45 层 = **7.55 B**，占全模型 **20.2%**。
- 计算代价：只算 top-4 ⇒ 4 × 2560 × 1024 ≈ 10.5M MACs/token/层 vs 普通 `v_proj` 2.6M ⇒ **4×**。
- 路由语义被 IFM 在源码注释里写死为"复刻 xLLM 原生"：
  > "XLLM applies router bias only to the values used for top-k selection. The selected routes are still weighted by the original router probabilities, then optionally normalized and scaled."
  即 **bias 只影响"选谁"，不影响"权重多少"** —— 与 DeepSeek-V3 的 e_score_correction_bias 完全一致。
  这也解释了 SGLang 为什么必须加 `xllm_source_router_gemm_partitions: 2`（见 §5.3、§7）。

### 2.4 逐层参数核算（与官方 index 完全对齐）

| 组件 | 每层参数 | × 层数 | 合计 |
|---|---:|---:|---:|
| dense 层（0-2）：attn(q/k/v/o/gate) 36,700,160 + MLP(6144) 47,185,920 + 2 norm | 83,891,200 | 3 | 251,673,600 |
| sparse 层：MoVA attn（q 10,485,760 + k 2,621,440 + o 10,485,760 + v_experts 167,772,160 + v_router 163,904 + gate 10,485,760） | 202,014,784 | 45 | 9,090,665,280 |
| sparse 层：MoE FFN（100×5,898,240 + shared 5,898,240 + gate 256,100） | 595,978,340 | 45 | 26,819,025,300 |
| sparse 层：2× 分组 RMSNorm | 5,120 | 45 | 230,400 |
| embed + lm_head（250,624×2560 ×2，不 tie） | — | — | 1,283,194,880 |
| final norm | — | — | 2,560 |
| **总计** | | | **37,444,792,020** |

- **校验**：`validation.json` 的 `logical_bytes: 74889584040` ÷ 2 = **37,444,792,020** —— 与上表**完全一致（0 误差）**。
  → https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/validation.json
- 张量数 16,998；48 分片。
- **激活参数**：sparse 层 98,073,764 ×45 + dense 层 83,891,200 ×3 = **4.665 B（不含 embedding）**；含 embedding = **5.948 B**。
  官方 vLLM recipe 与家族表都写 **5.95B active** ⇒ **"A4B" 这个名字偏乐观**（见 §7）。

### 2.5 模态 / 其他
- **纯文本**（`pipeline_tag: text-generation`，tags 无 image/audio/vision）。**无视觉、无音频**。用户当面问过，IFM 回复"正在做 vision"：https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B/discussions/10
- 无 mamba / GDN / 线性注意力状态 —— 纯 Transformer + KV cache。
- 词表 250,624，tokenizer 为 `PreTrainedTokenizerFast`，29.2 MB tokenizer.json。
- special tokens 用 `<|ifm|...|>` 体系，推理通道 `<ifm|think>` / `<ifm|think_fast>` / `<ifm|think_faster>` 三档（`reasoning_effort` = high/medium/low）。chat_template.jinja 52,157 B，支持 `tool_call_format` ∈ {json, xml, xml_typed}、`tool_presentation_format` ∈ {json, xml, markdown}。
  → https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/chat_template.jinja

## 3. 权重（分片 / 体积 / FP8 / GGUF / 社区量化）

### 3.1 主仓库：48 分片，74.92 GB

| 分片 | 单文件大小 | 数量 | 小计 |
|---|---:|---:|---:|
| 00001–00003 | 167,783,768 | 3 | 503,351,304 |
| 00004–00010 | 1,596,042,512 | 7 | 11,172,297,584 |
| 00011–00047 | 1,596,042,888 | 37 | 59,053,586,856 |
| 00048 | 4,162,438,632 | 1 | 4,162,438,632 |
| **weights 合计** | | 48 | **74,891,674,376**（= physical_bytes） |
| + README/tokenizer/index 等 | | | **74,922,541,275 B = 74.92 GB / 69.78 GiB** |

来源：https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B/tree/main ｜ 官方 `physical_bytes: 74891674376`、`logical_bytes: 74889584040`（migration_manifest.json）
- 注意：**FP32 磁盘权重集 139.5 GiB**（官方口径），加载需要 **≥256 GiB 主机内存**。
- 分支：`main` + `pretrain_*` / `mid_1_*`…`mid_4_*` / `sft_1_*` / `sft_2_*`。实测 `tree/pretrain_1100000` 返回 200 且 config.json oid 不同（1,505 B vs 1,509 B）⇒ 中间检查点真的存在。
  → https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B/tree/pretrain_1100000
  ⚠️ 但 hf-mirror 的 `/refs` 只回 `main`（镜像未同步 refs），不要据此判断分支不存在。

### 3.2 官方 FP8 仓 `IFM/K2-Horizon-MoVA-36B-A4B-FP8` —— **存在**
- 48 分片，总计 **48,389,895,531 B = 48.39 GB / 45.07 GiB**（比 BF16 小 35.4%）。
- 分片结构：00001–03 各 167,783,560；00004–10 各 1,006,398,592；00011–47 各 1,006,399,272；00048 3,572,795,232。
- `config.json` 暴涨到 **162,769 B**，因为带 `quantization_config`：

```json
"quantization_config": {
  "quant_method": "fp8",
  "activation_scheme": "dynamic",
  "weight_block_size": [128, 128],
  "ignored_layers": [ ... 共 3408 项 ... ]
}
```

- `ignored_layers` 3,408 条 = lm_head + embed + 全部 norm + 3 个 dense 层 MLP + **全部 router / v_experts**（保持高精度）。
  ⇒ **block-wise W8A8-FP8（128×128）+ dynamic 激活**，Hopper/Blackwell 友好；**Ada/A100 无 FP8 tensor core**（见 §7）。
- downloads 938 / likes 16，最后修改 2026-10-15。→ https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B-FP8/tree/main

### 3.3 官方 GGUF 仓 —— **存在**

| 文件 | 大小 |
|---|---:|
| K2-Horizon-36B-BF16.gguf | 74,924,627,296 (69.78 GiB) |
| K2-Horizon-MoVA-36B-A4B-Q8_0.gguf | 39,831,174,496 (37.10 GiB) |
| K2-Horizon-MoVA-36B-A4B-Q6_K.gguf | 30,765,365,856 (28.65 GiB) |
| K2-Horizon-MoVA-36B-A4B-Q5_K_M.gguf | 26,439,456,096 (24.62 GiB) |
| K2-Horizon-MoVA-36B-A4B-Q5_0.gguf | 25,879,005,536 (24.10 GiB) |
| K2-Horizon-MoVA-36B-A4B-Q4_K_M.gguf | 22,368,011,616 (20.83 GiB) |
| **仓总计** | **220,207,677,095 B = 220.21 GB** |

- downloads 22,854 / likes 153（家族里最热）。
- README 明确警告：**"requires a version of llama.cpp containing K2 Horizon architecture support. Mainline support merged in release b11454."**
  → https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B-GGUF/raw/main/README.md

### 3.4 社区量化（逐一实测 tree）

| 作者 | 仓库 | 档位 | 体积 |
|---|---|---|---|
| **bartowski** | `bartowski/K2-Horizon-MoVA-36B-A4B-GGUF` | 24 个 GGUF：IQ2_XXS 10.64 GiB → Q8_0 37.10 GiB；含 imatrix 267 MB + calibration-v6.txt | **仓 476.51 GB (443.78 GiB)**；Q4_K_M 22.70 GB |
| **Myric (APEX)** | `Myric/K2-Horizon-MoVA-36B-A4B-APEX-GGUF` | i-quality **21.05 GiB** (4.83 bpw) / compact **16.69 GiB** (3.83) / mini **14.86 GiB** (3.41) + 2× imatrix 140 MB | **56.76 GB** |
| **vcruz305 (EXL3/SAGE)** | `vcruz305/K2-Horizon-MoVA-36B-A4B-EXL3` | 2.00bpw 11.01 / 2.50 13.27 / 4.00 20.05 / 5.00 24.56 / 6.50 31.34 / 8.00 38.07 GB | 6 目录合计 ≈ **138 GB** |
| **Siladrim (GPTQ-Int4)** | `Siladrim/K2-Horizon-MoVA-36B-A4B-GPTQ-Int4` | 单档 Int4（GPTQModel 自定义，覆盖 100 FFN + 64 MoVA 专家） | **21.77 GB / 20.27 GiB**（6 分片） |
| **NANI-Nithin** | `NANI-Nithin/K2-Horizon-MoVA-36B-A4B-GGUF` | 33 个文件（BF16 69.78 / Q8_0 37.10 / Q6_K 28.65 / Q5_1 26.24 GiB …） | **622.96 GB** |
| **mlx-community** | `-4bit` / `-8bit` / `-bf16` | 3 仓，4bit = **26.42 GB (24.61 GiB)** | — |
| **txgsync（实验）** | `txgsync/K2-Horizon-MoVA-36B-A4B-MLA-oQ4e` | 把注意力改写成 **MLA / TransMLA** + oQ4e | 实验性，107 dl |

来源：逐个实抓 `https://hf-mirror.com/api/models/<id>/tree/main`

**没有** 官方 NVFP4 的 36B 仓 —— IFM 只发了 375B 和 32B 的 NVFP4（见 discussion #5 官方回复 aaryamonvikram 2026-10-12）：
https://hf-mirror.com/api/models/IFM/K2-Horizon-375B-A23B-NVFP4 、 https://hf-mirror.com/api/models/IFM/K2-Horizon-32B-NVFP4

## 4. 基准（官方 + 第三方）

### 4.1 官方模型卡（BF16 / SFT Phase2 / reasoning=high）

| 类别 | 指标 | 36B-A4B | Nemotron3 Ultra 550B | Nemotron3 Super 120B | G9v3-39A5B | Qwen3.6-35B-A3B | Muse Glimmer-30B | Gemma4 31B-it |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Agents | tau3-Banking | **26.8** | 14.2 | 10.3 | 22.1 | 9.3 | 23.5 | 14.8 |
| Coding | Terminal-Bench 2.1 | **58.6** | 53.9 | 38.6 | 32.6 | 44.9 | 51.7 | 43.4 |
| Coding | SciCode | 38.9 | 39.9 | 36.0 | 34.0 | 35.8 | **43.6** | **43.4** |
| SciReason | HLE (no tools) | 25.2 | **28.4** | 20.8 | 17.5 | 22.2 | 22.0 | 23.6 |
| SciReason | GPQA-Diamond | 80.8 | **86.7** | 80.0 | 80.5 | 84.1 | 83.5 | 85.7 |
| SciReason | CritPt | 2.1 | **3.1** | **3.1** | 0.3 | 0.3 | 2.6 | 1.4 |
| General | AA-LCR | 66.3 | **71.0** | 60.3 | 62.0 | 66.7 | 80.0 | 68.3 |
| General | AA-Omniscience Acc | 18.8 | 22.6 | **24.3** | 14.9 | 18.8 | 27.0 | 20.0 |
| General | AA-Omniscience Non-Halluc | 69.2 | 70.3 | 13.0 | **87.0** | 49.5 | 18.1 | 15.0 |

- 基线分数取自 Artificial Analysis；宣称 "MoE models up to 15× its size"、"frontier-class"。→ https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/README.md
- ⚠️ 官方模型卡**没有报 SWE-bench Verified / AIME / MBPP**，那些只在 32B 附录家族表里。

### 4.2 官方技术附录（`mid_4_final` 检查点，非 SFT 终版）

| 指标 | 36B | 7B | 32B | 375B |
|---|---:|---:|---:|---:|
| IFEval | 89.6 | 89.9 | 88.0 | 92.1 |
| MMLU-Pro | 79.2 | 75.7 | **79.5** | 82.6 |
| MMLU | 87.3 | 83.3 | 87.5 | 89.5 |
| BBH | 88.6 | 87.8 | 89.1 | 87.5 |
| AIME26 | **92.7** | 87.6 | 91.7 | 92.5 |
| GPQA-Diamond | 75.4 | 73.9 | 75.4 | 84.9 |
| GSM8K | 95.2 | 95.1 | 95.5 | 95.1 |
| MBPP | 87.2 | 91.0 | 87.8 | 93.8 |

- ⚠️ **36B 在 SWE-Bench Verified / Terminal-Bench / GDPval / BrowseComp+ / LCR 这几行是空白**（只有 7B 和 375B 有数据）。
  → https://hf-mirror.com/IFM/K2-Horizon-32B/raw/8395542bf746336ec697127cba5010a9f430470b/APPENDIX.md （§Evaluation）
- GPQA 从 mid_4 的 **75.4** 涨到 SFT 终版 **80.8**（+5.4），说明 README 表用的是 SFT 后模型。

### 4.3 第三方（独立）结果

| 来源 | 结论 | 链接 |
|---|---|---|
| **Artificial Analysis** | **尚未评测**：页面显示 "Intelligence Updated **N/A**"、"No publicly available API"，智能指数/速度/成本全部 Unknown。只登记规格（36B / 4B active / 524K / Apache-2.0 / text-only）。 | https://artificialanalysis.ai/models/k2-horizon-mova-36b-a4b |
| **SGLang 独立跑分** | GSM8K 全量 1,319 题，H200 TP2，两次独立启动：**95.45% / 94.84%，均值 95.15%**（temp 0, 32K 输出上限） | https://gh-proxy.com/https://raw.githubusercontent.com/sgl-project/sglang/main/docs/cookbook/autoregressive/IFM/K2-Horizon.mdx |
| **Luke's Dev Lab (YouTube)** | 独立测试**明确反驳 "frontier-class"**：>131K 上下文 in-context 召回明显退化；多个编码/开发任务失败或全崩；结论"远不及 Qwen 3.8 27B" | https://www.youtube.com/watch?v=I_Ay10006QY （经 HF discussion #9 转述） |
| **lukesdevlab 对比页** | 与 Ornith 1.5 35B-A3B 的同套件结果 | https://lukesdevlab.com/?a=ornith-ai%3AOrnith-1.5-35B-A3B-GGUF.json&b=NANI-Nithin%3AK2-Horizon-MoVA-36B-A4B-GGUF.json |
| **Myric 量化者自测** | wikitext-2 PPL：bf16 **6.9341 ± 0.04515**；i-quality 7.0252 (+1.31%)；compact 7.0657 (+1.90%)；mini 7.1900 (+3.69%)。agentic 3 套件 42/42 任务、253/253 用例全过 | https://hf-mirror.com/Myric/K2-Horizon-MoVA-36B-A4B-APEX-GGUF/raw/main/README.md |
| **vcruz305 KLD** | 8bpw top-1 96.43% / mean KLD 0.0047；2bpw 81.66% / KLD 0.1604。同代码 BF16 上限 97.71% / 0.0030 | https://hf-mirror.com/vcruz305/K2-Horizon-MoVA-36B-A4B-EXL3/raw/main/README.md |

- **LMArena 无条目**（未找到）。
- **没有 arXiv 技术报告**：模型卡自己写 "Technical report: Not yet available, In Progress, expected End of September 2026"，到 2026-10-31 仍未出现；arXiv 查询无 K2-Horizon 条目。

## 5. 引擎支持

### 5.1 Transformers
- 需要 **trust_remote_code=True**（`model_type: k2_horizon` 非官方架构，仓库自带 `modeling_k2_horizon.py` 49.5 KB / 1,105 行 + `configuration_k2_horizon.py` 3,529 B）。
- 模型卡验证组合：**Transformers 5.15.0 / PyTorch 2.13.0 / Safetensors 0.8.0**。config 里 `transformers_version: 5.13.0` 是生成 config 时的版本，不是最低要求。
- 依赖 `huggingface_hub.dataclasses.strict` 与 `PreTrainedConfig`（新 API）⇒ **老版本 transformers 会直接 ImportError**。
- 官方示例用 `dtype="bfloat16"`（不是 `torch_dtype`）、`device_map="auto"`，且要 `inputs.pop("token_type_ids")`。
  → https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B/raw/main/README.md

### 5.2 vLLM —— **已原生合并**
- 文件：`vllm/model_executor/models/k2_horizon.py`（**1,588 行 / 59,546 B**）、`vllm/reasoning/k2_horizon_reasoning_parser.py`、`vllm/tool_parsers/k2_horizon_tool_parser.py`、`recipes/models/IFM/K2-Horizon-MoVA-36B-A4B.yaml`、测试 `tests/model_executor/test_k2_horizon_rope_fold.py` 等 3 个测试文件。
  → 全树枚举：https://gh-proxy.com/https://api.github.com/repos/vllm-project/vllm/git/trees/main?recursive=1 （9,866 文件）
- **合并 PR：#55063，2026-09-03**（插件作者在 issue #55512 里确认："Native k2_horizon support landed in #55063 (merged Sep 3)"）→ https://gh-proxy.com/https://api.github.com/repos/vllm-project/vllm/issues/55512/comments
- 官方 recipe（YAML 原文要点）：

```yaml
hardware: { h200: verified }
parameter_count: "37.44B"
active_parameters: "5.95B"
context_length: 524288
variants.default: { precision: bf16, vram_minimum_gb: 90 }
compatible_strategies: [single_node_tep, multi_node_tep, multi_node_tp_pp]
default_strategy: single_node_tep        # tp: 2
base_args: [--trust-remote-code, --chat-template-content-format string,
            --dtype bfloat16, --enable-expert-parallel]
features.reasoning:    [--reasoning-parser k2_horizon]
features.tool_calling: [--enable-auto-tool-choice, --tool-call-parser k2_horizon]
```

- ⇒ **官方基线 = H200 + TP2 + EP + BF16，最低显存 90 GB**。→ https://gh-proxy.com/https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/IFM/K2-Horizon-MoVA-36B-A4B.yaml
- Kernel 细节（读源码）：
  - 自定义 `fused_mova_impl()`：把"单投影专家"塞进 `fused_experts` 的两段式 GEMM（w2 用恒等形状 `[E,K,N]` 模拟），支持 fp8 / int8 / int4-w4a16 / per-channel / block 多种量化。
  - `apply_partial_rope()` + `_rope_weight_perm()` + `is_rope_weights_folding_supported()` —— 权重侧 RoPE 折叠优化。
  - ⚠️ `compute_mova_v_sparse()` 每次 forward 都 `torch.stack([expert.weight for expert in self.v_experts])`，即**每次前向复制 64×2560×1024 的权重张量**（bf16 下 335 MB/层/次）。已知性能坑（见 §7）。
- 外挂方案：`stefanskiasan/k2-horizon-vllm` —— 单卡 48 GB + GPTQ-Int4 + `int4_per_token_head` KV，L40S 实测 prefill ~6,200 tok/s、decode ~69 tok/s、32 并发 ~1,020 tok/s、上下文 ~314K。→ https://github.com/stefanskiasan/k2-horizon-vllm

### 5.3 SGLang —— **已原生合并**
- 文件：`python/sglang/srt/configs/k2_horizon.py`（1,136 B，薄壳 config，避免 import 仓库代码）、`python/sglang/srt/layers/mova.py`（11,893 B，`mova_router_topk` + `fused_mova_impl` 的 Triton 实现）、`docs/cookbook/autoregressive/IFM/K2-Horizon.mdx`、测试 `test/registered/unit/layers/test_mova.py` 与 `test/registered/kernels/ops/moe/test_mova_routed_linear.py`。
  → 全树枚举：https://gh-proxy.com/https://api.github.com/repos/sgl-project/sglang/git/trees/main?recursive=1 （13,284 文件）
- **PR #37654 "[Model] Add native IFM K2 Horizon serving support"，merged 2026-09-03T08:39:44Z，作者 akhauriyash** → https://gh-proxy.com/https://api.github.com/repos/sgl-project/sglang/pulls/37654
- 官方 cookbook 明确边界：
  - **只验证了 H200 + BF16**："The current matrix covers NVIDIA H200 GPUs and BF16 checkpoints only."
  - 并行度：0.9B/3.7B/7B = TP1；32B 与 **MoVA-36B = TP2**；375B-A23B = TP8。
  - 注意力后端 `--attention-backend fa3`（FlashAttention-3，**Hopper 专属**）。
  - **必须加** `--json-model-override-args '{"xllm_source_router_gemm_partitions":2}'`，否则 router 数值与 checkpoint 不一致。
  - 375B 需要 `--model-loader-extra-config '{"enable_multithread_load":false}'`。
  - GSM8K 全量：0.9B 85.25 / 3.7B 92.00 / 7B 94.88 / 32B 95.98 / **MoVA-36B 95.15** / 375B 95.56。
  → https://gh-proxy.com/https://raw.githubusercontent.com/sgl-project/sglang/main/docs/cookbook/autoregressive/IFM/K2-Horizon.mdx
- ⚠️ **命名撞车**：SGLang 里另有 `multimodal_gen/.../mova_*.py`（OpenMOSS 的 MOVA **视频扩散**模型）和 `docs/cookbook/diffusion/MOVA`，与 MoVA 注意力**毫无关系**。搜索时极易误命中。

### 5.4 llama.cpp —— **已合并进主线**
- 架构名 `k2-horizon`（`LLM_ARCH_K2_HORIZON`，注册在 `src/llama-arch.cpp:174`）。
- 文件：`src/models/k2-horizon.cpp`（**360 行**）、`conversion/k2_horizon.py`、`common/parsers/k2-horizon.cpp`、`models/templates/IFM-K2-Horizon.jinja`
  → 全树枚举：https://gh-proxy.com/https://api.github.com/repos/ggml-org/llama.cpp/git/trees/master?recursive=1 （4,390 文件）
- 新增 KV 键：`LLM_KV_ATTENTION_VALUE_EXPERT_COUNT` / `..._USED_COUNT`；张量 `attn_v_gate`、`attn_v_exps`、`attn_v_gate.bias`

```cpp
// MoVA: route each token to n_value_expert_used value experts, V = sum_k w_k * silu(W_k x)
layer.attn_v_exps = create_tensor(..., {n_embd, n_embd_v_gqa, hparams.n_value_expert}, 0);
```

  → https://gh-proxy.com/https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/k2-horizon.cpp
- **主线合并版本：b11454**（官方 GGUF README 指定的最低版本）。
- 官方 fork 仍在：`ifm-ai/llama.cpp`（fork 自 ggml-org，26★，pushed 2026-09-17），分支 `model/K2Horizon`；旧地址 `MBZUAI-IFM/llama.cpp` 301 到它。
- 量化者 Myric 曾写"upstream has zero support（0 hits at 64a155d24）、PR 不存在、必须用 fork"——**2026-09-04 成立，现已过期**；但它给的 fork 名 `MBZUAI-IFM/llama.cpp` 仍可用（重定向）。

### 5.5 其他引擎

| 引擎 | 状态 | 依据 |
|---|---|---|
| **xLLM**（IFM 自家训练/推理栈） | 原生，唯一保留完整 router 数值 | https://github.com/ifm-ai/xllm （122★, Apache-2.0） |
| **TensorRT-LLM** | **无支持**（官方附录把 TRT-LLM 归入 "may require model-specific conversion"） | APPENDIX §Other Serving Frameworks |
| **TGI / Ollama / LM Studio** | 无官方支持 | 同上 |
| **MLX** | 社区 `mlx-community` 三仓（4bit/8bit/bf16），官方 2026-09-28 回复指向该 collection | https://hf-mirror.com/api/models/mlx-community/K2-Horizon-MoVA-36B-A4B-4bit + discussion #3 |
| **ExLlamaV3** | 社区 EXL3 六档（SAGE 方法） | https://hf-mirror.com/vcruz305/K2-Horizon-MoVA-36B-A4B-EXL3 |
| **EAGLE-3 投机** | 社区训练 1 层 draft（`Siladrim/...-EAGLE3`），~1.17×；**官方无 MTP 头** | https://hf-mirror.com/api/models/Siladrim/K2-Horizon-MoVA-36B-A4B-EAGLE3 |

## 6. A100-80GB 可行性（显存账）

### 6.1 官方口径（最权威）

> "Use at least 256 GiB of host RAM to load the current 139.5 GiB FP32 shard set. **Start with 2× 80 GiB GPUs for BF16 weight sharding, or 1× H200 141 GiB for short single-request validation; use 4× 80 GiB for 128K-class requests.**"

| 项 | 值 |
|---|---:|
| 存储参数 | 37.44B |
| 激活参数/token | 5.95B |
| BF16 权重 | **69.7 GiB (74.89 GB)** |
| FP32 权重（磁盘） | **139.5 GiB** |
| BF16 KV / 请求 @128K | **24.0 GiB** |
| 起始 TP | 2–4 |

→ https://hf-mirror.com/IFM/K2-Horizon-32B/raw/8395542bf746336ec697127cba5010a9f430470b/APPENDIX.md （§Hardware Planning）

### 6.2 自算 KV/token（与官方 24 GiB@128K 完全吻合）
- KV = 48 层 × 2(K,V) × 8 KV 头 × 128 head_dim × dtype
- **BF16：196,608 B = 192 KiB/token**；FP8：96 KiB/token；INT4：48 KiB/token

| 上下文 | BF16 KV | FP8 KV | INT4 KV |
|---|---:|---:|---:|
| 8K | 1.50 GiB | 0.75 GiB | 0.38 GiB |
| 32K | 6.00 GiB | 3.00 GiB | 1.50 GiB |
| 128K | **24.00 GiB** | 12.00 GiB | 6.00 GiB |
| 512K | **96.00 GiB** | 48.00 GiB | 24.00 GiB |

为什么这么大：**32 Q 头 / 8 KV 头 / head_dim 128，48 层全注意力、无 SWA、无 MLA**，KV 维度 1024。
IFM 自己在 discussion #7 承认："the attention layout of our model means it would take quite a bit memory for long generation"。
→ https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B/discussions/7

### 6.3 单卡 A100-80GB 逐一判定

| 方案 | 权重显存 | 剩余给 KV/激活 | 可行上下文 | 判定 |
|---|---:|---:|---|---|
| **BF16 全量 TP1** | 74.89 GB | 80 − 74.89 − ~2.5(CUDA ctx/workspace) ≈ **2.6 GB** | < 13K tokens | ❌ **不可行**（官方也说至少 2×80G） |
| **官方 FP8（W8A8 128×128）TP1** | 48.39 GB | ≈ **29 GB** | BF16 KV ≈ **150K**；FP8 KV ≈ 300K | ✅ 唯一现实的单卡方案（但有 A100 限制，见 6.4） |
| **GPTQ-Int4（Siladrim 21.77 GB）TP1** | 21.77 GB | ≈ **55 GB** | BF16 KV ≈ **290K+** | ✅ 空间充足，需 vLLM 插件 |
| **GGUF Q4_K_M 22.37 GB（llama.cpp）** | 22.37 GB | ≈ 55 GB | 8–128K 视 offload | ✅ 可行，但长上下文 prefill 很慢 |
| **BF16 TP2（2×A100-80G）** | 37.4 GB/卡 | ≈ 40 GB/卡 | BF16 KV ≈ 200K | ✅ 官方推荐路径 |

### 6.4 A100 专属限制（比显存更要命）
1. **无 FP8 tensor core（sm80）**：官方 FP8 仓在 A100 上会走 dequant / Marlin-FP8 回退，能跑但拿不到 Hopper 吞吐。
2. **无 FlashAttention-3**（FA3 仅 Hopper）：SGLang 官方 recipe 写死 `--attention-backend fa3` ⇒ **A100 上不能照抄**，必须换 fa2 / triton / flashinfer。
3. **无 `int4_per_token_head` KV**（Triton 实现针对 Ada sm_89 调优）：社区 314K 长上下文方案在 A100 上不成立；FP8 KV 在 sm80 上只能走 e5m2 回退，实际建议用 BF16 KV。
4. **MoE 100 专家 + MoVA 64 专家 = 164 个路由单元**：单卡时 `--enable-expert-parallel` 无效，全部专家权重常驻。
5. **无 mamba/GDN/线性注意力状态** ⇒ 只有 KV cache 一项额外开销，没有 recurrent state（这是好消息）。
6. **decode 是 compute-bound 不是 memory-bound**（插件作者实测）：A100 的 INT4/FP8 峰值只有 Hopper 的 1/3–1/4，L40S 的 ~69 tok/s 别期待在 A100 上更高。

**结论**：A100-80GB **单卡只能跑 FP8 或 INT4**，BF16 必须 ≥2 卡；128K 上下文在 FP8 单卡上勉强（~150K 上限）；512K 原生上下文在单卡 80GB 上**完全不可能**（需 96 GiB BF16 KV）。

## 7. 已知坑 / 社区反馈

### 7.1 架构级坑
1. **MoVA router 量化会翻转离散选择**（最隐蔽）——`attn_v_gate` 是 `[2560, 64]` 的路由矩阵，形状与 `ffn_gate_inp [2560,100]` 同构。llama.cpp 按**名字**保护 `ffn_gate_inp`，但不认识 `attn_v_gate` ⇒ 落到通用 `attn_*` 规则会被压到 **Q3_K**。Myric 的做法：**把 `attn_v_gate` 钉死 F32**（45 层全 F32，代价 24.2 MiB / 21 GiB 文件）。
   > "any architecture that names its router something new is unprotected by name-based handling" → https://hf-mirror.com/Myric/K2-Horizon-MoVA-36B-A4B-APEX-GGUF/raw/main/README.md
2. **vLLM 的 Transformers backend 直接跑不动 MoVA**：`combine_routed_experts` 是对 `self_attn.v_experts` 的 Python for 循环，与 vLLM 的 Linear 替换 + 自动 MoE fusion 冲突。必须用原生 `k2_horizon.py` 或插件。→ https://github.com/stefanskiasan/k2-horizon-vllm
3. **vLLM 原生实现的性能坑**：`compute_mova_v_sparse()` 每次 forward 都 `torch.stack` 全部 64 个专家权重（bf16 下 335 MB/层/次），45 层 = 每 token 前向复制 15 GB 级内存流量。高并发/长上下文应重点 profile。
4. **router 数值必须复刻 xLLM 的两段 GEMM**：SGLang 不加 `xllm_source_router_gemm_partitions:2` 会得到不同的 BF16 舍入 / FP32 累加顺序。
5. **MoVA 张量无法走标准 FusedMoE**（单投影，只有 w1 没有 w2）：要么像 vLLM 用恒等 w2 模拟，要么像 llama.cpp 写专用图。

### 7.2 性能 / 长上下文
6. **长上下文显存爆炸**：192 KiB/token（BF16 KV），128K 单请求 24 GiB。IFM 官方承认："…we have something in the work soon"。
7. **低显存体验差**：用户实测 IQ3_S @ 8 GB VRAM 只有 **12 tok/s**（对比同量级 30 tok/s），结论"这模型需要 16 GB 显存起步，但性能没有翻倍"；另一位用 IQ2_M + `-ncmoe 45` 拿到 20 t/s。→ discussion #7
8. **decode 是 compute-bound**：EAGLE-3 投机只能到 **~1.2×**（不是通常的 2–3×），suffix/arctic decoding **全负收益**（−42% @1、−60~−85% @8）。→ https://github.com/stefanskiasan/k2-horizon-vllm
9. **没有官方 MTP/投机头**（config + 源码 0 命中）；用户已在问："Any dflash/dspark? at least MTP maybe?" → discussion #13

### 7.3 能力宣称争议（最重要）
10. **"frontier-class" 被公开质疑**（HF discussion #9，2026-10-01，至今 open）：
    - 用户 Gogeta70 引用 Luke's Dev Lab 独立测试：>131K 上下文召回崩、编码任务屡败，"远不及 Qwen 3.8 27B"。
    - IFM 的 hunterhector 罕见坦诚："This is a 4B activated model… We will be quite surprised if we can be comparable to a dense 27B in terms of FLOPS"；承认 "I can see now the definition of frontier is different… Challenge accepted."、"We didn't train the model for a lot of Blender tasks. These are the lessons we learned"。
    - 第三方建议改写为 "Best in class results at 36B total parameters with 4B active"，IFM 回应 technical report is coming。
    → https://hf-mirror.com/api/models/IFM/K2-Horizon-MoVA-36B-A4B/discussions/9
11. **A4B 名不副实**：官方 vLLM recipe 与家族表都写 **5.95B active**（含 embedding）/ 4.665B（ex-embed），不是 4B。
12. **Artificial Analysis 至今未收录**（Intelligence Index = N/A），模型卡引用的 AA 数字是 IFM 自报。

### 7.4 文档 / 工程问题
13. **许可证文件缺失**：62 个文件里没有 LICENSE（见 §1.3）。
14. **文档内部矛盾**：32B 附录家族表把 3.7B/7B/375B 标为 `XllmForCausalLM`，但三者实际 `config.json` 都是 `K2HorizonForCausalLM`。
15. **32B 的 APPENDIX.md 已从 main 删除**（现在 404），只能按 pinned commit `8395542b` 取；36B 仓**从来没有** APPENDIX（5 个 revision 全 404）。
16. **训练数据仓 401（gated）**：`IFM/K2-Horizon-Pretrain-Data`、`IFM/K2-Horizon-Midtrain-Data` 匿名访问 401，但模型卡写 "training data/recipe … are public"。（`IFM/TxT360-v2` 是 200 开放）
17. **vLLM 0.28 把 `reasoning_content` 改名 `reasoning`**，老网关/客户端需同时映射两个字段。
18. **router 等价性两套方案**：vLLM 用 `--enable-expert-parallel`，SGLang 用 `xllm_source_router_gemm_partitions:2`，混用会漂。
19. **hf-mirror 的 `/refs` 只回 main**，会误判"中间检查点没发布"（实际 `tree/pretrain_1100000` 200）。
20. **MoVA 与 MOVA 撞名**：搜 "MoVA SGLang" 会命中 OpenMOSS 的 MOVA 视频扩散模型；搜 "K2" 会命中 Kimi K2。Myric 专门警告："**Not related to Moonshot's Kimi K2**… no MLA here"。

## 8. 国内可达性

### 8.1 ModelScope —— **有完整镜像**

| 项 | 值 |
|---|---|
| 主仓 | `IFM/K2-Horizon-MoVA-36B-A4B` → HTTP 200 |
| 文件数 / 体积 | **62 个文件，合计 74,922,534,551 B（74.92 GB）**，与 HF 的 74,922,541,275 B 差 6,724 B（仅 README/index 差异） |
| License | apache-2.0 |
| 下载量 / 星标 | **28 / 0**（几乎无人用） |
| CreatedTime / LastUpdatedTime | 1788490675 / 1788770678 ≈ **2026-09-02 / 2026-09-05**（落后 HF 的 2026-10-14） |
| FP8 仓 | `IFM/K2-Horizon-MoVA-36B-A4B-FP8` → 200 |
| GGUF 仓 | `IFM/K2-Horizon-MoVA-36B-A4B-GGUF` → 200 |
| 7B 仓 | `IFM/K2-Horizon-7B` → 200 |
| BackendSupport | vllm / sglang / lmdeploy / ollama **全为 null**（MS 未做后端适配标记） |

→ https://modelscope.cn/api/v1/models/IFM/K2-Horizon-MoVA-36B-A4B
→ https://modelscope.cn/api/v1/models/IFM/K2-Horizon-MoVA-36B-A4B/repo/files?Revision=master&Root=

- ⚠️ MS 快照停在 9 月初，**可能不含 10-14 更新的 README**；且**没有中间检查点分支**（只有 master）。
- ⚠️ MS 搜索 API `POST /api/v1/dolphin/models` 返回 404。

### 8.2 hf-mirror —— **完整可用**
- `/api/models/<id>`、`/api/models/<id>/tree/main`、`/<id>/raw/main/<file>`、`/api/models/<id>/revision/<branch>`、`/tree/<branch>` **全部 200**。
- 体积与 HF 元数据一致（`physical_bytes` 74,891,674,376 / tree 合计 74,922,541,275）。
- ⚠️ 已知缺陷：`/api/models/<id>/refs` 只返回 `main`（分支列表未同步），但按分支名直取 tree/raw 正常。

### 8.3 其他
- **huggingface.co 直连 = 不可达**（curl 返回 HTTP 000），必须走 hf-mirror。
- **gh-proxy 可用**：raw.githubusercontent + api.github.com 均可代理；但 **api.github.com 匿名限流很紧**（本次多次 403，出口 IP <IP>）。规避：`git/trees?recursive=1` 一次拿全树再本地 grep，比反复单文件请求省额度。
- **ifm.ai 不可达**：Cloudflare "Just a moment…" 403（blog/k2/ 与首页均 403）⇒ 官方博客正文未获取。
- **reddit 不可达**：eddrit 镜像被 Anubis PoW 拦截（"Making sure you're not a bot!"）。
- **arXiv**：无 K2-Horizon 条目（export.arxiv.org 对 http 返回 301，需 https）。

---

## 9. 未获取 / 不可达清单

| # | 缺什么 | 原因 | 影响 |
|---|---|---|---|
| 1 | **ifm.ai/blog/k2/ 博客正文** | Cloudflare 403（JS challenge），web_fetch 亦 fetch failed | 官方博客口径只能靠模型卡与第三方转述；无法核对 blog 里的额外数字 |
| 2 | **技术报告** | 官方标注 "In Progress，expected End of September 2026"，2026-10-31 仍未发布；arXiv 无条目 | §2 MoVA 的设计动机/消融只能从源码反推，无论文级依据 |
| 3 | **36B 专属技术附录** | 36B 仓 5 个 revision 的 APPENDIX.md 全 404；只有 32B 有（且已从 main 删除，需 pinned commit） | 家族级硬件/eval 表靠 32B 附录，36B 独立 ablation 缺失 |
| 4 | **Reddit / HN 讨论原文** | reddit 被 Anubis PoW 拦截；HN 未检索到主贴 | 社区口碑只有 HF discussions + YouTube 转述 |
| 5 | **许可证原文** | 仓库无 LICENSE 文件 | 只能引用 metadata 的 apache-2.0 声明 |
| 6 | **训练数据实际内容** | `IFM/K2-Horizon-Pretrain-Data` / `-Midtrain-Data` 匿名 401（gated） | "数据全开放"无法验证 |
| 7 | **TensorRT-LLM / TGI / Ollama 支持** | 官方附录仅说 "may require model-specific conversion"；TRT-LLM 仓 tree 查询被 GitHub 403 限流 | 只能判定"官方无支持"，不能 100% 排除社区 PR |
| 8 | **vLLM PR #55063 详情** | api.github.com 403 rate limit（PR 本体取不到，仅从 issue #55512 评论确认已合并） | 合并日期/作者靠二手确认 |
| 9 | **LMArena 排名** | 未找到条目 | 无人类偏好侧证据 |
| 10 | **Artificial Analysis 实际分数** | AA 页面明确 "Updated N/A / No publicly available API" | 第三方智能指数缺失，官方引用的是自报数 |
| 11 | **中间检查点权重** | 未下载（每个 ~75 GB × 数十分支）；仅验证 `tree/pretrain_1100000` 存在 | 只能确认"存在"，未验证内容质量 |
| 12 | **A100 实机验证** | 本机无 GPU | §6 显存账是解析计算 + 官方口径，非实测 |

---

## 10. 一句话结论

K2-Horizon-MoVA-36B-A4B 是 **MBZUAI/IFM（LLM360 谱系）2026-09-01 发布、Apache-2.0（但无 LICENSE 文件）** 的 **37.44B 总参 / 5.95B 激活（不是 4B）** MoE 模型，核心创新是 **MoVA——把 V 投影换成 64 选 4 的单投影 value 专家路由**（占 20.2% 参数），512K 上下文、250k Jais 词表、无 MTP、纯文本；**vLLM(#55063) / SGLang(#37654) / llama.cpp(b11454) 三引擎均已原生合并**（都以 H200 + BF16 为验证基线，无 TensorRT-LLM）；**A100-80GB 单卡只能走官方 FP8（48.4 GB）或 INT4（21.8 GB）**，BF16（69.7 GiB + 192 KiB/token KV）必须 ≥2 卡；最大坑是 **MoVA router 量化必须钉 F32**、**decode compute-bound 导致投机只 1.2×**、**长上下文 KV 巨大（24 GiB@128K）**，以及 **"frontier-class" 宣称已被独立测试公开质疑且 AA 至今未收录**。

---

### 关键链接速查
- 主仓：https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B
- FP8：https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B-FP8
- GGUF：https://hf-mirror.com/IFM/K2-Horizon-MoVA-36B-A4B-GGUF
- 32B 技术附录（家族权威表）：https://hf-mirror.com/IFM/K2-Horizon-32B/raw/8395542bf746336ec697127cba5010a9f430470b/APPENDIX.md
- vLLM recipe：https://gh-proxy.com/https://raw.githubusercontent.com/vllm-project/vllm/main/recipes/models/IFM/K2-Horizon-MoVA-36B-A4B.yaml
- vLLM 模型码：https://gh-proxy.com/https://raw.githubusercontent.com/vllm-project/vllm/main/vllm/model_executor/models/k2_horizon.py
- SGLang cookbook：https://gh-proxy.com/https://raw.githubusercontent.com/sgl-project/sglang/main/docs/cookbook/autoregressive/IFM/K2-Horizon.mdx
- llama.cpp 模型码：https://gh-proxy.com/https://raw.githubusercontent.com/ggml-org/llama.cpp/master/src/models/k2-horizon.cpp
- 单卡/vLLM 插件：https://github.com/stefanskiasan/k2-horizon-vllm
- 训练代码：https://github.com/ifm-ai/xllm
- ModelScope：https://modelscope.cn/models/IFM/K2-Horizon-MoVA-36B-A4B

