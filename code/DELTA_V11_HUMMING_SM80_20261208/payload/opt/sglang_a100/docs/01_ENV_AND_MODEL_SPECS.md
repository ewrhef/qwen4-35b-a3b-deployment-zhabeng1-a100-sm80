# 环境与模型结构规格（已去敏）

## 1. 计算硬件与容器约束

| 项 | 规格 |
|---|---|
| GPU | 单卡 `NVIDIA A100-SXM4-80GB` (`sm_80`, Compute Capability `8.0`) |
| 显存与带宽 | `80 GiB` (`81,920 MiB`) HBM2e，理论带宽 `2,039 GB/s` |
| 算力 | FP16/BF16 Tensor Core `312 TFLOPS`；INT8 Tensor Core `624 TOPS`（稀疏/带约束忽略）；SM 锁频 `1410 MHz` |
| CPU / 内存 cgroup v2 | `memory.max = 16 GiB`, `swap.max = 0`（容器进程匿名页超出即 OOM Kill） |
| 存储挂载 | `/opt` 为临时容器层（重置会清空）；`/data` 为 30 GB 持久化卷 |

---

## 2. 软件栈版本（Pod 实测快照）

- Driver: `595.91.07` | Runtime CUDA: `13.2` | `nvcc`: `12.8` (`V12.8.61`)
- Python: `3.11` (`/opt/sglang-venv`)
- `torch==2.14.1`
- `triton==3.8.0`
- `sglang==1.0.0`
- `sglang-kernel==0.4.11`
- `flashinfer-python==0.7.4`
- `flash_attn==2.8.3`（源码裁剪编译为 forward-only，`num_splits=1`，后向 stub）
- `humming-kernels==0.1.18`
- `transformers==5.19.0`
- `sgl-flash-mla==1.0.5`

---

## 3. 模型关键架构参数（摘自 `history_reports/06_model_config.json`）

- 架构：`Qwen4ExpForConditionalGeneration`（多模态：`language_model_only: false`，含 27 层 ViT 视觉编码器 + 视频支持）
- 底座量化：`w8a8_int8`（路由 MoE 专家为 INT8 per-channel；PLE table 为 FP8 E4M3FN）
- **Loop K=2 结构**：
  - `physical_layers = 40`，`loop_config = {start: 12, end: 27, k: 2}` → 展开 **`num_hidden_layers = 56`** 虚拟层
  - 56 层构成：**`14` 层 QSA (`full_attention`) + `42` 层 GDN (`linear_attention`)**（`full_attention_interval = 4`）
- 维度与超连接：
  - `hidden_size = 2048`，`hc_count = 4`，`hc_lowrank = 256`（HC 输入宽度 `HC * HS = 8192`）
- MoE 结构：
  - `num_experts = 256`，`num_experts_per_tok = 8`，`moe_intermediate_size = 512`（`gate_up N=1024, K=2048`；`down N=2048, K=512`）
- 注意力与稀疏索引：
  - QSA：`num_attention_heads = 16`, `num_key_value_heads = 2`, `head_dim = 256`, `partial_rotary_factor = 0.25`, `output_gate_type = sigmoid`
  - Indexer：`indexer_budget = 2048`, `indexer_compress_ratio = 4`, `indexer_n_heads = 4`, `indexer_kv_heads = 1`, `indexer_head_dim = 128`
- GDN 线性注意力：
  - `linear_conv_kernel_dim = 4`, `linear_num_key_heads = 16`, `linear_key_head_dim = 128`, `linear_num_value_heads = 32`, `linear_value_head_dim = 128`
- PLE：
  - `ple_layer_ids = [2]`, `ple_embed_dim = 2048`, `ngram_size = 3`, `ngram_vocab_size_base = 10000000`, `heads_per_ngram = 8`（常驻 FP8 约 `20.48 GB`）
- 原生上下文与 MTP：
  - `max_position_embeddings = 1048576` (1M)
  - 内嵌 1 层混合 MTP (`mtp_num_hidden_layers = 1`, `layer_types = ["full_attention"]`)
