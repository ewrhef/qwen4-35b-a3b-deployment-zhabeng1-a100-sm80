# Clover-35B-A3B 调研（2026-10-31，goal-b444fd62）

> 结论先行：这是**扩散语言模型**，不是自回归模型。A100-80G 上唯一同时满足「128 并发 + 128K」的路径是 **llama.cpp + Q4_K_M(23GB)**；
> SGLang 官方实现（PR 未合并）**只支持 BF16（69.3GB）且拒绝任何量化**，在 80G 卡上只剩 4.3GB 余量，装不下 128 并发。

---

## 1. 模型是什么（官方事实）

| 项 | 值 |
|---|---|
| 名称 | Diffuspace/Clover-35B-A3B-Preview（2026-10-24 发布，`likes 176`） |
| 许可 | **Apache-2.0** |
| 基座 | Qwen/Qwen3.6-35B-A3B（finetune） |
| 类型 | **块扩散语言模型（block diffusion）+ MoE**，文本-only |
| 参数 | **35B 总 / 约 3B 激活**，40 层（30 层 GDN 线性注意力 + 10 层全注意力，3:1） |
| MoE | 256 路由专家 top-8 + 1 共享专家，moe_inter 512 |
| 上下文 | **131,072（128K）**，prompt+生成合计 |
| 词表 | 248,320 |
| GDN | 16 K 头 / 32 V 头，head_dim 128，SSM dtype **fp32** |
| 全注意力 | 16 Q 头 / **2 KV 头**，head_dim 256，partial_rotary 0.25 |
| 解码 | `block_size=32`，LowConfidence 阈值 0.95；块内**双向注意力**（额外学习参数 `bd_gdn_conv_right_weight`、`bd_gdn_softmax_scalars`） |
| 架构名 | `CloverMoeModelLM`（custom code，`modeling_clover_moe.py` 42KB） |
| Transformers | 5.19.0 + torch ≥2.10 |

**基准（官方口径）**：SWE-bench Verified **73.6**、Terminal-Bench 2.1 **51.7**、τ³ Overall **65.3**、GPQA-D **83.8**、ZebraLogic **95.8**、AA-LCR **72.0**；六项 Agent 评测全部高于 Qwen3.6-35B-A3B。
**速度（官方口径）**：单张 **GB300**、BF16、bs=1、Agent 场景 **680 tok/s**；单张 **H200** Agent **515 tok/s**（同规模 Qwen+DFlash2 为 365）。

## 2. 权重与下载

- **BF16 主权重**：26 个分片，合计 **69.32 GB**；另含 `bd_gdn_conv_right_weight.safetensors`(1.5MB)、`bd_gdn_softmax_scalars`(15KB)。
- **GGUF（社区）**：Q4_0 **19.6GB**、Q4_K_M **23.0GB**、Q8_0 **37.9GB**；另有多个社区量化仓（AtomicChat / maternion / na0x2c6）、MLX-4bit、cmf。
- **没有官方/社区 FP8、AWQ、INT4、compressed-tensors**（HF 搜 `Clover-35B` 共 17 个仓，除 GGUF/MLX 外无其它量化格式）。
- **ModelScope 有镜像**（Diffuspace 组织），国内下载可走 ModelScope → hf-mirror。

## 3. 引擎支持矩阵（2026-10-31 实测核对）

| 后端 | 状态 | 关键事实 |
|---|---|---|
| **Transformers 5.19** | ✅ 可用 | `trust_remote_code=True`；BF16 69GB；无连续批处理服务 |
| **SGLang** | ⚠️ **PR #46927 未合并**（open，2026-10-28，42 文件 +5287） | 支持 block diffusion + **自投机解码**（`--speculative-algorithm clover`）；自带 Triton 内核 |
| **llama.cpp** | ⚠️ **PR #31306 未合并**（open，19 文件 +993，head = `Maphist0/llama.cpp-pub:dev-clover`） | 只支持**自投机解码**；GGUF 已可用；**只构建 CLI 示例 `llama-speculative-simple`，不含 server/批处理** |
| **vLLM** | ❌ 无 clover | 只有 DiffusionGemma 的 diffusion 调度器，与本架构无关 |

### SGLang PR 的三个硬限制（读源码确认）

1. **只支持未量化模型**：`clover_moe.py` 模型覆盖里 `if cfg.quantization is not None: raise ValueError("Clover supports only unquantized models")` → **A100 上必须塞 69.3GB BF16**。
2. **最快的 BD-GDN 内核锁 SM90/SM100**：`supports_clover_local_memory_triton()` 末尾 `torch.cuda.get_device_capability(...)[0] in (9, 10)` → **A100(SM80) 走通用 Triton 回退**（能跑，但不是快路径）。
3. 全注意力后端被强制为 **flashinfer**（A100 恰好支持）；线性注意力后端只允许 triton/flashinfer；PP=1、无 disaggregation。

### 3.1 官方 llama.cpp 用法：必须用魔改版，而且只有 CLI

官方 GGUF 仓写明：用 **PR #31306**（head 是社区 fork `Maphist0/llama.cpp-pub` 的 `dev-clover` 分支），且**只构建 `llama-speculative-simple` 一个目标**——不是 `llama-server`。

```bash
git clone https://github.com/ggml-org/llama.cpp.git && cd llama.cpp
git fetch origin pull/31306/head && git checkout --detach FETCH_HEAD
cmake -S . -B build-clover -DGGML_CUDA=ON -DLLAMA_CURL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build-clover --config Release --target llama-speculative-simple -j
```

运行（官方原样参数）：

```bash
./build-clover/bin/llama-speculative-simple \\
  -m models/Clover-35B-A3B-Preview-Q4_K_M.gguf -f prompt.txt \\
  --spec-type draft-self --spec-draft-n-max 15 \\
  --spec-accept-ratio 0.9 --spec-accept-delta 0.6 \\
  --temp 0 --top-k 1 --seed 42 -ctk bf16 -ctv bf16 \\
  -c 8192 -n 4096 -b 256 -ub 256 -ngl 99 -t 8 -tb 8 \\
  --flash-attn on --color off
```

四个必须知道的点：
1. **没有 server**：编译参数 `-DLLAMA_BUILD_SERVER=OFF`，PR 的 19 个文件里没有 `tools/server/*` → **无 OpenAI 兼容、无连续批处理**，一次请求 = 起一次进程读文件。
2. **`--spec-*` 只对那个示例程序有效**，不是通用 llama.cpp 参数。
3. `-b 256` 同时限制 prompt 批大小，长 prompt 必须自己调大。
4. 该 fork 另有 `llama-diffusion-cli` 与 `--diffusion-steps/--diffusion-algorithm(0–4)/--diffusion-visual`，属于分支上的扩散实验前端，不在官方 PR 里。

## 4. 1×A100-80GB 显存账（预算 73.6GB = 80×0.92）

单请求成本（实测参数推算）：
- **KV = 10 KB/token**（fp8；10 层全注意力 × 2 KV 头 × 256 head_dim）→ **128K = 1.28GB/请求**
- **GDN 状态 = 62.9 MB/请求**（30 层 × 32 V 头 × 128 × 128 × 4B，与上下文无关）

| 路径 | 权重 | 剩余 | 128 并发 @4K | 128K 单请求 |
|---|---|---|---|---|
| SGLang BF16 | 69.3 | **4.3** | ❌ 光 GDN 状态就要 8.1GB | ⚠️ 1.3GB，勉强 |
| Transformers BF16 | 69.3 | 4.3 | ❌ 无批处理 | ⚠️ |
| **llama.cpp Q4_K_M** | **23.0** | **50.6** | ✅ 8.1+5.2=13.3GB | ✅ |
| llama.cpp Q8_0 | 37.9 | 35.7 | ✅ | ✅ |

**但要注意：llama.cpp 这条路的「128 并发」只是显存上成立，工程上不成立** —— 官方 PR 只加了 `examples/speculative-simple`，`tools/server` 里没有任何 clover/diffusion 代码，**没有 OpenAI 兼容服务、没有连续批处理**。所以 A100 上「128 并发」目前**没有任何后端能真正提供**。

**结论：A100 上要「128 并发 + 128K」，现在无解；llama.cpp 只能单路 CLI 跑。** SGLang 的 BF16 路线在 80G 卡上是死路（除非社区出 FP8/INT4，或 SGLang 放开量化）。

## 5. 速度推算（标注：推算，非实测）

扩散解码与自回归不同：**一次前向并行产出 32 token 的块**，速度取决于「块内去噪轮数」而非逐 token 步长。

- 激活参数 3B：BF16 每步读 ~6GB → A100(1.6TB/s) ≈ 3.75ms/步；Q4 每步 ~1.5GB → **≈0.94ms/步**。
- 官方 H200 515 tok/s（BF16，带宽 4.8TB/s）→ 按带宽比折算 A100 约 **170–250 tok/s**；Q4 权重读得少，**400–900 tok/s** 量级（未验证）。
- 128 并发：MoE 权重按批共享，聚合吞吐应显著高于单流；参考同代 MoE 在 A100 的 C128 表现，**数千 tok/s 量级可期**（未验证）。

## 6. 已知坑 / 风险

1. **两个后端 PR 都未合并**——今天要用 SGLang/llama.cpp 都得从 PR 分支构建，随时可能变。
2. **扩散解码 ≠ OpenAI 兼容**：SGLang PR 引入 CLOG 调度器；流式语义、`max_tokens` 与 `block_size=32` 的对齐需实测（最后一块必须能在上下文内解决）。
3. **块内双向注意力**依赖 `bd_gdn_*` 两个额外权重，缺了会静默错误（必须整仓下载）。
4. **思考模式**默认开（`enable_thinking`），`dllm_think_end_bias` 控制收尾；对客户端表现为首 token 慢。
5. **重复控制默认已开**（presence_penalty 0.9、repetition 1.05、长度惩罚 10.0）——greedy 也生效，做评测要按官方默认，不要关。
6. **A100 无 FP8/FP4 核**：即便将来出 FP8 权重，A100 上也会掉速；A100 的最优档位仍是 INT4/AWQ + 原生 INT8 张量核。
7. **GDN 在 A100 只能走 Triton**（与 coder390 同一个坑，见 IRON_RULES P8）；SGLang 的 Clover 快核同样只要 SM90+。

## 7. 推荐（A100-80G）

**今天能做的**：llama.cpp 魔改版 + **Q4_K_M (23GB)**，自投机解码，**单路 CLI**。
- 显存 23 + KV/状态 ≈ 36GB（128K 单请求也只到 24.3GB），**够用**。
- 但**只能一条命令跑一个请求**，没有服务、没有并发。预期单流 400–900 tok/s（未实测）。

**想服务化 + 并发**：只能等 **SGLang PR #46927 合并**，而且它只吃 BF16（69.3GB）→ A100 80G 上只剩 4.3GB，**128 并发仍然放不下**（光 GDN 状态就要 8.1GB）。除非 SGLang 放开量化 + 社区出 INT4/FP8。

**结论：A100 + Clover，「128 并发」目前无后端可用。** 这张模型需要 H200(141GB)/GB300(192GB) 才能按官方姿势跑。

**换机建议**：这张模型明显是为 H200/GB300 设计的（141/192GB）。A100 上跑得动，但吃不到它的带宽优势。

## 8. 验收清单（有机器后照跑）

```bash
# 1 权重完整性（26 分片 + 2 个 bd_gdn 文件）
python3 - <<'PY'
import json,os
idx=json.load(open("model.safetensors.index.json"))
print("shards:", len(set(idx["weight_map"].values())))
PY

# 2 llama.cpp（PR #31306）构建
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && gh pr checkout 31306
cmake -B build -DGGML_CUDA=ON && cmake --build build -j
./build/bin/llama-cli -m Clover-35B-A3B-Preview-Q4_K_M.gguf -ngl 99 -p "用一句话解释扩散模型" -n 128

# 3 冒烟：非空 + 思考开关 + block=32
# 4 速度：单流 agent 场景 ×3 轮取中位；C32/C128 聚合；TTFT 冷/热
# 5 上下文：128K 边界（首尾各 1 次），确认不报 "exceeds context"
# 6 显存：nvidia-smi 峰值 + cgroup anon
```

**判据**：单流 ≥200 tok/s（Q4）、C128 聚合 ≥2000 tok/s、128K 不崩、显存 <72GB、连续 100 次无失败。
