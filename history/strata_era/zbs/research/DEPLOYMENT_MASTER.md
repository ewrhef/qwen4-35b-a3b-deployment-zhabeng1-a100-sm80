# 自部署模型大师课（v0.1，进行中）

> 目标：让读者真正理解自部署里每个事件、每个指标、它们之间的关系，并能自己做取舍。
> 结构：先讲失败（最贵的知识），再讲原理与指标关系，再讲全链路，最后给选型与实验。
> 所有外部结论后续补来源；本文件先落地第一手实测与公式。

## 第一部分：本会话的失败复盘（第一手）

| # | 现象 | 我的错误归因 | 正确做法/根因 |
|---|---|---|---|
| 1 | 引擎默认线程启动，只有 6.5 tok/s | 以为模型/引擎慢 | torch 按 nproc=128 起线程，cgroup 只有 4 核，线程自旋打爆；OMP/MKL/OPENBLAS/NUMEXPR 全部钉 4 |
| 2 | 显存够却反复 OOM | 以为权重太大 | mamba slot 的投机中间态才是大头（160 槽约 50GB）；并发由槽位数决定，不是 KV |
| 3 | 下载的 shard 只有 6.93GB（应 6.81GB） | 以为模型损坏 | 并发写 + curl -C - 续传污染；一律新文件名 + 精确 size 校验 |
| 4 | 清理进程时自己的 shell 被杀 | 以为 pkill 正常 | pkill -f 模式匹配到自己的命令行；用锚定模式或按端口取 PID |
| 5 | 客户端超时，先怪 gzip | gzip 是元凶 | 真实原因是中转层/边缘路径；诊断必须先取证（本地 vs 公网、逐段测） |
| 6 | QUIC 不注册，归因 CF 限流/UDP 全封 | 环境封了 | 是我把 hosts 钉到 TCP 最优 IP，UDP 路径并不适合；撤销后 QUIC 6 条注册 |
| 7 | 大回滚先杀后起，服务中断 | 回滚是安全的 | 任何回滚也是变更；先起新通路验证、再切流量、最后杀旧 |
| 8 | 多次起停几十个连接器 | 在"调试" | 连接器是账号级资源；数量、频率都要克制，入口通道不能动 |
| 9 | 把用户"重复一百遍"当情绪 | 用户只是发泄 | 用户明确指令 = 第一优先级，不评价、不降级、不夹带 |
| 10 | 用 pod 自身公网探针判断隧道 | 探针=真相 | pod 到公网/CF 的路径本身不完整；对外验收必须从外部控制机做 |

**最贵的一条**：智力第一——先想清楚（目标/影响面/证据/回滚），再动手；没证据不宣布原因。

## 第二部分：核心指标与它们的关系（先给公式）

### 2.1 单流速度
- tok/s = accept / step_time
- step_time ≈ (W_target + W_draft + W_kv_read) / effective_bandwidth
- 无投机（AR）：tok/s ≈ effective_bandwidth / W_total
- 结论：单流速度由「每步读多少字节」和「一步出几个 token（accept）」共同决定，二者相乘/相除。

### 2.2 显存账本
- 总显存 ≈ W_weights + KV + activation + mamba/linear state + CUDA graph + 碎片
- KV 字节/token = 2 × n_layers_full × n_kv_heads × head_dim × kv_bytes（fp8=1B, bf16=2B）
- 例：16 层全注意力、4 KV heads、256 dim、fp8 → 2×16×4×256×1 = 32KB/token；1M token ≈ 32GB
- 并发上限 ≈ min(KV 能容纳的 token/上下文, mamba 槽位/每请求槽数, max_running_requests)

### 2.3 首字与间隔
- TTFT = 排队 + prefill(输入 token 数 / prefill 吞吐) + 网络
- TPOT/ITL = 单步解码时间（受 accept 影响：accept 越高，同样 step 时间下每 token 平均耗时越低）
- 流式体感 = TTFT + TPOT×n；被中间层缓冲时，TPOT 会被"攒包"放大

### 2.4 吞吐与并发
- 聚合吞吐 = 并发数 × 单请求速度（未饱和时）；饱和后由算力/带宽上限决定
- 有效带宽 = 每步读取字节 / step_time；用它判断"是带宽受限还是算力受限"
- MFU/MBU：算力利用率/带宽利用率；decode 通常 MBU 高、MFU 低

### 2.5 投机解码
- accept = 每步验证通过的 token 数（含 1 个必中）
- 加速比 ≈ accept / (1 + draft_cost_ratio)，且必须无损（拒绝采样/贪心验证）
- 关键约束：draft 的 block_size 必须与引擎参数一致；draft 与目标分布越匹配，accept 越高

## 第三部分：全链路事件（待补，按层展开）
- 硬件层：GPU/显存/带宽/张量核/PCIe/NVLink
- 模型层：结构、上下文、tokenizer、量化
- 引擎层：调度、PagedAttention、CUDA Graph、chunked prefill、连续批处理
- 投机层：MTP/EAGLE/DFlash、验证、无损性
- 服务层：端口、反向代理、隧道、TLS/DNS、SSE/keepalive、鉴权
- 观测层：metrics、日志、GPU util 的误区、采样频率
- 决策层：选型树（显存/任务/速度）

## 第四部分：术语表（待补 A-Z）

## 第五部分：实验清单（待补，每项给最小复现命令）

## 第三部分：全链路事件与公式

### 3.1 硬件层（A100 为例）
- 关键参数：80GB HBM2e、**2039 GB/s** 理论带宽、108 个 SM、第三代张量核；SXM 版 NVLink ~600GB/s，PCIe 版走 PCIe。
- 算力口径：FP16 张量 312 TFLOPS、INT8 624 TOPS、INT4 1248 TOPS（均为密集；稀疏翻倍）。**没有原生 FP8/FP4**。
- 为什么关心带宽：自回归解码每步要把权重读一遍，**速度 = 带宽 ÷ 每步字节数**；算力主要影响 prefill/训练。
- 实测校准：A100 80G 拷贝约 1.77TB/s（理论 87%），只读解码约 1.6TB/s；任何"理论 2TB/s 就该到 X"的推算都要打这个折。
- 来源：NVIDIA A100 产品页 https://www.nvidia.com/en-us/data-center/a100/

### 3.2 模型层
- 参数量 → 显存：W_bytes = 参数量 × 位宽/8 + 量化 scale/zero-point 开销。例：27B × 4bit ≈ 13.5GB；加 embedding/视觉塔/lm_head 常到 18-20GB。
- MoE：总参数决定显存，**激活参数决定速度**。例：25.2B 总 / 3.8B 激活 → 每步只读激活专家，速度接近 4B 模型。
- 注意力形态：MHA/GQA/MQA 决定 KV 头数；线性注意力/GDN（Qwen3.8 的混合结构）用固定大小状态替代 KV，长上下文省显存但状态读写有固定开销。
- 上下文：KV 显存随 token 数线性增长；256K 上下文的 KV 账要单独算（见 3.7）。
- tokenizer：词表大小影响 lm_head 权重（如 248K 词表 × hidden 5120 × 2B ≈ 2.5GB），也影响"字符数↔token 数"换算（中英差异大）。
- 来源：vLLM 模型文档、各模型卡（Gemma 4/Qwen3.8）。

### 3.3 量化层
- 位宽 → 显存与内核：
  - bf16：2 字节/参数；A100 原生算力，简单但吃显存与带宽；
  - INT8（W8A8）：1 字节/参数 + scale；A100 有 INT8 张量核，prefill 快、解码读一半字节；
  - INT4（W4A16/W4A8）：0.5 字节/参数 + scale；解码读最少字节，A100 有 INT4 张量核（prefill 用），解码仍受反量化开销影响；
  - FP8：1 字节，**A100 无原生算力**，只能反量化跑，不划算；
  - NVFP4/FP4：**A100 不支持**，别用；
  - GGUF（Q4_K_M 等）：CPU/llama.cpp 生态，GPU 上通常比专用内核慢；
  - EXL3（trellis）：专门为 exllamav3 设计，A100 上实测带宽利用率不如 Marlin/INT4 内核。
- 量化收益公式：显存 ≈ 参数量 × 位宽/8；速度提升 ≈ 原字节数/新字节数（带宽受限时），但受内核效率打折。
- 质量：4bit 通用任务损失小，代码/数学/长链推理损失更敏感；写作类对 4bit 相对宽容。
- 来源：vLLM 量化文档、AWQ/GPTQ 论文、各量化仓库卡。

### 3.4 推理引擎层
- **连续批处理（continuous batching）**：请求按 token 步进动态进出批次，GPUs 不空转；是吞吐的核心。
- **PagedAttention**：KV 按固定大小 block 管理，逻辑块→物理块映射，消除碎片、支持前缀共享/COW；vLLM 的核心设计。
- **chunked prefill**：把长 prompt 切块与 decode 混批，降 TTFT 抖动、防 OOM；块大小是显存/延迟的取舍。
- **前缀缓存（radix/prefix cache）**：相同前缀只算一次，热请求 TTFT 可降到几十 ms。
- **CUDA Graph**：把整步/子图捕获成图，减少 CPU 派发；decode 必开，prefill 视显存取舍。
- **并行**：TP（张量并行，层内切）、PP（流水，层间切）、DP（数据并行，多副本）；单卡不涉及。
- **引擎选型**：LLM 服务 vLLM/SGLang 首选；llama.cpp 适合 GGUF/CPU；图像视频 ComfyUI/diffusers；语音官方仓库。
- 来源：vLLM PagedAttention 文档 https://docs.vllm.ai/en/latest/design/paged_attention.html；SGLang 文档 https://docs.sglang.ai/

### 3.5 投机解码（Speculative Decoding）
- 机制：draft 先猜 γ 个 token，目标模型**一次前向**验证这 γ+1 个位置，接受 k 个（含必中的 1 个）。
- 期望产出：E[tokens/step] = 1 + Σ(i=1..γ) p_i，p_i 是第 i 个 draft 被接受的概率；accept 就是实测的 E 值。
- 加速比 ≈ E[tokens] / (1 + draft_cost/target_cost)；所以要看 accept 和 draft 读多少字节，不能只看 accept。
- 无损性：贪心验证或拒绝采样可保证与目标同分布；accept 低不代表质量差，只代表 draft 不准。
- 四种路线：
  - MTP（模型自带多 token 头）：不用外挂 draft，SGLang NEXTN / vLLM Gemma4 MTP；
  - EAGLE 系（外挂头，吃目标 hidden states，需辅助层对齐）；
  - DFlash（块扩散 draft，一次出整块，需 block_size 匹配）；
  - n-gram/提示查找（查表，复制型内容 accept 极高，通用内容无效）。
- 硬约束：num_draft_tokens 必须与 draft 的 block_size 一致（SGLang 会直接报错或静默降级）。
- 本会话实测（A100，Qwen3.8-27B INT4）：
  - DFLASH：accept 2.2-3.0，步时 14.5ms，单流 172；
  - NEXTN/MTP：accept 2.1-2.7，步时约 22ms，单流 109-121（accept 没更高，步时更长）；
  - 结论：accept 与步时要一起看，E[tokens]/step_time 才是速度。
- 公式速记：tok/s = accept ÷ step_time；500 tok/s 在 14.5ms 步时下需要 accept≈7.25。

### 3.6 服务层（从引擎到用户）
- API：OpenAI 兼容（/v1/chat/completions、/v1/responses、/v1/models），流式用 SSE。
- SSE 保活：长 prefill 期间发空 chunk 或注释行（keepalive），避免中间层/客户端超时。
- 中间层缓冲：CDN/反代/隧道对**小包**会攒批，表现为"token 一阵一阵到"。
  - 诊断法：本地直连引擎测 token 间隔 vs 经过域名测；本会话实测本地 p50 23.7ms 稳定，公网 p90 674ms 攒包。
  - 对策：填充注释迫使 flush、关闭中间层压缩、或改用不攒包的路径。
- TLS/DNS：客户端到 CDN 的 TLS 由 CDN 终止，连接复用取决于客户端；隧道连接器到 CDN 的长连接由 cloudflared 维持。
- 隧道：cloudflared 连接器（QUIC 走 UDP/7844，HTTP/2 走 TCP/443）；边缘选择要按协议分别测（TCP 延迟 ≠ UDP 可达）。
- 鉴权/限流：API key、并发上限、body 大小、超时；公网入口不要裸奔。
- 观测端点：/healthz、/readyz、/metrics、/stats（引擎/中转各自提供）。
- 来源：vLLM 在线服务文档 https://docs.vllm.ai/en/latest/serving/metrics.html；SGLang 文档 https://docs.sglang.ai/

### 3.7 显存账本（把这笔账算清）
- 总显存 = 权重 + KV + 激活 + 线性注意力状态 + CUDA Graph + 碎片 + 预留。
- 权重：参数量 × 位宽/8 + scale（例：27B INT4 ≈ 13.5GB，实际含 embedding/lm_head 常 18-20GB）。
- KV/token = 2 × 全注意力层数 × KV头数 × head_dim × 每元素字节。
  - 例：16 层、4 KV heads、head_dim 256、fp8 → 2×16×4×256×1 = 32KB/token；1M token ≈ 32GB。
- 线性注意力/GDN 状态：每请求固定大小（与上下文无关），但**投机/并发中间态按槽位算**；本会话 160 槽约 50GB，直接把 KV 挤没（OOM 根因）。
- 激活：prefill 随 chunk 大小增长（注意力 L^2 项），chunk 32768 在 80G 上可能 OOM；decode 激活很小。
- CUDA Graph：按 max batch 捕获，几十 MB 到 1GB+。
- 碎片：长跑进程会有；用 expandable_segments 缓解。
- 并发上限 = min( KV 容量/上下文, 槽位/每请求槽数, max_running_requests, 图上限 )。

### 3.8 观测与排障（指标、误区、方法）
- 关键指标：
  - TTFT（首字延迟）= 排队 + prefill + 网络；
  - TPOT/ITL（每 token 时间）= 单步时间 / accept；
  - e2e = TTFT + TPOT × 输出长度；
  - 吞吐 = tokens/s（聚合）；并发 = running requests；
  - KV 使用率、队列长度、失败率、goodput（满足 SLO 的有效吞吐）。
- GPU util 误区：粗采样（1s）会漏 burst，把 GPU-bound 误判成 CPU-bound；要用 <=50ms 采样并同时看功率。
- 有效带宽 = 每步字节 / step_time，用它判断带宽受限还是算力受限；MFU 低、MBU 高是 decode 常态。
- 排障顺序：先本地直连测引擎 → 再加代理 → 再加隧道/CDN → 最后客户端；每段只改一个变量。
- 日志：引擎 decode batch 行（accept、吞吐、队列）、代理 dur_ms/status、隧道连接注册数。
- 来源：vLLM metrics 文档 https://docs.vllm.ai/en/latest/serving/metrics.html

### 3.9 选型决策树
1. 先算显存：权重（位宽）+ KV（上下文×并发）+ 状态/图，必须留 10-15% 余量。
2. 再算单流上限：tok/s ≈ 带宽 ÷ 每步字节 × accept；带宽用实测值（A100≈1.6-1.77TB/s）。
3. 看任务：写作→文笔/长上下文；代码→量化容忍度低；图像/视频→显存与步数；语音→小模型实时。
4. 看并发：聚合吞吐 = min(单流×并发, 算力/带宽上限)；槽位/图上限决定并发上限。
5. 看许可与工具链：Apache/MIT 优先；引擎支持决定能不能发挥（如 Gemma4 MTP 先看 vLLM）。
6. A100 80G 示例：
   - 写作：Gemma 4 31B AWQ INT4（19GB，256K）；
   - 速度/通用：Gemma 4 26B-A4B AWQ INT4（13GB，3.8B 激活）；
   - 图像：HiDream-O1-Image-Dev（8B，MIT）；
   - 视频：HunyuanVideo-1.5（8.3B，480p）；
   - 语音：CosyVoice 3 + Whisper。

## 第四部分：术语表 A-Z（一行定义 + 关系）

- accept：投机一步平均通过验证的 token 数；tok/s 的分子。
- activation：前向中间张量；prefill 时随 chunk 增大，decode 时很小。
- AR（autoregressive）：不投机，一步一 token；速度 ≈ 带宽/权重字节。
- AWQ/GPTQ：4bit 权重量化方法；AWQ 按激活敏感度保护通道，GPTQ 逐层误差补偿。
- bandwidth（显存带宽）：HBM 读写速度；decode 的速度上限。
- bf16：2 字节浮点；A100 原生算力。
- block_size：DFlash/EAGLE 的 draft 块大小；必须与引擎参数一致。
- chunked prefill：把长 prompt 切块混批，降 TTFT 抖动/防 OOM。
- continuous batching：请求按 token 步进动态进出批次，吞吐核心。
- context window：上下文长度；KV 显存随 token 线性涨。
- CUDA Graph：把执行序列捕获成图，减少 CPU 派发。
- dense vs MoE：dense 每 token 用全部参数；MoE 只激活少数专家（总参数定显存、激活定速度）。
- DFlash：块扩散式 draft，一次出整块候选。
- draft model：投机用的草稿模型/头；读它的字节也算进 step。
- EAGLE：吃目标 hidden states 的外挂投机头，需辅助层对齐。
- effective bandwidth：每步字节 / step_time；判断带宽还是算力受限。
- exl3：trellis 量化格式（exllamav3 生态）；A100 上带宽效率一般。
- FP8/FP4：1/0.5 字节；A100 无原生算力，需反量化，不划算。
- GDN/线性注意力：用固定状态替代 KV，长上下文省显存。
- goodput：满足 SLO 的有效吞吐（排除超时/失败）。
- GQA/MQA：多个 query 头共享 KV 头，省 KV 显存。
- GPU util：采样窗口内 GPU 忙碌比例；粗采样会误判，需 <=50ms + 看功率。
- HBM：显存类型；A100 80G 为 HBM2e。
- head_dim：每个注意力头的维度；KV 公式的一项。
- INT4/INT8：整数权重；A100 有对应张量核（prefill 用），解码仍看反量化。
- ITL/TPOT：相邻 token 间隔/每 token 时间；= step_time / accept。
- KV cache：已算过的 key/value；PagedAttention 按 block 管理。
- keepalive：流式期间的空帧/注释，防中间层超时。
- lm_head：输出投影；词表大时本身占 2-3GB。
- MBU/MFU：带宽利用率/算力利用率；decode 通常 MBU 高 MFU 低。
- mamba/SSM：状态空间模型；槽位按并发分配，投机中间态很吃显存。
- MTP：模型自带多 token 预测头；无需外挂 draft。
- n-gram spec：查表投机，复制型内容有效。
- NVFP4：NVIDIA FP4 格式；A100 不支持。
- OOM：显存不足；先查权重、KV、状态、图、碎片五项。
- PagedAttention：KV 分块 + 逻辑物理映射，消碎片、支持前缀共享。
- prefill：处理输入 prompt；算力受限，决定 TTFT 主体。
- prefix/radix cache：相同前缀只算一次，热请求 TTFT 可降到几十 ms。
- quantization group：量化分组大小（如 32/128），影响精度与反量化开销。
- rejection sampling：投机验证的无损采样法。
- RoPE/YaRN：位置编码/长度外推；1M 上下文要靠它。
- SLO：服务目标（如 TTFT<1s、TPOT<50ms）。
- speculative decoding：draft+verify 的加速框架；无损。
- SSE：Server-Sent Events，流式输出的 HTTP 形式。
- step_time：一次完整前向的墙钟时间；tok/s 的分母。
- TTFT：首字延迟 = 排队 + prefill + 网络。
- tokenizer：分词器；字符↔token 换算影响显存与计费。
- TP/PP/DP：张量/流水/数据并行；单卡不涉及。
- vLLM/SGLang：主流 LLM 服务引擎；vLLM 生态广，SGLang 投机/CUDA Graph 强。
- warmup：启动/空闲预热，避免冷启动抖动。
- weights：模型权重；显存账本第一项。
- zero-point：量化零点；与 scale 一起构成反量化参数。

## 第五部分：实验清单（每项最小复现）

1. 测显存带宽：torch 2GB copy，报告 GB/s；对照理论 2039GB/s。
2. 算 KV 账：按公式算 KB/token，与引擎日志的 KV 池 token 数对照。
3. 测 TTFT：流式请求记录首字节时间；冷（新前缀）/热（同前缀）各 5 次取中位。
4. 测 accept：抓引擎 decode batch 日志的 accept len / accept rate。
5. 测 step_time 与有效带宽：accept / tok/s = step；字节 / step = 有效带宽。
6. 量化对照：同模型 bf16 vs INT4，比 tok/s 与显存占用。
7. 并发扫描：C1/C8/C16/C32，记录聚合吞吐与失败率，找饱和点。
8. 攒包诊断：本地直连 vs 经域名，记录 token 间隔 p50/p90。
9. 显存账本核对：nvidia-smi 实测 vs 公式估算，差值是激活/图/碎片。
10. 线程实验：默认线程 vs OMP=1/4，观察是否被 cgroup 限流拖死。

## 第六部分：学习路径（建议顺序）

1. 先跑通一个 4bit 模型 + vLLM，测 TTFT/tok/s/显存；
2. 用公式反推：带宽、KV、accept，验证你看到的数字；
3. 做量化对照与并发扫描，理解吞吐/延迟取舍；
4. 加代理/隧道，做攒包与 TLS/SSE 实验；
5. 最后读引擎源码（PagedAttention/调度器/CUDA Graph），把"为什么会这样"闭环。
