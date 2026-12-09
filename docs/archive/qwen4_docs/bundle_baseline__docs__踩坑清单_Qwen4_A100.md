# 踩坑清单 · Qwen4-35B-A3B / 单卡 A100 / SGLang 1.0（v2）

> 记录规则：每条写明【现象 → 根因 → 处置 → 是否复发】。全部本机实测，非推测。
> v2 新增 P26–P37（tile 分档、det 税、dp4a 内核、混合精度与视觉塔等本轮新坑）。

---

### P01 · 接手时 GPU 被 hung 进程独占 77,546 MiB
- 现象：`nvidia-smi` 有 77.5 GB 占用，GPU util 0%，无流量。
- 根因：07:52 UTC 起 hung 的 SGLang（scheduler 已跑 7h21m CPU 100%）。
- 处置：按 pidfile/cmdline 精确 kill，**不要** `pkill -f sglang`。
- 复发：否。

### P02 · `pkill -f "sglang::scheduler"` 把自己也杀了
- 现象：ssh 命令 exit 255，脚本中断。
- 根因：pgrep 模式匹配到执行该命令的 shell 自身（命令行文本含该串）。
- 处置：写成 `stop_all.sh` 排除自身/父进程；或用 `[.]` 正则规避；pkill 与启动拆两次 ssh。
- 复发：已规避（本会话又踩一次同类：`pkill -f test_dp4a` 自杀）。

### P03 · 裸 `python` 不存在
- 处置：`export PATH=/opt/sglang-venv/bin:$PATH`，已固化到所有 driver。
- 复发：多次。

### P04 · 投机 JIT 报 `FileNotFoundError`（ninja 缺失）
- 处置：`pip install ninja`(1.13.2) + PATH 加 venv bin。
- 复发：否。

### P05 · 4.5 GB/step 字节账是错的
- 现象：按 4.5 GB 推 300+ t/s，永远到不了。
- 根因：漏乘 Loop K=2 的 pass 数（12 前 + 16×2 + 12 后 = 56 pass）。
- 处置：重算为 **7.49–7.58 GB/step**，旧口径作废。
- 复发：所有测算已改用新账。

### P06 · `--mamba-ssm-dtype bfloat16` 单开不涨 KV
- 现象：KV 700,288 原地不动，4K prefill 反掉到 1,986。
- 根因：SGLang 按显存比例把 mamba 槽 103→**206**，每槽省一半、总占用不变（8.49 GB）；4K 掉速是赶上 bf16 ssm kernel 首次 JIT。
- 处置：必须配 `--max-mamba-cache-size 80`；bench 前先 warmup。
- 复发：否。

### P07 · `max_mamba_cache_size // 5` 把并发静默限到 41
- 现象：设 206 槽后 `max_running_requests` 被算成 41，C16 压不上去。
- 根因：引擎用 `槽数 // 5` 反推并发（Issue #38846）。
- 处置：显式 `--max-running-requests 16` + 80 槽 → ssm_state 3.32 GB，KV **1,081,664**。
- 复发：否（配错就复发，写死配置）。

### P08 · 1M 上下文与显存的真实边界
- 现象：KV 1,081,664 时 available 仅 3.37 GB；再开 chunked-prefill 16K 或投机就 OOM。
- 处置：KV 锁 1,081,664、chunked 8192、max-prefill-tokens 16384、cuda-graph-bs 16；不再动。
- 复发：约束级，永久。

### P09 · 投机 2/4/8 步全部非逐位
- 现象：投机跑通 137.2 t/s，但双冷启动 `max|Δlogp|≠0`。
- 根因：verify 阶段走 triton linear-attn，不同 batch 形状选择不同 kernel。
- 处置：本轮未解开；主配置不开投机（G 优先）。
- 复发：是。

### P10 · `--dsa-topk-backend torch` 单独开无效
- 实测 1797 tok 漂移 2.207，无改善。
- 处置：弃用。
- 复发：否。

### P11 · `--disable-flashinfer-autotune` 单独开无效
- 漂移 0.465，且掉速。
- 处置：弃用。

### P12 · `--disable-radix-cache` 单独开无效
- 漂移 2.319。
- 处置：弃用。

### P13 · `CUBLAS_WORKSPACE_CONFIG=:4096:8` 单独开无效
- 漂移 2.321。
- 处置：弃用。

### P14 · `--attention-backend triton` 单独开无效
- 漂移 2.084。
- 处置：弃用。

### P15 · QSA 行阈值补丁只解决一半
- 现象：`rows≤64 才走 torch` 改成 8192 后，455 tok 干净，1797 仍有 1.123 漂移。
- 处置：保留补丁（4K prefill +66% 的功臣），但不能单独作为确定性方案。
- 复发：是。

### P16 · `torch.use_deterministic_algorithms(True, warn_only)` + workspace 无效
- 漂移 2.459；`warn_only=True` 管不到 `sgl_kernel`/Triton autotune。
- 处置：弃用。

### P17 · pytorch 采样（`--sampling-backend pytorch`）几乎免费但只解决一半
- 455 tok 0.032、1797 tok 0.174，decode 75.67（不掉速）。
- 处置：可保留作零成本候选，但不是完整解。
- 复发：是。

### P18 · triton attention + pytorch 采样组合仍漂 0.290
- 处置：弃用组合。

### P19 · 唯一 0/0 是 `--enable-deterministic-inference`，代价 4×（17–20 t/s）
- 根因：`enable_batch_invariant_mode()` 替换 `aten::mm/mm.out/addmm/bmm/_log_softmax/mean.dim/rms_norm`，全是慢实现。
- 处置：先接受，再用 P27 拆税。
- 复发：是（这是主线）。

### P20 · 稠密 INT8（d8）单流零收益、prefill −18%
- 现象：250 张量流式量化，BF16 2.81→int8 1.41 GB，decode 78.6（没变），8K 9,195→7,524。
- 根因：每步 350 次未融合 `per_token_quant_int8` 抵消带宽收益。
- 处置：不启用 d8；要做必须先把量化融进 GEMV（P29）。
- 复发：否（已弃）。

### P21 · `LoopUS merge needs BF16 weight`
- 现象：int8 权重下 Loop merge 报错。
- 处置：`patch_loopus_int8.py`：按行反量化 → 加 delta → 重算 scale → 写回 int8。
- 复发：否。

### P22 · 量化脚本踩 `IsADirectoryError`
- 现象：流式量化把 `~/.cache` 当文件读。
- 处置：白名单只扫 `*.safetensors`。
- 复发：否。

### P23 · MoE tile 对 M=1 无效（7 组扫描 78.2–78.6）
- 处置：M=1 别调 tile，直接放弃这条路。
- 复发：是（见 P26 的正确用法：分档）。

### P24 · `--disable-cuda-graph` 启动 5 秒 DIED
- 处置：禁用。CUDA Graph 必须开。

### P25 · profiler 403 / 缺少 admin key
- 处置：启动带 `--admin-api-key profkey123`，`prof.py` 补 Bearer 头。

---

## v2 新增

### P26 · 缺 MoE 静态配置 → C16 只有 265 t/s（最大单点）
- 现象：C16 聚合 264–265，MoE 每专家平均 1.25 token，tile 浪费 93%。
- 根因：本机没有 `E=256,N=1024/2048,A100-SXM4-80GB,int8_w8a8,per_channel_quant=True[_down]` 的 Triton 配置，回退 `BLOCK_M=64` 通用档。
- 处置：写 3 个 JSON 到 `SGLANG_MOE_CONFIG_DIR`，**必须按 M 分档**（见 P28）。
- 效果：C16 **264 → 763 t/s（+188%）**，4K prefill 7,376 → 8,930。
- 复发：配置目录丢了就复发，已备份 `/data/control/moe_cfg`。

### P27 · det 模式的 4× 税大头在 batch-invariant，不在 attention
- 现象：det 纯净 17–20 t/s；短路 `maybe_enable_batch_invariant_mode`（env `SGLANG_NOOP_BATCH_INVARIANT=1`）后 **61.1 t/s 且 0/0 保持**。
- 根因：`enable_batch_invariant_mode()` 把 `mm/addmm/bmm` 全换成 batch-invariant 慢实现；漂移源不在这层。
- 处置：保留短路补丁；剩余 19% 税（61.1 vs 77.7）仍在。
- 复发：是（未清零）。

### P28 · 统一 BM128 tile 会把 decode 打死（必须分档）
- 现象：全档 BM128/BN128 → decode 75.7 → **62.6**，4K 反升 8,514。
- 根因：M=1 时 BM128 浪费 127/128 tile 且并行度不足。
- 处置：`1..32 → BM16/BN64/BK128/w4`；`64..255 → BM64/BN64/BK128/w8`；`256+ → BM128/BN128/BK64/w8`。
- 效果：decode 77.7（超过基线）+ 4K 8,930，两者兼得。
- 复发：改配置就可能复发，已固化脚本。

### P29 · det 模式下 `get_moe_configs` 直接返回 None
- 现象：开 det 后静态 tile 配置全部失效（引擎走内置默认）。
- 根因：`fused_moe_triton_config.py` 在 det 模式下出于"防 autotune 漂移"直接返回 None。
- 处置：本轮未改（时间不够）；静态 JSON 本身是确定性的，理论上可安全放行，下一轮可打 3 行补丁让 det 也读 `SGLANG_MOE_CONFIG_DIR`。
- 复发：是。

### P30 · 自研 `__dp4a` MoE 核只到 425 GB/s
- 现象：M=1 59.3 µs/层（56 层 3.32 ms，425 GB/s），cosine 0.9998、逐位一致；M=16 507 µs/层。
- 根因：M=1 主要吃延迟（112 次小核 + 每核只读 25 MB），不是发射开销；CTA 合并到 32/16 行反而恶化到 101.9 µs。
- 处置：未挂引擎（挂上也只能 77.7→~93 t/s，不值风险）。
- 复发：是（要过 A1 必须重写为整图融合，不是这个核）。

### P31 · `load_inline` 在 JuiceFS 上卡死（ld D 状态）
- 现象：链接/libtorch 编译长时间 0% CPU、`ld` D 状态，两次（`/opt/cuda_ext_cache`、`/data/control/cuda_ext_cache`）。
- 处置：**纯 CUDA 用 nvcc 直接编 .so + ctypes 调用**，1.6 秒完成：
  `nvcc -O3 --use_fast_math -arch=sm_80 -shared -Xcompiler -fPIC -o /opt/moe_dp4a.so moe_dp4a.cu -lcudart`
- 复发：否（这是正解）。

### P32 · ssh 经 cloudflared 长命令必断（exit 255）
- 现象：`sleep 90 && cat ...` 这类长命令频繁 `client_loop: send disconnect: Broken pipe`；带 pkill 的启动命令直接自杀。
- 处置：长任务一律 `setsid nohup ... < /dev/null &`，用短命令轮询日志；pkill 与启动拆两次 ssh。
- 复发：本会话踩了 3 次。

### P33 · 视觉塔没接进前向（图像请求"看不到图"）
- 现象：真实 JPEG（640×480，9,251 B）走 data URI，服务 200，但 `prompt_tokens` 恒 30–32（与图像尺寸无关），模型回答"没有图片"。
- 根因：`enable_multimodal: true`、mm workers 16 线程都起了，但自定义 `qwen4_loopus_port.py` 只移植语言塔——**689 行里 `vision|visual|image|mm_input|multimodal` 命中 0 次**，vision 0.893 GB 权重在盘上无前向通路。
- 处置：未修（本轮优先级低于吞吐）；下一轮必须查 port 里 `get_image_feature` / `mm_inputs` 通路。
- 复发：是（硬约束未达成）。

### P34 · 端到端并发数字会把 prefill 算进去
- 现象：`--conc 16 --conc-ctx 8192 --conc-tokens 400` 得 420 t/s；同配置短 prompt 长生成得 **763 t/s**。
- 根因：wall 时间里含 16×4.6K 的预填（约 9 s），占比一半以上。
- 处置：报并发必须用短 prompt（~330 tok）+ 长生成（1200 tok）剥离预填；两个数都报。
- 复发：是（口径问题，写进方案 §3.1）。

### P35 · 30K prefill 塌到 1,802 t/s
- 现象：17,107 token prompt，TTFT 9.49 s → 1,802 t/s（8K 是 7,963）。
- 根因：QSA 长上下文注意力的增长项在 8K 后接管；不是客户端分词开销（服务端 TTFT）。
- 处置：未解；1M "能装不能喂"的直接证据，需在长上下文 prefill 上做分块/索引器优化。
- 复发：是。

### P36 · 换 tile 配置时 8K prefill 波动 ±5%
- 现象：8K 8,178 / 7,963 / 8,386 三次数值互有高低，4K 却稳定 +15%。
- 根因：8K 走 2 个 chunk（8192），第二 chunk 只有 1.4K token，tile 效率天然低；测量噪声 ±3%。
- 处置：8K 结论按区间报，不追单点；要救 8K 得改 chunk 策略而不是 tile。
- 复发：是。

### P37 · 服务重启后第一发请求吃 JIT 编译
- 处置：所有 bench 前必须 warmup（`bench.py` 自带 warmed 步），否则首档数字假低（4K 曾从 1,986 假值跳到 7,319）。

### P38 · MFU 只有 10.7%（D 线实测）
- 现象：8K prefill 引擎自报 **66.7 TFLOPS/s/GPU**（4K 65.1），按 INT8 稠密 624 TOPS 算 MFU **10.7%**。
- 根因：MoE 大 M 只跑 ~103 TOPS，其余算子（HC、QSA、GDN）在 int8 路径上大量回退 BF16；且 8K 被切成 8192+1.4K 两 chunk，第二段 tile 效率低。
- 处置：未解；要上 32% 必须让 MoE tile 吃满 + 稠密骨干整条 INT8 化（d8 的教训见 P20）。
- 复发：是。

### P39 · 引擎自带 TFLOPS/带宽自报，别浪费
- 现象：一直只看 `--enable-mfu-metrics` 的 /metrics，其实 **scheduler 日志本身**就打了 `est. prefill TFLOPS/s (per GPU)`、`est. read BW (GB/s per GPU)`。
- 处置：D/E 两项可直接从日志取（本轮 D=66.7 TFLOPS、E=488–491 GB/s），不必额外起 Prometheus。
- 复发：否。

### P40 · det+noBI 在 4056 tok 上逐位失败（G 线最大未解）
- 现象：455 / 1797 tok 双冷启动 `BITWISE_IDENTICAL: True`；同配置 **4056 tok**：`ids_equal=False, max|Δlogp|=1.80`，第 1 个生成 token 就分叉（`det_F4A.json` vs `det_F4B.json`）。
- 根因：det 覆盖的算子集在长上下文路径不完整——QSA `qsa_fast_topk` 的原子归约不保序（`qsa/kernel.py` 的 `QSA_TOPK_TORCH_MAX_ROWS` 只把慢路径的阈值从 64 抬到 8192，原子路径本身没改）。短上下文不触发，长上下文触发。
- 处置：未修。两条路：① `qsa_fast_topk` 内改固定序归约、去 atomicAdd；② 阈值降回 2048 并接受长上下文 prefill 掉速。
- 复发：是（这是 G 线唯一未通的档）。

### P41 · 质量门 14/16 的出处是另一套服务
- 现象：`/data/control/post_recover_20261206/quality_loop3.json` 写着 14/16，但 `base=http://127.0.0.1:18080`、`model=qwen4-35b-a3b-ud-q4_k_xl`。
- 根因：那是早期 qapi/Strata 栈的测试记录，不是当前 SGLang loop2 服务；原 harness 脚本在 pod 上已不存在。
- 处置：不能拿它当 K=2 的质量门结论；要复验必须重建 16 项同构测试（test 名单在 JSON 里：health / tool_weather×2 / tool_search / tool_calc / tool_multiturn / tool_no_call / markup×4 / code×2 / math / identity）。
- 复发：是（H 线仍是空白）。

---

## 附：本轮仍开着的口子（按优先级）

1. det 剩余 19% 税（P27）与 det 下 tile 失效（P29）——两者合起来能把确定模式的 C16 从 228 拉回 500+。
2. 视觉塔未接（P33）——硬约束未达成，必须修。
3. 单流 A1（P30）——需要整图融合重写，非调参可解。
4. 长上下文 prefill（P35）——1M 场景的实用性问题。
