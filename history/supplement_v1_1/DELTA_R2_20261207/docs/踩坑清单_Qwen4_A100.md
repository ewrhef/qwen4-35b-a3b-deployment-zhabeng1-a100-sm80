# 踩坑清单 · Qwen4-35B-A3B / 单卡 A100（v4 · 补齐 P42–P48）

> 接续 v3（P01–P41 见 `踩坑清单_Qwen4_A100_v3备份.md`）。本版只写**新增/翻案**，每条都带 pod 证据位点。

## P42 · decode 的 QSA 块选择绕过 canonical，是 4056/8500 分叉的唯一真因（翻案 P40）

**症状**：455/1797 双冷启 0/0，4056 `ids_equal=False, max|Δlogp|=1.80`，分叉在 `first_diff=1`；同进程 run0 vs run1 第 1 步 logp 也差 1.5e-2。
**证据**：`qsa_indexer.py::select_decode_tokens` 里 `use_fast_topk = (... self.block_topk==512 and not is_batch_invariant_mode_enabled())`，命中即调 `from sglang.kernels.ops.attention.fast_topk import fast_topk`（**原子抢槽、返回集合顺序每次不同、且不做 `_qsa_canonical`**），完全绕过 `qsa_fast_topk` 的 torch/canonical 分支。压缩块 = L/4，L>2048 时块数 >512 才真正触发筛选——所以短档一直“假通过”。
**修法**：`QSA_DECODE_TOPK_TORCH=1`（补丁 `patches/qsa_indexer_detdecode.diff`，落回 `qsa_fast_topk→_qsa_topk_torch→_qsa_canonical(desc)`）。
**结果**：4056 跨进程 `max|Δlogp|=0`；叠加 MoE tile 改动后 455/1797/4056/8500 四档仍 0/0（`det_F4DA/B.json`）。

## P43 · “同进程稳、跨进程不稳”≠ 原子随机，是配置/路径差异

同进程 run0/run1 logp 已有 1e-2 抖动，说明 decode 路径本身带顺序泄漏；一旦集合顺序不再 canonical，跨进程就会翻 argmax。判别方法：**先看同进程逐 token logp 是否逐位一致（而不是只看 ids）**。本轮正是靠“ids 47/48 相同但 lps 第 1 步不同”定位到顺序泄漏，而不是继续怀疑 prefill。

## P44 · det 模式把静态 MoE JSON 直接封锁

`fused_moe_triton_config.py` 两处 `if get_exec().deterministic.enable_deterministic_inference: return None`（日志 `Deterministic inference is enabled, using default MoE kernel config.`）。静态 JSON 无运行时随机性，放行安全。
**修法**：条件改为 `... and SGLANG_MOE_CONFIG_FORCE != "1"`；`SGLANG_MOE_CONFIG_FORCE=1`。
**结果**：det 档 C16 228.5 → **681.9**（最终 693.7 with dp4a）。

## P45 · 本版 SGLang 不读 SGLANG_MOE_CONFIG_DIR，只认包内目录；`_down` 的 N 是 512

日志实锤：`Config file not found at /opt/sglang-venv/.../configs/triton_3_8_0/E=256,N=512,...,per_channel_quant=True_down.json`。`E,_,N = w2_shape` → N 恒为 `moe_intermediate_size=512`（不是 2048）。原先建在 `/data/control/moe_cfg` 的 6 份 JSON 必须 `cp` 进包内 configs 目录才生效。

## P46 · 多模态“看不到图”的真因是缺 chat_template.jinja（翻案 P33）

`qwen4_loopus_port.py` 只 patch 内层 `Qwen4ExpModel.forward`，外层 `Qwen4ExpForConditionalGeneration` 与 0.893 GB visual 塔健在。真正元凶是启动日志 `No HuggingFace chat template found` / `defaulting to 'string' content format`：`/opt/models/qwen4-int8-loop2` 缺 `chat_template.jinja`，image_url 被整段丢弃。
**修法**：`cp /opt/models/qwen4-sgl/fp8/tokenizer-compat/chat_template.jinja /opt/models/qwen4-int8-loop2/`。
**结果**：同图 `prompt_tokens` 30→347（image_tokens 300），答“A100-OK739 / 上红下蓝”。

## P47 · 视频 400 不是模型问题，是 torchcodec 缺 ffmpeg 共享库

错误原文：`Could not decode video: Could not load libtorchcodec ... FFmpeg is not properly installed`。
**修法**：`conda install -c conda-forge ffmpeg`（7.1.1），服务进程加 `LD_LIBRARY_PATH=/opt/conda/lib`（`/opt/conda/bin/ffmpeg` 也要在 PATH）。
**结果**：mp4（2 s、12 fps、红→绿→蓝 + 白色方块右移）→ `video_tokens=216`，答“红、绿、蓝 / 白色方块向右水平移动”，全对。
**副作用**：`LD_LIBRARY_PATH` 带 conda libcurl 会打 `curl: no version information available` 警告（不影响 health）。

## P48 · bench.py 的“4K/8K”其实是 2,317/4,612 tok（假长度）

`int(tok_target*3.2/6.2)+1` 词→token 折算把长度砍半，从未跨过 8192 chunk。改用 `bench_prefill_exact.py`：按目标长度构造精确 `input_ids`（1M `int32` 仅 4 MB），`/generate` 直传，剥离 slow tokenizer 与聊天模板开销。
**结果（真长度）**：4K **10,924** / 8K **12,151** / 32K 11,619 / 90K 10,356 tok/s。
**注意**：每个 M 档首次请求会触发 Triton JIT（1–2 s），必须重复一次取第二次数，否则会把 4K 记成 2,885。

## P49 · dp4a 的两个新坑（本轮实测）

1. `MOE_DP4A_CHECK` 在 CUDA graph capture 中跑参考分支 → `cudaErrorStreamCaptureInvalidated` 直接崩服务。守卫：`not torch.cuda.is_current_stream_capturing()`。
2. dp4a 缓冲懒分配发生在 capture 期 → 有风险；改为在 `process_weights_after_loading` 预分配（`w13s/w2s` 转 bf16 副本，每层 ~1.5 MB）。
**精度**：逐层 cos ∈ [0.999864, 0.999969]，max|Δ|≈1e-3；**性能**：bs1 70.6→77.2，C16 681.9→693.7。

## P50 · 8K 与 4K 的 tile 最优解不同，必须按 M 分档

同一份 JSON 里：4096 档 BM128/BN128/BK64 → 4K 10,924；≥8192 档 BM256/BN64/BK128 → 8K 12,151。若全用 BM256，4K 掉到 8,912；全用 BM128/128/64，8K 只有 11,563。

## P51 · 555 行 dump 只看 ids 会误判“已确定”

`det_cmp` 必须同时比 ids 与 logprobs；本轮多次出现 `ids_equal=True` 但 `max|Δlogp|≈1.5e-2`（同进程），正是顺序泄漏的早期信号。

## 台账：本轮修复后仍未达标（不要自欺）

- A1 单流 77.2（目标 150–165）；A2 MTP 未测。
- E 带宽 ≈577 GB/s（目标 ≥1,100）。
- D 混合口径 MFU ≈26.3%（目标 32–42%）。
- 176K / 1M 真实 prefill 未跑（KV 容量 1,081,664 已证）。
- 路径：MoE dp4a（已验） + 安全子集 INT8 dense dp4a + QSA 零显存 topk + （可选）MTP，四件套同时落地才可能 150。

## P52 · 1M 单请求 OOM 的真位点：`pack_qsa_prefill_kv` 整段物化 packed K/V

实测 1,000,000 tok 单请求在跑到 `full token usage 0.59`（约 640k tok）时崩：
`sparse_attn.py:352 in pack_qsa_prefill_kv → torch.empty 632.00 MiB → torch.OutOfMemoryError`（剩余 43 MB）。
说明 KV 池（1,081,664 tok）够，卡的是 packed K/V 按整段 L 一次性申请，随 L 线性增长（1M 约 1 GB）。**修法**：按 ≤8192 tok 分段 pack，或 ring buffer 复用，峰值可压到 ≤64 MB。176K 已实测通过（18.88 s / 9,320 tok/s）。

**注**：本次 OOM 是 torch 抛异常导致 scheduler SIGQUIT，cgroup `oom_kill` 仍为 0；服务已重启回 1,081,664 KV（health 200、anon 5.08 GiB）。
