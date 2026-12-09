# Qwen4-35B-A3B 单卡 A100-SXM4-80GB v6 终版实测（2026-12-07）

## 最终驻留配置（当前 health=200）

- 脚本：`/opt/sglang_a100/serve_mtp_1m.sh`
- `STEPS=3 / DRAFT=4`；`MF=0.96`；`mamba=16`；`CPP=4096`；`MPT=4096`；`--max-total-tokens 1048576`
- `QSA_TOPK_TORCH_MAX_ROWS=16384`；`QSA_DECODE_TOPK_TORCH=1`；`enable-linear-replayssm-spec`；`speculative-attention-mode decode`
- KV：target K 7.00GB + V 7.00GB；draft K/V 各 0.50GB；`max_total_num_tokens=1048576`；`available_gpu_mem=3.03GB`；`anon≈5.2GB`；`oom_kill=0`
- **关键改动**：`qwen_sparse_attn_backend.py` 的 `pack_qsa_prefill_kv` 不再 `output_dtype=q.dtype`，直接以 KV 池原生 `fp8_e5m2` 打包，预填临时 packed K/V 从约 2.0GB 降到约 1.0GB。这是 1M+MTP 能过 OOM 的决定性改动。

## 已达成

- **真实 1M 预填 + MTP 同框**：`PREFILL_EXACT 1000000: ttft=263.51s -> 3795 tok/s`（证据 `prefill1m_fp8pack.out`）；服务 `health=200`。
- **四档双冷启全 0**：455/1797/4056/8500 各 48 步 `max|Δlogp|=0`，`ALL_BITWISE_IDENTICAL=True`（`det_final_fp8_c1/c2.json`）。
- **质量门 16/16**：`quality_final_fp8pack.out`。
- **C16 1455.7 t/s**（`perf_mtp1m_m24.out`；最终 mamba16 配置同量级 1415.9）。
- **n8500 根因修复**：`QSA_TOPK_TORCH_MAX_ROWS=8192` 导致 8500 行落入 `fast_topk_v2` 原子路径；提到 16384 后归零。

## 未达 / 诚实记录

- A2 单流：**246.7–274.0 t/s**，未到 300。`DRAFT=5` 被 QSA 硬拒（`speculative_num_draft_tokens <= 4`），QSA 下 3/4 是上限。
- A1 无 MTP：INT8 121–122；W4A8 117.3，未到 150。
- W4A8 只省显存不省时间：KV 1,572,352，A1 117.3，C16 742.9；最终被 INT8 取代。
- Draft 仍 3.40GB；仅共享 embed/lm_head 省 0.95GB，未瘦到 0.65GB。
- NVFP4 KV：官方 Qwen4 NVFP4 KV QAT 证据成立，但 SGLang stock 在 SM80 硬拒；自研 Path 1B 未实现。
- P62：本地 target/draft 等 token、字节比 13.86:1，不是 50/50；未按上游改。
- 多模态图/视频：未在最终配置跑专门 verify。
- 1M 预填 3795 tok/s，慢于无 MTP 基线 4280，但这是 1M+MTP 首次真实通过。

## 证据路径（pod）

`/data/logs/prefill1m_fp8pack.out`、`/data/logs/perf_mtp1m_fp8pack.out`、`/data/logs/perf_mtp1m_m24.out`、`/data/logs/quality_final_fp8pack.out`、`/data/logs/det_final_fp8_c1/c2.json`、`/data/logs/mtp1m_final_boot2.out`、`/data/logs/sglang_mtp1m.log`。
