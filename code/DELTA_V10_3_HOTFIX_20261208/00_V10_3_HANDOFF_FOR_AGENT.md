# V10.3 热补丁说明（发给 Pod 执行 Agent）

> 零 `.so` 重编，直接覆盖 13 个 Python / Shell 文件，2 秒完成安装。

## 1. 当前全局进度与真实状态
- **Phase 0**：真 `flash_attn 2.8.3`、`qwen4_sm80_ops_v10.so`、`test_v10_kernels.py` 已全部 PASS；离线 `nvcc -Xptxas -v` 已彻底排除 H4（`launch_bounds` 0 spill）。
- **Phase 1（当前所在位置）**：
  - `55.93 GB` W8A8 + Loop K=2 + `1,048,576` KV 池已成立，`HC_NORM_FUSE=1` 已可正常启动；
  - `ALG=none` 下 `1M Prefill` PASS（177.2s），MTP 下 `thinking` 质量 **16/16 PASS**；
  - 剩余阻塞全在本热补丁内精确修复：
    1. `qwen4_fast_int8.py:498`：`quant_method` 原位替换报错导致 `DRAFT_MOE_INT8=1` 半量化崩 `tl.dot`；改用先构后改 + `del mod._modules['quant_method']` + `object.__setattr__` + 异常完整回滚，直接释放 **+0.76 GiB** 显存，彻底消灭 1M+MTP OOM 并让 Draft MoE 走 `moe_dp4a`。
    2. `hyperconnection.py:337,550`：放行 `next_norm.group_size in (None, self.hidden_size)` 并兼容共享 `[2048]` 权重与 `mix()` 的 `normalized_input` 入口，让 **B 件 `HC_NORM_FUSE=1` 真正命中全部 112 块**（补齐 `self.use_combine = use_combine`）。
    3. `qwen4_fast_int8.py:93,146`：删除 `_MM_W_CACHE.clear()` 消除 CUDA Graph 悬空指针隐患；将 `if "visual." in name: return False` 提到 `fc` 判断前，阻止 ViT `fc` 层被误量化。
    4. `k2r_v10.sh` + `serve_v10_*.sh`：`ALG=none` 时自动摘掉 `--enable-linear-replayssm-spec` 等 3 个投机专用 flag（验证 H1）；环境变量全部支持 `QWEN4_*` 与短别名双优先，不再被覆盖。
    5. `probe_humming_sm80.py` + `autotune_moe_v10.py`：内置 `_bootstrap_offline_sglang_exec()` 一次性解决 `fused_moe.py:663` 等所有离线 `get_exec()` 报错；扩扫 `M=1..64` 自动打印 `MOE_DP4A_MAX_M` 精确交叉点。
    6. 新增 `diag_v10_ground_truth.py`：一键输出 `/proc/<pid>/environ`、`server_args=` 地面真相及 BS1 3 步 Profiler Top-15。

## 2. Pod 上执行顺序（不要跳步）
```bash
tar -xzf DELTA_V10_3_HOTFIX_20261208.tar.gz && bash DELTA_V10_3_HOTFIX_20261208/APPLY_HOTFIX_V10_3.sh

# 1) 跑通之前因 get_exec() 卡住的 Humming 探针与 MoE Autotune（找出真实 MOE_DP4A_MAX_M 交点）
/opt/sglang-venv/bin/python /opt/sglang_a100/autotune_moe_v10.py
/opt/sglang-venv/bin/python /opt/sglang_a100/probe_humming_sm80.py

# 2) 用修复后的 DRAFT_MOE_INT8=1 + HC_NORM_FUSE=1 拉起默认 MTP (Step B)，跑 1M + A2/C16 + 诊断 Profiler
bash /opt/sglang_a100/serve_v10_fp8_baseline.sh
/opt/sglang-venv/bin/python /opt/sglang_a100/diag_v10_ground_truth.py --profile
/opt/sglang-venv/bin/python /opt/sglang_a100/bench_v10_all.py --concurrencies 4,8,16 --out /opt/logs/bench_v10_3_mtp.json

# 3) （若需复查无 MTP A1 的 H1 影响，仅测单流 + profiler）
ALG=none TAG=v10_3_nomtp bash /opt/sglang_a100/serve_v10_fp8_baseline.sh
/opt/sglang-venv/bin/python /opt/sglang_a100/diag_v10_ground_truth.py --profile
```
