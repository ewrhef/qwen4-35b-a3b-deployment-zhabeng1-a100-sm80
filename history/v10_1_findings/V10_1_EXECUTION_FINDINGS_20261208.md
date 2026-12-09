# V10.1 执行端实测与卡点报告（2026-12-08）

> 执行端只做环境开关 A/B 与取证，**未修改任何 V10 包内代码**。所有结论以 pod 原始日志为准。

## 1. 包与补丁

- V10 原始包：`DELTA_V10_ULTIMATE_20261208.tar.gz`，SHA256 `303ae77e11fc9577955f5403701422e61fe68468b13ea9d4e8381a7b7472adc5`
- 第一版 hotfix：`d353ff6c...`，已应用；解决了 `HC_NORM_FUSE=1` 的 `ctypes.ArgumentError parameter 11`，默认配置可启动。
- 第二版 hotfix：`2dbe354252c0badd6d84371671ce50fccea502823e77f0053d0b73b18f564c8a`，已应用；`APPLY_HOTFIX_V10_1_OK`。

## 2. 启动与离线门

- 默认 `HC_NORM_FUSE=1`：`READY 95s`，主模型 `55.93 GB`，KV `1,048,576`，`[CONTRACT_ALL_PASS]`。
- `test_v10_kernels.py`：**`ALL_V10_KERNELS_PASS`**，包括 `combine_C_nullnorm M=64`（`maxdiff=0.000976562`，1 ULP 边界 5/524288）与 Python `hc_mix` 封装层实测。

## 3. 无 MTP 性能（`ALG=none`）

| 项目 | 中位数 | Tier 2 目标 | 结论 |
|---|---:|---:|---|
| A1 合成 512 | 109.4 t/s | >=168 | FAIL |
| A1 真实中文 512 | 115.0 t/s | — | — |
| A1 真实代码 512 | 115.2 t/s | — | — |
| C4 | 299.3 t/s | — | — |
| C8 | 407.7 t/s | — | — |
| C16 | 580.7 t/s | >=1,500 | 无 MTP档，不适用；仅记录基线 |
| C32 | 570.1 t/s | — | — |
| 1K Prefill | 4,036 t/s | — | — |
| 4K Prefill | 12,081 t/s | — | — |
| 8K Prefill | 12,831 t/s | 16,000–20,000 | FAIL |
| 32K Prefill | 11,848 t/s | — | — |
| 90K Prefill | 11,195 t/s | — | — |
| 176K Prefill | 10,600 t/s | — | — |
| 1M Prefill | 177.2 s / 5,642 t/s | 120–155 s | Tier 1 PASS；Tier 2 FAIL |

功耗快照：`104–134 W`，`anon 4.71 GiB`，`oom_kill=0`。

## 4. A1 为什么只有 109：已做的 A/B

| 配置 | A1 |
|---|---:|
| 默认 BF16 HC + `HC_NORM_FUSE=1` | 109.4 |
| 去掉 `--enable-deterministic-inference` | 109.7 |
| `HC_MODE=fp8` | 108.5 |
| `QWEN4_HC_INT8=1`（323 个 int8 模块，含 HC 162 个） | 105.7 |
| `MOE_DP4A_MAX_M=1` | 109.8 |

结论：不是确定性、不是 HC 精度模式、不是 MoE M=1 路径、也不是 ctypes 包装层。A1 稳定在 **9.1 ms/token** 左右。

## 5. 最硬的量级证据：HC mix 微基准

`test_v10_kernels.py` 自测输出：

```text
[BENCH] hc_mix_bf16_v10 (down+4xILP up) M=4 latency = 29.95 us (112x = 3.35 ms)
```

- 单 token 112 次 HC mix = **3.35 ms**，占 9.1ms 的 **36%**。
- 168 t/s 对应 5.95ms；需要从 9.1ms 砍 3.2ms。
- 也就是说：**即使 HC mix 完全归零，才刚好够摸到 168**；V10 的 HC BF16 持久核本身就是最大单体开销，和作者“砍 2.5–3.0ms”的预期相反。

建议作者对比旧 v4/v6 HC 核在同一 `M=1` 下的单次延迟；V10 这个 29.95us/次（M=4）明显偏高。

## 6. MTP Step B：两堵墙，未拿到 A2/C16

### 6.1 默认 `DRAFT_MOE_INT8=1`

draft CUDA Graph capture 阶段崩溃：

```text
tl.dot(a, b) -> Both operands must be same dtype. Got bf16 and int8
```

栈：`eagle_draft_cuda_graph_runner.py:611 capture_one_shape -> eagle_worker_v2.py:946 draft_forward -> ... -> triton fused_moe`

启动主模型 55.93 GB、draft 2.64 GB、KV 1M + draft 1M 都能过，但 draft 图捕获失败。

### 6.2 `DRAFT_MOE_INT8=0`（draft 回落 BF16）

能启动：

- 主模型 55.93 GB
- draft 3.40 GB
- 总显存 `79,257 MiB`
- 只剩 `2.57 GB`

第一个请求即 OOM：

```text
torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 64.00 MiB.
GPU 0 ... 43.06 MiB free ... 78.90 GiB in use
```

所以 MTP 档目前不是“慢”，是 **起不来**；A2/C16 目标无法进入实测。

## 7. Humming 探针：旧错修了，新错还在

v2 已修 `fused_moe_triton_config.py` 的 `get_exec()`，但 probe 继续走到：

```text
fused_moe.py:663 get_exec().moe.enable_fused_moe_sum_all_reduce
ValueError: config namespace 'exec' not published
```

同类“离线进程没有 runtime context”的调用还有未保护点，`autotune_moe_v10.py` 大概率同样。建议把离线探针路径上所有 `get_exec()` 统一做 `try/except` 或提前短路 `SGLANG_MOE_CONFIG_FORCE=1`。

## 8. 结论排序

1. **A1 的 109 不是包装 bug，是 HC mix 核 3.35ms/token 的物理账**；这是 Tier 2 最大卡点。
2. **MTP 的 draft INT8 路径有 dtype bug；BF16 回落又差 ~0.8GB 显存**，1M 同框放不下。
3. **Humming/autotune 离线探针还有未保护的 `get_exec()`**，Phase 2 无法决策。
4. 1M Prefill 177s、8K 12.8K 已经比旧无 MTP基线好，但离 Tier 2 仍有 14%–25% 差距。

## 9. 证据文件

- `logs/test_v10_kernels_hotfix2.out`
- `logs/probe_humming_hotfix2.out`
- `logs/bench_v10_hotfix_nomtp.out`
- `logs/bench_v10_hotfix_nomtp.json`
- `logs/sglang_v10_mtp_hotfix2.log`
- `logs/sglang_v10_mtp_hotfix2_draftbf16.log`
- `logs/bench_v10_mtp_draftbf16.out`
- `logs/serve_v10_mtp_draftbf16_launch.out`

Pod 原始路径均在 `/opt/logs/` 下同名文件。
