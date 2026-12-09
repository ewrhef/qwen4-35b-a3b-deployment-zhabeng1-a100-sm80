# POSTMORTEM：V6 收官阶段的四个致命错误

状态：pod 已不可用，以下为离线复盘；没有 GPU 复测，不把任何修复标成“已验证”。

## 1. 真 FA2 装完但从未重启引擎（最严重）

时间线：

- `sglang_v6_fp4_new.log`：17:36
- `sglang_v6_fp8.log`：18:05
- 真 `flash_attn 2.8.3` 编译安装完成：20:15

因此 **17:36 / 18:05 两批数字全部跑在 `flash_attn_sdpa_shim.py` 上**，包括：

- FP4 A2 16.7 t/s
- FP4 Graph 额外 4.61 GB
- A2 224.4/224.5 t/s
- C16 899.3 wall / 1,169.9 stream
- 8K 12,429.9 tok/s

这些数字只能证明 shim 路径，不能作为真 FA2 基线，也不能用于判定 FP4 死刑。日志里 `[QSA-TRITON] real flash_attn is installed; shim not needed` 是 shim 自己的版本字符串触发的误判，不能信。

**规则：以后 `import flash_attn`、确认 `flash_attn.__file__` 不是 shim、确认 QSA 实际走 `flash_attn_varlen_func`，三步全过之前，禁止跑任何 benchmark。**

## 2. 1M Prefill 不是内核坏，是页预算死锁

`max_total_num_tokens=1,048,576`，`page_size=64`，MTP draft=4，生成=1。

- 按 token 数：`1,048,560 + 4 + 1 = 1,048,565 < 1,048,576`，看似没超。
- 按页：`ceil(1,048,560 / 64) = 16,384` 页，**输入自己已经占满 16,384 页 = 全部 KV 池**。
- Draft 4 + 生成 1 还需要额外页，调度器永远凑不齐，于是 CPU 95% 自旋、GPU 0–3%、请求不入队。

所以“1,048,560 撑破”这个说法在 token 数上不成立，在**页对齐**上成立。安全输入必须给 draft/生成留整页，不能只留 16 个 token。

`tests/test_1m_budget.py` 用保守页预算算最大安全 N；`max_total=1,048,576/page=64/draft=4/gen=1` 时上限是 **1,048,448**，建议直接测 `1,000,000` 或 `1,048,000`，不要再贴边。

## 3. 200K OOM 里有 492 MiB 僵尸进程

`sglang_v6_fp8.log` L846：`Process 422465 has 492.00 MiB memory in use`，最后只差 64 MiB OOM。每次重启前必须：

```bash
pkill -9 -f sglang.launch_server || true
sleep 5
nvidia-smi
```

确认 GPU 0 MiB 再启动，否则旧进程会污染显存账本。

## 4. A2 224.5 的三个原因

1. 假 FA2 shim：每步多吃约 1.5–2 ms；
2. Draft 1 层 MoE 没进 INT8/dp4a：日志 `Using default MoE kernel config. Performance might be sub-optimal!`；
3. `perf_probe` 用 `range(100,612)` 乱码 prompt，accept len 只有约 2.0–2.8；正常文本应更高。

这三条没有一条在真 FA2 下复测过，所以 A2 224.5 不是真实上限。

## 5. 唯一站得住的好消息

`QWEN4_HC_INT8=0`、HC 全 BF16：

- A1 = 156.1 / 161.1 t/s，已过 150；
- 质量 16/16；
- 工具调用正常。

HC INT8 在 56 层累积后把 tool-call 打崩（5/16），**永久关闭 `QWEN4_HC_INT8`**，不要再拿它换 1 ms。

## 6. 已确认的代码 bug（V9 已离线修）

- `qwen_sparse_attn_backend.py` L1710：`QWEN4_QSA_PAGED_PREFILL=1` 没有 FP4 guard，FP4 下会把 `float4_e2m1fn_x2` 塞给 `sparse_gqa_paged_prefill_triton`。V9 已加 `and not _is_fp4_kv`。
- L2213：`scale_mode=0, gscale=1.0` 硬编码。V9 改为 `QWEN4_FP4_SCALE_MODE/K_GSCALE/V_GSCALE` 可覆盖并打印，默认仍为 MXFP4；NVFP4 必须设 `1` 并用官方 FP4 写读做 `max_diff==0` 对拍。
- Draft MoE 未 INT8：V9 **没有修**，因为本地包没有 `qwen4_exp_mtp.py`/Draft FusedMoE 结构，不能盲改；必须在新 pod 上按真实模块名补量化，再验 accept len。

## 7. 重建后的顺序（禁止跳步）

1. 新 pod 拉模型，重建 venv；
2. 编译/安装真 FA2，验证 `flash_attn.__file__` 和 `flash_attn_varlen_func`；
3. `pkill` 清僵尸，`nvidia-smi` 0 MiB；
4. 起 FP8 + HC off + CPP=8192，先质量 16/16；
5. 真 FA2 下重测 A1/A2/C16/8K，旧数字全部作废；
6. 再做 FP4 scale 对拍和 A/B；
7. 1M 用 `1,000,000` 或按 `test_1m_budget.py` 的安全 N，不贴边；
8. Draft MoE 单独补量化，最后再谈 DFlash2。
