# V10.4 热补丁说明（发给 Pod 执行 Agent）

> 在 V10.3 全部代码修复基础上，补全全部 4 个验真脚本漏洞（严格杜绝任何假阳性 PASS / 缺失 TTFT 伪造 decode 口径 / MoE 无参考对拍 / FP4 空探针）。零 `.so` 重编，2 秒安装。

## 1. V10.4 新增的 4 项验真闭环修复（叠加在 V10.3 6 项代码修复之上）
1. `verify_mtp_equiv.py`：
   - 缺 `output_ids` 时**强制判 `FAIL (missing_output_ids)`**，即使文本相同也不放行；同时从 `output_token_logprobs` 自动提取 IDs；
   - `/flush_cache` 失败立即抛异常（禁止吞异常串缓存）；
   - 调用 `/get_server_info` 强制校验 `record` 为无 MTP、`check` 为 MTP 开启，并记录进报告。
2. `test_v10_kernels.py`：`moe_dp4a_smallm`（`M=1,4,64`）补全真实 PyTorch FP32 MoE（`silu(gate)*up -> down -> weighted sum`）参考对拍（`cos >= 0.998`）。
3. `bench_v10_all.py`：写入 `/get_server_info` 来源标记；缺失真实 TTFT 时 `tps_decode=None`（绝不填 0 伪造 decode 速度），同步汇报 `median_e2e_tps`；并在单流/并发/8K 期间后台 0.5s 采样真实稳态/峰值功耗（W）。
4. `probe_fp4_kv_sm80.py`：补全真实 10 行 SM80 `qsa_extract_fp4_to_bf16` 对拍测试（含 `scale_mode=0/1` 及 `-1`/越界索引压缩，`maxdiff == 0.0`）。

## 2. Pod 上执行顺序
```bash
tar -xzf DELTA_V10_4_HOTFIX_20261208.tar.gz && bash DELTA_V10_4_HOTFIX_20261208/APPLY_HOTFIX_V10_4.sh

# 1) 跑实卡核对拍 + FP4 10行核对拍 + 离线 Autotune/Humming 交叉点探针
/opt/sglang-venv/bin/python /opt/sglang_a100/test_v10_kernels.py /opt/qwen4_sm80_ops_v10.so
/opt/sglang-venv/bin/python /opt/sglang_a100/probe_fp4_kv_sm80.py
/opt/sglang-venv/bin/python /opt/sglang_a100/autotune_moe_v10.py
/opt/sglang-venv/bin/python /opt/sglang_a100/probe_humming_sm80.py

# 2) 按单一配置顺序采集真凭实据：
#    Step A (ALG=none, 无 3 个 spec-only flag): 录 MTP 等价金标 + 测 A1 + diag_v10_ground_truth.py --profile
#    Step B (默认 NEXTN + DRAFT_MOE_INT8=1 + HC_NORM_FUSE=1): 过 1M + verify_mtp_equiv --mode check + bench_v10_all + quality + multimodal + 4档 0/0
```
