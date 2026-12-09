# Qwen4-35B-A3B 单卡 A100-SXM4-80GB · V10 终极恢复与冲顶作战手册

> 发给执行 Agent 的单一指挥文件。所有代码与补丁已预置在本增量包内，禁止从头摸索、禁止绕过 5 秒硬熔断门。

---

## 一、进度对账与上轮 Boot1b 尸检结论（别再走弯路！）

1. **我们之前已经做成的底座（不要丢、不要推倒重来）**：
   - 真 **`flash_attn 2.8.3`** 已经编好并实测跑通：`prof_v8_bs1` 证明 14 层 QSA 仅耗时 **`0.18 ms/轮`（仅占 0.9%，单层 10.6 us）**，`num_splits=1` 在 `topk=2048` 下不是主要瓶颈；
   - 自研 **`moe_dp4a`** 在 `M=4` 实测有效带宽 **`1,302 GB/s`（`3.25 ms/轮`）**，且 `M<=64` 调度在 Boot1b 已把 C16 从 605 拉到 935；
   - **`#51009/#54413` `pending ring`** 补丁思想正确；QAPI + Cloudflare Tunnel 网关链路已打通。
2. **为什么上轮 Boot1b 全面翻车？（已经从 `sglang_v9_fp8.log` 与 `prof_v8_bs1` 100% 实锤）**：
   - **容器重置后漏跑 `apply_loopus_port.py`**（`DELTA_V9` 没包 `qwen4_exp.py` 和 `serving_chat.py`）→ **`[LoopUS]` 和 `[fast_int8]` 零生效**！
     - SGLang 分配了 56 套未共享层（L40..L55 无权重）+ 161 个稠密层和 `lm_head` 全留在 BF16，主模型从旧 `sglang_v6_fp8.log` 的 **`55.87 GB`** 暴涨到 **`69.80 GB`**（`+13.93 GB`），吃爆了 1M KV 空间！**W8A8 原来就能塞 1M，并非必须 W4A8！**
     - `prof_v8_bs1` 显示 `INT8 dense = 0 次`，**41.0% GPU（8.22 ms/轮）白白浪费在 BF16 GEMM**！
   - `serving_chat.py` 缺少 `</think>` 保留补丁 + `/opt/models/qwen4-int8-loop2/` 缺 `chat_template.jinja`，导致 thinking 质量跌成 `11/16`、QAPI 文本吐出 `content=""`；
   - `v8hc` null 路径错乱是因为前向声明 CUDA 模板触发 `cudaErrorInvalidDeviceFunction` 且包装器返回 `0` 吞掉错误；`test_v8_hc.py` L62 用量化后的 `wi_dq` 冒充真值冤枉了 FP8 核；Triton MoE `M=64..512` 用 `BM=64` 填零空转；`hc_mix.py` `rows<=8` 导致 C16 回退到 `15.79 ms` 的 `triton_poi`。

**V10 已将上述所有代码问题一次性写好修死在包里！**

---

## 二、全面提档后的硬红线与冲顶目标

### Tier 1 硬红线（任一项 FAIL 禁止发布，全部必须在同一最终冻结配置下测出！）
1. **Loop K=2 + PLE 常驻**（主模型 `mem usage ~55.9 GB < 59 GB`）+ **KV >= `1,048,576`** + **真 `1,000,000` Prefill PASS**；
2. **`#51009` ring fix 常开 + MTP 贪婪 vs 无 MTP 贪婪等价门**（短文 + `>2048` 长文，每请求前 `/flush_cache`）；
3. **16/16 质量门**（默认 thinking 模式 + no-think 均验）+ **真实 JPG + MP4 双模态**；
4. **四档双冷启 `0/0` 确定性**（`455 / 1797 / 4056 / 8500`，48 步 `max|Δlogp|=0`）；
5. **`oom_kill == 0`、`anon < 15 GiB`、真 `flash_attn 2.8.3`（禁 shim）**；
6. **QAPI 公网 `https://<GATEWAY_HOST>` 全链路 PASS**（`/readyz` `pool_tokens >= 1048576`、非空文本、单/多工具、图片、视频）。

### Tier 2 提档目标
- **Phase 1（W8A8 + FP8 KV + 真 FA2 + 1M 生产固化基线）**：
  - `A1`（真无 MTP）≥ 168 t/s；`A2`（MTP 3/4）真实 `285–340+` / 合成 `340–390+ t/s`；
  - `C16` ≥ `1,500 t/s`；`8K Prefill` ≥ `16,000–20,000 tok/s`（双口径 MFU + 功耗）；`1M Prefill` `120–155 s`。
- **Phase 2（SM80 FP4 KV + Humming 0.1.18 + 高并发 C32/C48 + 2M 上下文极限冲顶）**：
  - 若 `probe_humming_sm80.py` 验证 `humming-kernels 0.1.18`（或 SM80 CUTLASS）在大 M 快于 Triton ≥15% 且逐位 `0/0`：启用 `QWEN4_MOE_HUMMING=w8a8` 冲 **`8K 20K–25K+ tok/s`**；
  - 切 **SM80 FP4 KV**（省 `+7 GiB`）：主推 **`1M + MRR=32/48` 稀疏 Graph 并发冲 `2,500–3,800 t/s`**，另测 **`2,000,000 (2M)` 上下文池**；
  - 实测 **`STEPS=3 / 4 / 5`（`DRAFT=4 / 5 / 6`）** 最优投机深度。

---

## 三、标准执行流程（直接照顺序执行，禁止跳步）

### Phase 0：安装 V10 + 离线核验 + Humming/FP4 探针 + 立刻存 `/data` 快照
```bash
# 1) 一键安装全部 V10 文件、LoopUS/</think> 挂钩、ring 补丁、编译 ops_v10.so 并 py_compile
bash /opt/sglang_a100/DELTA_V10_ULTIMATE_20261208/APPLY_V10.sh   #（按实际解压路径执行 APPLY_V10.sh）

# 2) 跑离线核与 shape guard 全门禁（必须 ALL_V10_KERNELS_PASS）
/opt/sglang-venv/bin/python /opt/sglang_a100/test_v10_kernels.py /opt/qwen4_sm80_ops_v10.so

# 3) 3 分钟验货 humming-kernels 0.1.18 & sgl_kernel & FP4 KV 路线
/opt/sglang-venv/bin/python /opt/sglang_a100/probe_humming_sm80.py
/opt/sglang-venv/bin/python /opt/sglang_a100/probe_fp4_kv_sm80.py

# 4) 30 秒全档 Triton MoE Autotune（修 M=64..512 填零 + 调优 4K/8K/16K）
/opt/sglang-venv/bin/python /opt/sglang_a100/autotune_moe_v10.py

# 5) 【防再次容器重置！】立刻把完整环境+真 FA2+V10 补丁备份进持久化 /data（仅 ~4.5 GB / 30 GB）
bash /opt/sglang_a100/snapshot_to_data.sh
```
> 若后续任何时候容器再次被重置，只需 1 行命令即可 <60s 恢复全部环境与 FA2（零重编）：
> `bash /data/a100_qwen4_snapshot/bootstrap_from_data.sh`

### Phase 1（Boot 1）：W8A8 + FP8 KV + 真 FA2 + 1M 满血基线验收
```bash
# Step A: 先无 MTP 启动录一次黄金等价基线
ALG=none TAG=v10_nomtp bash /opt/sglang_a100/serve_v10_fp8_baseline.sh
/opt/sglang-venv/bin/python /opt/sglang_a100/verify_mtp_equiv.py --mode record --out /opt/logs/mtp_equiv_gold.json
# （顺手测真无 MTP 单流 A1 + 16 项质量 no-MTP 参考）

# Step B: 正式开 MTP (3,4) 启动，自动过 6 项硬熔断门（不通过立刻停！）
bash /opt/sglang_a100/serve_v10_fp8_baseline.sh

# Step C: 按顺序过全部 Tier 1 + 成绩单 + Profiler + QAPI
/opt/sglang-venv/bin/python /opt/sglang_a100/verify_mtp_equiv.py --mode check --gold /opt/logs/mtp_equiv_gold.json
/opt/sglang-venv/bin/python /opt/sglang_a100/run_quality_16.py
/opt/sglang-venv/bin/python /opt/sglang_a100/multimodal_verify.py
# 四档双冷启 0/0 + 3 份 Profiler（BS1 / MTP / 8K）
/opt/sglang-venv/bin/python /opt/sglang_a100/bench_v10_all.py --concurrencies 4,8,16 --out /opt/logs/bench_v10_fp8.json
bash /opt/sglang_a100/start_qapi.sh
/opt/sglang-venv/bin/python /opt/sglang_a100/verify_qapi_public.py
```

### Phase 2（Boot 2–3）：SM80 FP4 KV + Humming + C32/C48 + MTP 4/5 + 2M 冲顶
- 根据 `probe_humming_sm80.py` 与 `probe_fp4_kv_sm80.py` 实测结果切换：
  - 若 Humming W8A8 在大 M 快 ≥15% 且 `det==0` → `HUMMING=w8a8`，否则 `HUMMING=off`；
  - 以 **FP4 KV** 启动 `serve_v10_peak_fp4.sh`（先测 **1M + C32/C48 高并发冲顶**，再测 `STEPS=4/5` 与 **2M 上下文池**）；
  - **严格定档**：仅当 Tier 1 全部零妥协全绿，且 3 次中位数不退化（`>= 98%` Phase 1）或并发/上下文显著突破，才冻结为终版；否则锁定 Phase 1 FP8 终版。
- 最后刷新 `/data/a100_qwen4_snapshot/`，复验 `verify_qapi_public.py`，交付单配置全证据最终成绩单 `Qwen4_A100_V10_FINAL.md`。
