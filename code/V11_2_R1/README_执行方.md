# V11.2 R1 — 执行方说明（照做，不需要判断）

## 这一轮做什么
在已启动的 v6best 基线上，**全自动**逐项 A/B，每项都必须通过严格 MTP 等价门（`verify_mtp_equiv.py`，逐 token 全等）才保留：

| # | 实验 | 改动 | 看什么 |
|---|---|---|---|
| 1 | nomtp | `ALG=none` | 录等价门金标；A1；1K/4K/8K/32K Prefill |
| 2 | mtp_old | v6best 原样 | 基线 A2、C4、C16、accept |
| 3 | mtp_new | 换官方 `c93e56b` MTP 权重（31 张量已确认不同） | accept、A2；不更快或不等价→自动 `--rollback` |
| 4 | wide45 / wide56 | `STEPS=4 DRAFT=5` / `STEPS=5 DRAFT=6` + `ALLOW_WIDE_DRAFT=1` | 突破 v6 的 DRAFT≤4 上限 |
| 5 | idxshare | `MTP_INDEX_SHARE=1` | A2 |
| 6 | postverify | `EAGLE_POST_VERIFY_GRAPH=1` | A2 |
| 7 | mamba24 | `MAMBA=24` | C16（不得被钳、KV≥1M） |
| 8 | cpp8k | `CPP=8192 MPT=8192` | 8K Prefill，且 1M 必须通过 |
| 8b | humming | 蚂蚁 Humming 0.1.20 正式适配（M≥9 走 Humming），`QWEN4_MOE_HUMMING=w8a8` 起服务 | 8K/32K Prefill ≥+5%、C16/单流不退、等价门通过、日志 SMOKE PASS 且无运行期回退才保留；否则自动恢复原适配文件 |
| 9 | final | 以上保留项组合 | 复测 + 1M + 16 题质量；质量不是 16/16 自动退回 v6best |

全部结束后，最优配置会**保持运行**（端口 30000），可直接接 QAPI。

## 步骤
1. 上传整个目录到 Pod：
   ```bash
   scp -r DELTA_V11_2_R1_20261209 <POD>:/root/
   ```
2. 启动（后台运行，约 2–3 小时，会多次重启服务，期间服务不可用）：
   ```bash
   bash /root/DELTA_V11_2_R1_20261209/RUN_R1.sh
   ```
3. 看进度：`tail -f /opt/logs/r1_driver_console.log`
   结束标志：末尾出现 `R1_RESULTS_TGZ=/opt/logs/v11_2_r1_results_<时间>.tar.gz`
4. 把这个 `tar.gz` 传回本地 `Downloads`。完事。

## 规则
- **不许改**任何测试、容差、内核、已安装文件；任何一步失败脚本会自己记录并继续。
- 不需要中途汇报或请示；跑挂了也只需把 `/opt/logs/r1_*` 目录和 `r1_driver_console.log` 一起传回。
- 想跳过两次 1M（各约 4–5 分钟）：`R1_SKIP_1M=1 bash /root/DELTA_V11_2_R1_20261209/RUN_R1.sh`
- 中途要停：`pkill -f run_r1.py`，然后 `bash /opt/sglang_a100/serve_v6best_on_v11.sh` 恢复基线。
- MTP 权重若已换且需手动回滚：`/opt/sglang-venv/bin/python /opt/sglang_a100/update_mtp_weights_v11_1.py --rollback`

## 前提（Pod 当前状态，已由脚本自检）
`verify_mtp_equiv.py` / `bench_v10_all.py` 已带 admin 鉴权头、`update_mtp_weights_v11_1.py` 已带 UA（GLM 第 1/2 轮批准改动 5、10）。

## Humming 说明
- 会把 `site-packages/sglang/srt/models/qwen4_humming_moe.py` 换成 V11.2 适配版（原版 sha `570ef6f7…283d` 才会换，备份为 `.bak.v112r1`）。
  新版在不设 `QWEN4_HUMMING_CC / QWEN4_HUMMING_TIER` 时行为与原版完全一致。不保留时脚本自动换回。
- 手动恢复：`cp -f /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_humming_moe.py.bak.v112r1 /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_humming_moe.py`

