# ZB1_ITER_01 逐任务操作手册

通用约定（所有任务都适用）：
- 包目录 `Z=/data/zb1/ITER_01`，Python 解释器 `PY=/opt/sglang-venv/bin/python`。
- **每个任务开始前**执行 `$PY $Z/bin/zb1_result.py start T##`；**结束时**执行 `zb1_result.py end T## <DONE|FAILED|BLOCKED> ...`。
- 带 `runs` 的任务一律用 `bash $Z/bin/eval_profile.sh <档名> <级别>` 来跑。这个脚本无论成败都会写 summary，跑完直接 `end T## DONE` 即可，指标会自动汇总进去。只有脚本本身执行不了时，才记 FAILED。
- 任务失败时：`zb1_result.py end T## FAILED --attempts 2 --error-file <日志> --note "<原因>"`。
- 依赖的任务失败时：`zb1_result.py end T## BLOCKED --blocked-by T##`。
- 每个补丁任务（T10/T11/T15/T23）跑完后，**不论结果好坏，都不要卸载补丁**。补丁默认是关闭的，只有对应档位的环境变量打开时才生效。
- 只要发现 `serve_zb1.sh` 输出 `[FATAL] loop2 未生效`，先执行一次 `bash $Z/bin/serve_zb1.sh base`。如果 base 也起不来，执行 `bash $Z/bin/restore.sh`，然后接着做下一个任务。

---

## S0 安全与工具链（约 1 小时）

### T00 预检（≤15 分钟）
```bash
mkdir -p /data/zb1/results/ITER_01 && cd $Z && sha256sum -c MANIFEST.sha256 --quiet && echo PKG_OK
$PY $Z/bin/zb1_result.py start T00
bash $Z/bin/preflight.sh
$PY $Z/bin/zb1_result.py end T00 DONE --metrics-json /data/zb1/results/ITER_01/preflight/metrics.json
```
检查 `preflight/metrics.json` 里的三项，把结论写进 notes：
- `flag_ple_offload_backend`：如果是 false，到 `ple_flags` 里找实际的参数名，按这个名字修改 `profiles/plefile.env` 和 `profiles/ctx*.env` 里的 `PLE_ARGS`。
- `reasoning_parsers`：如果里面没有 `qwen4`，按实际名称修改 `profiles/parser4.env`；完全没有对应项时，T24 记为 FAILED。
- `flag_speculative_token_map`：如果是 false，T18 的两档会启动失败。照常跑，记为 BROKEN 即可。

### T01 快照 + 恢复演练（≤25 分钟，必须 DONE）
```bash
bash $Z/bin/snapshot.sh
$PY $Z/bin/zb1_result.py end T01 DONE --metrics-json /data/zb1/results/ITER_01/snap/metrics.json
```
`drill_mismatch` 必须为 0。不为 0 就再跑一次；还不为 0，**整轮停止**，把 `drill_mismatch.txt` 交回。只有这种情况允许中止。

### T02 看门狗（≤5 分钟，必须 DONE）
```bash
setsid nohup $PY $Z/bin/watchdog.py >/dev/null 2>&1 &
sleep 12; tail -3 /data/zb1/results/ITER_01/watchdog/watchdog.log
$PY $Z/bin/zb1_result.py end T02 DONE --metric watchdog_pid=$(cat /data/zb1/watchdog.pid)
```
之后每做完一个任务，执行一次 `pgrep -f watchdog.py`。看门狗不在了就重新拉起，并在 notes 里记一笔。

### T03 nvcc 13.0（≤40 分钟）
```bash
bash $Z/bin/install_nvcc.sh
$PY $Z/bin/zb1_result.py end T03 DONE --metrics-json /data/zb1/results/ITER_01/toolchain/metrics.json
```
输出里必须有 `CPP_EXT_OK`，否则记 FAILED。T03 失败时，T04、T10、T11 记为 BLOCKED。

### T04 后台构建真 FA2（≤150 分钟，后台跑，不占 GPU）
```bash
$PY $Z/bin/zb1_result.py start T04
setsid nohup bash $Z/bin/build_fa2.sh >/dev/null 2>&1 &
```
**不用等它**，直接往下做。CPU 核数（T00 的 `nproc`）小于 16 时，T05 要等构建结束后才能开始，T06–T08 可以和构建并行。构建结束的标志是 `toolchain/fa2_build.log` 末尾出现 `FA2_BUILD_DONE`。之后执行：
`zb1_result.py end T04 DONE --metrics-json /data/zb1/results/ITER_01/toolchain/fa2_build.json`。如果 `ok=0`，记 FAILED，error-file 用 fa2_build.log。

---

## S1 基线（约 1 小时）

### T05 语料 + 生产原样基线（≤60 分钟）
```bash
$PY $Z/bin/zb1_result.py start T05
$PY $Z/bin/build_corpus.py
bash $Z/bin/eval_profile.sh base full
$PY $Z/bin/zb1_result.py end T05 DONE
```

### T06 KL 参考档（≤30 分钟）
```bash
bash $Z/bin/eval_profile.sh ref kl
bash $Z/bin/rekl.sh                 # 给 base 补算 KL 并重新汇总
$PY $Z/bin/zb1_result.py end T06 DONE --note "base dNLL=$(jq .dnll /data/zb1/results/ITER_01/runs/base/kl_vs_ref.json) top1=$(jq .top1_agree /data/zb1/results/ITER_01/runs/base/kl_vs_ref.json)"
```

---

## S2 让历史魔改真正生效（约 4 小时）

### T07 修 slow tokenizer（≤30 分钟）
```bash
$PY $Z/bin/tokfix.py
bash $Z/bin/eval_profile.sh tokfix quick
$PY $Z/bin/zb1_result.py end T07 DONE --metrics-json /data/zb1/results/ITER_01/tokenizer/metrics.json
```
`tokfix.py` 只有在新旧编码逐 token 完全一致时才会替换文件。如果 tokfix 的 verdict 是 BROKEN 或 QUALITY_REGRESSION，就把 `/data/zb1/cache/tok_backup/tokenizer.json` 拷回模型目录，并在 notes 里写明。

### T08 补齐缺失 MoE 配置（≤60 分钟）
```bash
$PY $Z/bin/moe_cfg_fix.py /data/zb1/logs/sglang_base.log
bash $Z/bin/eval_profile.sh moecfg quick
# ZB1.1：不是 WIN 就回滚复制的配置（它们是常驻改动，会带坏后面所有 base）
[ "$(jq -r .verdict /data/zb1/results/ITER_01/runs/moecfg/summary.json)" = WIN ] || $PY $Z/bin/moe_cfg_fix.py --revert
$PY $Z/bin/zb1_result.py end T08 DONE --metrics-json /data/zb1/results/ITER_01/moecfg/metrics.json
```

### T09 安装真 FA2 并评估（≤40 分钟；T04 FAILED 时记 BLOCKED）
```bash
bash $Z/bin/install_fa2.sh          # 输出必须有 FA2_REAL_OK
bash $Z/bin/eval_profile.sh fa2 quick
```
- 如果 fa2 的 verdict 是 BROKEN、QUALITY_REGRESSION 或 NOT_ACTIVE：执行 `bash $Z/bin/install_fa2.sh --revert`，并在 notes 里写明。
- 否则保留真 FA2。

**然后重建基线**（因为 T07–T09 的改动会一直保留）：
```bash
cp -r /data/zb1/results/ITER_01/runs/base /data/zb1/results/ITER_01/runs/base0   # base0 = 生产原样，永久保留
bash $Z/bin/eval_profile.sh base full && bash $Z/bin/rekl.sh
$PY $Z/bin/zb1_result.py end T09 DONE --metrics-json /data/zb1/results/ITER_01/toolchain/fa2_verify.json
```
从这里开始，所有 `vs_base` 都是和新 base 比。

### T10 dp4a MoE 小 M 快路径（≤50 分钟）
```bash
bash $Z/patches/apply.sh dp4a        # 编译 .so、安装胶水代码、离线数值自检，输出必须有 DP4A_SELFTEST_OK
bash $Z/bin/eval_profile.sh dp4a quick
$PY $Z/bin/zb1_result.py end T10 DONE
```
自检失败时记 FAILED（error-file 用 `patches_applied/dp4a.txt`），这一档不用跑。

### T11 HC v2 CUDA kernel（≤60 分钟）
```bash
bash $Z/patches/apply.sh hc2         # 必须输出 HC2_SELFTEST_OK，microbench/hc2.json 里有新旧耗时
bash $Z/bin/eval_profile.sh hc2 quick
$PY $Z/bin/zb1_result.py end T11 DONE
```

### T12 shared experts fusion（≤20 分钟）
`bash $Z/bin/eval_profile.sh sef quick` → `end T12 DONE`

### T13 prefill CUDA graph（≤20 分钟）
`bash $Z/bin/eval_profile.sh pgraph quick` → `end T13 DONE`

### T14 fast_int8 TIER 0/1/2（≤45 分钟）
依次执行 `eval_profile.sh tier0 quick`、`tier1 quick`、`tier2 quick`，然后 `end T14 DONE`。
三档的 dNLL 加上 base（TIER 3）的 dNLL，就能回答“降智是不是 TIER=3 造成的”。把四个 dNLL 写进 notes。

### T15 Humming MoE 接入（≤60 分钟；humming 档全部 MoE 层走 Humming w8a8，并释放原 INT8 权重）
```bash
bash $Z/patches/apply.sh humming     # 必须输出 HUMMING_SELFTEST_OK（否则 FAILED）
bash $Z/bin/eval_profile.sh humming quick
```

### T16 W4A8 专家（≤25 分钟）
`eval_profile.sh w4a8 quick` → `end T16 DONE`。数值漂移看 summary 里的 kl。

### T17 FP4 KV（≤30 分钟；T09 回退或失败时记 BLOCKED）
`eval_profile.sh fp4kv quick` → `end T17 DONE`。在 notes 里记 launch.json 的 `kv_tokens`，和 base 对比。

---

## S3 投机与并发（约 2 小时）

### T18 FR-Spec 热词表（≤50 分钟）
```bash
bash $Z/bin/serve_zb1.sh base && $PY $Z/bin/build_tokmap.py
bash $Z/bin/eval_profile.sh tokmap16k quick
bash $Z/bin/eval_profile.sh tokmap32k quick
$PY $Z/bin/zb1_result.py end T18 DONE --metrics-json /data/zb1/results/ITER_01/tokmap/metrics.json
```

### T19 投机配置扫描（≤60 分钟）
依次执行 `s2d3`、`s4d5`、`s5d6`、`s6d7`、`k2s3d6`，每档都是 quick，然后 `end T19 DONE`。

### T20 并发上限（≤30 分钟）
依次执行 `mrr24`、`mrr32`（quick），然后 `end T20 DONE`。启动日志里如果出现 `capped to`，原样记进 notes。

---

## S4 显存、prefill、容量（约 2.5 小时）

### T21 PLE 放 NVMe（≤50 分钟）
```bash
bash $Z/bin/eval_profile.sh plefile full
```
判定规则是“不许掉速”：**只有 verdict 为 WIN 或 NEUTRAL 才算可用**（任何一项 headline 掉速超过 1% 都不行）。
在 notes 里记三样：`launch.json` 的 `avail_gpu_gb`（对比 base，腾出了多少显存）、`kv_tokens`、各项 headline 的 vs_base。

### T22 chunk 8K/16K（≤30 分钟）
依次执行 `cpp8k`、`cpp16k`（quick），然后 `end T22 DONE`。

### T23 多轮增量 prefill 剖析（≤60 分钟）
说明：V6 的零拷贝 paged prefill 已在生产里默认开启，本任务不打代码补丁，而是剖析增量 prefill 的真实耗时构成（给 ZB2 写 kernel 用），再用 mtprefill 档关掉零拷贝做对照。
```bash
bash $Z/patches/apply.sh mtprefill   # 用 profiler 录一次“20K 历史 + 追加 700 token”的增量 prefill，写 profile/mtprefill_before.json
bash $Z/bin/eval_profile.sh mtprefill quick
```

### T24 parser（≤20 分钟）
```bash
bash $Z/bin/serve_zb1.sh base && $PY $Z/bin/parser_test.py --label qwen3
# 只有 T00 的 reasoning_parsers 里有 qwen4 时才测 qwen4 档；没有就在 notes 写“引擎无 qwen4 parser”
grep -q qwen4 /data/zb1/results/ITER_01/preflight/help.txt && bash $Z/bin/eval_profile.sh parser4 quick && $PY $Z/bin/parser_test.py --label qwen4
$PY $Z/bin/zb1_result.py end T24 DONE --metric qwen3_ok=$(jq .qwen3.ok /data/zb1/results/ITER_01/parser/report.json)
```

### T25 decode 每步耗时拆解（≤45 分钟）
```bash
bash $Z/bin/serve_zb1.sh prof
$PY $Z/bin/profile_decode.py --conc 1 --label base
$PY $Z/bin/profile_decode.py --conc 16 --label base
$PY $Z/bin/zb1_result.py end T25 DONE
```
这是 ZB2 写 kernel 的依据，一定要拿到。如果 `/start_profile` 返回 404 或 400，把 `--help | grep -i profil` 的输出记进 notes，然后记 FAILED。

### T26 上下文容量（≤45 分钟）
依次执行 `ctx1m`、`ctx1500k`、`ctx2m`，级别都是 cap，然后 `end T26 DONE`。如果 T21 不可用，先按 ctx 档文件里的注释修改 `PLE_ARGS`，再跑。

---

### T30 QSA decode 走 Triton（FA2 替代，≤30 分钟；必须在 T27/T28 之前做）
FA2 源码编不出来时，QSA 稀疏层 decode 仍在用 SDPA 冒充的 shim。SGLang 自带一个 Triton packed decode kernel（原来只给 ROCm 用），这里让 CUDA 也能走它。默认关闭，只有 qsatriton 档打开。
```bash
bash $Z/patches/apply.sh qsatriton   # 输出必须有 QSATRITON_APPLIED（或 already applied）
bash $Z/bin/eval_profile.sh qsatriton quick
$PY $Z/bin/zb1_result.py end T30 DONE
```

## S5 网关（≤60 分钟）

### T27 QAPI 定点优化版（Go 原源码，保留全部接口与行为）
改动清单见 `qapi/src/zb1_fast.go` 文件头和 `main_zh.go` 里的 “ZB1：” 注释。`go test` 里包含新旧规范化链的逐项等价测试，必须全部通过才会生成二进制。
```bash
bash $Z/qapi/deploy.sh build      # 找 Go（Pod 已有 → 下载+校验 → 都不行就自己装 ≥1.22 的 Go 后用 ZB1_GO=路径 重跑）→ gofmt → go vet（只记录）→ go test → go build；输出必须有 QAPI_BUILD_OK
bash $Z/qapi/deploy.sh test       # 新版用旧进程原参数在 18081 启动（只改 -max-slots 128、-max-body-parallel 64），A/B 写 qapi/ab.json
bash $Z/qapi/deploy.sh cutover    # 只有 pass=true 才原子替换 /data/qapi/qapi_zh 并在原端口重启；不健康自动回滚
$PY $Z/bin/zb1_result.py end T27 DONE --metrics-json /data/zb1/results/ITER_01/qapi/metrics.json
```
- 找不到 Go：执行 agent 自己装一个 ≥go1.22 的 Go（apt / conda / 官方 tar 均可），然后 `ZB1_GO=/路径/go bash $Z/qapi/deploy.sh build`。
- build 失败：T27 记 FAILED（error-file 用 `qapi/go_test.txt` 或 `qapi/go_build.txt`），旧网关保持不动。
- 切换后公网自检：`curl -s https://<GATEWAY_HOST>/healthz` 返回 200 或 401 即正常（在 notes 里记录）。
- Pod 重启后用 `/data/zb1/qapi/run_prod.sh` 拉起网关。旧的 `start_gateway_loop2.sh` 仍带 `-max-slots 16`，不要再用。
- **禁止** `pkill -f`（会把 ssh 和 agent 会话一起杀掉），脚本里只用 `pgrep -x` 加精确 pid。

---

## S6 收尾（≤2 小时，T28 必须 DONE）

### T28 组合 final 档、全量 bench、浸泡、上线
```bash
bash $Z/bin/final_driver.sh                    # 自动逐个尝试候选，选出 final 并以 full 级别评测
$PY $Z/bin/soak.py                             # 30 分钟 C16 混合负载
$PY $Z/bin/zb1_result.py end T28 DONE --metric final_profile=$(head -1 /data/zb1/results/ITER_01/final/final.env | tr ' ' '_') --metrics-json /data/zb1/results/ITER_01/final/soak_metrics.json
```
- 如果 `final_driver.sh` 返回 NO_CANDIDATE_ACCEPTED：执行 `bash $Z/bin/restore.sh`，用 base 上线，T28 仍然记 DONE，并在 notes 里写明。
- 浸泡期间如果出现 `soak_errors>0` 或 `oom_kill>0`：如实记录。如果错误率超过 1%，执行 `cp /data/zb1/final_candidates/cand_<下一个>.env /data/zb1/final.env && bash $Z/bin/eval_profile.sh final full`，然后再浸泡一次。
- **结束时生产必须是 final 档，并且健康**。

### T29 打结果包
```bash
bash $Z/bin/pack_result.sh
$PY $Z/bin/zb1_result.py end T29 DONE --metrics-json /data/zb1/results/ITER_01/pack_metrics.json
bash $Z/bin/pack_result.sh            # 再打一次，让 T29.json 也进包
$PY $Z/bin/zb1_check.py               # 必须输出 ZB1_ITER_01 COMPLETE
```
