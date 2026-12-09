# ZB1.2 最终交接书（总控 AI 写给执行 agent，2026-12-10 04:40）

> **这是总控短期内最后一次更新。** 这轮之后，结果不会再交给总控审，**由你自己按本文的规则验证、取舍、收尾，然后把结果交给用户**。
> 本文是 v1.2 系列的唯一权威说明，优先级：本文 > CHANGES_1_2_1.md > CHANGES_1_2.md > TASKS.md。冲突时以本文为准。

---

## 0. 一页纸：你要做什么

1. 换上本包（§1），先跑 `bin/zb1_check.py` 之外的完整性校验。
2. 把 §3 的插入任务按顺序跑完，每项按 §4 的规则自己判定**保留 / 撤回**。
3. 跑 T28（§5）组合最终配置并浸泡，确认生产健康。
4. 跑 T29 打结果包，`zb1_check.py` 必须输出 `ZB1_ITER_01 COMPLETE`。
5. 按 §8 的模板写一份**给用户看的总结**（中文、人话、带数字），连同结果包一起交给用户。

**你判断不了、规则里也没写的情况：一律选“保守”——撤回改动、保持现状、写清楚原因交给用户。不要为了结果好看去改判定、改阈值、改脚本。**

---

## 1. 换包

```bash
cd /data/zb1 && rm -rf _new && mkdir _new && tar -xzf ZB1_ITER_01_v1_2_final.tar.gz -C _new
cd _new/ZB1_ITER_01 && sha256sum -c MANIFEST.sha256 --quiet && echo PKG_OK   # 必须 PKG_OK
# 等当前这一档跑完（不要打断正在跑的 eval），再：
mv /data/zb1/ITER_01 /data/zb1/ITER_01_old_v12 && mv /data/zb1/_new/ZB1_ITER_01 /data/zb1/ITER_01
```
- 你之前**在包外改过的 `serve_zb1.sh`（admin key）以本包为准**，本包已正式包含这个改动（`ZB1_ADMIN=1` 门控）。不要再拷回你的版本，否则 MANIFEST 不过、T29 检查不过。
- 结果目录 `/data/zb1/results/ITER_01/` **不动**，之前所有数据保留。

---

## 2. 本系列已经确认的事实（判断时用，不要再怀疑）

| 事实 | 来源 |
|---|---|
| 生产 SGLang 有 QSA pending ring 步长不一致的 bug（backend 按 4，其他文件按 16）。v1.2 的 `zb12ring` 已修，并已打在生产上（你回报 `zb1_active_markers: ["zb12ring"]`） | 源码对比 |
| **qsatriton 是本轮最大赢家**：c1 +22%（201 t/s）、C16 +34%（1,049 t/s），dNLL 不变 | T30 |
| 同一配置测两次，c1 差 ±10%、C16 ±5%。**1% 以内的升降全是噪声** | base0 / base / final_cand_1 |
| PLE 放 NVMe：GPU 支持（属性 88=1，开源驱动，HMM）。卡点是 PLE gather kernel 用了 sm_80 不支持的 fp8e4nv，`plefp8` 补丁修。PLE 离开显存后可用显存 3.5GB → **24GB** | 取证包 |
| 降智不是 TIER=3 土法 INT8 造成的（TIER0–3 dNLL 都 <0.003） | T14 |
| 树形草稿（topk=2）与 QSA、replayssm 都不兼容，**永久判死** | 源码 |
| HC INT8 有害，**永久关闭**；确定性推理**不开**（用户决定） | 历史 |
| 引擎没有 qwen4 parser；用 `qwen3` / `qwen3_coder`，三项功能全过 | T24 |
| QAPI 新网关已切换上线，A/B 通过，大请求体错误 8 → 0，`effort:none` 已修 | T27 |
| HC v2 端到端更慢（LOSS），**不上线**；它 microbench 里“旧 kernel 0.09µs”是测法 bug，别引用 | T11 |

---

## 3. 插入任务（T28 之前按顺序做完）

```bash
Z=/data/zb1/ITER_01; R=/data/zb1/results/ITER_01; PY=/opt/sglang-venv/bin/python
```

| 步 | 命令 | 记到 | 预计 |
|---|---|---|---|
| 3.0 | 确认 v1.2 部分已完成：zb12ring 已打、新 base 已测、旧 base 存为 `runs/base_pre_zb12`。**没做完就先按 CHANGES_1_2.md 第 1–6 步做完** | — | — |
| 3.1 | **R1 验收**（见 §4.1）：对比 `runs/base` 与 `runs/base_pre_zb12` | T05 notes | 5 分钟 |
| 3.2 | 后台启动 FA2（低优先级）：`nice -n 19 env MAX_JOBS=1 bash $Z/bin/build_fa2.sh > /data/zb1/logs/fa2_v121.log 2>&1 &` | T04 | 后台数小时 |
| 3.3 | `bash $Z/patches/apply.sh plefp8` → `bash $Z/bin/eval_profile.sh plefile full` | T21 | 40 分钟 |
| 3.4 | plefile 能起来：`for t in ctx1m ctx1500k ctx2m; do bash $Z/bin/eval_profile.sh $t cap; done`，再 `eval_profile.sh mrr32ple quick`。起不来：这四档记 BLOCKED，写 `diag/plefile.md` | T26、T31 | 60 分钟 |
| 3.5 | `bash $Z/patches/apply.sh dp4a && bash $Z/bin/eval_profile.sh dp4a quick` | T10 | 20 分钟 |
| 3.6 | `$PY $Z/bin/tokfix.py && bash $Z/bin/eval_profile.sh tokfix quick` | T07 | 15 分钟 |
| 3.7 | `$PY $Z/bin/draft_moe_cfg.py install && bash $Z/bin/eval_profile.sh draftcfg quick` | T31 | 15 分钟 |
| 3.8 | `bash $Z/bin/eval_profile.sh mtr64 quick; bash $Z/bin/eval_profile.sh mtrlazy quick` | T31 | 30 分钟 |
| 3.9 | profiler：`bash $Z/bin/serve_zb1.sh prof && $PY $Z/bin/profile_decode.py --conc 1 --label base && $PY $Z/bin/profile_decode.py --conc 16 --label base`。**跑完删 `/data/zb1/prof/` 下的原始 trace**（/data 只剩约 22GB），只留 `profile/*.json` | T25 | 20 分钟 |
| 3.10 | `bash $Z/bin/rekl.sh`（按新噪声阈值重判所有档） | — | 5 分钟 |

每步做完照常 `zb1_result.py end T## <状态> --attempts N`。同一任务多次结果，以**最后一次**为准，前面的保留在 `__tryN` 目录里。

---

## 4. 自己判定的规则（没有总控审了，严格照这个来）

### 4.0 通用规则
- **质量红线**（任一不满足就撤回，不管多快）：`dnll_vs_base ≤ 0.01`、`top1_vs_base_pp ≥ −1`、`sc_agree_vs_base_pp ≥ −1`，且 bench `error_count ≤ 3`、生效审计 `active=true`。
- **速度**：用 `summarize.py` 的 verdict（已是按噪声定的阈值）。只有 **WIN** 才算赢。`MIXED/NEUTRAL/LOSS` 都不算赢。
- **复测**：一项被判 WIN、而且要进最终配置时，**再跑一次同级别 eval 确认**。两次都 WIN 才保留；一次 WIN 一次不是，按“不是”处理。
- **常驻改动**（装到文件系统里、跟着所有档走的）不赢就必须撤回，否则会污染后面所有对比和最终上线：

| 常驻改动 | 保留条件 | 撤回命令 |
|---|---|---|
| zb12ring（生产 bug 修复） | 见 §4.1 | `$PY $Z/patches/zb12_patch.py ring --revert` |
| plefp8 | 只影响 PLE 卸载路径，对其他档无影响，可一直保留 | `$PY $Z/patches/zb12_patch.py plefp8 --revert` |
| tokfix（fast tokenizer） | 逐 token 一致已在脚本里强制检查过；verdict 只要不是 `LOSS/QUALITY_REGRESSION/BROKEN` 就保留（它省的是 CPU，bench 上多半是 NEUTRAL） | `$PY $Z/bin/tokfix.py --revert` |
| draft_moe_cfg | 必须 WIN（复测两次） | `$PY $Z/bin/draft_moe_cfg.py --revert` |
| dp4a / humming / w4a8 / tokmaphead 的源码补丁 | 只在对应档用环境变量打开，默认关；不赢就不进最终配置即可，补丁可留 | 各自 `--revert` 或 `restore.sh` |

### 4.1 zb12ring 验收（最重要）
这是修生产 bug，**默认保留**。只有下面任一情况才撤回：
- 新 base 起不来，或 bench `error_count > 3`；
- 新 base 对比 `base_pre_zb12`：`selfcons.sc_argmax_agree` 下降超过 1pp，或 `kl_vs_ref.dnll` 上升超过 0.005；
- 新 base 的 c1 或 C16 比 `base_pre_zb12` 低超过噪声阈值（c1 8%、C16 5%），而且复测一次仍然低。

撤回后：重测 base full + rekl，写 `diag/zb12ring.md`（数字原样贴），s4d5/s5d6/s6d7 记 BLOCKED。

### 4.2 PLE（plefile、ctx*、mrr32ple）
- **用户硬要求：PLE 放 NVMe 不许掉速。** plefile 的 verdict 必须是 WIN 或 NEUTRAL，并且 c1、C16、prefill 各项都不能低于噪声阈值；否则不进最终配置（compose 已按这个写）。
- ctx 档只看能不能起（FITS/NOFIT），不看速度；但最终选上下文时**只能选 plefile 合格时的 ctx**。
- **绝对禁止** `SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1`；**绝对禁止**把表放 `/data`。
- 已知风险：表 20.5GB > 主机内存 16GiB，page cache 装不下，并发时可能掉速。这是正常的测试结论，如实记录即可。

### 4.3 草稿 token 5–7（s4d5/s5d6/s6d7）
- 这几档放开了 QSA 草稿上限，正确性只靠 KL/selfcons 兜底。**任何一档质量红线不过 → 该档判失败，不得进最终配置**，并在 notes 写清。
- 能起来且 WIN 的，compose 会自动取其中最好的一档。

### 4.4 多轮缓存（mtr64 / mtrlazy）
- 主要看 `mt_ttft_t2_s`（第 2 轮首字）。它是 LOWER 更好的指标，噪声阈值 15%。
- 显存会多用一些，`avail_gpu_gb < 2` 的不准选。

---

## 5. T28 最终配置

```bash
$PY $Z/bin/compose_final.py   # 先看 compose.json：chosen 里必须有 qsatriton（除非它这次复测掉出 WIN，那就写清原因）
bash $Z/bin/final_driver.sh && $PY $Z/bin/soak.py
```
上线前自查清单（全部满足才算 T28 DONE）：
1. `runs/final/active.json`：`active=true`，`zb1_active_markers` 里有 `zb12ring`（除非已撤回）和 `qsatriton`（除非已排除）。
2. final 的 c1、C16 **不低于 base 超过噪声阈值**；质量红线全过。不满足就按 TASKS 用下一个候选，全不行就 `restore.sh` 回 base 上线。
3. 浸泡 30 分钟：`soak_errors` 错误率 ≤ 1%、`oom_kill=0`。
4. 生产 `127.0.0.1:30000/health` = 200；QAPI（18080）走公网完整请求一次成功（开思考、关思考、工具调用、图片 base64 各一次）。
5. `loop2` 生效：日志里 `installed: K=2` 和 `expanded 40 physical layers -> 56 virtual layers` 都在。

---

## 6. 全程纪律（违反任何一条，本轮作废）
- **OOM**：看门狗一直开着；只看 `anon` 和 `oom_kill`，不看 `memory.current`。下载、编译、推理不要三样同时进行；FA2 后台编译只能 `MAX_JOBS=1`。
- **不准**：改 `bin/ patches/ qapi/ profiles/base.env`（参数级问题按 `ZB1_AGENT_DIAG_RULES.md` 新建 `_fixN` 档）；`pkill -f`；杀 sshd / cloudflared / 控制隧道；开确定性推理；开 HC INT8；动 `/opt/models` 权重和 adapter。
- **不准删、不准覆盖任何原始日志**。重跑前目录改名 `__tryN`。
- **不准在任何文件、日志、聊天、给用户的总结里出现密钥、token、admin key**。打结果包前跑一遍：
  `grep -rlE 'sk-[A-Za-z0-9_-]{16,}|BEGIN [A-Z ]*PRIVATE KEY|eyJ[A-Za-z0-9_-]{40,}|gh[pousr]_[A-Za-z0-9]{30,}' <打包目录>`，命中的文件删掉或打码。
- 回不去的状态：立刻 `bash $Z/bin/restore.sh`，恢复后继续下一项。

---

## 7. 结果包必须包含（T29）
- `/data/zb1/results/ITER_01/` 全部（含所有 `__tryN`、`diag/`、`profile/`、`tokenizer/report.json`、`microbench/`、`patches_applied/`）
- 所有 `.bak.zb12_*` 备份的**路径清单**（不用带文件本身）、`/data/zb1/cache/draft_moe_cfg.json`、`/data/zb1/final.env`、`compose.json`
- `diag/commands.log`：你手动执行过的每条命令（时间 | 命令 | 目的 | 结果）
- `zb1_check.py` 完整输出

---

## 8. 交给用户的总结（模板，中文，照填）

```
# 炸崩 1.2 结果
## 现在生产跑的是什么
- 引擎/模型/loop：……   最终配置里开了：……（逐项列）   上下文：……  并发：……
## 和本轮开始时的原生产（runs/base0）比（真实口径：chat 接口、开思考）
| 指标 | base0 | final | 变化 |  单流短 / 单流30K / C16 / C32 / 8K prefill / 128K prefill / 多轮第2轮首字 / 可用显存 / KV token
## 每一项的结论（一项一行）
| 项 | 结果（保留/撤回/失败/阻塞） | 关键数字 | 原因 |
  zb12ring / qsatriton / plefile / ctx1m~2m / mrr32ple / s4d5~s6d7 / tokmap / w4a8 / humming / dp4a / tokfix / draftcfg / mtr64 / mtrlazy / FA2 / FP4KV / hc2 / QAPI
## 撤回了什么、为什么
## 还没解决的问题（附证据路径）
## 待定项（用户 12/10 定的，没做）
- MTP/DFlash2 自蒸馏：需独占 GPU 数小时（停生产或另租卡）
- Strata 官方 loop 移植：需下载 Loop.safetensors（Pod 能上 hf-mirror）+ 临时恢复 Strata 单槽做对照，期间停生产
## 结果包：路径、大小、sha256
```
**写总结的要求**：只写事实和数字，每个数字能在结果包里找到出处；测出来不好的也要写；不要写“大幅提升”“完美”这类没有数字的话。

---

## 9. 已知的遗留（这轮不处理，写进总结即可）
- 草稿接受率 2.0–3.1（loop2 让草稿猜不准），根治靠自蒸馏（待定）。
- 现用 loop 是 yhfgyyf LoopUS，不是用户在 Strata 上验证过的那份（待定）。
- QAPI 对外模型名仍是 `qwen4-35b-a3b-ud-q4_k_xl-loop2`，与实际模型不符。**为了不打断现有客户端，这轮不改**，在总结里提醒用户自己决定。
- Cloudflare 连接器全落洛杉矶、跨洋大请求偶发卡顿：网络层问题，这轮不处理。
- 基础包：用户机器上 `ZB1_BASE_v1/` 目录已补齐并更新（见其 `history/supplement_v1_1/README.md`），打包由用户或下一个 AI 做。
