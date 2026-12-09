# 阅读账（2026-11-05，新接手 AI）

> 方法：用 read 工具整份读，长文件分段（OPS 450+450+381 行；IRON_RULES 300+233 行），
> 每段核对 totalLines 与已覆盖行数；不拿 grep 结果代替原文，不凭会话记忆。
> 本轮逐字读完 **34 份文档 / 7,529 行**；另有 pod 上的实时脚本与配置经控制通道完整读取。

## 一、已逐字读完（本地）

| 文件 | 行数 | 备注 |
|---|---:|---|
| HANDOVER_2026-11-05.md | 191 | 原 180 行；我追加 §14 后 191 |
| HANDOVER_2026-11-04.md | 174 | |
| TAKEOVER_2026-11-04.md | 199 | |
| handover/RULES.md | 523 | 全文 |
| handover/OPS.md | 1281 | 三段读完（1-450 / 451-900 / 901-1281） |
| handover/CHATBOX_FIX_2026-11-04.md | 411 | 全文 |
| handover/QWEN4.md | 1128 | 全文 |
| handover/QWEN4_DAY0_RUNBOOK.md | 208 | 全文 |
| handover/QWEN4_SWITCH.md | 119 | 全文 |
| ironrules-2026-10-30/IRON_RULES.md | 533 | 两段读完（1-300 / 301-533） |
| handover/BASELINE.md | 73 | |
| RECOVERY_NOW.md | 26 | |
| DELIVERY.md | 60 | |
| handover/BOOTSTRAP.md | 294 | |
| handover/FAILURES.md | 194 | |
| HANDOVER_FINAL.md | 142 | |
| handover/POSTMORTEM.md | 383 | 12 小时复盘全文 |
| handover/ALL_HISTORY_2026-10-30.md | 605 | 全文 |
| handover/HR_2026-10-30.md | 297 | |
| restore/README.md | 40 | |
| restore/xmin.py | 8 | |
| restore/ctl.sh | 29 | |
| restore/cfx.sh | 19 | |
| restore/cfrun.sh | 56 | |
| restore/agent_srv.py | 90 | |
| restore/diag.sh | 29 | |
| restore/chan_start.sh | 25 | |
| restore/kit/RUNBOOK.md | 192 | |
| restore/kit/deploy.env | 45 | |
| restore/kit/40_launch.sh | 67 | |
| restore/kit/50_qapi.sh | 41 | |
| tools/qwen4_check.sh | 36 | |
| tools/qwen4_watch.sh | 14 | |
| tools/qwen4_baseline.txt | 1 | |

合计：**7,529 行**（wc -l 实测）。

## 二、已完整读取的 pod 实时文件（经控制通道）

- 引擎：/opt/scripts/run_engine.sh、/data/scripts/run_engine_w8a8.sh、run_c390_int4_full_env.sh
- qapi：/data/scripts/run_qapi.sh、/data/qapi/main_zh.go 的 /tokenize 与 render 相关段
- 看护：watchdog_guard.sh、engine_guard.sh、qapi_guard.sh、tunnel_watchdog.sh
- 隧道：/data/scripts/cf_h2.yml、cf_quic.yml、启动进程 cmdline（token 已脱敏）
- 下载/安装：/data/tools/pdl.py、10_install.sh、dl_w8a8.sh、prep_w8a8.py
- 配置：/opt/models/coder390-w8a8/config.json 的 text_config 关键字段、index 中 visual 张量
- 日志：sglang.log、qapi.log、tunnel_watchdog.log、qapi_guard.log、进程树、端口、cgroup、GPU、磁盘

## 三、尚未逐字读（历史/研究类，列清单不隐瞒）

| 类别 | 文件 | 处理计划 |
|---|---|---|
| 旧交接 | handover/HANDOVER.md、HANDOVER_NOW_2026-10-30.md、POSTMORTEM_2026-10-26.md、RECOVERY.md、OPTIMIZATION_LOG.md、MATURE_PROXY_AUDIT.md | 待命轮次补读 |
| 旧铁律 | qwen38-speed/IRON_RULES.md 及 4 份 REFLECTION、RULES_2026-10-29、RESULTS_2026-10-29 | 待命轮次补读 |
| 旧审计 | ironrules-2026-10-30/READ_LEDGER.md、takeover-2026-10-29/（7 份） | 待命轮次补读 |
| 研究 | research/（INDEX、DEPLOYMENT_MASTER、A100 调查、Ornith/K2/Clover 6 份） | 与当前 Qwen4 无直接关系；待命轮次补读 |
| 源码 | qapi/main_zh.go（100KB）、main_zh.go.bak、warm.go、errors_zh.go、strip_test.go | 改 qapi 前必读；当前不改 |
| 套件 | deploy/kit、tools/、backup-2026-10-31/ 的脚本 | 与 restore/qwen4 套件重叠；用时再读 |
| 无关 | prompts/、out/、projects/rubiks/（前端小项目） | 非本任务 |

## 四、结论

- 与**当前生产、运维铁律、Qwen4 Day-0** 直接相关的文档已全部逐字读完；
- 未读部分是历史复盘/模型调研/旧套件，不影响当前判断；
- 任何需要引用细节的动作，仍按 RULES 的「现读」要求回原文核对。

## 五、第二轮补读（2026-11-05 03:40–04:00 UTC）

| 文件 | 行数 |
|---|---:|
| handover/HANDOVER.md | 199 |
| handover/HANDOVER_NOW_2026-10-30.md | 208 |
| handover/POSTMORTEM_2026-10-26.md | 215 |
| handover/RECOVERY.md | 59 |
| handover/OPTIMIZATION_LOG.md | 67 |
| handover/MATURE_PROXY_AUDIT.md | 89 |
| handover/RESULTS_2026-10-29_QWEN38_SPEED.md | 101 |
| handover/RULES_2026-10-29_QWEN38_SPEED.md | 89 |
| handover/REFLECT_2026-10-30_BASE_MODEL_ASSUMPTION.md | 87 |
| handover/REFLECT_2026-10-30_GOAL_MISSING_DOC_READ.md | 73 |
| handover/REFLECT_2026-10-30_GOAL_NOT_ARMED.md | 71 |
| handover/REFLECTION_2026-10-29_MISSING_REQUIREMENTS.md | 64 |
| takeover-2026-10-29/HANDOVER_2026-10-30.md | 121 |
| takeover-2026-10-29/STATE.md | 89 |
| takeover-2026-10-29/CODER390_REFLECTION.md | 101 |
| takeover-2026-10-29/READ_LEDGER.md | 73 |
| takeover-2026-10-29/PROGRESS.md | 10 |
| takeover-2026-10-29/notes/01-RULES-OPS-要点.md | 48 |
| qwen38-speed/IRON_RULES.md | 264 |
| qwen38-speed/REFLECTION_2026-10-29_CLIENT_TIMEOUT.md | 41 |
| qwen38-speed/REFLECTION_2026-10-29_EDGE_IP.md | 37 |
| qwen38-speed/REFLECTION_2026-10-29_INSTRUCTION_PRIORITY.md | 27 |
| qwen38-speed/REFLECTION_2026-10-29_TUNNEL_CONNECTORS.md | 37 |
| ironrules-2026-10-30/READ_LEDGER.md | 297 |
| qapi/main_zh.go | 3441 |
| qapi/warm.go | 258 |
| qapi/errors_zh.go | 95 |
| qapi/strip_test.go | 92 |

新增 **6,353 行**；累计 **13,882 行**。

补充说明：
- `qapi/main_zh.go` 与 pod 上 `/data/qapi/main_zh.go` 的 md5 完全一致（84f74c2c99c5db740ea72e2c01ef6a17），所以读本地即读生产源码；
  `warm.go`/`errors_zh.go` 的 md5 也与 pod 一致。
- 已确认 `warmPrefix` 走的是 `/v1/chat/completions/render`（SGLang 无此端点，404 后静默回退），
  与引擎日志里的 render 404 对应；不影响正文，属每次请求多一次本机 404。
- 第二轮对 Qwen4 kit 的加固：`--venv` 选择 0.5.23；dry-run 不再写 config；
  GDN 判定按 layer_types；KV 估算把 indexed_attention(QSA) 计入非线性格；
  用 hf-tiny-v2/tiny-random-Qwen4ExpForCausalLM 真机验证 probe/fetch/prepare 全链路（48MB，7/7 文件）。

仍待补读：deploy/kit、handover/kit、tools、research、projects/rubiks（及二进制指纹）。

## 六、第三轮补读（2026-11-05 04:00–04:10 UTC）

| 文件 | 行数 |
|---|---:|
| handover/kit/boot.sh | 44 |
| handover/kit/guardian.sh | 75 |
| handover/kit/nxec.py | 64 |
| handover/kit/dotdns.py | 66 |
| handover/kit/05_restore_all.sh | 60 |
| handover/kit/envcheck.sh | 40 |
| handover/kit/verify_slo.sh | 87 |
| handover/kit/baseline_check.sh | 68 |
| handover/kit/verify_perf.sh | 65 |
| deploy/INDEX.md | 31 |
| deploy/bench2.py | 84 |
| deploy/eval_set.py | 111 |
| deploy/compat_matrix.py | 54 |
| deploy/run_w8a8_base.sh | 32 |
| deploy/run_w8a8_dflash.sh | 44 |
| deploy/supervise.sh | 15 |
| deploy/convert_dflash_bf16.py | 38 |

新增 **978 行**；累计 **14,860 行**。

第三轮交付：新增 `qwen4/qwen4_compat.py`（21 项客户端兼容矩阵：OpenAI chat/completions、
Anthropic /v1/messages、Responses、tools auto/named、JSON mode、effort 别名、双 system、
无 /v1 路径、三路多轮、4 路并发；`--vision` 加 1x1 PNG）。
在现网 coder390 上实测 **21/21 PASS**（公网与控制机各一遍），已随套件推到 pod `/data/qwen4/`。

## 七、第四轮补读与验收件（2026-11-05 04:10–04:20 UTC）

| 文件 | 行数 |
|---|---:|
| restore/verify_qapi.sh | 75 |
| restore/mock_upstream.py | 109 |
| restore/kit/00_preflight.sh | 38 |
| restore/kit/10_install.sh | 39 |
| restore/kit/20_download.sh | 29 |
| restore/kit/30_prepare_draft.py | 102 |
| restore/kit/90_verify.sh | 64 |

新增 **456 行**；累计 **15,316 行**。

第四轮交付：
- `qwen4_quality.py`：贪心解码质量冒烟（数字/字母循环、空正文、身份错乱），现网 coder390 **3/3 PASS**；
- `qwen4_compat.py`：21 项兼容矩阵，现网 **21/21 PASS**（公网 + pod 各一遍）；
- `qwen4_bench.py`：tokenizer 精确基准。pod 实测 coder390 20K 输入：TTFT **4.41s**、decode **125.0 tok/s**、wall 5.51s、0 错误，与交接文档 123 tok/s 一致。

## 八、第五轮补读（2026-11-05 04:20–04:30 UTC）

| 文件 | 行数 |
|---|---:|
| tools/nx.sh | 5 |
| tools/nx_b.sh | 18 |
| tools/nx_asc.sh | 18 |
| tools/memguard2.sh | 32 |
| tools/guardian.sh | 23 |
| tools/preflight.sh | 41 |
| tools/tunnel_named.sh | 27 |
| tools/dl_model.sh | 41 |
| tools/run_zh.sh | 26 |
| tools/supervise_nb.sh | 33 |
| tools/asc_deploy.sh | 72 |
| tools/sgl45_deploy.sh | 78 |
| tools/vllm45_deploy.sh | 60 |
| tools/vllm45_fp8.sh | 63 |
| tools/nb_optimize.sh | 53 |
| tools/quant_fp8.py | 163 |
| tools/quant_fp8_v2.py | 174 |
| tools/quant_fp8_v3.py | 180 |
| tools/wexec.py | 25 |
| tools/wexec.js | 16 |
| tools/wsbridge.js | 56 |
| tools/wb.js | 33 |
| tools/wb2.js | 54 |
| tools/wb3.js | 54 |
| tools/t.js | 12 |
| tools/t2.js | 10 |
| tools/t3.js | 9 |
| research/INDEX.md | 51 |
| research/DEPLOYMENT_MASTER.md | 246 |

新增 **1,673 行**；累计 **16,989 行**。

要点：
- tools/run_zh.sh 是旧参数（notice 0s、idle-warmup=true），**不要**拿来起现在的 qapi；生产以 /data/scripts/run_qapi.sh 为准。
- tools/guardian.sh 与 supervise_nb.sh 指向 Nanbeige，是历史模型，不是当前 coder390。
- research/DEPLOYMENT_MASTER 的 KV 公式（2×16×4×256×1=32KB/token）与 qwen4_probe 的算法一致；mamba slot 的投机中间态是显存大头，Qwen4 起服后要以 get_server_info 的池为准。

## 九、第六轮补读（2026-11-05 04:30–04:50 UTC）

| 文件 | 行数 |
|---|---:|
| research/A100_80G_MODEL_SURVEY.md | 258 |
| research/CLOVER_35B_A3B.md | 149 |
| research/K2_HORIZON_MOVA_36B_A4B.md | 174 |
| research/ORNITH_1_5.md | 172 |
| research/K2_VS_ORNITH.md | 132 |
| research/K2_DEEP_REPORT.md | 554 |
| research/ORNITH_DEEP_REPORT.md | 398 |

新增 **1,837 行**；累计 **18,826 行**。

研究结论与当前任务的关系：这三家（Clover/K2/Ornith）都不是 Qwen4；它们是 10-31 的选型调研，
结论是"A100 单卡上 coder390 仍同时赢速度和可比智能"。Qwen4 出来后仍按 W8A8/FP8 + MTP + 512K 的既定路线，
不受这三份结论影响。

## 十、第七轮补读（2026-11-05 04:50–05:00 UTC）

| 文件 | 行数 |
|---|---:|
| backup-2026-10-31/MANIFEST.md | 24 |
| backup-2026-10-31/run_c390_int4_full.sh | 8 |
| backup-2026-10-31/run_c390_int4_full_env.sh | 4 |
| backup-2026-10-31/run_qapi_c390.sh | 13 |
| backup-2026-10-31/engine_guard.sh | 13 |
| backup-2026-10-31/tunnel_watchdog.sh | 14 |
| backup-2026-10-31/watchdog_guard.sh | 6 |
| backup-2026-10-31/cf_h2.yml / cf_quic.yml | 8 |
| restore/kit/check_equiv.py | 76 |
| restore/kit/check_stale.py | 101 |
| restore/kit/bench.py | 110 |
| restore/kit/bootstrap_remote.sh | 111 |
| restore/kit/make_int4_fixed.py | 231 |
| restore/kit/selftest_model_dir.sh | 71 |
| restore/kit/selftest_verify.sh | 17 |
| restore/kit/selftest_bench.sh | 18 |
| restore/kit/20_download.sh | 29 |

新增 **854 行**；累计 **19,680 行**。

要点：backup-2026-10-31 是 INT4 时代的本地重建（brand 非空、max-slots 1、notice 1400），
与当前 W8A8 生产（brand 空、max-slots 4、notice 0）不同；只能当历史兜底，不能照抄。

## 十一、第八轮补读（2026-11-05 05:00–05:10 UTC）

| 文件 | 行数 |
|---|---:|
| deploy/bench.py | 103 |
| deploy/gen_one.py | 55 |
| deploy/inspect_dflash.py | 13 |
| deploy/install_sglang.sh | 13 |
| deploy/make_identity_template.py | 16 |
| deploy/recover_tunnel.sh | 18 |
| deploy/w4_fix_step1.py | 51 |
| deploy/w4_fix_step2.py | 44 |
| deploy/w4_fix_step3.py | 45 |
| handover/kit/README.md | 74 |
| handover/kit/10_install.sh | 40 |
| handover/kit/20_download.sh | 21 |
| handover/kit/30_prepare_model.py | 72 |
| handover/kit/40_launch.sh | 65 |
| handover/kit/50_qapi.sh | 26 |
| handover/kit/00_recover.sh | 89 |
| handover/kit/deploy_new_pod.sh | 85 |
| handover/kit/fast_rebuild.sh | 31 |
| handover/kit/tmux_tunnel.sh | 17 |
| handover/kit/wsbridge.py | 24 |
| handover/kit/wb3.js | 54 |

新增 **956 行**；累计 **20,636 行**。

历史坑（已确认，不再踩）：handover/kit/50_qapi.sh 仍是 -max-slots 1024 旧参数；
40_launch.sh 的 cuda-graph-max-bs-decode=$MAX_RUNNING(20) 会挂；00_recover 的 heredoc 里 $CFD 不展开。
当前生产以 /opt/scripts/run_engine.sh + /data/scripts/run_qapi.sh 为准，未动。

## 十二、第八轮补读（续）：prompts 与 out（2026-11-05 05:10–05:20 UTC）

| 文件 | 行数 |
|---|---:|
| prompts/p1_rainy_konbini.txt | 5 |
| prompts/p2_pelican_svg.txt | 1 |
| prompts/p2b_pelican_svg.txt | 15 |
| prompts/rubiks-schlegel-prompt.md | 385 |
| out/pelican.svg | 330 |
| out/rainy_konbini.html | 501 |
| out/rainy_konbini.clean.html | 489 |

新增 **1,726 行**；累计 **22,362 行**。

注：out/rainy_konbini.html 是带 markdown 围栏的模型原输出（501 行），clean.html 是去掉围栏的 489 行版本；
pelican.svg 是纯 SVG 动画（330 行）。这三个是另一项生成任务的产物，与 Qwen4 无关，只作完整性阅读。

## 十三、第八轮续读：projects/rubiks 核心（2026-11-05 05:20–05:30 UTC）

| 文件 | 行数 |
|---|---:|
| projects/rubiks/build.js | 56 |
| projects/rubiks/src/algs.js | 64 |
| projects/rubiks/src/geometry.js | 131 |
| projects/rubiks/src/glutil.js | 242 |
| projects/rubiks/src/cube.js | 579 |
| projects/rubiks/src/index.template.html | 205 |

新增 **1,277 行**；累计 **23,639 行**。

注：projects/rubiks/prompt.md 与 prompts/rubiks-schlegel-prompt.md md5 相同（e2100adf…），只读一份即可。
build.js 会把 8 个 src 脚本 + style.css 内联成 index.html，并校验无外部依赖、无 console.log，输出字节数与 sha256；
剩余 src/style.css(1591)、solver.js(876)、renderer.js(819)、graph.js(863)、app.js(1434) 与 e2e 测试留待下一轮。

## 十四、第九轮补读：rubiks 样式与求解器（2026-11-05 05:30–05:45 UTC）

| 文件 | 行数 |
|---|---:|
| projects/rubiks/src/style.css | 1591 |
| projects/rubiks/src/solver.js | 876 |

新增 **2,467 行**；累计 **26,106 行**。

## 十五、第十轮补读：rubiks 渲染/图论/应用（2026-11-05 05:45–06:00 UTC）

| 文件 | 行数 |
|---|---:|
| projects/rubiks/src/renderer.js | 819 |
| projects/rubiks/src/graph.js | 863 |
| projects/rubiks/src/app.js | 1434 |

新增 **3,116 行**；累计 **29,222 行**。

## 十六、第十轮续：rubiks 测试/构建/截图 + qapi 旧版 diff（2026-11-05 06:00–06:15 UTC）

| 文件 | 行数/项 |
|---|---:|
| projects/rubiks/test/test-cube.js | 119 |
| projects/rubiks/test/test-solver.js | 97 |
| projects/rubiks/test/test-graph.js | 181 |
| projects/rubiks/test/browser/e2e.js | 806 |
| qapi/main_zh.go.bak ↔ main_zh.go 的 diff | 1399 |
| test/browser/out/*.png | 11 张（sha256 全部记录）|

新增 **2,602 行**；累计 **31,824 行**。

验证结果（实测）：
- node build.js 重建 index.html：203,362 B，sha256 **af730fd2862eb2bb2ff03a24549977514e6f4a008db8af89d91562c9c6fcb918**，与仓库内文件逐字节一致（等于覆盖了 203KB 构建产物）。
- test-cube：26 小块 / 54 贴纸 / 54 种转动 / 400 步回代通过。
- test-solver：300 次回归通过，CFOP 22.63 步、桥式 22.63 步、最长 514ms。
- test-graph：54 点 / 108 弧 / 36 种外层与宽层路径通过。
- 截图：11 张全部 sha256 记录；01（初始 1440×900）、02（求解计划）、05（移动端 390×844）已视觉查看，版式/立体/图论/解法台均正常。
- qapi 旧版与当前版的全部差异已逐行读（品牌移除、SSE 写锁、abort、/tokenize 计数、fitPromptBudget、默认关思考等）。

## 十七、覆盖结论（2026-11-05 06:05 UTC）

- 接管/生产/Qwen4 相关文本已全部覆盖：交接文档、OPS/RULES/IRON_RULES、QWEN4 预研、CHATBOX_FIX、全部研究、qapi 源码（当前版 + 旧版逐行 diff）、deploy/restore/handover/backup/tools 套件、rubiks 源码/测试/e2e。
- 构建产物 projects/rubiks/index.html 用 build.js 逐字节重建验证（sha256 af730fd2…，203,362 B），单测全过；截图 11 张记录 sha256，01/02/05 已视觉查看。
- 未逐字节读的仅：第三方 node_modules、权重/日志/二进制、凭据文件（cf_creds.b64 不打印）。
- 累计 31,824 行；阅读账闭合。
