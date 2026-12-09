# 总控 AI 记忆锚点（上下文压缩后第一个读这个文件）
最后更新：2026-12-09 21:20 CST

## 【12/10 04:45】出最终包 `ZHABENG1\ZB1_ITER_01_v1_2_final.tar.gz`（2999692 B，sha 5bd5bd3858a4…，100 文件）= v1.2.1 + FINAL_HANDOFF_1_2.md
- 用户定：这是总控短期最后一次更新；执行 agent 按 FINAL_HANDOFF 自行验证收尾，结果直接交用户，不再回总控
- FINAL_HANDOFF 要点：质量红线、噪声阈值 WIN+复测、常驻改动撤回表、zb12ring 验收条件、PLE 不许掉速、T28 上线自查、纪律、结果包清单、给用户的总结模板、遗留项
- 基础包目录 PROGRESS/VERDICTS 已追加 v1.2 结论；tar 未重打

## 【12/10 04:30】收到 zb12_evidence（sha f5e8d9a3…，本地副本见下），出 v1.2.1 `ZHABENG1\ZB1_ITER_01_v1_2_1.tar.gz`（2,993,916 B，sha cfc043d7…8fc5f，99 文件，新增 T31）。详见 CHANGES_1_2_1.md
- **更正**：PLE 不是硬件问题。属性 88=1、开源驱动 HMM。真卡点：qwen4_exp.py PLE gather kernel 用 tl.float8e4nv（sm80 不支持）→ plefp8 补丁 uint8 位解码。PLE 离显存后 avail 24GB（基线 3.5GB）
- **qsatriton 是最大赢家**：c1 +22%（201）、C16 +34%（1049）。上次 T28 跑在 T30 之前，final 没带它
- 测量噪声：同配置 c1 ±10%、C16 ±5% → summarize 改噪声阈值（c1 8/并发 5/prefill 3/TTFT 15），rekl 重判
- dp4a 能编，自检阈值过严 + triton import 路径错（真实路径 moe_runner.triton_utils.fused_moe）
- tokfix bug：slow 比 slow；重写为 TikTokenConverter 构造真 fast
- T25 403：需 admin key（执行 agent 包外改了 serve_zb1.sh，v1.2.1 官方化，换包覆盖）
- FA2 C++20 编译被杀（-j3），改 MAX_JOBS=1
- 多轮：t2 2.07s 未命中、t3 0.23s 命中；mamba_track_interval=256 → mtr64/mtrlazy 档
- 草稿 bf16 MoE 缺 E=256,N=512 配置 → draft_moe_cfg.py + draftcfg 档
- hc2 microbench 旧 kernel 0.09µs 是我的测法 bug；e2e LOSS 不变
- QAPI 已切换：A/B 过，大 body 错误 8→0；parser 定 qwen3；Pod 能上 hf-mirror/PyPI/GitHub

## 【12/10 04:05】用户定：MTP 自蒸馏、Strata loop 移植 两项「待定」
- 两项都不进 ZB1.2 本轮执行，也不删；保留在待定清单，用户点头再排期
- 原因（我的记录）：都需要停生产数小时（自蒸馏独占 GPU；Strata 移植要临时恢复 Strata 单槽做金标准对照）
- ZB1.2 其余并入项照做：dp4a、HC 融合、真 FA2/FP4 KV、草稿 bf16 MoE 配置、tokenizer、QAPI radix、parser、图片 URL、网络；仍以 ZB12_COLLECT.sh 证据为前提
- 注意：Strata loop 待定 → 当前生产仍是 yhfgyyf LoopUS K=2；草稿接受率低（2.0–2.75）这一瓶颈本轮不解决

## 【12/10 04:00】用户定：没有 ZB2，原 ZB2 内容全部并入 ZB1.2
- 并入项：Strata loop 移植 + 金标准对照、MTP 自蒸馏、HC 整层融合、dp4a 修复、真 FA2/FP4 KV、草稿 bf16 MoE 配置调优、tokenizer、QAPI radix 前缀、parser、图片 URL、网络
- 先取证：`ZHABENG1\ZB12_COLLECT.sh`（只读，产出 /data/zb1/zb12_evidence.tar.gz）。拿到后再写 ZB1.2 完整版
- 待用户拍板：自蒸馏需独占 GPU 数小时（停生产或另租卡）；Strata adapter 需 Pod 能从 hf-mirror 下载

## 【12/10 03:55】出 ZB1_ITER_01 v1.2 收口修复包 `ZHABENG1\ZB1_ITER_01_v1_2.tar.gz`（2,984,429 B，sha 11d70b2f…92ba，93 文件）。详见包内 CHANGES_1_2.md
- 用户定：v1.2 = 不加新功能，历史魔改全部修通、修 bug，作为节点版本；建仓库交给别的 AI，不归我
- **R1 生产 bug（A 级，源码核实）**：qwen_sparse_attn_backend.py 被 V6 覆盖回旧版，4 个 build_pending/group_ring_slots 调用没传 ring_size(→4)，而 pool/metadata/indexer/graph_metadata 用 16 → eager 与 graph 路径 pending ring 槽位不一致、跨请求重叠。修法同 V10。可能是降智来源之一
- R2 wide-draft 闸门（V11.1 移植，QWEN4_QSA_ALLOW_WIDE_DRAFT=1）；R3 tokmap INT8 lm_head scale 不跟裁 → 反量化 BF16 hot head；R4 v5.so 重编（v5.cu sha 5b5e49f7）；R5 w4a8 标记 bug；R6 humming 0.1.20 前向 gemm_type；R7 plefile 参数补全+ple_probe；R8 k2s3d6 判死（QSA 只支持链式）
- 未修（缺证据）：T10 dp4a、T11 HC v2 LOSS、FA2、tokfix
- patches/zb12_patch.py 已在生产文件副本上演练：apply/幂等/revert 逐字节一致；未上 A100
- 注意：ZB1_BASE_v1_1.tar.gz（137.9MB）打包时工具被中断，可能不完整，用前先校验/重打；ZB1_BASE_v1 目录本身已补齐（supplement_v1_1）

## 【12/10 03:30】基础包完整性核对（按内容 sha256 比对，非文件名）
- 用户纠正：聊天记录里“长篇只读了开头”那段是用户转贴的执行 agent 原话，不是上个总控说的。我认错，不再纠缠署名
- 全在：_qwen4_docs 18/18；BUNDLE_20261207 570/570；evidence_stage、work、bundle_baseline、delta_stage(R3–R6)、V11 交付、.doubao 轨迹、各 DELTA 解包
- **缺（有价值）**：
  1. **DELTA_R2_20261207 整包没进**（Downloads 和 ALL_EVIDENCE/history 里都有）：det_*.json 确定性、quality_k2_sglang.json、tier_scan2.out、dp4a_check/perf、patches/w8a8_int8_dp4a.diff、moe_config.diff、qsa_indexer_detdecode.diff、multimodal_verified.json、prefill1m/176k、R2 版 qwen4_sm80_ops.so
  2. **草稿 MoE 配置 `E=256,N=512,...int8_w8a8,per_channel_quant=True(.json/_down.json)` 在 V7/V8/V9 delta 里都有**，基础包和 Pod 都没有 → 解释了“draft 用默认 MoE config”，ITER_01 T08 不该现场 tune，直接用这两个文件
  3. 版本不同：Downloads 的 DELTA_V10_ULTIMATE（12/08 18:16，242KB，15 个文件内容不同：hyperconnection/w8a8/fast_int8/hc_mix/k2r_v10 等）≠ 基础包那份；AUDIT_V6_CHECKLIST.md、Qwen4_A100_v7_FINAL.md、README_DELTA.md(V8)、start_ssh.sh 也是不同版本
  4. ALL_EVIDENCE 里 local/ 的 v7_addon_v2.cu、v7_combine_addon.cu、build_delta.py、fetch_model_*.py、trim_fa_setup.py；pod/build_flash 的 flash_attn setup.py/flash_api.cpp 修改版（真 FA2 构建当年怎么改的，T04 直接相关）；.cu v7/v8/v8full/v8hc（PULL2 里有）
  5. 早先已查：.tmp-tool-results 199MB、VPS zbs/ornith/au_*.json、dot_dsh session_projcache、zbs/.bak/F18.186_pre
- 不缺：.so/.pyc/嵌套 tar 等二进制或重复件

## 【12/10 03:20】基础包 vs 原始材料 清点结果（按文件名+大小逐个比对）
- 原始：`scratch\qwen4_a100_v10_ultimate\` 5.7GB/2.6 万文件；基础包 337MB = 10 份摘要文档（上个会话写，二手）+ code/ 61MB + **history/ 235MB 原件拷贝（一手）** + ACCESS
- 文本原件覆盖率：.doubao 轨迹、work、bundle_baseline、delta、V11 交付、各 DELTA 包 = 100%；evidence_stage 99%；Strata VPS 71%（3632/4310 个文件）
- 没进基础包：①`.tmp-tool-results` 199MB（豆包 agent 工具输出原文，多为对已收录文件的 grep，bash 输出可能有独有数据）②VPS 缺 `zbs/ornith/au_*.json` 5.3MB（社区各家模型/量化调研）、`dot_dsh/storages/session_projcache` 3.8MB（DeepSeek harness 会话缓存，可能含 Strata 时期对话）、`zbs/.bak/F18.186_pre…md` ③无关项目 extra/、handoff 自解压包与分卷（与 vps 重复）、FULL_WORKSPACE 整包、权重/adapter/.so/trace
- 【03:25 补】用户贴出基础包制作过程：12/09 20:52 起约 31 步、约 15 分钟写完 10 份摘要（共约 2.3 万字），这一阶段只读了 2 份目录清单，history/ 是脚本整体复制。REQUIREMENTS 仅 2045 字符。→ 10 份摘要只能当索引，不能当依据
- **结论：材料基本都在 history/ 里；缺口是“没读”。10 份摘要建在上个会话未读全的基础上；history/ 原件（要求全集 6.4 万字、Strata 主文档 37 万字、333 条原话 92 万字、主运行记录 638 万字、日志）没人完整读过**

## 【12/10 03:15】新会话已完整通读（聊天记录全文、本锚点、基础包 00/GOAL/VERDICTS/PROGRESS/RULES/HISTORY/ENV/REQUIREMENTS/PROTOCOL/INDEX、PULL_FINDINGS、ITER_01_PLAN、MISSION、README_FIRST、CHANGES_1_1、HOTFIX、DIAG_RULES、证据包全部 T00–T23 + 7 个 BROKEN excerpt）
### 证据包里 BROKEN 档的根因（A 级，报错原文已读）
| 档 | 报错原文 | 根因 | 谁的问题 / 怎么修 |
|---|---|---|---|
| w4a8 | `OSError: /opt/qwen4_sm80_ops_v5.so: cannot open shared object file`（qwen4_w4a8.py:25 `_lib`） | 代码写死 v5.so，Pod 上没有 | 环境/代码：用 nvcc13 现编 v5（sglang_a100 下无 v5.cu，需查 W4 kernel 在哪个 .cu）或改指向含 W4 符号的 .so |
| tokmap16k/32k | `RuntimeError: size of scales_b is not matched`（qwen4_fast_int8.py:251 `_fast_linear` → int8_scaled_mm，decode graph capture） | TIER3 把 lm_head（248320 行）量化成 INT8 并按全词表存 scale；FR-Spec 裁剪草稿词表后行数变了，scale 没跟着裁 | **我的设计漏洞**：tokmap 档必须让 fast_int8 跳过草稿 lm_head，或按 token map 切 scale |
| s4d5/s5d6/s6d7 | `NotImplementedError: Qwen QSA requires speculative_num_draft_tokens <= the QSA compress ratio (4)`（qwen_sparse_attn_backend.py:391 `_require_chain_speculation`） | V-07 原样复现：ring 扩容补丁 / ALLOW_WIDE_DRAFT **在生产代码里没生效** | 代码：ZB2 必须真改 `_require_chain_speculation` + pending ring 容量（基于 PULL2 真实文件） |
| k2s3d6 | `ValueError: --enable-linear-replayssm-spec requires a linear draft chain (topk in {None,1}) … Got topk=2` | 我的档案 bug：树形草稿和 replayssm 互斥 | 我的问题：该档要去掉 `--enable-linear-replayssm-spec` |
| humming (T15) | `[humming-v11] SMOKE FAIL (gemm_type must be specify for MoE GEMM)` | humming 0.1.20 接口变了（V-08 原样） | 代码：调用处补 gemm_type 参数 |
| plefile (T21) | 包里没有原文 | 待 plefile_evidence.txt | 见下 |
### 其他事实
- T12 sef MIXED、T13 pgraph LOSS、T14 TIER0/1/2 都是 MIXED（速度），T20 mrr24/32 LOSS（旧测法）、T22 cpp8k/16k MIXED、T23 mtprefill LOSS
- **PLE 判断把握下调为“中”**：ENV.md 写 Driver 595.91.07，A100 支持开源内核模块；Pod 驱动若是开源模块且内核开了 HMM，属性 88 可能=1，那 BROKEN 就是我 plefile.env 缺 `--ple-offload-embedding`/`--ple-offload-dir` 的配置 bug。仍需日志定。但“16GiB 内存装不下 20.5GB 表 → page cache 被挤 → 掉速”这条不变
- 基础包 GOAL.md 里“PLE 放 NVMe 社区实测只慢约 1.5%”是错的（无出处），ZB1_BASE_v2 要改；社区实测见 sglang issue #51385
- ENV 写 4 vCPU，T00 测 nproc=128（nproc 看的是宿主机核数，cgroup 配额应以 4 为准，编译 MAX_JOBS≤2 仍然对）
- 云端副本：agent_files/zhabeng1/ANCHOR_CLOUD.md；证据包本地 `ZHABENG1\ZB1_EVIDENCE_1.tar.gz`

## 【12/10 03:05】新会话接手（旧会话被平台风控封，用户导出了聊天记录给我）
- 证据包（执行 agent 01:55 发的）已存本地 `ZHABENG1\ZB1_EVIDENCE_1.tar.gz`（19.7KB，T00–T23.json + summaries + 7 个 BROKEN 档 excerpt）
- **T21 plefile BROKEN 分析**：launch 失败，ready_s=120 超时，tracebacks=2，anon 0.08GiB（进程已死），报错原文不在包里
  - 根因（高把握，待 server.log 坐实）：file backend 让 Triton gather 直接读 mmap，需要 GPU 支持 pageable memory access（CU attr 88，HMM/ATS）。加载时 fail-loud 检查（PR #48689）；租用 A100 多为闭源驱动无 HMM → 拒绝启动
  - 我的档案 bug：plefile.env 只写了 `--ple-offload-backend file`，没写 `--ple-offload-embedding` 和 `--ple-offload-dir /data/...`
  - 就算修好也违反“不许掉速”：Pod 内存 16GiB < PLE 表 20.48GB，page cache 装不下。社区 issue #51385（GB300）：cache 被挤出时 1K×16 输出 1247→352 tok/s、32K×32 ITL 14→57ms；整表常驻 cache 时也比 pinned 慢约 11%。**我之前说的“社区实测只慢 1.5%”没有出处，已向用户更正**
  - 结论：这台 Pod 上 PLE→NVMe 判“环境真死”（待日志坐实）；禁止设 SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK=1（无 HMM 的卡会非法访存）。腾显存改走 FP4 KV + 草稿瘦身；大内存机器 + pinned 作为 ZB2 选项
  - 已给执行 agent 只读取证命令，产出 `/data/zb1/results/ITER_01/diag/plefile_evidence.txt`
- 分工定：脚本跑固定流程；执行 agent 取证/补环境/参数级 _fix 档；根因判断、代码修复、上线决定归我

## 【12/10 02:05】执行 agent 获准“试着诊断+修复”，规则见 `ZHABENG1\ZB1_AGENT_DIAG_RULES.md`
- 用户要求：agent 可能分析错，原始数据必须全部打包；**最终由我亲自看原始日志判断，不信 agent 的结论**
- 要点：原始日志不删不覆盖（重跑前改名 __tryN）；diag/<档>.md 写现象/假设/证据/把握；commands.log 记录所有手动命令；只能新建 _fixN 档和补环境；_fix 档不进 T28 final，ZB2 由我决定

## 【12/10 02:00】出 v1.1 代码修复包 `ZHABENG1\ZB1_ITER_01_v1_1.tar.gz`（sha c1ac2e6a…72b，89 文件，31 任务含新 T30）。改动见包内 CHANGES_1_1.md
- 修：install_nvcc 补 dev 头/ninja/jq；build_fa2 sdist + c++17→c++20；moe_cfg_fix --revert + T08 自动回滚；bench quick 在 MRR>16 时测 C32；tokfix 记 first_diff；新 T30 qsatriton（QSA decode 走 SGLang 自带 sparse_gqa_packed_decode_triton，原为 ROCm 分支）；T24 只要求 qwen3
- 不知道根因、需要执行 agent 回传证据的：T15 humming（microbench/humming.json error + 日志）、T16 w4a8 BROKEN、T18 tokmap16k/32k BROKEN、T19 s4d5/s5d6/s6d7/k2s3d6 BROKEN（server.log 报错原文）、T04 新版仍失败时 fa2_build.log.errsum、T12/T13 summary
- ZB1_HOTFIX_1_1.md 被 v1.1 包取代（顺序要求仍有效：T26 后补做，再 T27/T28/T29）

## 【12/10 01:50】出了 ZB1.1 热补丁 `ZHABENG1\ZB1_HOTFIX_1_1.md`（只改顺序和测法，包内零改动）
- H1 T10/T11/T15 在 T26 后、T27 前重跑；H2 T08 对比 base0 超 3% 就回滚复制的 MoE 配置；H3 mrr24/32 改 full 重测（quick 不含 c32，是我的测法 bug）；H4 BROKEN 档取证 broken_evidence.txt；H5 回传中途结果；H6 环境补丁留痕
- 17:40 状态：15 DONE / 5 FAILED（T04 T09 T10 T11 T15）/ 1 BLOCKED（T17）；T13 pgraph LOSS、T12 sef MIXED、T16 w4a8 BROKEN、T18 两档 BROKEN、T19 只有 s2d3 能起（MIXED），其余 BROKEN；T24 会 FAILED（引擎没有 qwen4 parser）
- 预计 21:00 左右全部收尾

## 【12/10 01:45】ITER_01 中途结果（执行 agent 回报，A 级）
- 真口径 base full：c1 steady 159.5 / per_req 173.4 t/s，accept 2.99，ttft 0.23s；C16 802 t/s（per_req 53，accept 2.75）；prefill 8K 7351、32K 9122、128K 8873 t/s。C16 802 是新的真基线（旧 1087 是 V6 尺子）
- T14：dNLL TIER3 0.00267 / TIER0 0 / TIER1 0.00205 / TIER2 0.00025 → **降智不是 TIER3**，头号嫌疑转为 LoopUS adapter（ZB2 Strata loop 移植优先级上调）
- T04 FA2 源码编译失败：`Device.h(51): identifier "Device" is undefined`（flash-attn 2.8.3 + torch 2.14 头 + nvcc13）→ T09/T17 BLOCKED。ZB2：换新版 flash-attn 源码或让 QSA prefill 走 flashinfer
- T07 tokfix NOT_ACTIVE（fast/slow 编码不一致，没替换）；T08 moecfg MIXED（c1 −5.9%、c16 +5.4%、prefill −19.3%）——**我的疏漏：T08 复制的配置是常驻改动，T09 重建的 base 带着它**。已让执行 agent 对比 base0 与新 base，prefill 掉了就删掉复制的配置再重测 base
- T10/T11 因缺 cusparse.h FAILED（我的 install_nvcc.sh 漏装 dev 头），执行 agent 已补；T15 humming 自检 maybe_prepare 返回 False；T18 tokmap16k BROKEN（原因待查）
- 已要求：T26 跑完、T27 之前插入重跑 T10/T11/T15（否则 T28 final 组合不含它们）
- 执行 agent 用 Pod 上 detached 串行驱动 /data/zb1/run_all.sh，SSH 隧道 RTT 0.5–0.9s 是物理下限

## 【12/10 01:40】执行 agent 早已在跑旧版包，运行中途换成了新包（c72eba05，校验 OK，旧包备份在 /data/zb1/ITER_01_old_v1）。当前进度到 T20，T18/T19 已 DONE
- T10/T11 之前因为 `fatal error: cusparse.h` 编译失败。**这是我的 bug**：install_nvcc.sh 走 pip 那条路只装了 nvcc/runtime/cccl，没装 cuBLAS/cuSPARSE 头文件，而 ATen/cuda/CUDAContext.h 需要这些头。执行 agent 已经从 conda 的 targets/x86_64-linux/include 链接过去
- 执行 agent 原计划 T29 之后再重跑 T10/T11/T15 → **已建议改成 T28 之前重跑**（否则 final 组合不会带上这三项）
- ZB2 待修：install_nvcc.sh 要补装 cublas/cusparse/cusolver/curand 的 dev 头文件

## 【12/10 01:35】ZB1_ITER_01 已打包交付
- `ZHABENG1\ZB1_ITER_01.tar.gz`（2.96MB，87 个文件，sha256 c72eba05…31ca5d6，旁边有 .sha256），内含 MANIFEST.sha256
- QAPI 不带 Go 工具链：deploy.sh build 依次找 Pod 已有的 go（需 ≥1.22）→ 联网下载 go1.23.4 并校验 sha 6924efde… → 执行 agent 自己装好后用 ZB1_GO=路径 重跑
- 已做的静态检查：所有 .py 语法、tasks.json 每个 runs 都有 profile、TASKS 引用的文件和档案都存在、bash 的 if/fi、do/done、case/esac 配平、Go 括号配平、无 pkill -f。**都没在 GPU 或 Go 环境里实际跑过**
- 下一步：等用户交回 ZB1_RESULT_01.tar.gz → 分析 → ZB2（Strata loop 移植、MTP 自蒸馏、HC 整层融合、按 T25/T23 的 profile 写 kernel、香港中转）

## 【23:10】批2 已同步进 ZB1_ITER_01（patches/ qapi/ 新增 5 个 profiles），T15/T23 说明已改。云端进度副本：agent_files/zhabeng1/ANCHOR_CLOUD.md
- 旧 QAPI 已读清：Go 源码 `ZHABENG1\QAPI_OLD\main_zh.go`（3768 行，= history/strata_era/zbs/qapi/main_zh.go，另有 warm.go、errors_zh.go、strip_test.go、go.mod go1.22）。生产二进制 /data/qapi/qapi_zh（leakfix），监听 127.0.0.1:18080，-max-slots 16，鉴权是单个 -api-key / 环境变量 QAPI_KEY（为空则不鉴权），接口含 /v1/chat/completions /v1/completions /v1/messages(Anthropic) /v1/responses /v1/models /readyz /status /stats /relay/metrics /.well-known/qapi.json，guard 白名单、SSE 心跳+首帧 1.2KB 填充（Cloudflare 冲刷）、abort、pool-guard、中文错误翻译
- **决定：QAPI 不用 Python 重写（会丢 /v1/messages、/v1/responses 等功能），改为在 Go 源码上做定点优化**：单次 Unmarshal/Marshal 合并 10 次解析；修 effort:none 冲突（off 时删 reasoning_effort）；warmPrefix 调 /v1/chat/completions/render 在 SGLang 上 404 → 每请求白耗一次往返，关掉；保留全部接口和行为。Go 工具链 go1.23.4.linux-amd64.tar.gz 已下载到云端 workspace/downloads（73.6MB），打进迭代包 tools/，Pod 上 GOPROXY=off 离线编译
- qapi2.py / deploy.sh 的“正则抓 sk- key”方案作废：deploy.sh 要改成从旧进程 cmdline 的 -api-key 或 environ 的 QAPI_KEY 读取（只写文件不打印）
- 引擎 radix 参数：mamba_radix_cache_strategy=extra_buffer，mamba_track_interval=256 → 混合模型前缀只能命中到最近的 mamba 检查点
- 下一步：①写 QAPI Go 补丁（qapi/qapi_opt.patch.go 或直接新 main_zh.go）+ build.sh + 改 deploy.sh；②静态全检；③README_FIRST、MANIFEST、打包
- 注意：23:05 有一条回复被平台内容过滤拦截（误报，疑似大段工具输出里有类 key 字符串/随机填充串）。以后读文件不要整段打印密钥相关代码或 base64 串

## 【21:50】正在生成 ZB1_ITER_01（目录 ZHABENG1\ZB1_ITER_01\）。MTP 自蒸馏已定放 ZB2
- 用户要求：目标要极其明确，有成果定义（云端执行 agent 走“目标验收”模式，目标模糊会提前收工）→ 设计成 TASKS.md 加 tasks.json，再配 bin/zb1_check.py：每个任务都必须有 /data/zb1/results/ITER_01/T##.json，否则检查不通过
- 分三批写：
  - 批1：MISSION、TASKS、检查器、快照/恢复/守护进程、bench、KL、serve 启动器、FA2/nvcc/tokenizer/FR-Spec/MoE tune/PLE 等脚本
  - 批2：dp4a v2 胶水代码（`_dp4a_buffers`/`_apply_v3` 在所有版本里都**根本不存在**，只有 kernel/moe_dp4a.cu，C ABI 接口是 moe_dp4a_forward，scale 是 bf16，限制 K=2048、I=512、M≤8）、HC 新 CUDA kernel（要先读 hyperconnection.py 的 mix/combine）、多轮 prefill 修复
  - 批3：QAPI Go 重写（旧代码在基础包 code/QAPI_V6_LOOP2_FINAL_20261209.tar.gz）
- 社区现成方案：FR-Spec 直接用 SGLang 自带的 `--speculative-token-map`（裁剪草稿 lm_head）
- 进度记录：每写完一批，就在下面追加“已完成文件”
- **已完成（批1）**：MISSION.md、tasks.json（T00–T29，含 runs/run_level/required_*）、bin/zb1_check.py、bin/zb1_result.py、bin/serve_zb1.sh（base.env + 档案 env 覆盖；默认 STATUS DONE=测完，不要求更快）、profiles/base.env + 30 个档案、bin/snapshot.sh、bin/restore.sh、bin/watchdog.py
- **批1 待写**：bin/eval_profile.sh（launch→audit→bench→kl→selfcons→summarize）、audit.py、summarize.py（verdict：BROKEN/NOT_ACTIVE/QUALITY_REGRESSION/WIN/LOSS/NEUTRAL，阈值 ±1%，dnll>0.01）、bench_zb1.py（requests 流式，thinking 开，quick/full/kl/cap 四级）、kl_drift.py（/generate input logprobs top20 + selfcons）、data/corpus.txt（本地用基础包代码拼出来）+ prompts、preflight.sh、install_nvcc.sh、build_fa2.sh、fa2_verify.py、tokfix.py、moe_cfg_fix.py、build_tokmap.py、parser_test.py、profile_decode.py、compose_final.py、soak.py、pack_result.sh、TASKS.md、00_README
- **【22:10】批1 全部完成**：另外写好了 eval_profile.sh、audit.py、summarize.py、bench_zb1.py、kl_drift.py、build_corpus.py、data/corpus.txt（1000 万字符）、prompts.json（48 条）、preflight.sh、install_nvcc.sh、build_fa2.sh、install_fa2.sh、fa2_verify.py、tokfix.py、moe_cfg_fix.py、build_tokmap.py、parser_test.py、profile_decode.py、soak.py、rekl.sh、compose_final.py、final_driver.sh、pack_result.sh、**TASKS.md（逐任务命令）**；新增档案 prof.env、parser4.env，fa2.env 改为检查 `[QSA-FA2] real flash_attn` 且不能出现 shim
- **批2 要写（TASKS.md 已经引用）**：`patches/apply.sh <dp4a|hc2|humming|mtprefill>`。要求：编译出 .so，装胶水代码，离线自检后输出 DP4A_SELFTEST_OK / HC2_SELFTEST_OK / HUMMING_SELFTEST_OK；日志里打印 `[ZB1-ACTIVE] <名>`；写 results/ITER_01/patches_applied/<名>.txt；hc2 另写 microbench/hc2.json；mtprefill 先写 profile/mtprefill_before.json。另外还要补 `profiles/fp4kv.env`（先读 kv_cache_hook.py 看 FP4 是怎么启用的）。全部默认关闭，由环境变量开启：MOE_DP4A_M1 / QWEN4_HC_V2 / QWEN4_ZB1_HUMMING / QWEN4_ZB1_MTPREFILL
- **批3**：qapi/deploy.sh test|cutover，产出 qapi/ab.json（含 pass）和 qapi/metrics.json（qapi2_build_ok、ab_ttft_old_ms、ab_ttft_new_ms、radix_hit_new、cutover）。最后生成 MANIFEST.sha256、00_README_FIRST.md，打成 ZB1_ITER_01.tar.gz
- 批2：patches/（dp4a 胶水 + 编译、hc2、humming、mtprefill、fa2 标记、fp4kv 档）；批3：qapi Go

## 【21:45】用户定：用 nvcc（装 13.0 对齐 torch cu130）、上真 FA2（生产现在是 sdpa-shim 冒充）、ITER_01 范围 A–F 全部实现
- 用户质疑 MTP 优先级：本意是“魔改架构带来硬实力”，MTP 属于外围。我的回答：速度 = 接受长度 ÷ 每步耗时。kernel/架构降低每步耗时，是硬实力，单流和并发都受益；MTP 提高接受长度，主要利好单流，高并发时收益很小。两者相乘，**主线定为硬实力**。
- 草稿/MTP：ITER_01 只调配置（steps/topk/draft 用的 MoE 配置）并加 FR-Spec 风格的草稿裁剪词表；自蒸馏放到 ZB2，等 Strata loop 定版后再做（现在训，换 loop 后就作废了）——等待用户确认
- 硬实力清单：真 FA2 + QSA prefill；HC 整层融合（nvcc）；norm+残差+INT8 激活量化融合；MoE 小 M decode kernel（dp4a 修复、verify M=4×bs）、Humming 接入；lm_head/草稿词表裁剪；nsys 全 profile，拆出每步耗时
- 训练提示词数据来源（公开 / 真实请求）：用户还没选

## 【21:35】Pod 真实源码已拿到并分析完
- 解包在 `ZHABENG1\PULL2\`。分析结论在 **`ZHABENG1\PULL_FINDINGS.md`（必读）**。要点：dp4a 没生效、Humming 没接入、HC 用的是 V6 版加 v4.so、draft 用默认 MoE 配置、slow tokenizer、accept len 只有 2.0–2.75

## 【21:28 决定】用户选 B：炸崩迭代，要搞大的
- 用户否定了“收工版 A”。要求是：要搞就搞大的，而且我必须确保真有大收益可拿。
- 用户会把 Pod 真实源码拉取包（ZB1_PULL，命令已给）放到 `C:\Users\<USER>\Downloads\`，**等收到再写 ITER_01**，这一轮直接给出完整 kernel 级代码。
- 已向用户承诺的六大杠杆和预估：①loop2 草稿自蒸馏，AL 2.7→4.5，单流 147→230+；②HC 融合 kernel，3.35ms→1ms；③MoE M16/M32 + autotune + Humming/W4，C16→2000+、8K prefill→18K；④显存：PLE 放 NVMe 20GB + FP4 KV 6.5GB + draft 瘦身，KV 拿到 ≥1M、冲 2M，C32；⑤1M prefill 去掉 pack 重复打包，目标 ≤130s；⑥QAPI 重写 + radix 命中 + 香港中转，多轮首字 <1s。

## 我是谁 / 在做什么
- 我是 AWS Quick，**炸崩计划 ZHABENG1 的总控 AI**。用户是“小白”老板，要求速度第一，同时要我独立思考，不要只顺着他说。
- 用户设备 WIN-VS199RSC0FC（Windows）在线。我能读写的目录：`C:\Users\<USER>\.gemini` 和 `C:\Users\<USER>\Downloads`。
- 工作目录：`C:\Users\<USER>\.gemini\antigravity\scratch\ZHABENG1\`
  - `ZB1_BASE_v1\` 和 `ZB1_BASE_v1.tar.gz`：基础包（sha `058dbd54…53c6cbf0`，151.6MB）。**先读其中的 00_START_HERE、GOAL、VERDICTS、PROGRESS、RULES、HISTORY、REQUIREMENTS、ENV、PROTOCOL、INDEX**
  - 本文件 `ZB1_CONTROLLER_ANCHOR.md`
  - 待产出：`ZB1_ITER_01\`
- 原始素材：`C:\Users\<USER>\.gemini\antigravity\scratch\qwen4_a100_v10_ultimate\`（含 DELTA_V11_1 全量包、V11 交付、Doubao 项目目录）；整包 `...\scratch\FULL_WORKSPACE_20261209.tar.gz`（sha f426831f…f3dd）
- **我没有 Pod 执行通道**。执行 agent 拿“基础包 + 迭代包”去 Pod 上跑，用户把回执包转给我。

## 用户最新要求（12/09 21:18，ITER_01 的需求）
1. **历史上所有魔改都要做到真正生效**，不能降级，也不能只是“代码存在”。我直接给出优化好的完整代码实现。
2. 这一轮要让执行 agent **满负荷干几个小时**：集中停一次生产，把所有测试和验证项写好。
3. PLE 可以放到 NVMe，但**不允许性能下降**。原来没测过，这一轮作为测试项。
4. 必须充分调研社区，保持领先；社区里有的类似实现直接搬过来用。
5. **QAPI 网关代码要优化到极致**（原来是执行 agent 写的，质量差）。同时给执行 agent 写清楚注意事项。
6. 结果交回后，再出 ZB2。

## 已定的关键判断（详见基础包 VERDICTS）
- V6 的 274/1455 没开思考，作废。唯一可信基线是**思考 max、30K 输入、单流 147.3 t/s**。C16 是 1,087（V6 尺子测的）。
- 当前 loop 用的是 yhfgyyf LoopUS（LoRA 合并、K=2），**不是用户验证过的 Strata 官方 loop**（`strata-engine/Qwen4-35B-A3B-Strata/Qwen4-35B-A3B-Loop.safetensors`，sha 072faae7…，dual_coda，cd_thinking）。Strata 源码在基础包 `history/strata_era/zbs/work/strata-0174/loop_adapter.cu|hpp` 和 `strata_rebuild_src/`。
- 降智嫌疑：TIER=3 土法 INT8（lm_head 和所有投影层，按行无校准）、loop 不对。
- 草稿模型在 loop2 下接受率低（DFlash2 AL 2.72，MTP 2.65–2.8），是单流最大瓶颈。解法：loop 定版后做自蒸馏微调 MTP/DFlash2。
- KV/上下文目标越大越好（≥1M，冲 2M）。800K 是被迫的。
- mamba 槽按每请求 5 个配（80 → 16 并发）。
- 真死的只有 HC INT8。FP4 KV、DFlash2、wide draft、Humming、M16 capture、autotune 都是“测错了”或“bug 可修”。
- 不搞做题测智商，也不设性能门。只记录数据，外加 KL 漂移和逐 token 防 bug 护栏。
- 确定性关闭。

## ITER_01 设计草案（正在写）
目录：`ZHABENG1\ZB1_ITER_01\`，包含 MISSION.md、payload/、APPLY.sh、ROLLBACK.sh、MANIFEST.sha256、REPORT_TEMPLATE.md
阶段（集中停生产，约 6–8h）：
- S0：只读核实 Pod 现状；全量快照（被改过的 site-packages 文件、.so、脚本、adapter、qapi）存到 `/data/zb1/snap`，并演练恢复；启动守护进程（anon>13GiB 或空闲显存<1GiB 时杀压测客户端）
- S1：拉回真实源码（被改过的 sglang 文件，加上 qwen4_exp.py、eagle_worker_v2.py、qwen_sparse_attn_backend.py、hyperconnection.py、w8a8_int8.py、fused_moe_triton_config.py、qwen4_loopus_port.py、qwen4_fast_int8.py、model_runner.py、serving_chat.py），写一份 server_info 和环境快照
- S2：“魔改生效审计”：每项开关逐项核实是否真的走到（日志标记、计数器、nsys/profiler 抽查）。清单：dp4a M1/MAX_M、QSA det topk、paged prefill、HC v4/v11 kernels、HC_NORM_FUSE、draft MoE INT8、share_draft_io、fast_int8 tiers、ring patch、ALLOW_WIDE_DRAFT、EAGLE_POST_VERIFY_GRAPH、MTP_INDEX_SHARE、真 FA2、MoE tile json、replayssm
- S3：统一尺子（我写的 bench_zb1.py：chat 接口、think、real、30K/短，C1/C4/C16/C32，prefill 8K/32K/1M，KL 漂移）。基线测一遍
- S4：A/B 矩阵（一次只改一个变量）：TIER 0/1/2/3；MAX_M 8/16/64；mamba 80/96；draft 3/4/5/6 + wide；POST_VERIFY_GRAPH；INDEX_SHARE；parser qwen4 vs qwen3；KV fp8_e5m2 vs bf16；**PLE NVMe（--ple-offload-backend file，含 page cache 预热）vs 显存**；FP4 KV（真 FA2）；ctx 1M/1.2M/2M 可行性；Humming probe；Triton autotune
- S5：QAPI 新版（我重写的 Go 网关）部署到测试端口 18081，做 A/B 和压测，通过后再切换
- S6：恢复到最优配置上线，打回执包
- 代码需要用到 Pod 真实源码。**这一轮先给配置级和脚本级的“全部生效”实现，以及 QAPI 重写；kernel 级的重写放 ZB2，基于 S1 拉回的源码来写**（这一点要向用户说明）

## 待用户拍板
- 无（PLE NVMe 已同意，条件是“不许降性能”）
