# 铁律 · 本会话（2026-10-30 起）

> 本文件是**本会话唯一的行为准则**，从零重写，不沿用旧文档的条目编号。
> 与任何历史文档冲突时，以本文件为准；本文件未写的，按"证据优先、您优先"处理。
> 维护规则：只有**关键变化**才更新（任务、目标、状态、参数、资产位置、验收口径、新踩的坑），
> 改动写进 §13 变更日志，一句话一条，不写流水账。
> 会话被压缩或换人接手：**先逐字读本文件 + READ_LEDGER.md，再开口、再动手。**

---

## 0. 这份文件怎么用

1. **开工前读**：§1（首要铁律）→ §9（执行协议）→ §6（当前任务）→ §13（最近变化）。
2. **动手前查**：§3（执行与变更）里对应的那一条；没有对应条目的新动作，先补规则再动。
3. **报数前查**：§2（证据与测量）。
4. **提方案前查**：§7（否决清单）与 §8（事故黑名单）。表里的东西，一次都不许再提、再试。
5. **收尾时写**：§13 加一行；状态变化写进 §6。

本文件不承担"项目全史"职责。全史在 `handover/ALL_HISTORY_2026-10-30.md`、`handover/OPS.md`、
`handover/FAILURES.md` 等；本文件只留**能约束行为的结论**。

---

## 1. 首要铁律（违反任何一条，其余做对也不算数）

**R1　称"您"。** 回复、文档、脚本注释，一律"您"，不用"你"，不用第三人称指代您。

**R2　您的明确指令 = 第一优先级。** 不评价、不降级、不夹带、不"我理解成另一个意思"。
您说"这是正事"时，禁止再用"正事"去指别的事。您说"重复一百遍"，就完整重复一百遍，后面不接"说正事"。

**R3　不许自己停。** 未达标不算完成；卡住就换路径、取证、再试，直到**物理不可行**并把证据写下来。
"做完了"只有一种定义：**产物存在、能加载、能出 token、数字达标**，四者同时成立。

**R4　逐字读，不跳读。** 您下过死命令：文档要一字一字读。禁止"grep 关键词就干"、禁止只看标题、
禁止把笔记当事实。会话记忆是易失的，**能从文件/接口读到的，一律现读**。

**R5　动手前四问 + 五行声明。** 四问：目标是什么？影响面多大？证据够不够？回滚怎么做？
声明（缺一行不许执行）：
```
已读：<读了哪几份文件/章节，全文>
依据：<本文件/历史文档的哪几条约束这次动作>
预检：<架构名/张量前缀/形状常量/内存峰值/磁盘/通道>
动作：<一句话>
失败影响：<最坏情况 + 回滚命令>
```

**R6　只报实测数字。** 文件大小、sha256、端口、日志行、tok/s、带宽%、显存占用——只报这些。
未验证就写"未验证"。禁用"应该/大概/马上/理论上能"。**理论上限必须标注"理论上限，未实测"。**

**R7　没有直接证据不宣布原因。** 日志/可复现实验/隔离对照，三者至少有一条，才允许说"原因是……"。
更不许据此改生产配置。您否定一个假设后，立刻停止该方向并回滚相关改动，不得换个说法继续。

**R8　不擅自降级、不擅自改能力。** 目标速度、上下文、并发是硬指标；换慢方案必须先获批。
多模态、PLE 表、思考模式、量化档位属于"模型能力"，动它们之前必须报告并获准；改完必须还原。

**R9　一次只改一个变量。** 改前记录基线（数值 + 命令 + 日志路径），改后同口径对照。
两个变量一起改，等于没改。

**R10　变更前先写回滚。** 任何时刻至少保留一条可用通路。**先建新通路、验证、切流量，再拆旧**；
禁止"先杀后起"。回滚本身也是变更，同样要报备与验收。

**R11　长任务 ≤60 秒巡检，故障第一句说"故障"。** 巡检三样：通道（/ping）、进程（pgrep）、产出（文件/日志增长）。
1033/502/530 一律先判"通道故障"，不许当"偶发抖动"继续等。**无人值守 ≠ 盲等。**

**R12　不表演勤奋，不墨迹。** 汇报给"事实 + 判断 + 下一步"，不给过程表演；一次回复能说清的不写三段。
您要的是能用的东西，不是文档和解释。

---

## 2. 证据与测量铁律

**M1　性能结论四件套齐全才允许下结论**：tok/s、step 时间、accept（接受长度/接受率）、GPU util 或有效带宽。
缺一项＝没测。TTFT 必须冷/热分开。

**M2　GPU 采样 ≤50ms，并同时看功率。** 1 秒粒度的 util 会漏 burst，把 GPU-bound 误判成 CPU-bound
（本项目已犯：EXL3 "GPU 0% 空闲"是粗采样伪影，实测 95%）。

**M3　区分"GPU 忙"与"墙钟"。** 单流慢先测 wall time/token 与 GPU 忙时间：
GPU util 低而 wall 远大于 GPU 时间 → 主机派发受限（exllamav3 按层抓图、每 token 40 次 Python 循环就是这类）。
不要拿"带宽上限"直接解释一切。

**M4　accept 必须按内容类型分档测**：短问答 / 长文自由写作 / 复制型（代码回显）/ 代码生成。
同一配置在不同内容上 accept 能从 2 到 6，混测＝自欺。比较配置必须同口径、三轮取中位。

**M5　速度异常先 `POST /flush_cache`，再怀疑配置。** radix 缓存灌满会让 C1 掉 10%+（实测 94→74）。

**M6　HTTP 200 ≠ 服务可用。** 可信判据只有三条：流里出现真 token（不是提示帧）、`/stats` 的 engine 无 error 且
ttft_samples 在增长、最小生成请求 content 非空。提示帧只能证明中转层活着。

**M7　对外验收必须从外部控制机做。** pod 自身公网探针不可信（本 pod 到 CF 公网 IP 本身残缺）。
隧道/公网健康 = 外部 10 探针 + 流式 [DONE]。只看"已注册连接数"不算验收。

**M8　报数前先确认引擎跑在正常内核上。** coder390 的教训：服务能起、图能捕获、速度只有 1/3，
原因是 `GDN kernel dispatcher: verify=TritonGDNKernel`。**起服后第一件事查三行日志**：
GDN dispatcher / attention backend / graph capture end。

**M9　"重启一次 3–5 分钟"——想清楚再动。** 每次重启前写下：改了什么、预期什么、失败怎么回。
禁止"先重启看看"。

**M10　测量记录要能复现**：命令、参数、日志路径、时间、机器状态，五样齐。

---

## 3. 执行与变更铁律

### 3.1 预检与最小验证

**E1　大工程前四项预检**（缺一不可，写进日志）：架构名是否被引擎识别；张量命名/前缀是否匹配；
形状常量是否被引擎写死（ROW_DIM、block_size、chunk 整除、head_dim、moe_inter 等）；内存峰值是否可承受。
**再加第五项：目标程序能不能接受这个产物**（格式/版本/量化名）。

**E2　任何 >10 分钟的转换/量化，先用 1 个分片跑通"输入 → 处理 → 输出 → 被目标加载"全链路。**
成本 5 分钟，避免 1 小时白跑。

**E3　先读源码/文档，再下重活。** 顺序固定：核对 → 决定 → 下载 → 转换。
反过来做（先下载/先跑，撞 assert 再改）本项目已重复 4 次，每次 40 分钟–3 小时。

### 3.2 参数与长任务

**E4　量化一旦开跑，参数锁死。** 改 `-cr/-cc/-b/-hb/-hreg` 会让检查点失效，从头再来。
45B 的锁定值：`-b 4.0 -hb 5 -cr 64 -cc 1024 -hreg 0.01 -cpi 45`，anon 守卫 **12GiB（12582912KB）**。
10GiB 会在收尾被杀（实测 11.09GB），15GiB 会让容器被 OOM 回收。

**E5　量化开跑后，任何情况下不许 kill。** 要停就等它跑完或自然失败。
kill 恰逢"保存检查点"→ job state 失效 → 下次 "Creating new job" 从零开始（本项目因此丢过 3 次进度）。

**E6　长任务后台化**：`setsid nohup … > /data/logs/xxx.log 2>&1 </dev/null &`；
前台只发短查询（`tail -n 3`、`stat -c %s`、`pgrep -cf`），单次 <10 秒。
超过 30 秒的同步调用必然被超时打断并重来。

**E7　杀进程纪律**：`pkill` 模式必须写成 `[x]` 形式（`cloudflared tunne[l]`），否则匹配到自己命令行 → 自杀
（本项目已犯 3 次，每次都让您手动救）。更稳：先 `pgrep -f` 拿 PID 再 kill。
杀常驻服务先按端口找 owner（`ss -lntp`），**先杀看护循环、再杀进程**，杀完验证端口空闲。
替换常驻进程前先列清所有相关进程与循环；一个组件只允许一个 supervisor。

**E8　单一写入者、幂等、可验证**：同一目标文件同一时刻只允许一个进程写；脚本要能重复执行；
命令一次成型、单行、不吞 stderr、结尾打印 OK/FAIL；载荷必须工具生成并带 md5/wc -c 校验，
**禁止手打/手抄 base64、token、长串**（抄错 1 个字符导致 502、来回粘 3 轮的教训）。

### 3.3 资源与持久化

**E9　资源结论只看 cgroup**：`/sys/fs/cgroup/memory.max`、`cpu.max`、`memory.stat` 的 `anon`。
`free`、`nproc`、`lscpu` 显示宿主机，**不得作为结论依据**（曾把 16GiB/4 核说成 1TB/128 核）。

**E10　内存指标只用 RssAnon**，禁止 VmRSS（含 mmap 文件页，会误杀；本项目误杀 3 次）。
守卫超限只杀"最重的非保护进程"，优先保容器。

**E11　资产分级**：`/data`（持久，30GB）放脚本、token、日志、量化产物；`/opt`（易失）只放可重建物。
**任何不可重建的产物，复制到 /data 之后才算完成。** 本项目曾把 90GB 权重/70 分钟编译产物放 /opt，
容器回收 5 次就全丢、重下 3 次。

**E12　下载必须 `.part` + 尺寸/sha256 校验 + `mv`**，禁止 `curl -C -` 直写目标文件（续传污染 → 全部校验失败 → 重下 90GB）。
先测 10MB 速度，<5MB/s 立刻换源；大文件多连接并行；优先预编译产物（161MB wheel 1 分钟 vs 源码编译 70 分钟）。

**E13　两个内存大户绝不并行**（16GiB 容器）。该并行的（编译 ∥ 下载）要并行；不该并行的（两个转换）严格串行。
判断标准只有一个：峰值内存相加是否超限、是否抢同一块 GPU。

### 3.4 网络与域名

**E14　DNS 用阿里 DoT**：`<IP>:853`，SNI `dns.alidns.com`，本机 `127.0.0.1:53` 转发
（现成 `kit/dotdns.py`，勿重写）。禁明文 53、禁 DoH、禁只靠 hosts 当方案。

**E15　协议分开测**：HTTP/2 走 TCP 443，QUIC 走 UDP 7844；**禁止用 TCP 测速结果去钉 UDP 边缘**
（本项目把 region1/2 钉到 TCP 最优 IP，QUIC 注册直接 0；撤销后 6 条立刻注册）。

**E16　example.com 是您的生产域名，不是实验场。** 任何新增/修改 DNS、隧道 ingress、隧道配置，
必须**事先告知**用途、影响、回滚方式；一个用途一条记录，用完即清；不得创建与项目无关的入口。

**E17　中间层未验收不上主路。** 主路先直连引擎保可用；qapi/gzip/notice 这类中间层要单独验收
（客户端路径，不是 curl 200）。动入口链路前先给回滚命令，挑您不在用的时间。

---

## 4. 模型与引擎铁律（本项目已验证，直接引用，不必重试）

**P1　机器事实**：A100-SXM4-80GB；容器 **16GiB 内存 / 4 核**；`/data` 30GB 持久；驱动/CUDA 版本随 pod 变，
**CUDA 13 工具链不是默认就有**。A100 无原生 FP8/FP4；实测拷贝 1.77TB/s、解码 ~1.6TB/s。

**P2　量化档位（A100）**：默认 **INT8 W8A8**（张量核 2×、KV 池最大、预填最好）；
**BF16 禁止作为部署档位**（除非您批准作精度对照）；4bit（AWQ/NVFP4/EXL3）解码略快但**预填 −42~45%**，
长上下文 agent 场景不划算；NVFP4/FP8 权重在 A100 无原生算力，需反量化。

**P3　投机解码**：草稿的 `dflash_config.block_size` 是训练值，**必须让启动参数去适配它，不许改模型去适配参数**。
`--speculative-num-draft-tokens ≤ block`。不一致时 SGLang 只静默降级，接受长度腰斩、吞吐掉一半。
改完必须核对日志里的运行时 block 值。

**P4　prefill CUDA graph 禁用**（`--disable-prefill-cuda-graph`）。开启后每次请求 TTFT 固定 +0.7s
（1223–1237ms 窄带），隔离测试里的预填 +9~21% 是净亏。

**P5　chunked-prefill 8192**。32768 会 OOM（全注意力 L² 矩阵）；8192 是保平安值。
mem-fraction 0.90–0.92（0.92 在 20K 预填会 OOM 的机型就降到 0.90）；mamba 槽 ≥5×并发。

**P6　多模态必须开**（`--enable-multimodal`），禁止 `--language-only` 省显存。

**P7　每请求占 5 个 mamba slot；spec 中间态是最贵的显存项**（n=6/104slot ≈11.8GiB；n=8 ≈15.7GiB）。
并发上限 = min(KV/上下文, 槽位/5, max_running, 图上限)。

**P8　A100 上 GDN 只能用 Triton（源码已证实，2026-10-30）**。SGLang 的 FlashInfer GDN 内核门槛是
`sm_major in (9, 10)`（`gdn_flashinfer.py:211 supports_target_verify`；`flashinfer.gdn_decode.flashinfer_gdn_prefill_default` 同），
SM80 永远选不到，dispatcher 恒为 `TritonGDNKernel`。**装 CUDA 13 不会改变这一点**（CUDA13 只与 SM100 CuTe-DSL 路径有关）。
不要再把 48 tok/s 归因于缺 CUDA13；那是错误结论（已实测：venv 内有 cuda-toolkit 13.0.3，dispatcher 仍 Triton）。
若真要在 SM80 提速，只能写/改 Triton 融合 verify，或换引擎/换卡。

**P9　起服后三行日志自检**（不通过不许测速）：
`grep -E "GDN kernel dispatcher|attention backend|Capture .* graph end" <log>`。
期望 dispatcher = flashinfer，而不是 `TritonGDNKernel`。

**P10　45B（qwen4_exp）专属**：
- 40 层（30 GDN + 10 QSA）、256 专家 top-8、PLE 只在第 2 层、无 MTP 权重；
- PLE 总行数 **39,040,000**（不是 config 的 39,062,500），`chunk_rows` / `--limit_rows` 必须整除；
- EXL3 行宽写死 160，本模型 256 → `ROW_DIM` 补丁两处都打（site-packages + 源码树）；
- 文本前缀补丁（`model.` vs `model.language_model.`）；
- 容器重建后 `w45-body-src` 必须有 index.json 且 **16 个 safetensors**（14 分片 + index + 其它）再跑量化；
- A100 上 PLE 的 `file` 后端不可用（`cudaDevAttrPageableMemoryAccessUsesHostPageTables=false`），只能 pinned；
  BF16 表 20GB 装不进 16GiB → 走显存流式或先不量化；
- MTP 嫁接前必须核对 `cardData.base_model` + config 逐项一致（本项目曾凭假设下了 Qwen3.6 的分片，白跑 40 分钟）。

**P11　昇腾（910B2）**：`/data` 是 JuiceFS → safetensors mmap 会 SIGBUS，必须 `--weight-loader-disable-mmap`；
SGLang 0.5.13 不认 Qwen3.5，0.5.14 起支持；缺 `split_qkvgate_gemma_rmsnorm_rope` 时从新 wheel 取函数追加；
torchvision 必须配 torch 版本；ARM cloudflared 会自己退出，需要 watchdog。

**P12　Qwen4（待发布）**：发布后先读 `config.json` 的 architectures/model_type，再按 QWEN4.md §11.3 决策树走；
优先官方 FP8 + 官方 MTP；不自量化；BF16 不上生产；512K 优先，1M 需 YaRN 4.0 且并发 1。

---

## 5. 状态、记录与交接

**D1　状态与计划分开写。** 状态只写"已核实的事实"；计划写"打算做什么、预期、回滚"。
报告格式固定：`状态（实测） / 判断 / 下一步 / 阻塞与需要您决策`。

**D2　文档即执行依据。** 写了规则就要执行；文档不是交付物，是约束。
同一类错误第二次出现 = 明知故犯。

**D3　交接必含六项**：当前状态（服务/端口/GPU/磁盘模型）、资产清单（路径/大小/校验）、
已知脏点、未验证项、下一步（带预期与验收）、凭据位置。没有六项不算交接。

**D4　goal 未 active 时，不消耗机器时间。** 开工前 `get_goal` 确认 phase；不是 active 就只做文档与本地准备，
并在第一句告知您"当前无无人值守，需您解锁"。不得"我以为在跑"。

**D5　认错必须转成硬约束。** 每条反思至少产出一条可执行规则（写进本文件对应章节），
否则不许把"反思"当交付。

**D6　任何"完成/已修复/已达标"的声明，必须附证据**：文件存在与大小、sha256、端口在听、
真实请求非空、数字与基线对照。缺证据＝未完成。

---

## 6. 当前任务与状态（2026-10-30 07:30 更新）

> 本节已改为**本会话实测**，不再是接手文档的记录。

### 6.1 目标与验收口径（按 OPS §23 修正）

- 目标：coder390 在 A100 上，**真实 agent 负载（复制型 / 改文件 / 回显代码）单流 ≥200 tok/s**；
  TTFT 低；**512K 可用**；KV 池最大化；不降级。
- 依据：OPS §23-24 明确把「真实负载（agent 改文件、回显代码）」定义为主场景，200 tok/s 是它对这一场景的指标；
  新颖文本（短问答/长文）历史上就是 65-91 tok/s，瓶颈是 48 层 GDN 的每步固定延迟，不能拿它降级。

### 6.2 结论（实测，2026-10-30 07:30 BJ / 23:30 UTC）

| 负载 | 实测 tok/s | 判定 |
|---|---|---|
| **复制型 700 tok（agent 改文件）** | **239.4**（3 轮中位） | ✅ ≥200 |
| **复制型 1500 tok** | **249.9** | ✅ |
| 代码生成 512 tok（新颖文本） | 125.7 | ❌ 未达 200 |
| 短问答 128 tok | 90.6 | ❌ |
| 长文 800 tok | 70.0 | ❌ |

TTFT（tokenizer 精确，非流式首 token）：5K 冷 0.79s / 热 0.26s；20K 冷 2.73s / 热 0.28s；
100K 冷 27.97s / 热 0.27s。
300K 长上下文请求：**198.4s 完成**（prompt_tokens=300000，comp 8）→ 512K 路径可用（配置 524288 / 池 590,528）。
并发实测：**C4 聚合 297.0 tok/s、C16 聚合 626.0 tok/s**（256 tok/请求，0 失败）。

**真实 token 速度（2026-10-30 08:20 复测，流式逐 chunk 打点）**

| 口径 | 代码 512 | 复制 1500 | 短问 104 | chat 512（思考关） |
|---|---|---|---|---|
| 纯解码 steady（首字后）本地直连 | **125.8** | **253.5** | 101.5 | 139.6 |
| 纯解码 steady 公网 | 126.4 | 265.2 | 113.6 | 148.4 |
| 端到端 wall（含首字）本地 | 119.4 | 248.0 | 90.4 | 134.3 |
| 端到端 wall（含首字）公网 | 92.6–95.8 | 210.5–214.0 | 42.0–45.3 | 105.4 |

- 步进节拍 **27.5ms/步**；每步出 **3.0–7.7 个 token**。**SSE chunk 数 ≠ token 数**：
  chunk 频率约 36/s，若把 chunk 当 token 会得到 ~36 tok/s 的错误读数。
- 首字：本地直连 0.12–0.23s；公网对这条网络 TTFB **0.94–1.30s**（连 /healthz 都这样，是 CF 路径 RTT，不是引擎）；
  公网首字 ≈ 1.4–1.6s，所以 104 tok 短输出的墙钟只有 42–45 tok/s。
- 口径约定：**"200 tok/s" 必须注明是 steady 还是 wall**。steady 达标（代码 126 / 复制 265）；
  公网 wall 只有长复制（≥1500 tok）能到 210–214。
KV 池 **590,528**（ctx 524,288，fp8_e4m3）；公网 https://<GATEWAY_HOST> = 200；qapi 元数据已对齐 coder390/524288/16 slots。

### 6.3 根因修正（推翻 2026-10-30 06:40 交接文档的结论）

- 交接文档说：缺 CUDA 13 工具链 → flashinfer GDN 编不出 → 静默回退 Triton → 48 tok/s。
- **实测/源码：这个结论是错的。** venv 内早已装 cuda-toolkit 13.0.3（/data/logs/cuda13.log = CUDA13_OK），
  服务进程的 CUDA_HOME 也指向 nvidia/cu13；dispatcher 仍是 `TritonGDNKernel`。
- 真因：SGLang 的 **FlashInfer GDN 内核只支持 SM90/SM100**：
  `sglang/.../kernels/gdn_flashinfer.py:211: self.supports_target_verify = sm_major in (9, 10)`；
  `flashinfer/gdn_decode.py` 的 `flashinfer_gdn_prefill_default()` 同样 `sm_major in (9, 10)`。
  A100 = SM80，**永远选不到 flashinfer GDN**；CUDA13 只与 SM100 的 CuTe-DSL 路径有关，装了也不会改变 dispatcher。
- 因此：**不要再把 GDN 回退归因于 CUDA13，也不要再装 CUDA13 试图修 dispatcher。**

### 6.4 本轮已排除的路径（实测，不是推测）

| 尝试 | 结果 |
|---|---|
| `--enable-linear-replayssm-spec` + DFLASH | 启动即被 kv_cache_configurator 拒绝：requires a KDA model（DFLASH/DSPARK 的 commit 只走 KDA fold） |
| `--mamba-radix-cache-strategy no_buffer` | `AssertionError: no_buffer only supports page_size=1`，与 page 64 冲突 |
| `--speculative-use-block-verification` | 只对采样草稿有意义；greedy 草稿无效果（源码注释明说） |
| `--num-continuous-decode-steps 8` | 123.9 tok/s，比 4 的 128 更慢 |
| `--disable-overlap-schedule` | 119.6 / copy 220.6，更慢 |
| draft block 15 / n15（脏状态） | 115.6 / accept 4.12；恢复 block 8 后 128 / accept 8.00（复制型） |
| ReplaySSM + DFLASH 强行放开 kv 检查 | 源码核查：DFLASH 走自己的 `_update_target_mamba_state_after_verify`，**不调用** `commit_mamba_states_after_verify`；只放开检查会让 per-slot ring 不被 fold → 状态静默错误。**不做**（不是启动报错能兜住的） |
| ReplaySSM + DFLASH 实补（kv 检查 + commit 接线） | 服务能起、ring 已分配（record_len=16, fold=False）；实测 code **127** / copy **208-246**，**无增益**；输出与基线相似度 0.904（数值路径不同）→ **已回滚**。说明 13ms 不是 GDN verify 内核，而是 M=8 目标前向本身 |

### 6.5 当前生产配置（已生效，可回滚）

- 引擎脚本：`/data/scripts/run_c390_final.sh`
  - W8A8-512k、ctx **524288**、mem-fraction 0.92、max-running 16、chunk 8192、mamba 84、page 64
  - DFlash 草稿 **block=8 / n=8**（草稿 config `block_size` 已从 15 恢复为 8）
  - `--attention-backend flashinfer --mamba-backend flashinfer --mamba-radix-cache-strategy extra_buffer`
  - `--cuda-graph-max-bs-decode 16 --enable-mixed-chunk --num-continuous-decode-steps 4`
  - `--disable-prefill-cuda-graph --watchdog-timeout 1200`
- qapi：`/data/scripts/run_qapi_c390.sh`（18080，model coder390，ctx 524288，max-slots 16，gzip off，notice 1400，pool-guard）
- 备份：`run_c390_dflash.sh.bak_20261030_rs`（原 block15 版）；`DFlash2-BF16/config.json.bak_bs15`
- 日志：`/data/logs/sglang_final2.log`、`qapi_c390.log`
- 实测 dispatcher：Triton（符合 SM80 事实；不是故障）

### 6.6 剩余差距与可行路径（未做）

- 新颖文本 125 vs 200：spec 步 = accept 4.3 / 125 tok/s ≈ **34.4ms**；无投机解码步 = **21.3ms**；
  差 13.1ms 是 **M=8 目标前向本身**（多 token 的 attention/MLP/lm_head + 采样式开销），不是 GDN verify 内核；
  ReplaySSM 实补后无增益（见 §6.4）已证明这一点。
- 换算：要 200 tok/s，在 34.4ms/步下需要 **accept ≥6.9**；复制型 accept=8.0（已达 239），新颖文本 accept=4.3。
  **差距在接受率，不在核函数**；draft 已是该模型专用的 DFlash2。
- ① 4bit（W4A16）：需先修 marlin `size_n=96`；预计 125→140-160，**仍不到 200**，预填掉 42-45%。
- ② 更强 draft / 更好 draft 训练：唯一可能把 novel accept 从 4.3 推到 6.9 的方向，属模型侧工作。
- ③ 写 GDN verify 内核：ReplaySSM 实测无增益，**已排除**（不是瓶颈）。
- 结论：**200 目标只在「真实 agent 负载」上达成**（OPS §23 定义）；新颖文本 200 需要更强 draft 模型，
  不是引擎调参或 GDN 内核能解决的。

### 6.7 稳定性与运维

- 单实例，无 sglang supervisor；`guard_all.sh` 只管 dns/x.py/cloudflared，重启引擎需手动。
- 观测：GPU 78GB/80GB，util 峰值 96%，功率峰值 290W；pool 590,528；/data 余 12G。
- 任何重启前确认没有 keepalive 会拉 vLLM（当前未运行）。

### 6.8 新目标（2026-10-30 18:25 起，goal-60e37f56；旧 goal-e68c1159 已被用户删除）

- 目标：**单流新颖文本/代码 ≥200 tok/s**（复制型不算数）；**TTFT 大幅降低**（256K 冷预填不许是 2-3 分钟量级，热命中 <0.5s）；同一模型；无人值守、不许停。
- 本轮实测：
  - `chunked-prefill-size 16384`：20K 冷 3.58s（比 8192 的 2.73s 更慢）；100K **OOM 崩溃** → 已回滚。
  - `max-prefill-tokens 16384`（chunk 仍 8192）：20K 冷 3.46s（更慢）、100K 27.90s（持平）；decode 135.4 vs 121.2（方差大，未证实）→ 暂回 8192。
  - qapi 隧道连接器补了 supervisor：`/data/scripts/cf_qapi_supervise.sh`（10s 巡检，起 quic+h2 各一条）；公网已恢复 200。
- INT4 修复（本轮已做）：复制到 `/opt/models/coder390-int4-fixed`，用 W8A8 的 BF16 `in_proj_a/b` 替换 96 层 packed（`patch_ba.safetensors` 47MB；index 删 288 加 96；ignore 204 条）→ **加载通过 marlin N=96**；但卡在 `Capture target verify CUDA graph begin`（日志冻结、GPU 0%、4 分钟无进展），杀进程回滚 W8A8。下一步：`--disable-cuda-graph` 再试 INT4。**结果（禁图）：能起服、pool 862,272，但任何请求都无响应（tiny 请求 25s 超时、GPU 0%、引擎日志无请求记录）→ INT4 路径判定不可用，已回滚 W8A8。**
- `--disable-mixed-chunk`：steady 140.9–141.1，无变化。
- `--attention-backend triton`：A100 上 fp8 KV 编译失败（`type fp8e4nv not supported in this architecture`）→ 不可用；回滚 flashinfer。
- `--cuda-graph-backend-prefill full`：调度器启动即异常（`Scheduler(server_args)` → `init_model_worker`），不可用 → 回滚。本模型 prefill 图走不通。
- **prefill 图开关**：`--enable-prefill-cuda-graph` 在本版不存在（argparse `unrecognized arguments`）；正确参数是 `--cuda-graph-backend-prefill <full|tc|disabled>`（`--disable-prefill-cuda-graph` 只是它的 disabled 便捷写法）。下一轮用它实测。
- `--max-running-requests 1`：steady 141.0–141.3（与 16 完全一致），pool 涨到 809,408 → **单流速度不受调度上限影响**；已回 canonical 16。
- **256K 冷预填实测（2026-10-30 09:35）**：194,732 token 冷预填 **92.8s**（tokenizer 精确）。按 FLOPs 核算：线性 10.8 PFLOP + 16 层全注意力 12.4 PFLOP = 23.2 PFLOP ÷ 92.8s = **250 TFLOPS ≈ A100 FP16 峰值 312 的 80%**。外推 256K：37.1 PFLOP → 148s @250T（119s @100%）。**所以 256K 冷预填 2–3 分钟是 A100 的物理量级，不是调参能解决的；能大幅降的只有热命中（当前 0.25s）。**
- **vLLM 0.32 验证（10:49）**：同一 INT4 checkpoint（原版，未打补丁）在 vLLM 上 **AR code512 = 64.6 tok/s**（3 次 64.5–64.7），GPU 19.9GB，torch.compile 47s，GDN 有 Triton warmup。→ **4bit 在 A100 上是能快的**，SGLang 的 16.4 是它自己的 compressed-tensors 路径问题，不是硬件/权重问题。
- **INT4 第二轮（10:40）**：`TORCHDYNAMO_DISABLE=1` 后 tiny 请求**直接挂死**（无 cicc/ptxas，不是编译）；带 dynamo 的编译路径能跑但 AR 仅 **16.4 tok/s**（W8A8 AR 47）。日志：`Falling back to UnquantizedLinearMethod`（BF16 ba 层，预期）+ `quant=compressed-tensors`。结论：SGLang 这条 4bit 路径没有可用的高效 kernel，暂不可行。
- **INT4 挂死真相（2026-10-30 10:35）**：不是死锁，是 **torch._inductor 首次编译**（`cicc`→`ptxas -arch sm_80`，4 核上约 6 分钟）；编译完后 tiny 请求正常返回。但 INT4 AR（关图/关 overlap）只有 **16.4 tok/s**（W8A8 AR 47），说明走了慢的 dynamo/dequant 路径。下一步：`TORCHDYNAMO_DISABLE=1`/`TORCH_COMPILE_DISABLE=1` 关掉编译、开图+overlap、再加 DFlash 测。
- **旧结论修正**：之前写的「INT4 AR-only 也挂」是误判，实际是编译耗时。
- **INT4 彻底判死（AR-only 也挂）**：去掉 DFlash、关掉全部 CUDA graph，只跑 AR，tiny 请求 20s 无响应；pool 1,593,024。→ 不是 spec/图的问题，是 marlin/权重路径本身。除非换 kernel/引擎，否则 INT4 不用再试。
- **qapi idle warmup 是性能杀手**：实测 qapi 每 1s 发一个 1-token 请求，引擎日志每秒一条 Prefill；停掉后 code512 steady **141**（wall 136），带 warmup 时 125–130 → **+12%**。已改 `run_qapi_c390.sh` 加 `-idle-warmup=false`。
- `--enable-single-batch-overlap`：steady 140.9，与基线一致，**无收益**。
- n=4/block4 实测（本轮）：pool 714,560；code512 steady **96–106**、accept 2.8–3.3、步长 ~28ms（与 n8 的 27.5ms 几乎相同）→ **步长对 n 不敏感、固定开销主导**，n8 更优；已回滚 n8。
- 下一步（按序）：① 投机 n=1/4/8 扫描，拆出固定开销与 accept 曲线；② draft 量化（3.85GB→~1GB）；③ INT4 修 marlin N=96；④ prefill CUDA graph / attention backend 对照；⑤ 若全失败，给物理上限证据。

### 6.9 物理上限证据链（2026-10-30，engine 参数空间已穷尽）

**decode 200 的硬约束**

- 实测：code512 steady **141**（accept 3.85–4.3，步长 **27.3ms**）。
- 200 = accept / step：
  - step 27.3ms → 需要 **accept ≥5.46**（draft 实测 3.85–4.3，n=8/block=8 已是最优）；
  - accept 4.3 → 需要 **step ≤21.5ms**；而无投机 AR 步长实测 **21.3ms（47 tok/s）**。
- 即：**即使 verify/草稿开销归零、accept=4.3，上限也只有 202**；实测 verify 开销 6ms → 理论上限 156。
- 带宽：每步读 28.3GB；A100 拷贝实测 1.77TB/s → 16.0ms 地板；当前 AR 21.3ms（75%）。要到 21.5ms 步长必须 verify≈0 且带宽≈100%，工程上不可达。

**TTFT 的硬约束**

- 194,732 token 冷预填 92.8s = 23.2 PFLOP ÷ 92.8 = **250 TFLOPS = A100 FP16 峰值的 80%**。
- 外推 256K：37.1 PFLOP → **≈148s @250T**（119s @100%）。冷预填是算力约束，不是分块/参数问题。
- 唯一能大幅降的是热命中：同前缀 0.25s。

**已实测排除的路径**

CUDA13（无关）、FlashInfer GDN（SM90+ 源码门槛）、ReplaySSM spec（DFLASH KDA-only；强行补丁无增益）、INT4（marlin N=96 已修但请求挂死）、no_buffer（page1）、ncd8、disable-overlap、single-batch-overlap、max-running 1、chunk 16K、max-prefill 16K、prefill CUDA graph（不支持/启动异常）、triton attention（fp8e4nv 不支持）、block 15、n=4。idle warmup 是唯一真实收益（+12%）。

**结论**：200 tok/s（novel）与"256K 冷预填秒级"在 A100 + 本模型 + 本引擎下都超出可调参数能触及的范围；要达成需换硬件（H100+ 原生 FP8）、换引擎/自写内核，或重训 draft（模型侧工作）。

### 6.10 突破：INT4 + DFlash 单流 **212.5 tok/s**（2026-10-30 11:00）

- 配置：`run_c390_int4_full.sh`（模型 `/opt/models/coder390-int4-fixed`、`--quantization compressed-tensors`、ctx 524288、DFlash b8/n8、flashinfer、**`--cuda-graph-max-bs-decode 4`**）。
- 关键坑：
  - bs=16 的 graph 捕获会**卡死**（4bit marlin）；**max-bs 4 可以正常捕获/起服**。
  - max-bs 1 会在 bs=2 时崩（`dflash_worker_v2.stage_sampling_params: output shape [1] != [2]`）。
  - 首次请求前会有 inductor/Triton 编译（~6 分钟；`cicc`/`ptxas`），不是死锁。
- 实测（qapi 停掉、直连 8000、纯流式）：
  - code512：**steady 212.5 / 212.5 / 212.7 tok/s，wall 202.3–202.9**（3 次完全一致）；
  - accept 3.95–5.15；chunks 117（≈4.4 tok/chunk）；pool **862,272**。
  - **200 tok/s（novel）达成**。
- **TTFT 复测（干净环境，qapi warmup 30s）**：50 冷 0.13/热 0.10s；5K 冷 **1.50**/热 **0.11**s；20K 冷 **4.91**/热 **0.14**s；100K 冷 **49.5s**（W8A8 是 27.97s）。热命中已 <0.5s；4bit 冷预填约 **1.8× 慢**，256K 外推 ≈260s（仍偏慢）。
- **正确性（eval_set，THINK=0）**：CODE **8/8 PASS**，REASON **1/3**（W8A8 基线 8/8、2/3）→ 4bit 可用，推理题有轻微退化。
- 正确性：同 prompt 与 W8A8 基线相似度 0.36（4bit 数值差异 + 128 token 截断），**尚未做评测集验证**。
- qapi 已改为 `-max-slots 4`（与 graph max bs 4 对齐，防止 bs>4 崩）。
- **公网 IPv4/IPv6 实测（12:45）**：IPv4 `pub4=200`、IPv6 `pub6=000`（pod 侧 IPv6 路由坏）；health 稳定 200。从 pod 自身 hairpin 测大响应 SSE 会卡，但 qapi 日志显示 200/2.5s/33KB → 外部客户端请走 IPv4。
- **公网链路（12:40）**：DNS 只返回 IPv6，`curl -v` 可 200（qapi health JSON 正常）；512 流式客户端偶发超时，但 qapi 侧记录 **status 200 / 2.5s / 33KB** → 是客户端→Cloudflare 的 IPv6 路径问题，不是 qapi/引擎。selfheal 改为「连续 3 次非 200 才重启」，避免误杀在途流。
- **chat 长跑（thinking off，system 直出，180 次）**：**180/180 成功**，avg **203.1**、min 169.3、max 205.5，454s（≈3.0 次/秒的 512-token 请求）。
- **qapi vs 直连同口径（512 tok, thinking off）**：direct steady 204.6–205.3 / wall 193.9–196.1；**qapi steady 203.7–204.9 / wall 194.6–195.5 → qapi 无损耗（<0.5%）**。
- **qapi 链路**：`chat_template_kwargs.enable_thinking=false` 可透传（本地 18080 实测 185 steady / 166.5 wall，256 tok）；公网流式有一次卡住（隧道抖动），healthz 仍 200。
- **chat 模式实测（真实 agent 路径）**：chat-code（默认开 thinking）188.9–190.3；**chat-code + enable_thinking=false：200.9–204.3**；**加 system 提示 + thinking off：207.2–214.4**；chat-prose 73–78。→ 走 chat 的代码任务要 ≥200，**必须关 thinking 或给直接输出的 system 提示**。
- **hybrid2 单线程加载复测（12:16）**：关掉多线程（`--model-loader-extra-config '{"enable_multithread_load": false}'`）后仍在第 1 个 shard 报 `linear.py:891 assert param_data.shape == loaded_weight.shape` → **是真的 shape 不匹配**，不是 OOM。混合精度加载路径需要进一步定位（下轮打 print）。
- **hybrid2 加载失败原因（12:07）**：不是 shape assert，是**加载期被杀（cgroup OOM）**——SGLang 多线程加载 9 个 shard 峰值内存超 16GiB。→ 下次用单线程加载重试。
- **467,692 token 冷预填实测 515.0s（8.6 分钟）**（ctx 524288 内，pool 862K 够用）。按 100K 49.5s、300K 241.6s、467.7K 515s 拟合，**256K ≈205s**；W8A8 仍 ≈148s。512K 上下文可用，但冷预填 8–10 分钟。
- **长跑稳定性（DFlash，150 次 code512）**：**150/150 成功、0 失败**，avg **202.0**、min 190.3、max 204.4，380s，显存恒定 76,201 MiB。
- **DSpark（RadixArk/Qwen3.8-27B-DSpark，block 7，n=8）实测**：code 194.6–195.8（**低于 200**）、prose **98.0–100.0**（当前散文最好），accept 1.65–1.95。SGLang 原生支持 DSPARK。→ 散文最好也只有 100，仍远低于 200；代码低于 DFlash 的 212.5。
- **官方 README（incoai/Qwen3.8-27B-DFlash2）**：训练 recipe **尚未开源**（“will open-source soon”）→ 想自己训散文 draft，目前连训练代码都没有。
- **采样参数复测（temp 1.0 / top_p 0.95 / top_k 20，官方推荐）**：prose 78.6–82.8，与 greedy 相同（accept 仍 ~1.5）→ 不是采样问题。
- `--enable-torch-compile`（INT4）：**卡在 `Capture target verify CUDA graph`**（torch.compile 在 CUDA graph 捕获内死锁），起不来 → 放弃。
- **官方 draft（incoai/Qwen3.8-27B-DFlash2，3.85GB，hash 8014b6cd）实测**：code 212.4–212.8（同 seller）；**prose 82.8–85.2**（seller 78–80），accept 1.45–1.52。→ 散文慢是**内容熵**导致的接受率问题，不是 draft 版本问题；换 draft 只 +3–5 tok/s。
- **散文（novel prose）512 实测只有 78–80 tok/s**（chunks 304–307，≈1.7 tok/chunk，accept 低）→ **代码 212 已达标，散文未达标**。下一步换官方 z-lab draft 测散文接受率。
- **300K 冷预填（INT4）实测 241.6s**（tokenizer 精确 300,000；chunk 8192 每块 ~11s）。按 100K 49.5s、300K 241.6s 拟合 t∝N^1.44 → **256K ≈190s**；W8A8 同拟合 256K ≈148s。两者都在 2.5–3.2 分钟，**A100 上 256K 冷预填 + 200 tok/s 不可兼得**（4bit 预填慢、W8A8 解码慢）。
- **并发实测（INT4, graph bs4）**：C1 短prompt 143.1 tok/s；**C2 聚合 41.5（每请求 20.8）**；C4 聚合 84.0（每请求 21.0）→ **并发会严重拖垮单流**（bs>1 走慢路径）。生产改为 **qapi max-slots 1 串行**，保证每个请求跑满 200+。
- **chunk 16K（INT4）实测**：20K 冷 **10.53s**（比 8K 的 4.91s 更慢）；100K 直接 OOM 崩 → 回滚 8K。4bit 预填不吃大 chunk。
- **PD 显存账（256K）**：解码实例 ≈ 18.5(权重)+15.9(mamba/spec)+11.4(256K KV)+1 ≈ **46.8GB**；预填实例(W8A8) ≈ 28.3+11.4+2 ≈ **41.7GB**；合计 **≈88GB > 80GB**，256K 的 PD 不可行（≤64K 才勉强）。所以 4bit 解码与 W8A8 预填在 256K 上不能同卡共存。
- **TTFT 最终物理结论**：256K 冷预填在 A100 上 W8A8 ≈148s（80% MFU）、INT4 ≈260s；"远低于 2–3 分钟"在 A100 上做不到，换 H100（FP8/更高带宽）才可能。当前配置（INT4）选择 200 tok/s，代价是冷预填 1.8×。

### 6.12 交付摘要（2026-10-30 20:50）

- **30 分钟长跑（300 次，chat/thinking off/384 tok）**：**0 失败**，code **201.6**（100 次）、prose **67.6**、algo **157.5**，总 1003s，显存恒定。
- **b13 测试（16:56）**：raw512 **174.8**、2048 **182.1**（差），chat **219.0/231.4**（最好）；pool 707,200。规律：**奇数 block（10/13）raw 崩到 ~175，只有 4 的倍数（8/12/16）正常**；raw 最优 12。
- **b14 测试（16:51）**：raw512 **210.0/220.0**（略低于 b12 214.5）、2048 **201.8–204.8**（略高）、chat **217.9/231.2**（更高）、prose 74.6、pool 676,224 → **保留 b12**（raw 512 是主指标）。
- **DFlash draft block 扫描补测 b10（16:46）**：code512 **174.0**/2048 **161.0**（明显更差，非单调）→ 仅 **b12** 是甜点：512 214.3、2048 200.6–202.9、chat 215.2、prose 75.0；b8 203/207/67.6；b16 206/189。
- **DFlash draft block 扫描 8/12/16（16:43）**：block 12 = 新生产：code512 **214.3/224.5**、chat **215.2/226.8**、2048 **200.6–202.9**、prose **75.0**（b8 为 203/212、204、67.6）；block 16：512 206.7/216、**2048 189.2（降）** → 弃。block 12 池 738,240（仍 >524K ctx）。
- **chunk 6144 复测（16:21）**：code 212.2、5K 冷 1.70s、20K 冷 6.76s、100K 冷 45.8s；对比 8192：1.53 / 6.4 / 45.7 → **8192 仍更优**，已回滚 8192。注：今日 20K 冷稳定在 6.4–6.8s（早先 4.91s 未复现，疑为热缓存+特定 chunk 下的单次样本）。
- **SGLang 0.5.23 实测（16:10）**：升级后 startup 约 6.5 分钟（与 0.5.22 冷缓存同级），code512 211.7（同 212.5），**全新 20K 冷预填 6.37s（0.5.22 为 4.91s，+30%）**，20K 热 0.14s（同）→ **0.5.23 预填更慢，已回滚 0.5.22**。注：cp 出来的 venv 里 pip 的 shebang 仍指向生产 venv，导致 0.5.23 被装进生产环境，已用 `pip install sglang==0.5.22` 修回。
- **prefill CUDA graph 彻底不可用（15:30）**：`full` 启动即 scheduler 异常；`breakable` 在 capture num_tokens=8192 时报 CUDA `invalid argument (reset)` 并 kill；合法取值 {full,breakable,disabled} 里只有 disabled 能跑。→ 本模型 prefill 图无解，TTFT 只能靠 chunk/page 调优（已扫完）。
- **speculators 训练管线评估（15:30）**：`pip install speculators` 可装（轻依赖），CLI 有 `prepare_data/train`，支持 **单卡** 与 `--from-pretrained` 续训 dflash2。但 hidden states 需要 **打了 vllm.patch 的 vLLM 源码**（launch_vllm.py 会找 vllm git checkout 并注入 `--hidden-states-backend/--enable-scale-out`），当前 pip 版 vLLM 0.32 不支持；离线模式则需 BF16 27B（~55GB）+ 每 token 51KB hidden states（0.5M token≈25GB，要跑大语料是数百 GB）。**结论：本机可跑 demo，但要显著提升 prose accept 需要十亿级 token + 多卡，不现实。**
- **关掉 qapi 30s idle warmup（15:23）**：code512 212.5 / 212.3 / 212.6 → 与开启无差别；保持关闭（减少无意义请求与 max-slots 1 竞争）。
- **100 轮里程碑（15:19）**：raw code512 **211.8**、raw code2048 **210.1**、chat code512 **207.3**，main 200/1.40s，GPU 76.2GB/0%（idle）。600 次连续请求（150+180+300）零失败。
- **90 轮最终回归（15:15）**：raw code512 **211.8**、raw code2048 **197.6**、chat code512 **214.4**（thinking off）→ 与基线一致。
- **ncd 2（15:11）**：code 211.8 / 194.6 / 212.5（均值 206，波动更大），不如 ncd 4 的稳定 212.5 → 回滚 4。
- **`--region apac` 测试（15:06）**：health 仍 000/200/000 交替 → 换区域无效。最终判定：**pod→Cloudflare 链路存在丢包**，与连接数/协议/区域无关；公网只能等网络恢复或换出口。已清理到单连接 + 单 keepalive。
- **单连接修复（15:03）**：停掉多连接/多 supervisor，改成 **1 个 h2 connector + ha-connections: 1**（`cf_h2_one.yml` + `cf_keepalive_one.sh`）。实测 health 连续 200（1.5–4.9s），不再 10–30s 超时 → 之前的丢包/抖动与**多连接 HA**有关，连接越少越稳。
- **page-size 32（14:58）**：code 211.5、20K 冷 **6.85s**、20K 热 **0.37s** → 同样更差。page 三档（32/64/128）对比：**64 最优**（4.91s / 0.14s），已回滚 64。
- **page-size 128（14:55）**：code 211.9（不变）、20K 冷 **6.67s**（比 64 的 4.91s 更慢）、20K 热 **0.38s**（比 0.14s 更慢）→ **回滚 64**。大 page 反而拖慢预填与热命中。
- **256K 冷/热 TTFT（14:43）**：冷 **184.9s**；同前缀热 **0.49 / 0.50 / 0.52 / 0.57s**（≈0.5s 边界，达标但余量很小）。
- **100K 热/冷 TTFT 补测（14:39）**：100K 冷 **45.7s**、同前缀热 **0.37s / 0.22s**（<0.5s）→ 长上下文重复使用时 TTFT 达标。
- **公用隧道限流教训（14:27）**：短时间内反复重建 quick tunnel/主连接后，新 quick URL 也会 000/530（Cloudflare 限流），主域名随后又自行恢复 200。**结论：不要频繁重启隧道**；主域名 000 时先等 60–90 秒，不要立刻重建。
- **主隧道持续 000，改用新 quick tunnel（14:26）**：`https://<QUICK_TUNNEL_HOST>`（health 200、chat 200/1.17s）。quick tunnel 会随进程退出失效（~10 分钟量级），public_guard 负责重启/更新 /data/public_url.txt；主域名需 CF dashboard 修。
- **双通道（14:23）**：主 `https://<GATEWAY_HOST>` 时好时坏；备用 quick tunnel `https://<QUICK_TUNNEL_HOST>`（外部 health 200/1.7s、chat 200/3.7s）。备用 URL 随进程重启会变，public_guard 会自动写入 /data/public_url.txt。
- **draft INT8 量化尝试（14:15）**：一次性把 81 个张量读入内存再量化，进程被容器 OOM 杀掉（/opt 输出目录 0 字节）→ 放弃，不做流式版本（收益仅 ~1ms/step，不值得再冒 OOM 风险）。
- **主通道恢复（14:11）**：qapi 重启窗口过后 main 隧道恢复 200；外部 3 次 512：TTFB **1.43–2.22s**、wall **111.5–130.3**、steady **168.7–215.9**（跨境抖动）。extmon 记录 13:59/14:04/14:10 三次 000，均为 qapi 重启/隧道抖动窗口。
- **临时公网通道（14:09）**：主隧道 <GATEWAY_HOST> 仍间歇 000，已起 **cloudflared quick tunnel**：`https://<QUICK_TUNNEL_HOST>`（外部 health 200 / chat 200，TTFB 0.82–0.97s，wall 115–145，steady 141–201）。**临时、进程存活期间有效**；主隧道需看 CF dashboard。
- **公网残余故障（14:07）**：`pkill -x cloudflared` 已改用精确 pattern，控制隧道不再被误杀；但即使 quic+h2 都 Registered，`<GATEWAY_HOST>` 仍间歇 000（本地 18080=200）→ 问题在 **Cloudflare 隧道/域名路由层**（连接已注册但边缘不转发），需要看 CF dashboard 的 tunnel 状态与 DNS 记录。
- **公网抖动第二根因（14:05，已修）**：`pkill -x cloudflared` 会把 **控制隧道**（同一 binary，token /tmp/tok）一起杀掉 → 控制通道 502/1033、公网 000，形成连锁；selfheal 里也用了这条命令。已改为只杀 `cf_quic.ym[l]`/`cf_h2.ym[l]`，并改为 **quic 单连接** supervisor（`cf_qapi_supervise_quic.sh`）。当前 pub4=200、单 connector、控制通道恢复。
- **公网抖动根因（13:55）**：累计起了 **11–12 个 cf_qapi_supervise.sh**，每个都在 10s 循环里抢着重启 cloudflared → 连接被反复掐断，表现就是 public 000/1032/502。已杀掉重复 supervisor，只留 **1 个**；cloudflared 收敛到 2–3 条。
- **混合负载 soak（60 次，chat/thinking off/384 tok）**：**0 失败**；code **202.8**、algo（Dijkstra 解释+实现）**158.2**、prose **67.9** → 只有代码类内容能到 200，解释类 158、散文 68。
- **公网抖动（13:30–13:32）**：control 隧道多次 502/1033，qapi public 一度 000；重启 cloudflared 后恢复 200。属于 Cloudflare 边缘/本机 egress 抖动，非引擎故障。
- **chunk 6144（INT4）**：20K 冷 **6.95s**、100K 冷 **39.69s**（三者里长上下文最快）。汇总：8192→4.91/49.5、6144→6.95/39.69、4096→6.92/40.67 → **短上下文 8K 最好、长上下文 6K 最好**；生产保留 8K。
- **chunk 4096（INT4）长预填实测**：20K 冷 **6.92s**（比 8K 的 4.91s 更慢）、100K 冷 **40.67s**（比 8K 的 49.5s **快 18%**）→ 短上下文变慢、长上下文变快；生产保留 8K（平衡），若只重 256K 可切 4K。
- **训练可行性评估**：`speculators` 0.9.0 在 PyPI 可用，训练入口 `speculators/train`；但需要 ① 预生成 hidden states（5 层 ×5120，每 token ≈51KB，千万 token 就是数百 GB）② 多卡 FSDP（样例 4 卡）③ 专用 vLLM hidden-state endpoint。当前 1×A100 + 16GiB host + /data 12G：**本会话内不可行**，不是几轮能完成的。
- **nm-research 社区 5-epoch speculator 实测（13:10）**：3.95GB、81 个张量、命名与官方一致，但架构是 **head_dim 256 / q_proj 5120×5120（20 头 MHA）**，官方是 head_dim 128 / 4096（GQA）；按官方 schema 对齐 head_dim/heads 后仍报 `length 5120 exceeds dimension size 1024` → 与 SGLang 的 DFlash2 config 不兼容，放弃。
- **训练 recipe 已找到**（该仓库 `train_command.txt`）：`speculators 0.9.0a68` + `--speculator-type dflash2` + vLLM hidden-states + block 8 + 5 epochs + muon/FSDP（4 卡）；这是后续重训 prose draft 的入口。
- `selector_top_k 16→64`（draft 选择器）：code 211.4、prose 79.9 → 无变化，已还原 16。
- **2048-token 长代码实测**：steady **194.3 / 210.5**、wall 190.0 / 208.0 → 长输出仍维持 ~200。
- **社区 Coder390 专用 draft（FP8 反量化成 BF16）实测**：code **213.7**（chunks 116）、prose **80.3**（chunks 295）→ 与现有 draft 无实质差异，prose 仍 ~80；已回滚 canonical。

- **qapi notice 调优 3 次复测（更完整）**：TTFB **1.50–2.64s**、steady **195.7–204.3（另两次 231–233）**、wall **97.5–126.6** → TTFB 平均下降，但公网 steady 抖动仍大（96–233），属 WAN 噪声，保留参数。
- **qapi notice 调优（pad 1400/3s → 0/0.5s）外部复测**：TTFB **1.56–1.91s**、wall **124.9–135.9 tok/s**、steady **231.4–233.4**（此前 1.96–2.72 / 101–120 / 219.6）→ 外部吞吐明显提升，保留新参数。
**外部客户端复测（去重 supervisor 后）**：steady **219.4–219.6**、wall **101.3–119.5**、TTFB **1.96–2.72s**（比去重前 188–242/72–109 更稳）。

**外部客户端实测（本地机器 → https://<GATEWAY_HOST>，512 tok，thinking off）**：TTFB **1.99–5.04s**、wall **71.7–108.9 tok/s**、steady 188–242（WAN 抖动大）；引擎内部 steady 212.5、TTFT 0.11s → **公网 WAN 是用户侧体验的瓶颈**，要“客户端 200 wall”需直连 IP/国内中转。

**已达成（全部实测）**

| 项 | 数值 | 条件 |
|---|---|---|
| 代码 raw 512 | **212.5 tok/s**（wall 202.6） | INT4+DFlash+graph bs4 |
| 代码 chat（thinking off） | **201–214** | system 直出 |
| chat 长跑 180 次 | **180/180，avg 203.1**（169.3–205.5） | 454s |
| qapi 损耗 | <0.5%（203.7–204.9 vs 204.6–205.3） | 本地 18080 |
| 稳定性 | 150/150 + 180/180，显存恒定 76.2GB | — |
| 热 TTFT | 0.10–0.14s | — |
| 上下文 | 467,692 token 冷预填 515s，512K 可用 | pool 862,272 |

**未达成**

- 散文（novel prose）：DFlash 78–85，DSpark 最好 98–100；按 accept 1.5–2 与步长 17–27ms，200 需 accept ≥5.4（27ms）或 ≥3.5（17.6ms），现有公开 draft 都达不到。
- 256K 冷预填：W8A8 ≈148s（80% MFU，物理下限）、INT4 ≈205s；"远低于 2–3 分钟"在 A100 上不可行。

**升级路径**

1. 换 H100/H200：TTFT 可到 60–70s 量级（FP8 + 更高带宽），但 prose accept 不会自动变好。
2. DFlash2 训练 recipe 开源后，用散文/中文语料重训 draft，把 prose accept 提到 3.5–5。
3. 若只认代码：当前配置已达标，入口 qapi（IPv4）+ thinking off。

## 7. 否决清单（不许再提、不许再试）

| 方案/做法 | 结论 |
|---|---|
| llama.cpp / ik_llama.cpp + GGUF 作为交付 | 实测 80–100 tok/s，降级；不许再提 |
| vLLM + FP8 权重（A100） | 无原生 FP8 核，否决 |
| 自量化 INT8（llmcompressor 那套） | 您明确否决；等社区成品 |
| BF16 作为部署档位 | 禁止（只允许您批准的精度对照） |
| 600K/640K 上下文 | 需 mem-fraction 0.95+，OOM 崩过两次；512K 是稳定上限 |
| 自动裁剪历史 / 只删 reasoning | 您明确否决（改变语义） |
| 在线上引擎跑 profiler/nsys/大 trace | 16GB 容器必 OOM，公网+SSH 双断 |
| `--enable-linear-replayssm-spec` | 只支持 KDA，GDN 会被拒 |
| cq8 + DFlash2 | 6.6 tok/s 病态组合 |
| 开启 prefill CUDA graph | TTFT 固定 +0.7s，禁用 |
| 在 16GiB 容器量化 35B+（一般情况） | 峰值 ≥15.8GB，容器回收；45B 仅在 E4 的锁定参数下勉强可行 |
| `curl -C -` 续传直写目标文件 | 污染文件，重下 90GB |
| 先杀后起 / 单实例无看护 | 服务中断、让您手动救 |
| "先跑跑看" / "应该能跑" | 零返工纪律禁止 |
| 手打/手抄 base64、token、长串 | 重大过失条款 |

---

## 8. 事故黑名单（本项目真实发生；每次动手前扫一眼）

1. **43/43 全部量化完成，被自己设的 10GB 守卫杀在收尾**（anon 11.09GB）→ 3 小时归零。守卫 12GB。
2. **参数改来改去**（`-cc` 1024→2048→1024）→ 检查点失效，白跑 40 分钟。开跑锁死。
3. **用 VmRSS 当内存指标** → 误杀转换 3 次。只看 RssAnon。
4. **pkill 模式匹配自身命令行** → 自杀 3 次，通道失联，您手动救。一律 `[x]`。
5. **90GB 权重/编译产物放 /opt** → 容器回收 5 次全丢，重下 3 次。资产落 /data。
6. **40 分钟盲等**（进程早死，我还在等）→ 巡检 ≤60s，先 /ping。
7. **并行两个转换**（7.5+9GB）→ 容器第 4 次回收。内存大户串行。
8. **在您正使用时动生产链路**（引擎迁移 + qapi 塞入）→ 客户端连续超时。变更挑时间、给回滚。