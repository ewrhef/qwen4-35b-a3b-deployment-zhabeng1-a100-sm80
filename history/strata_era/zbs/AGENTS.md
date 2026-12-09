# 工作区指令（索引；主文档才是权威）

- **🚨 需要您决策的阻塞项（永久置顶，答复前不许消失；主文档 F.18.192 §3）**：
  1. 是否提供**独立构建机**（推荐，代价最低；控制机无 CUDA/GPU，pod 上永不编译）；
  2. 或批准**一次性 ~40 分钟停机编译窗口**（两台引擎都停、headroom 算术成立才允许）；
  3. 或**接受现状**（单实例 Loop3：90K 预填 3,074 tok/s、decode 90.6 t/s、质量 14/16），不再动引擎内核。
  **不解决这一项，剩余目标（6,500/200、16 并发+Loop 正确、用满 80G）在现有资源下不可达。**
- **🚨 铁律 R-ALL-DISCLOSE（用户 2026-12-06 指令，主文档 F.18.192 §1，与 F.18.167 同级）**：
  1. 任何**需要用户出资源/出决策/出授权**的事，**必须在对话正文第一段直接说**，不得只写进文档（文档是备份，不是通知渠道）。
  2. 任何**降低可用性/安全性**、或与"已交付"口径不符的事实，必须主动说，不等用户问。
  3. 任何**未实测/未复验**的东西，禁止用肯定句式汇报。
  4. 每轮收尾前自答三问：有没有需要用户出资源的？有没有影响可用性/安全性的？有没有说成已验证其实没验证的？答不上不许收尾。
  5. 违反第 1 条 = **未完成交付**。
- **最高优先级唯一权威**：`/home/<USER>/zbs/本会话主文档.md`（4,460+ 行，~418 KB，持续增长）。DSH 的 `dsh-agent-instructions` 已把它加入工作区指令候选（`maxBytes 1048576`），按 cwd 作用域只在本工作区全文逐字注入；本文件只是索引。任何回答/操作前以主文档为准；冲突时主文档赢。
- **作用域铁律（2026-12-06 事故，F.18.185）**：`preset-standard` 的 `persona.prefix` 是**全局系统提示**，对所有工作区、所有新会话生效。2026-12-05 曾把本主文档路径写进 persona，导致 `/home/<USER>/测试`（水杯博弈题）等无关工作区的新会话也去 `read /home/<USER>/zbs/本会话主文档.md`（有 session 日志实证）。已于 2026-12-06 删除，persona 恢复中性单行。**铁律：persona 里禁止出现任何具体工作区路径/文件名；工作区级权威只能写在本文件与主文档里，靠 cwd 作用域生效。** 改 profile 后必须 `dsh --profile web --dump-config` 且合成配置里 `/home/<USER>/zbs` 计数为 0。
- **2026-12-06 09:04 CST 第 9 次 OOM 事故（F.18.186/187）**：我把 `build-kq` 编译（anon 10.1GB @44/149）和两台引擎（生产 4.6G + loop3 2.0G）塞进同一个 16 GiB cgroup，整机被回收；`/opt` 全丢、`/data` 保留。**锁死规则（F.18.187，无条件执行）**：pod 上永不编译；若必须编，先算 `memory.max − engines_anon − 2GiB ≥ 峰值` 且 8080/8081 都停；watchdog 只看 headroom，不杀 sshd/cloudflared/qapi；一次只做一件事。
- **当前生产（F.18.188 恢复 / F.18.189 验收 / F.18.190 复验，2026-12-06 10:20 CST）**：**单实例全 80G Loop3** —— Qwen4-35B-A3B UD-Q4_K_XL / 官方 Strata 0.1.74 包 `/opt/strata/strata`（`strata` 517,063,408 B，引擎 PID 2766）+ 官方 `strata-vision` / **Loop3（`--loop-passes 3`，日志 `loop adapter loaded (T=3 … hooks=88)`）** / MTP spec3 / int8 KV / 1M 上下文 / vision GPU / 全专家 10240 驻留（19.92GiB）；config `/opt/strata_qwen4_loop3_80g.json`（md5 `d8fb3d6207a52d0d0bf9d856c5cc6c8d`）；8080 `loaded:true`、GPU ~49.8–51.2 GiB、anon ~4.9–5.4G、`oom_kill 0`；qapi 18080 **单实例**（PID 3600，`-max-slots 1`，`-default-effort high`，`-wait/queue-notice 0`，`-max-output-tokens 0`，pool_tokens=1048576）；CF 控制 4 / h2 5 / quic 7（均实测）。**全程零编译、零 OOM**；资产转换只用官方 Python 工具（split/pack/mtp_rt/make_profile）。质量门 **14/16**（markup_search/markup_zh，与 Qwen4 基线同类）。
- **F.18.189/190 实测基线**：长思考公网流 3 轮共 **665 s 全 200**、最大帧间隔 0.0 s、无 502/524/429；冷 8K 预填 2,791 tok/s、冷 90K **3,074 tok/s**、decode 2K **90.6 t/s**、TTFT 2.82 s（本地）/4.25 s（公网 8K cold）；`/v1/models` 单 id `qwen4-35b-a3b-ud-q4_k_xl`；非流式 `content='9.9'` + `reasoning_content`。**结论：可调参数空间已穷尽**（F.18.163/93/94/148/171/173/189 全部零/负结果）；剩余三项（6,500/200、16 并发+Loop 正确、用满 80G）已由代码级证据证明必须改引擎内核，而 F.18.187 锁死"pod 上永不编译"、控制机无 CUDA ⇒ **除非给独立构建机或明确编译窗口，否则当前状态即最优**。详见主文档 F.18.190 §6。
- **用户硬要求（最高优先级，24 条）**：见主文档 **F.18.167** 或 `HANDOFF_2026-12-06.md` §0.5。核心：1M / Loop2 必开 / 6,500 prefill + 200 decode / 16 并发且正确 / 用满 80G / 可魔改引擎 / 质量优先（14/16 基线）/ qapi 单实例 / 视觉必须 GPU / 无人值守不问 / 停生产 ≤3 分钟自动恢复 / 只看 anon / 重活只在 Pod / 禁 quick tunnel 与 api32 / 交接列全。**违反任何一条，工作不算交付。**
- **交接与反思**：F.18.166 已写入“GPU vision 切换证据、9 条错误反思、纠正规则、现场交接/回滚/启停命令”。下一任先读 F.18.166 + F.18.167，再动服务器。
- **独立交接简报**：`/home/<USER>/zbs/HANDOFF_2026-12-06.md`（§0.5 = 用户 24 条硬要求；另含现状表、基线、5 分钟检查单、启停/回滚、实验件清单、已证伪清单、未完成方向、凭据路径）。
- **DFlash2 是实验、不在生产**：patched 二进制 `/opt/strata-build-engine/build-q4lite/strata`（md5 `3303d193…`）+ pack `/opt/models/qwen4-q4/dflash2-qwen4.pack` + config `/opt/strata_qwen4_dflash2.json`；1M/180K 实测 3,090.9 / **92.1**（MTP 81.9，+12.5%），但质量门 **11/16 vs MTP 14/16**（markup 5 项退化 + 一次空代码），按“质量优先”已回滚；重新启用前必须先证明 spec 验证在 greedy 下逐 token 等价，并复验 ≥14/16。
- **硬约束**：只看 `/sys/fs/cgroup/memory.stat` 的 `anon`；不杀 sshd/cloudflared/控制隧道；改动先备份可回滚；一次一变量；动手前五行声明；停生产窗口 ≤3 分钟并自动恢复；`/opt` 运行、`/data` 只放日志/备份。
- **动手前**：先在主文档 grep 变量/配置，已 settled 的不再重测；测完当天写 F.18（日期、配置、数字、结论），不写“以后注意”。
- **审计台账**：`AUDIT/READ_LEDGER.tsv` 289/289；`AUDIT/REREAD_2026-11-07.tsv` 293 行。不要声称重读未登记的文件。
- **压缩**：90% 触发、压后约 15%；压缩后先读主文档 F.18，再动服务器。
