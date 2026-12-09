# Qwen4 A100 V10 独立复核（2026-12-08）

审查范围：本目录去敏交接包的核心源码、启动脚本、验收脚本与历史报告，并结合用户转述的最新运行记录。没有连接远端 Pod，没有当前进程的原始日志、Profiler Trace 或 GPU 实测；本次不修改运行源码、不写新 CUDA 核。用户转述的 ptxas/质量/OOM 结果作为运行记录使用，不冒称本机复现。

结论：现有工程成果有价值，但不能据此宣布“只差两次 Boot、已经达到物理封顶”。目前有一个源码与 traceback 相互印证的 Draft 半量化故障、一个尚未定位分配点的运行时显存峰值、一个尚未建立严格可比基线的 A1 性能问题。更紧迫的是修正验收方法：包内 MTP 等价脚本存在确定的假阳性，部分测试名称和报告承诺超出实际覆盖。

## 1. 可以确认的事实与证据边界

| 项目 | 裁定 |
|---|---|
| Draft MoE INT8 启动失败 | 用户 traceback 与源码执行顺序相符；可确认半量化状态形成机制。 |
| H4：M=1 HC 因寄存器 spill 导致 A1 回归 | 用户提供的 ptxas 结果不支持这一机制；不应据此修改 launch_bounds。无 spill 不能进一步证明 HC 耗时没有回归。 |
| CPP=8192、MF=0.9503 的 1M 请求 OOM | 已知这个配置在该次运行中没有足够显存完成申请；尚不能确认具体张量或随 CPP/总长度变化的方式。 |
| CPP=4096 解决 1M OOM | 待远端运行结果；没有通过证据。 |
| C16 回归已经归因于 MAX_M=64 | 高价值 A/B 候选，但本包没有同配置 64→8 的 C16 测试结果，不能称已坐实。 |
| 161.1→109.4 是严格同口径回归 | 历史报告记录了这些速度，但原始基准与配置/Trace 未齐；必须先统一时间口径与输入。 |
| 最新 thinking 16/16、no-think 15/16 | 依用户运行记录；原始完整输出不在此包。不能自行改成“两种模式全绿”。 |
| ring 修复完整闭环 | 本包不足以证明远端实际生效；关键依赖文件缺失，提供的调用点快照仍是旧签名。 |

历史报告中的事实与推断也要分开。例如[旧 Boot1b 报告](history_reports/05_boot1b_index_sanitized.md:87)曾断言 W8A8 无法容纳 1M，而[交接总览](00_HANDOFF_BRIEF.md:47)已指出当时漏跑加载钩子。不能把旧报告里的推断当作当前硬件常数。

## 2. 最高优先：MTP 等价门会把错误输出判成 PASS

位置：[等价验证脚本](code_to_review_and_optimize/scripts/verify_mtp_equiv.py:116)。

原逻辑：

```python
g_ids, c_ids = g.get("output_ids") or [], c.get("output_ids") or []
first_diff = None
if g_ids and c_ids:
    # 仅两边都有 IDs 时才比较
    ...
passed = exact_text or (first_diff is None)
```

本次用 Python AST 抽出原脚本的实际比较循环，在 CPU 上直接执行，确认两个反例均误报 PASS：

| gold / current | 文本 | 当前结果 | 正确裁定 |
|---|---|---|---|
| IDs 都缺失 | `A` / `B` | PASS | 无法验证，应失败或记为未测。 |
| IDs 为 `[10]` / `[20]` | 两边同为 `same` | PASS | token 不等，应失败。 |

还存在三项证据缺口：

- [flush_cache](code_to_review_and_optimize/scripts/verify_mtp_equiv.py:26)吞掉所有异常，不能保证每轮确实清缓存。
- [record/check 模式](code_to_review_and_optimize/scripts/verify_mtp_equiv.py:85)只控制存盘/比较，不切换 MTP，也不检查服务实际配置。两次都对同一 MTP 服务跑，仍可能被命名为“等价门”。
- [长 prompt](code_to_review_and_optimize/scripts/verify_mtp_equiv.py:33)是文本拼接，没有断言实际 token 长度，不能代表已覆盖 4056/8500 与全部跨组相位。

修正准则：根据实际 SGLang API 契约取得完整输出 IDs，缺失/不完整即不能 PASS；仅以完整 IDs 相等判等；核实 baseline 确为无 MTP、candidate 确为 MTP；flush 失败要暴露；记录模型/补丁/二进制摘要与输入 IDs。近似平局的 logit margin 可以帮助诊断差异，不能把 token 不等改判为严格等价通过。

ring 本身也尚未由此包证明闭环：[补丁工具](code_to_review_and_optimize/scripts/patch_ring_v10.py:10)涉及五份实现，三份关键依赖未包含；提供的[indexer 调用点](code_to_review_and_optimize/sglang_patches/qsa_indexer.py:270)及[backend 调用点](code_to_review_and_optimize/sglang_patches/qwen_sparse_attn_backend.py:826)仍未传补丁新增的 ring_size。工具还用单一 marker 跳过同文件整组修改，末尾 OK 不检查全部模数/分配/元数据一致。远端可能已另行打补丁，但容量数字和此份快照不能代替运行代码验证。

## 3. Draft MoE：真正的错误是“先改权重，失败后继续服务”

位置：[量化与挂载](code_to_review_and_optimize/sglang_patches/qwen4_fast_int8.py:484)、[外层异常处理](code_to_review_and_optimize/sglang_patches/qwen4_fast_int8.py:523)。

执行顺序是：

```text
生成 INT8 权重/scales
→ 替换原权重与参数（486–493）
→ 创建新 MoE runner（495–497）
→ mod.quant_method = qm_new（498，用户 traceback 的失败点）
→ 外层仅记录异常并继续返回（526–528）
```

这可以解释旧分发器拿到 INT8 权重后出现 BF16×INT8 的 tl.dot 报错；不应归因于 Triton 无法支持 INT8。

从注册表移除旧 child module 再挂普通对象，能针对当前 TypeError，但单补这一行仍不构成完整修复。权重、scales、分发器和 runner 应作为同一次转换提交；失败必须完整回滚或终止启动，禁止留下半转换对象继续服务。前置验证应覆盖实际 dtype、scale shape、分发器类型与一次代表性 forward；日志不能只有“quantize failed”却仍允许 READY。

`DRAFT_MOE_INT8=0` 是当前脚本的正确输入名，见[启动映射](code_to_review_and_optimize/scripts/serve_v10_fp8_baseline.sh:26)。直接设置 `QWEN4_DRAFT_MOE_INT8=0` 会被这行映射覆盖。

“Draft 量化质量必然无损、3 步耗时必然砍半”都没有本地实测支持。理想投机验证能保持目标分布，前提是目标验证/接受拒绝与缓存实现正确；当前不能跳过等价门。

## 4. 1M OOM：调小 CPP 合理，但此前判据树过度确定

用户转述：申请 64 MiB 时全卡仅余 56.69 MiB。这个信息只能定位到显存峰值不足，不能识别是哪块张量，更不能据“6.66 秒”推算已处理了多少 chunk。

同为 64 MiB 的示例：

```text
BF16 [8192, 4096] = 64 MiB
INT32 [8192, 2048] = 64 MiB
库也可能申请固定 64 MiB workspace
```

即使 CPP 减半后仍报 64 MiB，也不能单凭字节数证明是固定 workspace：申请点可能已经改变，或者分配取整、总长度相关对象、碎片状态改变。必须看精确 traceback 与张量 shape。

本地已有两个重要约束：

- [Indexer](code_to_review_and_optimize/sglang_patches/qsa_indexer.py:41)已经有 128 MiB logits 行分块预算，[select_prefill_tokens](code_to_review_and_optimize/sglang_patches/qsa_indexer.py:470)也实际按行分块。不能继续以“完全没分块”为前提诊断当前 FP8 OOM。
- [普通 QSA extend](code_to_review_and_optimize/sglang_patches/qwen_sparse_attn_backend.py:1717)在 FP8 且 paged flag 有效时可走直接 paged 路径；这不等于 GDN、其他激活或元数据没有显存峰值。

下一份远端证据只需要：失败堆栈到精确分配行、当时 shape/dtype、累计已 prefill tokens、PyTorch allocated/reserved/peak 与全卡 free、最终 KV 池 token 数和 graph pool 占用。CPP=4096 可以继续尝试，但一次成功只能证明该请求在该状态下可过。

MF 从 0.9503 降到 0.94 只是预算候选，并非保证多出 0.8 GiB 可用空间。当前池大小由[KV configurator](code_to_review_and_optimize/sglang_patches/model_runner.py:1053)解析；减 MF 可能让池容量低于 1M，也可能受显式 cap 影响。每次改 MF 都必须重新核对 `max_total_num_tokens >= 1,048,576` 与运行峰值。

## 5. C16：MAX_M=8 值得测试，但还不能叫已证元凶

[启动脚本](code_to_review_and_optimize/scripts/serve_v10_fp8_baseline.sh:7)默认 64；[实际分发守卫](code_to_review_and_optimize/sglang_patches/w8a8_int8.py:591)是：

```python
_dp4a_max_m = max(8, int(env_value))
```

因此 `MAX_M=1` 实际等于 8；前 AI 把这次实验解释为“仅 M=1”不准确。对真实 BS1，两者都会使用 dp4a，所以这个实验本来也不区分 A1 路径。

[CUDA MoE](code_to_review_and_optimize/cuda/qwen4_sm80_ops_v10.cu:383)确实按 token-expert 对执行，不跨 token 按专家分桶；重复量化也能从源码确认。这使得并发/verify 大 M 下退回 tuned Triton 成为合理实验。

但是“102 个唯一专家、额外搬 4.59 GB、精确多耗 3.53 ms”不是实测：唯一专家数来自跨 token 独立、均匀 top-8 路由模型，实际相关性与 L2 命中会改变 DRAM 流量；Triton 分桶也不等于权重只读一次。应标成估算，用相同构建/输入、三次中位数和对应 CUDA 时间对比 `MAX_M=64/8`。切换分发路径后也要复查正确性与确定性，不能只看速度。

## 6. A1：前 AI 的排除法存在逻辑跳跃

相同 launch 数、相同字节、更高估算 occupancy、M1 无 spill，都不能证明 kernel 相同耗时。还可能存在指令数、访存调度、共享内存、缓存、graph 路径或测量定义差异。

本包里所谓 `hc_mix_bf16_v7_forward` 是兼容符号，[实际接的是 V10 down/up](code_to_review_and_optimize/cuda/qwen4_sm80_ops_v10.cu:1684)，名字相同不能证明运行的还是旧实现。

`ALG=none` 时启动脚本确实仍传[投机相关参数](code_to_review_and_optimize/scripts/serve_v10_fp8_baseline.sh:41)。这值得去掉后 A/B，但本包缺相应 GDN backend，无法证明这些参数在无投机时生效；“42 层每层 60 微秒所以一定是它”只是凑量级。

图状态应核对[实际 can_run_graph 分支](code_to_review_and_optimize/sglang_patches/model_runner.py:2129)，并在 trace 中关联目标 forward、draft、metadata 与 sampling。不能仅靠 `cudaGraphLaunch : cudaLaunchKernel` 的数量比诊断图断裂。图内本就有很多 kernel 节点，图外 metadata 也可以正常发核。

也不要盲关 `QSA_DECODE_TOPK_TORCH`。当前配置在[Top-K 分发](code_to_review_and_optimize/sglang_patches/qsa_kernel.py:89)会提前返回自研确定性 CUDA 核，没有重复 torch.topk/sort；关掉该 flag 后，[decode indexer](code_to_review_and_optimize/sglang_patches/qsa_indexer.py:540)可能改走直接 fast_topk，绕开 `QSA_DET_TOPK`。这是算法路径变更，需重新验证确定性，不能当成无风险的“关掉 Torch 慢路径”。

先固定输入 IDs、输出步数、warmup、时钟与输出计时定义，再抓当前无 MTP 的 steady-state trace。Profiler 用来定位，最终速度用关闭 Profiler 的同口径重复测试验证。无需再猜 H5/H6 或修改 launch_bounds。

## 7. HC：有真问题，也有已经被当前源码解决的疑点

- B 件 guard 的 `group_size == HS` 会排除 `None`，见[准入判据](code_to_review_and_optimize/sglang_patches/hyperconnection.py:551)。本模型默认 false 分支将输入先变成 `[M,4,2048]`，再用共享 2048 权重归一化，见[初始化](code_to_review_and_optimize/sglang_patches/hyperconnection.py:199)及[mix](code_to_review_and_optimize/sglang_patches/hyperconnection.py:336)。所以具体数学路径可以每支归一化，不能泛称所有 `None` 都等同 2048。
- 但不能只放宽 guard 就认为融合接好了：`mix(normalized_input=...)` 仍断言 per-branch flag，且外部 decoder 调用方不在包内；必须验证调用方如何消费预归一化输出、PLE/Loop 边界是否允许复用。
- C 件当前数据流中，with_gate 收到的就是 `hyper_input_normed`，residual tuple 又保存同一张量。因此“x 一定不是 nrm”不能作为此快照的定罪依据。真实阻塞是 `self.use_combine` 未在初始化赋值，见[使用点](code_to_review_and_optimize/sglang_patches/hyperconnection.py:450)。保持关闭合理。
- [combine 的 empty_like](code_to_review_and_optimize/sglang_patches/hc_mix.py:400)在 CUDA Graph 捕获中不必然导致图断裂；正常图私有 allocator 支持这类捕获期分配。不能看见 empty_like 就宣判多 2.5ms。
- 不应直接套“按 shape 全局四 buffer ping-pong”。安全性涉及所有仍活跃的 residual/nrm/Loop 状态、stream 与 graph 的执行顺序，而不仅是 `out_res != res`。已有[Loop 状态保护](code_to_review_and_optimize/sglang_patches/qwen4_loopus_port.py:339)也说明生命周期是实际问题。核内多个 CTA 读取全宽 nrm，若输出覆盖仍在读取的 nrm，可能跨 CTA 竞态。
- 把 grid `(rows,HC)` 展平成 `rows*HC` 并不增加 CTA。把共享内存行距从 256 改为 260，也不改变同一行内 `lane*8` 的跨 lane 步长。两条都不能作为无测量的性能修复。

## 8. 现有“全绿”标签超出了脚本覆盖

[核测试](code_to_review_and_optimize/scripts/test_v10_kernels.py:166)对 MoE 只检查 `rc==0` 和 finite，没有参考数值对拍；[combined HC mix](code_to_review_and_optimize/scripts/test_v10_kernels.py:182)只做 M4 计时，无对应输出断言。FP8 up/dense 接口有声明，但缺实际对应测试。文件末尾 `ALL_V10_KERNELS_PASS` 不能扩展解释成全算子/全路径/端到端质量正确。

[全量基准](code_to_review_and_optimize/scripts/bench_v10_all.py:43)把 TTFT 缺失兜底为 0，此时所谓 decode t/s 实为 completion/e2e；如果 TTFT 是首 token 到达时刻，后续 token 吞吐分子通常要用 N−1。[并发统计](code_to_review_and_optimize/scripts/bench_v10_all.py:74)混用了整组 wall 与各请求相对 TTFT，不能当作严格 GPU decode 区间；客户端 C 个请求也不证明 GPU batch 始终为 C。[功耗](code_to_review_and_optimize/scripts/bench_v10_all.py:119)只有前后快照，未测稳态或峰值；prefill 每档只有一次；没有独立带宽测量实现。

[FP4 probe](code_to_review_and_optimize/scripts/probe_fp4_kv_sm80.py:1)虽然文档写“10 行 parity”，实物只有 40 行，做符号和字符串检查，完全没有写读/解量化对拍或真实 SM80 调用。符号存在、版本号够新，都不能替代真实 API 契约与 GPU 运行。

普通 FP4 chunked prefill 在[dtype guard](code_to_review_and_optimize/sglang_patches/qwen_sparse_attn_backend.py:1715)之后会落到[pack + Triton CK](code_to_review_and_optimize/sglang_patches/qwen_sparse_attn_backend.py:1740)，不会自动进入 decode/verify 的[FP4 解包 + FA2](code_to_review_and_optimize/sglang_patches/qwen_sparse_attn_backend.py:2195)。缺失的 pack 实现使我们无法断言一定错误，但“1M FP4 全链已通”没有证据。

## 9. no-think 15/16 不能直接归因 parser，也不能直接豁免

[markup 检查](code_to_review_and_optimize/scripts/run_quality_16_nothink.py:141)对正确 JSON 后的额外 `</tool_call>` 本来就宽容。本次 CPU 抽取原解析函数实测：Paris 城市 + 单闭合 PASS，Paris 城市 + 双闭合同样 PASS。

反例：同一工具调用如果城市返回中文“巴黎”，[测试却要求英文 Paris](code_to_review_and_optimize/scripts/run_quality_16_nothink.py:176)，会 FAIL。这只是可复现的测试边界，不能据此断言远端这次恰是中文地名。

应查看失败的完整原始输出、实际测试脚本摘要与服务 parser 结果，再区分模型格式错误、测试判据问题或 parser 问题。不能通过删尾标签或降低标准强行制造 16/16；[交接硬约束](00_HANDOFF_BRIEF.md:15)写明 thinking/no-think 均验收。

## 10. 最小执行顺序（不新增 CUDA 优化）

1. 当前 CPP=4096 的稳定性尝试先收结果。若失败保存完整 OOM 栈和内存数据，不用“申请大小相同”替代分配点定位；任何 MF 变更重查 1M 池门槛。
2. 修 MTP 等价验收的假阳性，核实实际 ring 补丁后的五文件、模数、pool 容量与 graph 元数据一致。本包提供的是补丁工具和不完整快照，不能代表远端补丁已闭环。
3. Draft INT8 单独修整组转换与异常策略。失败则回滚或启动失败；保持其他变量不变，先正确性再看 A2。
4. 固定基准口径后只做有区分力的 A/B：C16 的 `MAX_M=64/8`；无 MTP 的 spec-only 参数有/无。用当前 trace 测耗时分解；不要把历史多个 build 的最优值拼成一表。
5. 最终候选重新跑质量、MTP token 等价、双冷启确定性、多模态、1M 与公网验收。无 MTP 参考配置和 MTP 候选应显式标识，不能用“同一实例”措辞掩盖当前脚本没有切换功能。Boot 次数预算不能代替这些必要验收。

不采纳的结论：未 profile 的“物理底噪不可压缩”、保证 300/20K 的性能承诺、无数据的“已封顶”、把 MF 调低就保证 1M、把 ring 容量数字当完整修复、把测试末尾 PASS 字符串当正确性证明。性能上限可以建模，但模型参数、估计 DRAM 字节与实测时间必须分别标注。
