> # ⚠️ 先读 `FINAL_HANDOFF_1_2.md`（v1.2 最终交接书，总控最后一次更新；本轮由执行 agent 自行验证收尾，结论交用户）

# ZB1_ITER_01 —— 先读这个

## 这是什么
炸崩计划第 1 轮迭代包。一次集中停机（预计 8–10 小时），让执行 agent 在 Pod 上按顺序跑完 T00–T29 共 30 个任务：
- 让历史上所有“写了但没生效”的魔改真正生效（真 FA2、dp4a MoE 小 M kernel 重写、HC v2 kernel、Humming 接入、tokenizer、MoE 配置、FP4 KV、W4A8……）
- 统一用真实口径测速（chat 接口、开思考、真实文本），同时测质量漂移
- 测 PLE 放 NVMe（不许掉速）、上下文 1M/1.5M/2M、并发 24/32、投机配置扫描
- QAPI 网关 Go 定点优化，A/B 测试通过后切换
- 最后自动组合出最优配置上线，浸泡 30 分钟，打结果包

> **v1.2.1（12/10 04:30）**：按取证包修的热更新，先读 `CHANGES_1_2_1.md`。
> **v1.2（12/10）**：收口修复版，先读 `CHANGES_1_2.md`（含 1 个生产 bug 修复和插入执行顺序）。

## 交给执行 agent 的方式
1. 上传 `ZB1_ITER_01.tar.gz` 到 Pod，解包：
   ```bash
   mkdir -p /data/zb1 && tar -xzf ZB1_ITER_01.tar.gz -C /data/zb1 && mv /data/zb1/ZB1_ITER_01 /data/zb1/ITER_01
   cd /data/zb1/ITER_01 && sha256sum -c MANIFEST.sha256 --quiet && echo PKG_OK
   ```
   基础包 `ZB1_BASE_v1` 只是背景资料，执行 agent 想了解来龙去脉可以看，**不需要上传到 Pod**。
2. 让执行 agent 先读 `MISSION.md`（目标和铁律），再读 `TASKS.md`（每个任务的精确命令）。
3. 云端执行 agent 如果用“目标模式”，**目标原样填下面这段**：

> 在 Pod 上执行 /data/zb1/ITER_01/TASKS.md 中 T00–T29 全部 30 个任务，严格遵守 MISSION.md 的 7 条铁律。每个任务用 bin/zb1_result.py 记录结果（DONE / FAILED / BLOCKED，DONE 的意思是“测完并记录”，不要求变快）。完成的唯一判定：`/opt/sglang-venv/bin/python /data/zb1/ITER_01/bin/zb1_check.py` 输出 `ZB1_ITER_01 COMPLETE` 且退出码为 0；在此之前不得结束，遇到失败按 TASKS.md 记录后继续下一个任务。最终交付：生产 SGLang 以 final 档健康运行、QAPI 在线、/data/zb1/ZB1_RESULT_01.tar.gz 及其 .sha256，并贴出 zb1_check.py 完整输出。

4. 跑完把 `/data/zb1/ZB1_RESULT_01.tar.gz` 拿回来交给总控 AI，用来做 ZB2。

## 目录
```
ZB1_ITER_01/
├── 00_README_FIRST.md   本文件
├── MISSION.md           目标、完成定义、7 条铁律
├── TASKS.md             T00–T29 逐任务命令
├── tasks.json           验收器读的任务定义
├── MANIFEST.sha256      校验清单（bin/ patches/ qapi/ base.env 等被改动即判不通过）
├── bin/                 安全（快照/恢复/看门狗）、尺子（bench/KL）、启动器、各任务脚本、验收器
├── profiles/            base.env（生产原样）+ 各单变量测试档
├── patches/             zb1_ops.cu/.cpp/.py（dp4a MoE + HC v2 kernel 与接入）、apply.sh、离线自检
├── qapi/                Go 源码（原 main_zh.go 定点优化 + zb1_fast.go + 等价测试）、deploy.sh、A/B 测试
└── data/                测速语料（约 1000 万字符）、48 条思考类提示词
```

## 需要知道的风险
- 所有 kernel 和 Go 代码都只做过静态检查，没有在 A100 上编译或运行过。每一项都带离线自检或等价测试，不通过的那项记为 FAILED，不会带着错误上线。
- 真 FA2 要在 Pod 上现编（只编 sm80，后台跑 1–2 小时）。编不过的话，FA2 和 FP4 KV 两项记为失败，其余照常。
- QAPI 需要 ≥go1.22 的编译器：先找 Pod 上已有的，没有就联网下载（会校验 sha256），再不行由执行 agent 自行安装。
- 全程开着看门狗，主机内存 13GiB 时杀测试和编译进程，14.5GiB 时连 SGLang 一起杀，保证 oom_kill=0。
- 生产回不去时执行 `bin/restore.sh`，恢复到 T01 快照。
