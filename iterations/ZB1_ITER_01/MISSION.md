# ZB1_ITER_01 任务书（执行 agent 必读，唯一目标定义）

## 一句话目标
在 Pod 上按 `TASKS.md` 依次执行 T00–T29 共 30 个任务，每个任务都把结果写进 `/data/zb1/results/ITER_01/T##.json`。最后由验收脚本判定完成：

```bash
/opt/sglang-venv/bin/python /data/zb1/ITER_01/bin/zb1_check.py
```

**只有这条命令输出 `ZB1_ITER_01 COMPLETE` 并且退出码为 0，任务才算完成。** 在此之前，任何“阶段性总结”“主要工作已完成”都不算完成，不准结束会话。

## 成果定义（Definition of Done，缺一项都不算完成）
1. 30 个任务结果文件 `T00.json` … `T29.json` 齐全，并且全部通过 `zb1_check.py` 的格式和证据校验。
2. 每个任务的状态只能是下面三种之一：
   - `DONE`：步骤全部执行完毕，数据已记录。**优化变慢了、没生效、启动崩了，只要如实记录，也算 DONE。** DONE 指的是“测完了”，不是“变快了”。
   - `FAILED`：按步骤至少尝试 2 次仍然执行不下去（比如编译失败）。必须附上报错原文和日志文件。
   - `BLOCKED`：前置任务 FAILED，导致本任务没法做。必须写明 `blocked_by`。
3. T01（快照 + 恢复演练）、T02（看门狗）、T28（最终上线）必须是 `DONE`。其余任务允许 FAILED 或 BLOCKED。
4. 最终状态：生产 SGLang 在 127.0.0.1:30000 健康运行，配置是 T28 选出的 `final` 档；QAPI 在线，对外服务正常。
5. 结果包 `/data/zb1/ZB1_RESULT_01.tar.gz` 和它的 `.sha256` 已生成（T29）。

## 时间预期
总共 **8–10 小时**。单个任务的时间上限见 `tasks.json` 里的 `max_min` 字段。超过上限还卡着，就按 FAILED 记录，然后进入下一个任务，**不要停下来等人**。如果 5 小时内就“做完”了，基本可以肯定跳过了步骤，先跑一遍 `zb1_check.py` 查一下。

## 铁律（违反任何一条，整轮作废）
1. **不准修改** `bin/`、`patches/`、`qapi/` 下的任何文件，也不准修改 `profiles/base.env`。`zb1_check.py` 会逐个校验 sha256。唯一的例外是 `profiles/` 下除 `base.env` 以外的档案：只有当 `--help` 证实某个参数改名了，才可以按 TASKS.md 里写明的方式修改，并在结果的 `notes` 里写清楚改了哪里。
2. **不准自己写替代脚本、不准伪造数据。** 所有指标都来自 `bin/` 脚本生成的 JSON，用 `bin/zb1_result.py --from-run` 自动导入，不准手填数字。
3. **全程必须开着看门狗**（T02）。主机 16GiB 内存没有 swap，`oom_kill` 必须一直是 0。任何编译都要带 `MAX_JOBS` 限制。
4. **不准删除或覆盖** `/opt/models` 下的权重，也不准动 `/opt/sglang-loopus/adapter`。
5. 一旦出现回不去的状态（生产起不来，且原因不明），立刻执行 `bin/restore.sh`，恢复到 T01 的快照。恢复之后照样继续下一个任务。
6. **不准在任何文件里打印、复制密钥或 token。**
7. loop2 必须一直开着：每次启动都由 `serve_zb1.sh` 自动检查 `installed: K=2`。

## 目录
- Pod 上的包目录：`/data/zb1/ITER_01/`（由 `ZB1_ITER_01.tar.gz` 解开）
- 结果目录：`/data/zb1/results/ITER_01/`，其中：
  - `T##.json`：每个任务的结果
  - `runs/<档名>/`：每一档的启动日志、生效审计、bench、KL、summary
- 快照：`/data/zb1/snap/`
- 日志：`/data/zb1/logs/`

## 汇报
每完成一个任务，在会话里输出一行：`T## 状态 用时 关键数字`。全部完成后，贴出 `zb1_check.py` 的完整输出和结果包的 sha256。
