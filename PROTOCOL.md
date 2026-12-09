# PROTOCOL —— 基础包 / 迭代包 / 回执包循环

## 1. 三种包
| 包 | 命名 | 谁出 | 内容 |
|---|---|---|---|
| 基础包 | `ZB1_BASE_vN.tar.gz` | 总控 AI | 目标、历史、判定、规则、环境、凭据、证据、通用脚本。大版本更新时升 N |
| 迭代包 | `ZB1_ITER_NN.tar.gz` | 总控 AI | 本轮 `MISSION.md`、`payload/`（代码和脚本）、`APPLY.sh`、`ROLLBACK.sh`、`MANIFEST.sha256`、`REPORT_TEMPLATE.md` |
| 回执包 | `ZB1_RESULT_NN.tar.gz` | 执行 agent | 本轮全部原始日志、JSON、`server_info`、启动日志、填好的 `REPORT.md`、`sha256sum` 校验输出 |

## 2. 循环
1. 用户把“基础包 + 本轮迭代包”交给执行 agent（可以是全新的 agent）。
2. 执行 agent 依次读：`00_START_HERE.md` → `RULES.md` → `ITER_NN/MISSION.md`，然后严格按 MISSION 的步骤执行。
3. 执行 agent 打出回执包交给用户，用户转交给总控 AI。
4. 总控 AI 核实原始数据，更新 `PROGRESS.md`（必要时更新 `VERDICTS.md` 和 `HISTORY.md`），再出下一轮迭代包。

## 3. 执行 agent 的规则（给执行 agent 看）
- 你的工作：**执行、记录、回滚、交回**。
- 不要改 payload 里的任何文件。报错时，把命令、完整输出、`nvidia-smi`、anon、时间记进 REPORT，按 MISSION 里写的失败处理继续往下走。
- 不要写“结论”和“建议”，只写事实和数据。有观察可以写在 REPORT 的“观察”栏，但必须和事实分开。
- 每一步开始前和结束后都往 `/data/zb1/results/ITER_NN/run.log` 追加一行：`[时间] STEP x START/END 结果`。上下文被压缩后，先读这个文件恢复进度。
- 停生产时把窗口控制在 3 分钟以内，并且自动恢复。
- 遇到 MISSION 没覆盖的情况：先回滚到安全状态，记录下来，跳到下一步；不确定能不能跳，就结束本轮并交回执包。

## 4. 回执包必须包含
- `REPORT.md`（照 `REPORT_TEMPLATE.md` 填写）
- `run.log`
- 每个测速 JSON 的原件
- 每次启动的 SGLang 日志，最多保留尾部 2MB，以及 `server_info.json`
- `sha256_check.txt`
- 本轮修改前后的关键文件 sha 对照（APPLY 脚本会自动生成）
