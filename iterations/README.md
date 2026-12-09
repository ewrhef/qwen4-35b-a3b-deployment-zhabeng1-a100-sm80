# iterations/

| 目录 | 内容 | 状态 |
|---|---|---|
| `ZB1_ITER_01/` | 第 1 轮迭代包 v1.0（T00–T29 的早期版本） | 历史基线，保留用于对比 |
| `ZB1_ITER_01_v1_2_final/` | 第 1 轮迭代包 **v1.2 final**（含 v1.2.1 热修、T00–T31、最终交接书） | **当前权威版本** |

## 先看哪个

- 要在 Pod 上执行：`ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md`
- 要看改了什么：`ZB1_ITER_01_v1_2_final/CHANGES_1_2.md`、`CHANGES_1_2_1.md`
- 要看任务与判定：`tasks.json`、`TASKS.md`、`FINAL_HANDOFF_1_2.md` §3–§5
- 要看验收记录：`../docs/iteration/acceptance/`

## 公开镜像差异

`ZB1_ITER_01_v1_2_final/` 是脱敏镜像：移除了第三方 `data/corpus.txt`，网关域名替换为 `<GATEWAY_HOST>`，`MANIFEST.sha256` 已按镜像重新生成。原包 sha256 与差异说明见 `ZB1_ITER_01_v1_2_final/PACKAGE_PROVENANCE.md`。
