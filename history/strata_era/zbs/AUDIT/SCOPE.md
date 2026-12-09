# 阅读范围（2026-11-07）

- 全量文本清单：4,339 files / 47.9MB / 1,020,345 lines（`FILES_INVENTORY.tsv`）
- 逐字阅读范围：**项目自有 289 files / 2.78MB / 53,614 lines**（`PROJECT_FILES.tsv`）
- 排除但保留索引：
  - `/home/<USER>/zbs/strata_rebuild/Strata-main/**`：Strata 上游源码/第三方/bench（4000 files）
  - `/home/<USER>/zbs/ornith/**`：模型/数据集 JSON（111 files）
  - `venv-local`、`site-packages`、`node_modules`、二进制、模型权重、超大原始日志
- Token 只记录路径/权限/hash，不把 secret 内容写入 durable 文档。
- 阅读完成前禁止改配置/重启服务。
