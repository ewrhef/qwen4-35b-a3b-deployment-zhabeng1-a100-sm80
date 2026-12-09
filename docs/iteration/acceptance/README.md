# v1.2 最终包本地验收

本目录保存对 `ZB1_ITER_01_v1_2_final.tar.gz` 的**本地静态验收**记录。

- 验收器：`scripts/validate_iteration_package.py`
- 最新报告：`ACCEPTANCE_2026-12-10.md`
- 验收范围：sha256、大小、tar 路径安全、MANIFEST 逐文件哈希、文件数、必需文件、交接书结构、tasks.json、Python/JSON/Shell 语法、密钥残留、基础包文档新鲜度、仓库镜像完整性。
- **不在范围内**：A100 上的运行时行为、T00–T31 实测、T28 上线自查、30 分钟浸泡。这些必须按 `iterations/ZB1_ITER_01_v1_2_final/FINAL_HANDOFF_1_2.md` 在 Pod 上执行。

## 关键结论

- 原包 sha256：`5bd5bd3858a46d609ce5eb63bbcf74af93c3ed77e2069880a88ca4ba4a88b84c`
- 大小：`2,999,692 B`
- 文件：`101` 个（`MANIFEST.sha256` 覆盖 `100` 个，逐文件哈希全部匹配）
- 任务表：`T00–T31` 共 `32` 项；交接书 §0 仍写 `T00–T29`，属于文档滞后，以 `tasks.json` 为准
- 语法：Python / JSON / Shell 全部通过
- 密钥：官方包内无 token/私钥；有 4 处网关域名标识，公开镜像已替换
- 公开镜像：`data/corpus.txt` 移除，`MANIFEST.sha256` 重新生成
