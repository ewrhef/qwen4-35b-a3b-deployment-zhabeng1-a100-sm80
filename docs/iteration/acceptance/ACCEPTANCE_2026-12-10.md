# ZB1 v1.2 最终包验收报告

- 时间：2026-12-10 04:29:37
- 包：`ZB1_ITER_01_v1_2_final.tar.gz`
- sha256：`5bd5bd3858a46d609ce5eb63bbcf74af93c3ed77e2069880a88ca4ba4a88b84c`
- 大小：2999692 B
- 结论：**PASS**

| 检查 | 结果 | 详情 |
|---|---|---|
| package_size | PASS | 2999692 (expected 2999692) |
| package_sha256 | PASS | 5bd5bd3858a46d609ce5eb63bbcf74af93c3ed77e2069880a88ca4ba4a88b84c |
| tar_safe | PASS | [] |
| tar_entries | PASS | 108 entries (expected 108) |
| single_root | PASS | ['ZB1_ITER_01'] |
| file_count | PASS | 101 (expected 101) |
| manifest_entries | PASS | 100 (expected 100) |
| manifest_files_exist | PASS | [] |
| manifest_hashes | PASS | [] |
| manifest_covers_all | PASS | [] |
| required_files | PASS | [] |
| readme_points_to_handoff | PASS | > # ⚠️ 先读 `FINAL_HANDOFF_1_2.md`（v1.2 最终交接书，总控最后一次更新；本轮由执行 agent 自行验证收尾，结论交用户） |
| handoff_sections | PASS | [] |
| handoff_has_质量红线 | PASS | 质量红线 |
| handoff_has_两次都 WIN | PASS | 两次都 WIN |
| handoff_has_撤回命令 | PASS | 撤回命令 |
| handoff_has_OOM | PASS | OOM |
| handoff_has_密钥 | PASS | 密钥 |
| handoff_has_qsatriton | PASS | qsatriton |
| handoff_has_生产 | PASS | 生产 |
| tasks_json | PASS | 32 tasks |
| tasks_count | PASS | 32 (expected 32) |
| tasks_T28_T29 | PASS | ['T28', 'T29', 'T30', 'T31'] |
| tasks_ids | PASS | ['T00', 'T01', 'T02', 'T03', 'T04', '...', 'T30', 'T31'] |
| handoff_task_range_note | PASS | handoff §0 says T00–T29/30, tasks.json has T00–T31/32; T30/T31 added in v1.2 |
| python_syntax | PASS | [] |
| json_syntax | PASS | [] |
| shell_syntax | PASS | [] |
| secrets_package_critical | PASS | [] |
| secrets_package_identifiers | WARN | 4 identifier-like hits; official package OK, public mirror must redact |
| secrets_corpus_thirdparty | WARN | 49 hits (corpus excluded from repo) |
| base_PROGRESS.md_updated | PASS | mtime=2026-12-10 04:13 |
| base_VERDICTS.md_updated | PASS | mtime=2026-12-10 04:13 |
| controller_anchor | PASS | 2026-12-10 04:13 |
| repo_mirror_exists | PASS | C:\Users\<USER>\ComateProjects\chats\zhabeng-a100\iterations\ZB1_ITER_01_v1_2_final |
| repo_mirror_file_set | WARN | missing=[] extra=['PACKAGE_PROVENANCE.md', 'README_REPO.md'] |
| repo_PROGRESS.md_synced | WARN | sanitized copy may differ; inspect |
| repo_VERDICTS.md_synced | WARN | sanitized copy may differ; inspect |
| repo_clean | WARN | M PROGRESS.md  M README.md  M SANITIZATION.md  M VERDICTS.md ?? docs/iteration/acceptance/ ?? history/zb12_evidence/ ?? iterations/README.md ?? iterations/ZB1_ITER_01_v1_2_final/ |

## 说明

- 本报告只验证包完整性、MANIFEST、语法、密钥残留和仓库同步。
- A100 上的运行时验收（T00–T29、T28 上线自查、30 分钟浸泡）必须按 `FINAL_HANDOFF_1_2.md` 在 Pod 上执行。
- `data/corpus.txt` 为第三方测试语料，公开仓库镜像不收录；官方包内 MANIFEST 仍覆盖它。
