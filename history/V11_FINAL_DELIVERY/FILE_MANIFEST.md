# 交付文件详细清单（DELIVER_V11_FINAL_20261209）

## 根目录文档（7 个）
| 文件 | 说明 |
|---|---|
| FINAL_SUMMARY.md | 最终总结：实测指标、与目标差距、根因、结论 |
| PROGRESS.md | 全程进度账本（每步动作/数据/问题/越权改动与回退/5.4指令执行），末尾 DONE_ALL |
| REPORT_TO_GLM54.md | 第1轮述职完整报告（G1–G14 逐门明细+全部日志路径） |
| GLM54_CONSULT_LOG.md | 5.4 第1、2次述职完整问答原文 |
| PROJECT_CONTEXT.md | 项目唯一事实源（角色/铁律/阶段） |
| DIRECTIVE_TO_GLM.md | 给 5.4 的性能优先硬指令 |
| TASK_FOR_EXECUTOR.md | 最初任务书 |

## Pod 日志（logs/，共 64 个）
| 文件 | 大小 | 说明 |
|---|---|---|
| bench_v11_1_final.json | 125508 | G13 首次401失败残片（留证） |
| bench_v11_1_final.json.inputs | 4096 | 其他日志 |
| bench_v11_1_nomtp.json | 8527952 | G13 no-MTP 全量基准 JSON（C1/C4/C8/C16+1K–1M prefill 原始数据） |
| bench_v11_1_nomtp.json.inputs | 4096 | 其他日志 |
| g10_quality16_nothink_20261208_194507.log | 1194 | G10 No-Think 15/16 质量门 |
| g10_quality16_thinking_20261208_194016.log | 1202 | G10 Thinking 16/16 质量门 |
| g11_multimodal_20261208_194630.log | 181 | G11 PyAV 缺失 BLOCKED |
| g13_bench_20261208_195424.log | 1759 | 其他日志 |
| g13_nomtp_glm54_20261208_220707.log | 5512743 | G13 no-MTP 基准运行日志（5.4修复后） |
| g14_snapshot_20261208_195826.log | 139 | G14 QAPI/快照 |
| g14_start_qapi_20261208_195808.log | 67 | G14 QAPI/快照 |
| g14_verify_qapi_20261208_195817.log | 136 | G14 QAPI/快照 |
| g1_pod_verify_sha256_20261208_200845.log | 4483 | G1 包完整性校验 |
| g2_apply_v11_1_20261208_184146.log | 8496 | G2 APPLY（含 parents[2] bug） |
| g3_full_kfix.log | 19303 | G3 早期修改版日志（留证，非包原版） |
| g3_full_kfix2.log | 26988 | G3 早期修改版日志（留证，非包原版） |
| g3_full_kfix3.log | 26987 | G3 早期修改版日志（留证，非包原版） |
| g3_full_kfix4.log | 29115 | G3 早期修改版日志（留证，非包原版） |
| g3_full_kfix6.log | 29940 | G3 早期修改版日志（留证，非包原版） |
| g3_full_kfix7.log | 29789 | G3 早期修改版日志（留证，非包原版） |
| g3_pkg_original_20261208_193154.log | 18780 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_dense_20261208_193216.log | 2691 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_guards_20261208_193216.log | 51 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_hc_20261208_193216.log | 8580 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_moe_20261208_193216.log | 207 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_norm_20261208_193216.log | 8315 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_rmsnorm_20261208_193216.log | 72 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_suites_20261208_193216.summary | 597 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_suites_driver.log | 597 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_topk_20261208_193216.log | 269 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_pkg_original_wrapper_20261208_193216.log | 45 | G3 包原版 FAIL 证据（dense/moe/rmsnorm/K64） |
| g3_round2_20261208_215643.log | 29391 | G3 round2 全量 PASS 日志（5.4批准修复后） |
| g4_nsys_guide_20261208_193338.log | 394 | G4 nsys 缺失 BLOCKED |
| g5_mtp_dryrun_20261208_193350.log | 2341 | G5 403 失败证据 |
| g5_mtp_dryrun_direct_20261208_193404.log | 3117 | G5 403 失败证据 |
| g5_mtp_dryrun_glm54_20261208_212741.log | 2341 | G5 403 失败证据 |
| g5_mtp_dryrun_ua_20261208_215114.log | 0 | G5 加UA后 dry-run 日志 |
| g5_mtp_dryrun_ua_long_20261208_215634.log | 11129 | G5 加UA后 dry-run 日志 |
| g6_humming_audit_20261208_193415.log | 256 | G6 Humming 审计/升级/probe |
| g6_humming_upgrade_20261208_193415.log | 1120 | G6 Humming 审计/升级/probe |
| g6_probe_humming_20261208_193435.log | 1502 | G6 Humming 审计/升级/probe |
| g7_ab_20261208_195424.log | 1387 | G7 C16/MAX_M A/B（401 失败） |
| g8_restore_prod_20261208_200536.log | 3992 | G8 生产档启动/恢复 |
| g8_serve_prod_20261208_193559.log | 4079 | G8 生产档启动/恢复 |
| g9_mtp_equiv_record_20261208_195028.log | 1965 | 其他日志 |
| g9_mtp_equiv_record_glm54_20261208_220535.log | 2086 | G9 MTP等价金标 record（修复后） |
| g9_nomtp_serve_20261208_194801.log | 3813 | 其他日志 |
| g9_nomtp_serve_glm54_20261208_215834.log | 5947 | G9 no-MTP 服务启动（修复后） |
| g9_nomtp_serve_glm54b_20261208_220323.log | 3730 | G9 no-MTP 服务启动（修复后） |
| glm54_round1_g3_20261208_213222.log | 29542 | 5.4第一轮修复后G3 |
| glm54_round1_recompile_20261208_212754.log | 0 | 其他日志 |
| glm54_round1_recompile_20261208_213059.log | 0 | 其他日志 |
| glm54_round1_recompile_final_20261208_213451.log | 378 | K%256 .so 重编译最终日志 |
| glm54_round1_unittest_20261208_212721.log | 11663 | 5.4第一轮8处patch后单测16/16 |
| mtp_equiv_gold.json | 78381 | G9 MTP等价金标 JSON |
| qapi.log | 559 | QAPI 网关日志 |
| quality_k2_sglang.json | 2056 | G10 质量门 JSON 明细 |
| quality_k2_sglang_nothink_20261208_194507.json | 2056 | G10 质量门 JSON 明细 |
| sglang_c16_m64.log | 61902 | 历史 C16 基线（参考） |
| sglang_c16_m64_hcoff.log | 840047 | 历史 C16 基线（参考） |
| sglang_v11_humming_prod.log | 85661 | 生产MTP档服务日志（170–183 t/s 实测来源） |
| sglang_v11_nomtp_g9.log | 64078 | no-MTP 服务运行日志 |
| sglang_v11_nomtp_glm54.log | 52058 | no-MTP 服务运行日志 |
| sglang_v11_nomtp_glm54b.log | 506190 | no-MTP 服务运行日志（最大样本） |
