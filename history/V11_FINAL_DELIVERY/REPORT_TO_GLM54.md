# REPORT_TO_GLM54 — V11.1 单卡 A100 真机验收述职简报

- 日期：2026-12-09（UTC）
- 执行机：`ssh <POD>`，NVIDIA A100-SXM4-80GB，cgroup `memory.max=16 GiB`，`swap=0`
- 全量包：`DELTA_V11_1_20261208`（tar SHA256 `c0940c4b0b1df997cd50a2c5901e364eaf899abe2657ea287257730c268d56ea`，MANIFEST `fd8d61bc4e1aecd19365620ebde764abf0c36359885bdad86d6975fae2951761`）
- 执行定位：按包执行 / 真机验证 / 如实记录并落盘；未修改任何源码、测试、容差、核或分派条件。此前越权改动已全部回退，Pod 安装文件与包内原版逐字节一致。

---

## ① 项目目标

在单卡 A100-SXM4-80GB（`sm_80`，无原生 FP8/FP4 Tensor Core，无 PDL）+ 16 GiB 主机 RAM cgroup 上，交付 Qwen4-35B-A3B 的 V11.1 生产部署：

- LoopUS **Loop K=2**：40 物理层 `12+16+12` → 56 虚拟层（14 QSA + 42 GDN）。
- **20.48 GB FP8 PLE 常驻 VRAM**，禁止 CPU offload。
- **1M 上下文**：`max_total_num_tokens >= 1,048,576`，真实 1M Prefill 无 OOM。
- MTP 投机解码、真 JPG/MP4 多模态、公网 QAPI、`/data` 快照。
- 质量门：Thinking **16/16**；确定性门：`455/1797/4056/8500` 双冷启逐位 **0/0**；`oom_kill=0`、`anon<15 GiB`。
- Tier 2 目标（以真机为准）：A1 无 MTP `156–168+ t/s`、A2 MTP `280–340+ t/s`、C16 同口径、8K `16K–20K+`、1M 同口径再压 15%–30%。
- 4-bit（Humming W4A8/AWQ）与 FP4 KV 仅定位为显存扩容（MRR=32 / 2M），不作为 A1 提速主线。

---

## ② 当前进度（一句话）

包完整性 G1 与生产档启动 G8 通过；Thinking 质量 16/16 通过；其余门存在 FAIL/BLOCKED（G2/G3/G4/G5/G6/G7/G9/G11/G12/G13/G14 未全绿）。**没有编造任何 PASS**；所有结果以 `/opt/logs/` 原始日志为准。当前线上已恢复生产 MTP 服务，health=200。

---

## ③ G1–G14 逐项结果与实测数据

### G1 包完整性 — PASS

- Pod 侧 `bash VERIFY_SHA256.sh`：`VERIFY_SHA256_OK`，80/80 OK；tar 与本地 SHA256 一致。
- 日志：`/opt/logs/g1_pod_verify_sha256_20261208_200845.log`

### G2 安装与离线单测 — PARTIAL / FAIL

- `APPLY_V11_1.sh` 步骤 1–6 通过：75 载荷安装、`/data` 目录、LoopUS/chat_template hook、`PATCH_RING_V10_OK`、`nvcc -O3 -arch=sm_80` 重编 `ops_v11.so`、`py_compile` 全过。
- 步骤 7 失败：包内 `tests/test_v11_1_upgrades.py` 在安装布局 `/opt/sglang_a100/tests` 下 `parents[2]` 越界，`IndexError: 2`；`APPLY_EXIT=1`。
- 该问题为包内测试路径假设 bug；未修改（已回退到包原版）。
- 日志：`/opt/logs/g2_apply_v11_1_20261208_184146.log`

### G3 5 文件 Ring + 核契约 — FAIL

- 包原版完整命令：`test_v11_kernels.py /opt/qwen4_sm80_ops_v11.so --require-wrapper`
  - 日志：`/opt/logs/g3_pkg_original_20261208_193154.log`
  - 结果：FAIL，`dense.float32.M4.K2048.bias0`，`bad_elements=32, max_abs=1.646351257048817e-3, relative_l2=2.1537516407898902e-4`。
- 包原版逐 suite（summary `/opt/logs/g3_pkg_original_suites_20261208_193216.summary`）：
  - `hc` PASS 30 cases：`/opt/logs/g3_pkg_original_hc_20261208_193216.log`
  - `norm` PASS 36 cases：`/opt/logs/g3_pkg_original_norm_20261208_193216.log`
  - `dense` FAIL：最后 PASS 为 `dense.float32.M4.K2048.bias1`；按循环顺序下一用例 `dense.bfloat16.M8.K2048.bias0` 报 `bad_elements=1, max_abs=1.953125e-3, relative_l2=7.226075792672983e-5`：`/opt/logs/g3_pkg_original_dense_20261208_193216.log`
  - `guards` PASS 1 case：`/opt/logs/g3_pkg_original_guards_20261208_193216.log`
  - `topk` PASS 4 cases：`/opt/logs/g3_pkg_original_topk_20261208_193216.log`
  - `rmsnorm` FAIL：`RuntimeError: value cannot be converted to type int8_t without overflow`，发生在测试 harness `Runner.exercise` 对 int8 输出 `fill_(-987654)`，尚未进入核验证：`/opt/logs/g3_pkg_original_rmsnorm_20261208_193216.log`
  - `moe` FAIL：`MoE gate/up BF16 h`，`bad_elements=10, max_abs=1.953125e-3, relative_l2=1.5699428812025718e-3`：`/opt/logs/g3_pkg_original_moe_20261208_193216.log`
  - `wrapper` PASS（`--suites guards --require-wrapper`）：`PASS_SELECTED_CONTRACTS wrapper=PASS cases=2`：`/opt/logs/g3_pkg_original_wrapper_20261208_193216.log`
- 已知问题（已证实）：
  - dense/moe 失败为 Group64 量化在精确平局（组内最大值一半）处的单码差异；核用真除法，torch GPU reference 用 `amax * (1/127)`，1 ulp 差异翻转；5 次重跑逐位一致，同输入 gmem 路径也出现，排除竞争/编译/结构 bug。
  - `rmsnorm` 为测试 harness 的 int8 sentinel 溢出 bug。
  - K=64 时 smem 路径 `quant8_g64_in_warp` 的全掩码 shuffle 只有 8 lane 参与，会半 warp 死锁；包原版 dense 顺序在到达 K=64 前已因 tie 失败，故本次未再次触发；此前修改版 dense-only 曾实测卡死（进程 100% CPU/GPU，已 kill），仅作已知风险记录。

### G4 nsys 节点级摸底 — BLOCKED

- Pod 无 `nsys`（`command -v nsys` 为空，`/opt/nvidia/nsight-systems/bin/nsys` 不存在）；`MODE=guide bash profile_nsys_v11_1.sh` 返回 RC=2。
- 日志：`/opt/logs/g4_nsys_guide_20261208_193338.log`
- 未安装 nsys（不擅自改环境）；未生成 `--cuda-graph-trace=node` trace。

### G5 `c93e56b` MTP 热替换 — FAIL（网络/鉴权）

- 默认镜像 `https://hf-mirror.com`：`HTTP Error 403: Forbidden`；日志 `/opt/logs/g5_mtp_dryrun_20261208_193350.log`
- 直连 `https://huggingface.co`：`URLError: [Errno 104] Connection reset by peer`；日志 `/opt/logs/g5_mtp_dryrun_direct_20261208_193404.log`
- `/data/.hf_token` 不存在；`QWEN4_HF_MIRROR` 未设置。未换权重、未改模型目录。

### G6 Humming 5 路 PK — PARTIAL（升级 PASS，probe FAIL）

- 审计：`humming-kernels 0.1.18`；日志 `/opt/logs/g6_humming_audit_20261208_193415.log`
- 升级：`0.1.18 -> 0.1.20`，`HUMMING_IMPORT_OK`、`[HUMMING_UPGRADE_OK]`；日志 `/opt/logs/g6_humming_upgrade_20261208_193415.log`
- `probe_humming_sm80.py` FAIL：4 个后端编译就绪，但 5 路 PK 在 triton runner 报
  `AttributeError: '_FallbackDisp' object has no attribute 'hidden_states_pre_quant'`
  （`probe_humming_sm80.py:219` -> `sglang/srt/layers/moe/moe_runner/triton.py:237`）；未生成 `/data/control/v11_moe_routing.json`。
- 日志：`/opt/logs/g6_probe_humming_20261208_193435.log`

### G7 C16 `MAX_M` / A2 特性 A/B — FAIL（鉴权）

- `ab_c16_and_a1_v11.py` 在 `/flush_cache` 处 `HTTP Error 401: Unauthorized`；未取得 A/B 数据。
- 日志：`/opt/logs/g7_ab_20261208_195424.log`

### G8 生产档启动 — PASS（带 Humming 回退告警）

- `CONTRACT_ALL_PASS V11.1 Ready!`；health=200。
- `main_model_mem=55.85 GB (<59)`；`max_total_num_tokens=1,048,576`；GPU 77,524 MiB；`anon=5,133,242,368 B`（约 4.78 GiB）；`oom_kill=0`。
- Humming 冒烟失败：`[humming-v11] SMOKE FAIL (gemm_type must be specify for MoE GEMM); rejecting Humming context`，按设计自动回退 dp4a/triton，未崩溃。
- 频率锁定失败（容器权限）：`The current user does not have permission to change clocks...`，未阻断启动。
- 首次启动日志：`/opt/logs/g8_serve_prod_20261208_193559.log`；server 日志 `/opt/logs/sglang_v11_humming_prod.log`
- 恢复生产 MTP 档日志：`/opt/logs/g8_restore_prod_20261208_200536.log`；当前 health=200。

### G9 无 MTP / 有 MTP 严格等价门 — FAIL（鉴权）

- 无 MTP 服务启动 PASS：`CONTRACT_ALL_PASS`；`/opt/logs/g9_nomtp_serve_20261208_194801.log`，server `/opt/logs/sglang_v11_nomtp_g9.log`。
- `verify_mtp_equiv.py --mode record` FAIL：`/flush_cache` 返回 `HTTP Error 401: Unauthorized`；未取得金标。
- 日志：`/opt/logs/g9_mtp_equiv_record_20261208_195028.log`；`/opt/logs/mtp_equiv_gold.json` 仅 871 B，为失败残片，不可用。

### G10 全量 16 题质量门 — Thinking PASS 16/16；Non-Thinking 15/16

- Thinking：**16/16 PASS**；日志 `/opt/logs/g10_quality16_thinking_20261208_194016.log`。
- Non-Thinking：**15/16**，失败项 `markup_weather`（`calls=['get_weather']`，但 `content` 仍含原始 `<tool_call>...` 标记）；日志 `/opt/logs/g10_quality16_nothink_20261208_194507.log`。
- 固定 JSON 路径被 no-think 覆盖；no-think JSON 另存 `/opt/logs/quality_k2_sglang_nothink_20261208_194507.json`；thinking 以日志为证。

### G11 JPG + MP4 双模态 — BLOCKED

- `multimodal_verify.py` 导入阶段 `ModuleNotFoundError: No module named 'av'`（PyAV 缺失），未发出多模态请求；未安装依赖。
- 日志：`/opt/logs/g11_multimodal_20261208_194630.log`

### G12 四档双冷启 0/0 — BLOCKED（包内无 runner）

- 包内有 `serve_v11_humming_det.sh`（det 服务档）与 `verify_mtp_equiv.py`（MTP 等价），但未找到“455/1797/4056/8500 各 48 步 `max|Δlogp|` 双冷启”的可执行 runner；历史文档只引用旧 `det_final_fp8_c1/c2.json`，不是当前实测。
- 未自写测试；无 0/0 数据。

### G13 终版基准 + 1M Prefill — FAIL（鉴权）

- `bench_v11_all.py --concurrencies 4,8,16 --out /opt/logs/bench_v11_1_final.json` 在 `/flush_cache` 处 `HTTP Error 401: Unauthorized`；仅生成部分 `bench_v11_1_final.json`（125,508 B）与 `.inputs/`，不可作为完整基准。
- 日志：`/opt/logs/g13_bench_20261208_195424.log`

### G14 公网 QAPI + `/data` 快照 — PARTIAL

- `start_qapi.sh` PASS：`qapi started pid=12641 max_slots=16 model=qwen4-35b-a3b-ud-q4_k_xl`；日志 `/opt/logs/g14_start_qapi_20261208_195808.log`
- `verify_qapi_public.py` FAIL RC=2：缺 `QAPI_PUBLIC_URL/QAPI_API_KEY` 或 `/data/.qapi_public_url`、`/data/.qapi_api_key`；日志 `/opt/logs/g14_verify_qapi_20261208_195817.log`
- `snapshot_to_data.sh` TIMEOUT RC=124（300 s）；`/data/a100_qwen4_snapshot/sglang-venv.tar.gz.tmp` 3,390,046,208 B 未完成，旧 `sglang-venv.tar.gz` 4,370,407,620 B 仍在；日志 `/opt/logs/g14_snapshot_20261208_195826.log`

---

## ④ 所有问题与已证实事实

1. **全量包测试路径 bug**：`test_v11_1_upgrades.py` 第 18 行 `parents[2]` 在安装布局 `/opt/sglang_a100/tests` 下越界，APPLY 第 7 步 `IndexError: 2`。
2. **Group64 量化平局单码差异**：dense/moe 在“组内最大值一半”的精确平局处，核（真除法）与 torch GPU reference（`amax*(1/127)`）差 1 个量化码；5 次逐位一致，gmem/smem 同样出现，排除竞争/编译/结构 bug；影响约 1e-3 量级，低于 BF16 分辨率。
3. **K=64 smem 死锁**：`quant8_g64_in_warp` 的全掩码 `__shfl_xor_sync` 在只有 8 lane 进入时是未定义行为；K=64/M<=4 会卡死。包原版 dense 顺序在到达 K=64 前已因 tie 失败，本次未再次触发；此前修改版 dense-only 曾实测卡死并 kill。
4. **rmsnorm harness int8 溢出**：`Runner.exercise` 对非浮点输出 `fill_(-987654)`，int8 输出直接 `RuntimeError`；测试未进入核验证。
5. **`/flush_cache` 401**：服务器设置了 admin key，而包内 `verify_mtp_equiv.py`、`ab_c16_and_a1_v11.py`、`bench_v10_all.py` 均不带鉴权头；G7/G9/G13 因此失败。
6. **Humming 0.1.20 API 不兼容**：`gemm_type must be specify for MoE GEMM`，冒烟失败自动回退；`probe_humming_sm80.py` 报 `_FallbackDisp` 缺 `hidden_states_pre_quant`；无 routing json。
7. **nsys 缺失**：G4 无法执行；未安装。
8. **HF 网络/鉴权**：默认镜像 403，直连 reset，无 `/data/.hf_token`；G5 无法 dry-run/热替换。
9. **PyAV 缺失**：G11 无法生成 MP4。
10. **G12 无 runner**：包内没有四档双冷启 0/0 的可执行比较脚本。
11. **QAPI 凭证缺失**：`/data/.qapi_public_url`、`/data/.qapi_api_key` 不存在；公网验收无法进行。
12. **snapshot 超时**：300 s 未完成 venv 打包，`.tmp` 3.39 GB 残留；未删除。
13. **无 OOM**：G8/G9/G10 期间 `oom_kill=0`；生产档 `anon=5,133,242,368 B`，GPU 77,524 MiB。
14. **已回退**：所有此前的测试路径守卫、K%256 分派、dense/MoE/wrapper 容差、rmsnorm sentinel 改动均已用包内 payload 原文件覆盖；`.cu`/`test_v10_kernels.py`/`test_v11_1_upgrades.py` 的 sha256 与包内原版逐字节一致；`.so` 用 APPLY 同参数重编为 `f1eb5ef8e01c035c5d0fb59d8db7749048e0edfcbf4949f7003f6153a89a05ae`；本地全量包/tar 未改。

---

## ⑤ 测试日志绝对路径清单

- G1：`/opt/logs/g1_pod_verify_sha256_20261208_200845.log`
- G2：`/opt/logs/g2_apply_v11_1_20261208_184146.log`
- G3 完整：`/opt/logs/g3_pkg_original_20261208_193154.log`
- G3 summary：`/opt/logs/g3_pkg_original_suites_20261208_193216.summary`
- G3 hc：`/opt/logs/g3_pkg_original_hc_20261208_193216.log`
- G3 norm：`/opt/logs/g3_pkg_original_norm_20261208_193216.log`
- G3 dense：`/opt/logs/g3_pkg_original_dense_20261208_193216.log`
- G3 guards：`/opt/logs/g3_pkg_original_guards_20261208_193216.log`
- G3 topk：`/opt/logs/g3_pkg_original_topk_20261208_193216.log`
- G3 rmsnorm：`/opt/logs/g3_pkg_original_rmsnorm_20261208_193216.log`
- G3 moe：`/opt/logs/g3_pkg_original_moe_20261208_193216.log`
- G3 wrapper：`/opt/logs/g3_pkg_original_wrapper_20261208_193216.log`
- G4：`/opt/logs/g4_nsys_guide_20261208_193338.log`
- G5 默认镜像：`/opt/logs/g5_mtp_dryrun_20261208_193350.log`
- G5 直连：`/opt/logs/g5_mtp_dryrun_direct_20261208_193404.log`
- G6 审计：`/opt/logs/g6_humming_audit_20261208_193415.log`
- G6 升级：`/opt/logs/g6_humming_upgrade_20261208_193415.log`
- G6 probe：`/opt/logs/g6_probe_humming_20261208_193435.log`
- G7：`/opt/logs/g7_ab_20261208_195424.log`
- G8 首次生产档：`/opt/logs/g8_serve_prod_20261208_193559.log`
- G8 server：`/opt/logs/sglang_v11_humming_prod.log`
- G8 恢复生产档：`/opt/logs/g8_restore_prod_20261208_200536.log`
- G9 无 MTP 启动：`/opt/logs/g9_nomtp_serve_20261208_194801.log`
- G9 无 MTP server：`/opt/logs/sglang_v11_nomtp_g9.log`
- G9 record：`/opt/logs/g9_mtp_equiv_record_20261208_195028.log`
- G9 残片 gold：`/opt/logs/mtp_equiv_gold.json`（871 B，不可用）
- G10 thinking：`/opt/logs/g10_quality16_thinking_20261208_194016.log`
- G10 no-think：`/opt/logs/g10_quality16_nothink_20261208_194507.log`
- G10 no-think JSON：`/opt/logs/quality_k2_sglang_nothink_20261208_194507.json`
- G11：`/opt/logs/g11_multimodal_20261208_194630.log`
- G12：无（包内无 runner）
- G13：`/opt/logs/g13_bench_20261208_195424.log`
- G13 部分 JSON：`/opt/logs/bench_v11_1_final.json`（125,508 B，非完整）
- G14 start：`/opt/logs/g14_start_qapi_20261208_195808.log`
- G14 verify：`/opt/logs/g14_verify_qapi_20261208_195817.log`
- G14 snapshot：`/opt/logs/g14_snapshot_20261208_195826.log`
- QAPI 网关日志：`/opt/logs/qapi.log`

---

## 当前 Pod 状态（2026-12-09 20:08 UTC）

- 生产 MTP 服务运行中：`127.0.0.1:30000`，health=200；`CONTRACT_ALL_PASS`；GPU 77,524 MiB；`anon=5,133,242,368 B`；`oom_kill=0`。
- QAPI 网关运行中：`127.0.0.1:18080`，pid 12641，`max_slots=16`。
- `.so`：`/opt/qwen4_sm80_ops_v11.so` sha256 `f1eb5ef8e01c035c5d0fb59d8db7749048e0edfcbf4949f7003f6153a89a05ae`；源码与包内原版一致。
- 本地全量包与 tar 未改；G1 MANIFEST 完整性成立。

---

## 结论

按全量包原版完成了可执行的 G1–G14 全部门并落盘。通过项：G1、G8、G10-Thinking（16/16）。未通过/受阻项：G2（包测试路径 bug）、G3（dense/moe tie、rmsnorm harness overflow、K=64 潜在死锁）、G4（nsys 缺失）、G5（HF 403/reset）、G6-probe（Humming API）、G7/G9/G13（`/flush_cache` 401）、G11（PyAV 缺失）、G12（无 runner）、G14（QAPI 凭证缺失、snapshot 超时）。未修改任何源码/测试/容差，未编造 PASS。
