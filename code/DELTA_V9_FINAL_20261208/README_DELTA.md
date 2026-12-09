# DELTA_V9_FINAL_20261208（V8 + 2 个离线 hotfix）

**V9 只做离线修，不冒充已验证：**
1. `qwen_sparse_attn_backend.py` 的 Paged Prefill 增加 FP4 guard，避免把 `torch.float4_e2m1fn_x2` 塞给 Triton；
2. FP4 解压的 `scale_mode/k_gscale/v_gscale` 改为 `QWEN4_FP4_SCALE_MODE/K_GSCALE/V_GSCALE` 可覆盖并打印；
3. 新增 `tests/test_1m_budget.py`，按 `page_size` 做保守预算，拒绝 `1,048,560` 这种“页先占满、Draft/生成拿不到页”的输入；
4. 新增 `POSTMORTEM.md`，把 FA2 装完没重启、shim 废数字、1M 页死锁、200K 僵尸 OOM 全部写死。

其余 payload 文件与 V8 相同，未在 pod 上重新 Boot；V9 不能当作性能验收包。

基线：`BUNDLE_A100_Qwen4_20261207.tar.gz`（`bundle_baseline`，570 files / 21 MB）。

本包是**严格按 pod 绝对路径组织的增量包**：`payload/opt/...` 与目标机 `/opt/...` 一一对应；`FILES.tsv` 给出目标路径、权限、类别、sha256；`APPLY.sh` 按表安装并自动备份；`AUDIT_V6_CHECKLIST.md` 是强 AI v6 指令的逐条实现/测试/缺陷清单。

## 先看结论

**目标没有全部实现。** 已落地并验证的：v6 离线核 `ALL_OK`、FP8 终版 A2 224.5 / C16 899.3 / 8K 12,429.9、HC off 质量 16/16、Draft 共享 0.96 GiB、真 FA2 2.8.3 已编译安装。未闭环的：真 FA2 下 FP4、1M Prefill、HC INT8 质量、Draft +2.2 GB、残余 BF16 清零、A2≥300/C16≥1,400/8K≥18K。

## 旧包漏项（本包已补）

旧 `DELTA_V6_FINAL_20261207.tar.gz` 只按分类目录放“新增文件”，不是可 apply 的差异包，且漏了终版运行必需项：

| 漏项 | 后果 |
|---|---|
| `/opt/qwen4_sm80_ops_v4.so` + `qwen4_sm80_ops_v4.cu` | `serve_v6_fp8.sh` 的 `QWEN4_HC_SO` 默认指 v4；终版 HC BF16 必需。基线只有 `kernel/moe_dp4a.so`，没有 v4 |
| `sglang/srt/models/qwen4_loopus_port.py` | INT8 权重上做 LoopUS LoRA merge；旧版只接受 BF16，会抛 `LoopUS merge needs BF16 weight` |
| `sglang/srt/speculative/eagle_worker_v2.py` | `_share_draft_io()` 共享 target `embed_tokens`/`lm_head`；不包含则丢 0.96 GiB |
| `sglang/srt/model_executor/model_runner.py` | 实际运行的 model_runner 版本，基线只有空 `.diff` |
| `qsa/kernel.py`、`qsa/qsa_indexer.py` | `QSA_TOPK_TORCH_MAX_ROWS` 与 paged prefill 路径 |
| `fused_moe_triton_config.py` + 6 个 `E=256...json` | A100 INT8 W8A8 MoE tuned config |
| `torch/utils/cpp_extension.py`、`flashinfer/.../sampling.cuh` | CUDA 12.8 / C++20 构建修复 |
| `serve_mtp_1m.sh` 的 `MOE_DP4A_M1=1`、`LD_LIBRARY_PATH` | 你点名的发现 4；本包已修，`bash -n` 通过，未 Boot |
| `serve_v6_fp8.sh` 默认 `HC_INT8=1/CPP=16384` | 与实测 16/16 的 `0/8192` 不一致；本包已改为 `0/8192` |
| `serve_v6_fp4.sh` 旧 `HC_INT8=1 + HC_SO=v6.so` | 会踩 HC INT8 质量崩；本包已改为 `0 + v4.so` |

`k2r.sh` 与基线**完全相同**（sha256 `54b5269e...f65f5`），所以不放入 payload，只放 `reference/k2r.sh` 作为完整性核对；`serve_v6_fp8.sh` 直接调用基线里的 `/opt/sglang_a100/k2r.sh`。

## 目录

```text
payload/opt/...                 33 个差异文件（目标绝对路径镜像）
docs/Qwen4_A100_v7_FINAL.md     终版报告（已修正 mtp-share 误判）
docs/flash_attn_build5.log      FA2 2.8.3 构建日志
logs/                           关键实测 JSON / boot log / 1M 失败输出
reference/k2r.sh                基线同文件（sha 与 BUNDLE 一致，不覆盖）
reference/flash_attn_sdpa_shim.py  旧 SDPA shim（仅参考；真 FA2 已装，不要覆盖）
AUDIT_V6_CHECKLIST.md           7 大发现 + 5 改造 + Phase 1–4 + bug 清单
FILES.tsv                       目标路径 / 权限 / 类别 / sha256 / payload 源
APPLY.sh                        按 FILES.tsv 安装 + 自动备份
VERIFY_SHA256.sh                校验 payload
RESTORE.sh                      用 `.bak.delta_v8_20261208` 回滚
CHANGED_VS_BUNDLE.txt           逐文件相对 BUNDLE 的说明
MANIFEST.sha256                 包内所有文件 sha256
```

## 应用

```bash
tar -xzf DELTA_V8_FINAL_20261208.tar.gz
cd DELTA_V8_FINAL_20261208
bash VERIFY_SHA256.sh
sudo bash APPLY.sh
```

要求目标机已装基线 `BUNDLE_A100_Qwen4_20261207.tar.gz`（至少存在 `/opt/sglang-venv`、`/opt/sglang_a100/k2r.sh`、模型目录）。本包不含模型权重、SGLang 原版源码树、`k2r.sh`、FA2 wheel。

## 终版启动

```bash
cd /opt/sglang_a100
QWEN4_HC_INT8=0 CPP=8192 MPT=8192 bash serve_v6_fp8.sh
```

- `serve_v6_fp8.sh` 现在默认 `HC_INT8=0`、`CPP=8192`、`MPT=8192`，与实测 16/16 配置一致；可 env 覆盖。
- `QWEN4_HC_INT8=1` 实测质量 5/16，工具调用空 `content`，不能作为终版。
- 真实 FA2 已装：`flash_attn 2.8.3` + `flash_attn_2_cuda...so`。**装好后尚未 Boot 过**；旧 FP4 16.7 t/s 是 shim/triton 路径，不能判 FP4 死刑。

## 回滚

覆盖前自动备份为 `<目标路径>.bak.delta_v8_20261208`：

```bash
sudo bash RESTORE.sh
```
