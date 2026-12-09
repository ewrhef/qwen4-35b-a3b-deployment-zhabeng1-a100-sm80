# V6 终版生产交付核验（2026-12-09）

## 结论

生产 Pod 上运行的已不是 V6BEST，而是 **V6 原版启动脚本 + V6 原版补丁 + 真实 V6 内核 / V4 HC 内核** 的 V6 文件级还原版本。

已启动并保持运行：

- 进程 PID：`25866`
- 启动命令：`/opt/sglang-venv/bin/python -m sglang.launch_server`
- health：`200`
- `/v1/models`：`200`
- `max_total_num_tokens=1048576`
- `kv_cache_dtype=fp8_e5m2`
- `max_running_requests=16`
- `max_mamba_cache_size=16`
- `disable_radix_cache=True`
- `enable_deterministic_inference=True`
- `chunked_prefill_size=4096`
- `max_prefill_tokens=4096`
- GPU：`80062 MiB / 81920 MiB` 已用，`oom_kill=0`

## 实际安装的 V6 文件

| 文件 | SHA256 |
|---|---|
| `/opt/sglang_a100/serve_mtp_1m.sh` | `65fe0f53a1f1d66ff8736ecf6edd2d8edb334fa7c768b456c343c112b3c62d9f` |
| `/opt/sglang_a100/k2r.sh` | `54b5269ed92943abd02c23d810a15db50260920183d44d50dd6511729f9f65f5` |
| `/opt/qwen4_sm80_ops_v6.so` | `59de521ebb6c4676ef94ebc216348f0d2138c4ccff4919df0f508033d4dece06` |
| `/opt/qwen4_sm80_ops_v4.so` | `9aef1d858981ed473443b77ca418643a4574de17bc29cf3062558c73c5191c83` |

7 个 V6 Python 补丁已覆盖安装：

- `qwen_sparse_attn_backend.py`
- `qwen4_fast_int8.py`
- `hc_mix.py`
- `hyperconnection.py`
- `kv_cache_hook.py`
- `w8a8_int8.py`
- `flash_attn/__init__.py`

启动环境额外带上了 `MOE_DP4A_M1=1`、`MOE_DP4A_SO`、`QSA_DET_TOPK=1`、`QWEN4_HC_SO=v4` 等 V6 内核相关变量；原始 `serve_mtp_1m.sh` 未显式导出 `MOE_DP4A_M1`，这是当前唯一需要说明的启动差异。

## 性能实测

按 V6 历史同口径（`/generate`，512 input / 160 output）：

- A2 单流：`208.3 / 209.0 / 212.2 t/s`
- C16：wall `2.50s`，`1107.9 t/s`；复测 `1125.9 t/s`

V6 历史最佳记录：

- A2：`246.7–274.0 t/s`
- C16：`1,415.9–1,455.7 t/s`

**性能没有回到历史值。** 原因已核查：

1. 当前 Pod 只有 V11.1 基座 venv，V6 包是增量包，7 个补丁只能覆盖关键文件，基座其余代码不是 V6 完整树。
2. Pod `/data/a100_qwen4_snapshot/sglang-venv.tar.gz` 是 4.1GB 完整快照，但其关键补丁哈希与 V6 包不一致，**不能当 V6 完整 venv 使用**。
3. GPU 负载时已到 1410MHz，且 `nvidia-smi -lgc` 无权限，排除单纯锁频问题。
4. 日志存在 V6 包自身也有的 `[dp4a] prealloc failed: 'W8A8Int8MoEMethod' object has no attribute '_dp4a_buffers'`。

要真正复现 246/1415，必须拿到 V6 完整 venv（整树）或完整 V6 基线；当前可用材料里没有。

## QAPI

- 本地 `127.0.0.1:18080` 正常
- `readyz=200`
- 模型名：`qwen4-35b-a3b-ud-q4_k_xl-loop2`
- 公网 `https://<GATEWAY_HOST>/v1/models` 返回 200
- 连接器保持 h2 + quic 各 4 条连接

## SSH 通道

已修复 `tail -f` 默认 1 秒轮询问题，改成 `tail -s 0.01`，常驻 SSH 管道建立成功。

实测：

- 本地命令注入 / FIFO 分发：`6–13ms`
- 端到端 SSH 命令往返（VM → Cloudflare → Pod）：`423–470ms`
- 新建独立 SSH 会话：约 `0.96s`

**200ms 未达到。** 当前 VM 到 Cloudflare 边缘/RTT 本身约 0.4s，物理链路限制；继续在 VM 上换 plink/复用只能改善会话建立，压不到 200ms。要 200ms 内必须改直连线路或就近跳板，或把执行端放到离 Pod 更近的机器。

## 回滚

V11.1 旧文件备份：

`/data/v6_deploy/backup_20261209_000317`

## 证据

- `/data/logs/v6_exact_boot.out`
- `/data/logs/v6_exact_server_info.json`
- `/data/logs/sglang_mtp1m.log`
- 本地副本：`work/v6_exact/evidence_20261209/`
