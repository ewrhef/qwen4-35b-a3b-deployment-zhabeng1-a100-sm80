# 部署历史最佳配置（v6 终版）— 执行方说明

## 是什么
历史上唯一一次全部门同时全绿的版本：v6 终版（R6，2026-12-07，原脚本 `serve_mtp_1m.sh`）。
- A2（MTP 3/4）246.7–274.0 t/s；C16 1,415.9–1,455.7 t/s；1M+MTP 263.51 s
- thinking 16/16；455/1797/4056/8500 双冷启动 0/0

本目录在 **Pod 当前已安装的 V11.1 代码** 上复刻 v6 的启动参数，不修改任何已安装文件。

## 与 V11.1 生产档的差异（只有这些）
| 项 | V11.1 生产档 | 本配置（=v6） |
|---|---|---|
| Radix 前缀缓存 | 开（把并发钳到 4 路） | **关** |
| 确定性推理 | 关 | **开** |
| mamba 槽位 | 24 | **16** |
| CPP / MPT | 4096 / 8192 | **4096 / 4096** |
| Humming | auto（冒烟必失败后回退） | **off** |

## 步骤（照做，不需要判断）
1. 把本目录两个文件传到 Pod：
   ```bash
   scp serve_v6best_on_v11.sh perf_v6_same_ruler.py <POD>:/opt/sglang_a100/
   ```
2. 启动（会自动停掉当前服务）：
   ```bash
   bash /opt/sglang_a100/serve_v6best_on_v11.sh 2>&1 | tee /opt/logs/v6best_boot.log
   ```
   - 必须看到 `[CONTRACT_ALL_PASS] V11.1 Ready!`
   - 末尾"并发核查"必须 **看不到** `capped to 4`
3. 测速（同 v6 口径）：
   ```bash
   /opt/sglang-venv/bin/python /opt/sglang_a100/perf_v6_same_ruler.py 2>&1 | tee /opt/logs/v6best_perf.log
   ```
4. 如需 QAPI 对外：`bash /opt/sglang_a100/start_qapi.sh`

## 失败怎么办
| 现象 | 处理 |
|---|---|
| 启动 OOM / KV < 1,048,576 | 原样记录，回到生产档：`bash /opt/sglang_a100/serve_v11_humming_prod.sh` |
| 日志仍有 `capped to 4` | 原样记录日志，不要自行改参数 |
| 单流明显低于 200 t/s | 再跑一次 `DET=0 TAG=v6best_nodet bash /opt/sglang_a100/serve_v6best_on_v11.sh`，再测速一次，两份结果都传回 |
| 想测 v6 的另一档 | `MAMBA=24 TAG=v6best_m24 bash ...`（v6 该档实测 C16=1,455.7） |

## 传回
把下面文件传回本地 `Downloads`：
`/opt/logs/v6best_boot.log`、`/opt/logs/v6best_perf.log`、`/opt/logs/perf_v6best_*.json`、`/opt/logs/sglang_v6best*.log`
