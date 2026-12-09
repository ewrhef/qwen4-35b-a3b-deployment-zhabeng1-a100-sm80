# V11.1 最终收尾总结（A100-SXM4-80GB 单卡）

## 一、最终实测指标（2026-12-08，全量包 + GLM-5.4 批准修复后）
### 并发 / 单流（no-MTP 档，客户端 batch，3 次中位数，数据源 /opt/logs/bench_v11_1_nomtp.json）
- C1（≈A1 单流）e2e: 108.02 t/s
- C4 e2e: 272.32 t/s
- C8 e2e: 278.41 t/s
- C16 e2e: 283.89 t/s（C4→C16 不增长，MAMBA=24 钳并发到 4）

### Prefill（no-MTP，wall time，数据源同上）
- 1K: 0.213s / 4K: 0.377s / 8K: 0.777s / 32K: 3.17s / 90K: 24.15s / 176K: 26.12s / 1M: 187.49s

### MTP 档（生产服务日志实测）
- 单流 gen: ~170–183 t/s；accept len: 2.65–2.80；cuda graph: True

### 启动/资源（G8 生产档）
- main_model_mem=55.85GB；max_total_num_tokens=1,048,576；GPU 77,524MiB；anon≈4.78GiB；oom_kill=0

### 质量/正确性
- G10 Thinking 16/16 PASS；No-Think 15/16（markup_weather，parser 残留）
- G3 round2（GLM-5.4 批准修复后）: PASS_SELECTED_CONTRACTS wrapper=PASS cases=140
- G9 金标: complete=True eligible=True keys=27

## 二、与目标差距
| 指标 | 实测 | 目标 | 差距 |
|---|---|---|---|
| A1 单流 | 108 t/s | 156–168 | -35% |
| C16 | 284 t/s | ~1500 | -80% |
| 8K Prefill | ~10.5K t/s | ≥16K | -35% |
| 1M Prefill | 187.5s | ≤150s | +25% 慢 |
| A2 MTP 单流 | 170–183 t/s | 280–340(流水线) | 单请求口径基本达标 |

## 三、根因与遗留
1. MAMBA=24 把实际并发钳到 4（mamba cache 5 slots/req）→ C16 上不去（5.4 已确认）
2. Humming 0.1.20 冒烟失败自动回退 dp4a/triton（gemm_type 参数不兼容）
3. G5 MTP 权重差异 31/32 张量（UA 修复后可下载，未换权重，待决策）
4. G4 nsys 未装、G11 PyAV 未装（环境阻塞）
5. G12 包内无 runner（0/0 双冷启未测）
6. G14 公网 QAPI 缺 ingress（<GATEWAY_HOST> 530）；snapshot 300s 超时
7. 全部修改有备份（.bak.glm54_1 / .bak.v11_1*）与 sha256 记录，见 PROGRESS.md

## 四、结论
按全量包 + GLM-5.4（3次述职限2次执行）推进到可运行生产服务；性能未达标，主瓶颈为并发扩展（MAMBA）与 Prefill；所有数据真实落盘，未编造。
