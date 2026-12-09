# 实测基线（2026-10-22/23，A100-SXM4-80GB，Coder390 W8A8）

## 生产配置（最后一次运行的完整参数）
```
模型      /opt/models/coder390/INT8/W8A8-512k   (W8A8 int8, 31.4 GiB)
草稿      /opt/models/coder390/dflash2/DFlash2-BF16
模板      /opt/models/coder390/identity/chat_template.jinja   (品牌身份, 46 字符)
量化      --quantization w8a8_int8   KV: fp8_e4m3
上下文    524288        池 577,472 token
调度      mem-fraction 0.92  chunked-prefill 8192  max-mamba-cache 104 (≈20 并发)
投机      DFlash2 n=6 / block=6   num-continuous-decode-steps 4
注意力    flashinfer   mamba extra_buffer   disable-prefill-cuda-graph
图        cuda-graph-max-bs-decode 20
优先级    --enable-priority-scheduling --disable-priority-preemption --default-priority-value 0
线程      OMP/MKL/OPENBLAS/NUMEXPR = 4（cgroup 只有 4 核）
```

## 速度（直连 127.0.0.1:8000，tokenizer 精确计）
| 场景 | 数值 |
|---|---|
| C1 decode @5K，短输出，思考关 | 152 tok/s |
| C1 decode @20K | **91–133**（中位 ~115；随接受长度 2.6–4.9 波动） |
| C1 decode @50K | 101 tok/s |
| C1 decode @100K | 100 tok/s |
| C16 总吞吐 | **212–216 tok/s**（每路 61） |
| C20 总吞吐 | 200–281 tok/s |
| 短期高峰（300 token 生成） | 164–167 tok/s |

## 首字（TTFT）
| 场景 | 冷 | 热（前缀缓存命中） |
|---|---|---|
| 5K | 0.19 s | — |
| 20K | 3.4 s | 0.24 s |
| 30K | **5.93 s**（另一次测得 2.37 s，部分命中） | **0.36 s** |
| 50K | 7.8 s | — |
| 100K | 20.0 s | — |
| 128K | 40.8 s | — |
| 256K | **150.6 s** | — |

物理下界：27.8B × 256K ≈ 1.26e16 FLOPs；A100 INT8 峰值 624 TOPS → 理论 ≥20 s。
30K 预填等效 ≈280 TFLOPS（45% MFU）。

## 质量（可执行评测，`eval_set.py`）
8 道代码题（全部带单测）+ 3 道推理题：

| 配置 | 代码 | 推理 |
|---|---|---|
| 思考关 | **8/8** | 2/3 |
| 思考开（生产默认） | 7/8（lru 缺 OrderedDict import） | **3/3** |

结论：EfficientThink 微调必须保留思考；关思考可换 3–5 倍速度。

## 客户端兼容性（`compat_matrix.py`）
15/15 通过：basic / stream+usage / max_completion_tokens / effort=max / effort=none /
effort=high / system 数组 / tools auto / tools 指定 / stop / json_mode /
/v1/completions / /v1/messages / /v1/responses / /v1/models

## 有效的优化（保留）
| 改动 | 效果 |
|---|---|
| 线程数 207 → 23（OMP=4 等） | decode +11% |
| `--num-continuous-decode-steps 4` | C16 +32%，单路 +12% |
| DFlash2 n=6/block=6 | decode 52 → 133 |
| `nice +10` 降 jupyter/code-server 优先级 | 稳定 |

## 试过并否决（勿再试）
TBO（单卡非 EP 不支持）、`--schedule-conservativeness 0.6`（OOM）、
`--stream-interval 2`（无收益）、`schedule-policy lpm`（无收益）、
`--max-prefill-tokens 16384`（无收益）、chunk 12288/16384（OOM/无收益）、
`--linear-attn-backend flashinfer`（与 extra_buffer 冲突）、
`--speculative-num-draft-tokens 7`（C1 −13%）、
**INT4 W4A16**（marlin 预填要反量化：20K 冷首字 6.36s vs 3.39s，C16 111 vs 212 → 否决）。
A100 结论：**W8A8 双向最优**（INT8 张量核预填/批量解码都是原生）。
