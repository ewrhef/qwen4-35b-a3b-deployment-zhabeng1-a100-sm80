# IQ3_S A100 效率排查与优化方案（2026-11-06）

目标：解释 SC117/Qwen3.8-Flash-Next IQ3_S 在 A100-80G + llama.cpp 上 prefill 约 1.5K、decode 64-88 的原因，并给出可落地方案。
当前服务：512K、4 槽、MTP4、f16 KV、mmproj GPU；llama/qapi/public IPv4 均 200。

## 1. 实测与 A100 利用率

| 指标 | 实测 | 估算利用率 |
|---|---:|---:|
| prefill（2K prompt） | 1.1-1.6K tok/s | 约 4-6% BF16 峰值（6B active） |
| decode 1 槽 | 84-88 tok/s | 约 11% HBM 带宽（约 2.6GB/token） |
| decode 4 槽 | 64-68 tok/s | 约 8-9% HBM 带宽 |
| decode 4 槽 + mmproj GPU | 64 | 同上 |

假设：125B 总参 / 6B active，IQ3_S 3.5bpw，A100 312 TFLOPS BF16、2.0TB/s。

## 2. 根因

1. A100 是 sm80，没有原生 FP8/FP4；IQ3_S 要 dequant 成 FP16/BF16，lookup 与 dequant 开销大，6% MFU 是这条路径的典型值。
2. llama.cpp 的 qwen4exp/QSA/GDN/MoE kernel 在 sm80 上不成熟；QSA 稀疏选择、MoE gather、GDN、hyper-connection 都额外吃时间。
3. 上下文越长 decode 越慢：llama.cpp issue #28734 的 A100 实测 32K decode 46.5，250K 只有 20.1；我们 512K 会比 262K 慢。
4. 4 槽不是单流快路径：-np 4 + kv-unified 增加 compute buffer 和连续批处理开销；1 槽 84-88，4 槽 64-68。
5. mmproj/vision 有代价：Strata issue #4987 实测 --vision 让 prefill 慢约 40%、decode 慢 30-50%；我们 mmproj GPU 约掉 4 tok/s，长上下文可能更明显。
6. MTP 已接近最优：draft 4 最好；draft 5 约 78，draft 8 约 50，12 更差；spec-draft-p-min 0.5 把 acceptance 提到 63.5% 但 decode 降到 60。
7. IQ3_S 的 IQ4_NL lookup 格式偏慢；官方 Q2_0 能到约 94 tok/s，因为它避开 lookup，但质量从 93.26 降到 89.07。
8. 模型 n-gram/PLE 表 28.8GB 在磁盘 mmap；社区提示驻留内存可让 prefill 快约 1.7 倍；容器 cgroup 只有 16GiB，装不下。
9. 当前编译：GGML_CUDA_FORCE_MMQ=OFF、FA_ALL_QUANTS=OFF、GRAPHS=ON、arch=80。MMQ 对 IQ 量化可能有用，FA_ALL_QUANTS 主要影响 4-bit KV。

## 3. 优化矩阵

| 优化 | 预期收益 | 代价 | 建议 |
|---|---|---|---|
| 1 槽替代 4 槽 | decode +25-30% | 并发降到 1 | 单流优先 |
| 去掉 mmproj/vision | decode +4-6%，长上下文 prefill 可 +40% | 失去视觉 | 纯文本生产 |
| 512K 降到 262K | 长上下文 decode 提升 | 上下文减半 | 不需要 512K 时 |
| GGML_CUDA_FORCE_MMQ=ON | 未知，可能 +5-15% | 需重编 | 值得一次 A/B |
| FA_ALL_QUANTS=ON | f16 KV 基本无用 | 需重编 | 1M q8 profile 再开 |
| Q2_0 量化 | 约 94 decode | 质量约 95.6% | 质量可接受时 |
| n-gram 全驻留 | prefill 约 1.7 倍 | 28.8GB > 16GiB | 不可行 |
| vLLM/SGLang + AWQ | 可能大幅提升 | SC117 无 AWQ 权重 | 需另量化 |
| Strata 引擎 | 2x3090 4K prefill/111 decode | A100 不在支持列表 | 风险高 |

## 4. 推荐 profile

- Speed：1 槽、512K、MTP4、f16、不加载 mmproj；目标 84-88。
- Balanced（当前）：4 槽、512K、MTP4、f16、mmproj；64-68。
- 1M：1 槽、q8 KV、MTP4、无 mmproj；57-70，显存临界。

## 5. 下一步

1. 后台用 -DGGML_CUDA_FORCE_MMQ=ON -DGGML_CUDA_FA_ALL_QUANTS=ON 编 llama-bench（不装 UI），对比 pp/tg。
2. 有增益再重编 llama-server，1 槽/4 槽各测一次。
3. 无改善则保持当前 4 槽或切 1 槽；不再反复长测。

## 6. 来源

- llama.cpp issue #28734：https://github.com/ggml-org/llama.cpp/issues/28734
- llama.cpp issue #30005：https://github.com/ggml-org/llama.cpp/issues/30005
- llama.cpp issue #28633 / PR #28634：https://github.com/ggml-org/llama.cpp/issues/28633
- Strata issue #4987：https://github.com/Niko1221/Strata/issues/4987
- Strata issue #5237：https://github.com/Niko1221/Strata/issues/5237
- A100 Qwen3.8-Flash-Next 实测：https://dev.to/oooocean66/hands-on-qwen38-flash-next-and-a-glimpse-into-qwen4s-design-philosophy-llamacpp-support-2p2c
- 2x3090 配方：https://github.com/DominikBucko/qwen38-flash-next-2x3090
- 本机实测：MTP4 1 槽 84-88、4 槽 64-68；p-min 0.5 60；DFlash 标准 38-48；hotocooo 29-30；25K prefill 1605。

## 7. 关键新发现：5090/4090 的 5K 是 Strata，不是 llama.cpp

- Strata issue #5005：RTX 4090 48GB + Qwen3.8-Flash-Next IQ3_S，131K 上下文、KV int8、vision off、parallel 1、spec=6、spec-min-p=0.70、expert cache 39.65GB，实测 prefill 4,057-4,420 tok/s、decode 160-162 tok/s、MTP acceptance 78.4%。
- 5090 的 5K prefill/150 decode 属于同一引擎路线；A100 上 llama.cpp 的 1.5K/68 不是 A100 的问题，是引擎差距。
- Strata 在 A100：issue #5034 已在 2x A100 40GB（sm_80）上自编译 DeepSeek 引擎跑通；官方 feed 不带 sm80 cubin，需要源码用 CMAKE_CUDA_ARCHITECTURES=80-real;80-virtual 构建，A100 属未测试卡。
- 风险：issue #4879 报告本地编译 Strata 引擎会静默降低 IQ 量化质量，官方预编译才干净；A100 没有官方 sm80 包，只能自编译，因此必须做质量/工具调用验收。
- 要用 Strata 跑 SC117：需要 iq_pack.py 把 IQ3_S 打包成 native pack、配 expert profile/PLE，并用手写 strata serve 参数；不是即插即用。
- 可先借用的 Strata 配置：vision off（prefill 约 +40%）、parallel 1、MTP 调参、KV int8、prefill auto；但 p-min 0.5 在 llama.cpp 上实测掉速，不能照搬。

### 可行性判断

| 方案 | 预期 | 代价 |
|---|---|---|
| 保持 llama.cpp 4 槽 | 64-68 decode / 1.5K prefill | 当前可用 |
| llama.cpp 1 槽 + 无 vision | 84-88 decode / 约 1.5K prefill | 并发 1 |
| Strata A100 自编译 | 可能 2-3 倍（参考 4090 4K/160） | 构建/pack/质量验收，未官方支持 |
| 换 5090/4090 + Strata | 5K/150 已验证 | 换硬件，32/48GB 需 offload |

结论：要接近 5K/150，唯一现实路径是 Strata；llama.cpp 在 A100 上已接近这条路径的上限。是否投入 Strata A100 实验，需要您拍板。
