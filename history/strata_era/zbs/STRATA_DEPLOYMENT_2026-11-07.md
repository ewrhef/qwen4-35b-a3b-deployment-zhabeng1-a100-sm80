# Strata 部署重要信息（2026-11-07）

目标：在 A100-80G 上部署 SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated IQ3_S，使用 Strata，追求最高 decode / 最大 prefill / 最快 TTFT；不降级配置。

## 1. 关键结论

- SC117 官方 README 明确支持 Strata：不需要 patched build，Strata 把 SC117 当普通 GSQ-RCO pack。
- 但 A100 sm80 不在 Strata 官方 feed；必须源码构建。
- Strata 构建脚本分两个变体：
  - VARIANT=cuda12：archs 60;61;70;75;80;86;89，min driver 575.51，包含 sm80。
  - VARIANT=cuda13：默认 archs 75;86;89;120，不含 sm80。
  - 注意：这不是说 CUDA 13 不支持 sm80。CUDA 13 官方仍支持 Turing(sm75) 到 Blackwell，Ampere sm80 仍在支持范围内；是 Strata 的 cuda13 构建配置刻意省略了 sm80（收窄构建矩阵/产物体积，A100 不是其主目标）。A100 要跑，选 cuda12，或用 CUDA 13 工具链并自行把 80 加进 ARCHS。
- 当前 Pod：nvcc 12.6，驱动 595.91.07 / CUDA 13.2；cuda12 变体匹配（min driver 575.51）。
- 官方 feed 无 sm80；自编译 Strata 有 IQ 量化质量风险（Strata issue #4879），必须做严格质量/工具调用验收。
- 当前 llama.cpp 使用 79.3/81.9GB，仅约 2.0GB 空闲；跑 Strata 前必须停 llama/qapi 并保留回滚。

## 2. SC117 Strata 资产

必须下载：

- IQ3_S shard1 + shard2（已有）
- mtp-q2_0.gguf（Strata 用；llama.cpp 用 mtp-Q4_0）
- strata/rt/*（Strata runtime 目录，约 0.77GB）
- mmproj（可选，视觉用；追求速度建议 vision off）

Strata 启动需要的字段：

    --pack     <由 SC117 IQ3_S 重新生成的 pack>
    --native   ./model/IQ3_S/...-00001-of-00002.gguf
    --mtp      ./model/strata/rt
    tokenizer  <新 pack 的 tokenizer 目录>
    vision.model <SC117 shard1；vision off 时不需要>

重要：必须为 SC117 重新生成 native pack。不能复用官方 GSQ-RCO 的 pack，因为移植改变了 tensor offsets，旧 pack 会报 native_experts.txt does not match the model。

生成 pack：

    python tools/iq_pack.py       --gguf /opt/models/qwen3.8-flash-iq3s-sc117/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf       --out /opt/strata/packs/sc117_iq3_s

两个 shard 必须放在同一目录，packer 会自动找 shard2。

## 3. Strata 构建（A100 sm80）

源码：Niko1221/Strata，构建脚本 packaging/build_cuda_linux.sh。

    VARIANT=cuda12     ARCHS='60;61;70;75;80;86;89'     BUILD_VISION=0     packaging/build_cuda_linux.sh

说明：

- ARCHS 保留 cuda12 完整集合，避免 package_engine 的 arch 校验失败；实际 A100 用 sm80。
- BUILD_VISION=0 只构建文本引擎，减少构建/运行开销；需要视觉再单独构建 strata-vision。
- 依赖：CMake/Ninja、Python venv + requirements.txt/requirements-build.txt、pinned third_party/llama.cpp（setup.get_llama_cpp()）。
- 产物：out-engine-cuda12；引擎为 strata + libstrata_kq.so。
- 如果只想要最小构建，可尝试 ARCHS=80，但 packaging/package_engine.py 可能拒绝；先用完整 cuda12 集合。

## 4. 已查到的性能参考

- SC117 README（Strata，双 GPU layer split，448-token decode）：
  - decode 104.4 tok/s
  - prefill 3035.1 tok/s @ 41K
  - speculative acceptance 67.1%
  - shard1 51.28GiB，expert cache 12095 slots
- Strata 4090 48GB + Qwen3.8-Flash-Next IQ3_S（issue #5005）：
  - prefill 4057-4419 tok/s
  - decode 160-162 tok/s
  - MTP acceptance 78.4%
  - 131K、KV int8、vision off、parallel 1、spec=6、spec-min-p=0.70、expert cache 39.65GB
- 5090：约 5K prefill / 150 decode（同路线）
- 2x3090 配方：4,191 prefill / 111.5 decode
- 当前 A100 + llama.cpp：prefill 1.4-1.5K、decode 68-93；差距是引擎。

## 5. 激进配置起点（A100 单卡）

参考 4090/SC117 与 A100 80GB：

    strata launch --family qwen --model iq3_s       --context 262k --vision off --parallel 1       --set spec=6 --set spec-min-p=0.70       --set vram-reserve-mib=1024       --set prefill=auto:32768       --set STRATA_HC_Q8=1       --pack /opt/strata/packs/sc117_iq3_s       --native <shard1> --mtp <strata/rt>

- A100 80GB 可全放 55GB 权重，不需要 4090 的 39GB expert cache；但 expert profile/cache 仍可提高 MoE 命中。
- 先 262K，再试 512K/1M；KV int8 与 vram-reserve-mib 按显存调。
- 先 --parallel 1、spec=6/p-min=0.70；再扫 spec=4/6、p-min。
- vision off：Strata 实测 --vision 会让 prefill 慢约 40%、decode 慢 30-50%。

## 6. 风险

1. A100 sm80 不受官方支持；自编译无官方质量保证。
2. issue #4879：本地编译 Strata 可能静默降低 IQ 量化质量；必须做代码/JSON/工具调用/长上下文验收。
3. DFlash2 必须目标匹配；SC117 无专用 DFlash2，只能用 MTP/Strata pack；不要拿 incoai/hotocooo 的 DFlash2 硬套。
4. 需要停 llama/qapi 才能腾出 80GB；必须保留当前 llama 回滚脚本和配置。
5. 当前网络/CF tunnel 已稳定；Strata 测试期间建议只动本地服务，不同时改 tunnel。

## 7. 执行顺序

1. 下载 strata/rt 和 mtp-q2_0.gguf；
2. 拉 Strata 源码，准备 venv/CMake/Ninja/llama.cpp；
3. cuda12 + sm80 源码构建；
4. iq_pack 生成 SC117 pack；
5. 停 llama/qapi，启动 Strata，先短上下文 smoke；
6. 验收：prefill、TTFT、decode、MTP acceptance、工具调用、长上下文；
7. 与 llama.cpp 对比；满意再切 qapi upstream，保留回滚。

## 7.5 构建进展（2026-11-07）

- GitHub 的 main 源码归档缺少 tools/、third_party/ggml/、third_party/ggml-tq/、tests/ 等目录（export-ignore），不能直接构建。
- 已补齐：
  - pinned llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d（gh-proxy zip）；
  - tools/iq_pack.py、strata_pack.py、pack_index.py、mtp_fetch.py（raw）；
  - third_party/ggml 的 LICENSE/VERSION.txt/ggml-common-tq.h/ggml-common.h；
  - third_party/ggml-tq/tq.cuh、tq-mmq-tiles.cuh；
  - tests/core/dma_batch_parity.cu、tests/cuda/hc_q8_stream_test.cu。
- ninja 1.13.2 装在 /opt/strata/venv。
- CMake 已配置成功：CUDA arch 60;61;70;75;80;86;89，trellis MMQ overlay 已开，build-cuda12 生成。
- 构建已启动，日志 /opt/iq3s/logs/strata_build.log；目标 strata + strata_kq。
- CMake 测试块在归档源码里被异常注册；已通过补文件解决，若还有缺文件继续单个补齐。

## 8. 来源

- SC117 README：https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF
- Strata 源码：https://github.com/Niko1221/Strata
- build_cuda_linux.sh：https://github.com/Niko1221/Strata/blob/main/packaging/build_cuda_linux.sh
- Strata issue #5034（A100 sm80 自编译）：https://github.com/Niko1221/Strata/issues/5034
- Strata issue #5005（4090 IQ3_S 4.1K/160）：https://github.com/Niko1221/Strata/issues/5005
- Strata issue #5237（无审查 MTP vs DFlash2）：https://github.com/Niko1221/Strata/issues/5237
- Strata issue #4879（自编译 IQ 质量风险）：https://github.com/Niko1221/Strata/issues/4879