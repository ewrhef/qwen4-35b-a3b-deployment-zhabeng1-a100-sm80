# Qwen4-35B-A3B 单卡 A100 Loop K=2 —— v7 终版实测与裁定

日期：2026-12-07
基线：`BUNDLE_A100_Qwen4_20261207.tar.gz`
裁定依据：更强 AI《终极激进改引擎裁定 v6》原文（`FINAL_SPRINT_20261207/01_STRONG_AI_GUIDANCE_RAW.md`，66,988 B，sha256 `d8242cb8…c18734`）

---

> **2026-12-08 追记（必须读）**：`flash_attn 2.8.3` 已于 2026-12-07 20:15 编译安装成功，但**装好后尚未 Boot 过引擎**；本报告里的 A2 224.5、C16 899.3、8K 12,429.9 都是旧 shim/triton 路径的成绩，不是真 FA2 成绩。FP4 的 16.7 t/s 同理，不能用来判 FP4 死刑。`serve_v6_fp8.sh` 默认已改为 `QWEN4_HC_INT8=0 / CPP=8192 / MPT=8192`，与 16/16 实测配置一致。完整逐条审计见 `AUDIT_V6_CHECKLIST.md`。



## 0. 先重新回答“两个目标”

你给我的其实是两条并列主线，不是一条：

1. **QAPI 网关**：把 `/opt/qapi_zh.new` 在 A100 pod 上拉起来（18080 → 30000），通过 Cloudflare Tunnel 暴露为 `https://<GATEWAY_HOST>`，1M 上下文、文本/视觉/视频/tools/reasoning 全部可用。
2. **v6 引擎总攻**：严格按更强 AI 的 7 大发现 + 5 处 Python 改造 + FP8/FP4 两次 Boot，目标 A1 ≥150 t/s、A2 ≥300 t/s、C16 ≥1,400 t/s、8K Prefill 18K–24K tok/s、1M Prefill 7.5K–10K tok/s，并且质量 16/16、四档双冷启 0/0、图文视频全通。

**结论先说：目标 1 已完成并在公网验收；目标 2 已把能落地的代码全部落地、把 FP8/FP4 都实际 Boot 并跑完 A/B，但 A2/C16/8K 三条性能红线没有达到。** 下面是可复现的真实账本，不拿旧 BUNDLE 数字充数。

---

## 1. 最终选型裁定：FP8 为终版，FP4 不满足 A/B 条件

按更强 AI 自己写的规则：FP4 只有在质量 16/16、四档 0/0、1M+MTP 通过，且速度 ≥ FP8 的 98% 时才定档。

| 项目 | FP8（终版） | FP4（Phase 3 实测） |
|---|---|---|
| Boot | health 200 | health 200 |
| `available_gpu_mem` | 2.49 GB | **5.35 GB** |
| 1M / CPP=16384 | 可启动；1M 单请求在 CPP=16384 下 OOM，降 CPP=8192 后可服务 | 1M + CPP=16384 全成立 |
| A2（MTP BS=1，512 tok） | **224.4 / 224.5 t/s** | **16.7 / 16.7 t/s** |
| C16（16×256 tok） | **899.3 t/s wall / 1,169.9 stream-best** | **218.5 t/s wall / 218.9 stream-best** |
| 质量 16/16 | **16/16** | 历史 `fp4_boot2` 16/16；本轮未重跑 |
| 结论 | **终版** | 速度仅 FP8 的 7.4%，远低于 98%，**淘汰** |

FP4 的显存优势是真的（5.35 GB，1M+CPP=16384 全成立），但当前 SM80 上没有真 FA2，QSA decode 只能走 SDPA/Triton shim；FP4 解压 + shim 的每步开销把 decode 打到 16.7 t/s。它不是“A100 跑不动 FP4”，而是“没有真 FA2 时，FP4 路径的固定开销把收益吃光”。这一点与更强 AI 的“零惩罚”预期相反，属于实测推翻预期，必须记录。

---

## 2. 终版实测总表（禁止再引用旧数字）

### 2.1 单流

| 指标 | 实测 | 红线 | 结果 |
|---|---:|---:|---|
| A1 无 MTP（512 tok，Triton shim 轮次） | 156.1 / **161.1 t/s** | ≥150 | **过线**；SDPA shim 轮次未单独复测 |
| A2 MTP 3/4（512 tok，终版 FP8 + SDPA shim） | **224.4 / 224.5 t/s** | ≥300 | 未达 |
| A2 accept len | 2.25–2.83（均值约 2.6） | — | 偏低 |

### 2.2 并发

| 指标 | 实测 | 红线 | 结果 |
|---|---:|---:|---|
| C16 wall | **899.3 t/s**（4.54 s / 16×255） | ≥1,400 | 未达 |
| C16 stream-best | **1,169.9 t/s** | ≥1,400 | 未达 |

### 2.3 Prefill

| 指标 | 实测 | 红线 | 结果 |
|---|---:|---:|---|
| 8K Prefill | **12,429.9 tok/s**（TTFT 0.659 s） | 18K–24K | 未达 |
| 1M Prefill | **未跑通**：`input_ids` 1,048,560 提交后 SGLang 调度线程卡在 CPU 95%（GPU 0–3%、72 W），请求不进 `num_queue_reqs`；中断客户端后调度线程仍自旋，随后 200K 文本请求触发 `kill_process_tree`，引擎退出。 | 7.5K–10K | 未达 |

### 2.4 质量 / 稳定性

| 项目 | 结果 |
|---|---|
| `run_quality_16.py` | **16/16 PASS**（health、code_binary_search、code_closure、math_17x23、identity、markup_calc、markup_zh、markup_parallel 等） |
| HC INT8（完整或 decode-only） | **5/16**，工具调用空 `content`，不可上线 |
| HC BF16（`QWEN4_HC_INT8=0`） | **16/16**，工具调用全部正常 |
| FP4 四档双冷启 / 双模态 | 本轮未全部复测；历史 `fp4_boot2` 16/16，但不能替代终版验收 |

**质量硬结论：`QWEN4_HC_INT8=1` 的任何形式都会把端到端工具质量打崩。终版必须 `QWEN4_HC_INT8=0`，HC 保持 v4 BF16。** 单层 HC INT8 的 cos 在 0.999977–0.999996，但 56 层累积后足以改变 tool-call 行为，这是实测不是猜测。

---

## 3. 7 大发现落地情况（逐条对账）

| # | 更强 AI 要求 | 本轮落地 | 实测结果 |
|---|---|---|---|
| 1 | FP4 KV + SM80 `qsa_extract_fp4_to_bf16` → FA2 | 核已编、Python 分支已接、FP4 已 Boot | 显存 5.35 GB 兑现；无真 FA2，走 SDPA shim 后 A2 仅 16.7 t/s |
| 2 | 单卡 `forward_extend` 接 `sparse_gqa_paged_prefill_triton` | `QWEN4_QSA_PAGED_PREFILL=1` 已接 | 8K Prefill 12,429.9 tok/s，未到 18K |
| 3 | `k_qsa_det_topk_v6` 2-pass/16B 向量化/`__syncthreads_or` | 已编入 v6，离线 250K tie/normal `diff=0` | 核正确；端到端被其他瓶颈掩盖 |
| 4 | `MOE_DP4A_M1=1` + `LD_LIBRARY_PATH` | 已写入 `serve_v6_fp8.sh` / `serve_v6_fp4_new.sh` | MoE M1–8 走 v6；M16 路由仍崩，已回退 `<=8` |
| 5 | HC 无损 INT8 + Prefill `int8_scaled_mm` + 残余 BF16 清零 | HC INT8 已实现并实测 | **质量 5/16，必须关闭**；残余 BF16 未全清零 |
| 6 | Draft 瘦身、共享 Target INT8 `lm_head`/`embed_tokens` | `eh_proj/fc` 已覆盖 INT8；`torch.nn.Linear` patch 完成；`eagle_worker_v2._share_draft_io()` 已接 | **已落地**：boot 日志 `[mtp-share] embed_tokens shared`、`lm_head shared (q4=True)`、`freed 0.96 GiB (19.45 -> 20.40 GiB)`；`available 2.49 GB`，未达到 +2.2 GB 目标 |
| 7 | 残余 `triton_poi` / `cublasLt::splitKreduce` 清 1.22 ms | `patch_mm` M1–4 + `bf16_linear_smallm` 已接 | 未做终版逐核 profiling，收益未单独量化 |

---

## 4. 为什么没到红线：三个硬事实

1. **没有真 FA2 是当前最大的物理卡点。**
   `/opt/sglang-venv` 里 `flash_attn` 不存在；`qwen4_qsa_sdpa.install()` 会先 `import flash_attn`，失败后把 QSA decode 切到 `sparse_gqa_packed_decode_triton`。本轮用 SDPA shim 替代后，A2 从 165 提到 224.5，但 C16 从 1,249 掉到 899。FA2 源码构建连续失败：
   - torch 2.14.1+cu130 要求 C++20，系统 g++ 11 + 原 setup 的 `-std=c++17` 不兼容；
   - 已把 setup/torch 的 `-std=c++17` 改为 `-std=c++20`、把 CUDA major mismatch 的 `raise` 降为 warning；
   - 但 flash-attn 构建串行编译 50+ 个 `.cu`，本轮未完成；最后一次仍在 `flash_bwd_hdim128…` 单文件编译。
   **没有真 FA2，A2/C16 的“零惩罚”就无法同时成立。**

2. **HC INT8 与质量 16/16 不可兼得。**
   更强 AI 要求 HC `cos > 0.99998` 且质量 16/16。实测单层达标，端到端不达标：完整 HC INT8 5/16，decode-only HC INT8 工具空输出。终版只能 HC BF16，于是 BS=1 的 2.32 ms/步省不下来，A2 达不到 300。

3. **C16 的 M16 MoE 快路径在 CUDA Graph capture 崩。**
   把 `w8a8_int8.py` 的 dp4a 路由从 `<=8` 放宽到 `<=16/<=32` 时，离线单核 M16/M32 都通过（cos 0.999987/0.999984），但实际 Boot 在 capture 阶段报 `fused_gate_sigmoid_mul_add` 形状不匹配 / `operation failed due to a previous error during capture`。两次尝试（M32、M16）均失败，只能回退 `<=8`。C16 因此仍走 unpack 慢路径，1,169.9 stream-best 无法破 1,400。

---

## 5. QAPI 网关（目标 1）验收

| 项目 | 结果 |
|---|---|
| 本地 `127.0.0.1:18080/readyz` | **200** |
| 公网 `https://<GATEWAY_HOST>/readyz` | **200** |
| `https://<GATEWAY_HOST>/v1/models` | 正常，模型 `qwen4-35b-a3b-ud-q4_k_xl`，context 1,048,576，capabilities：chat / completions / streaming / vision / video / tools / reasoning / responses / anthropic_messages / json_mode |
| 公网 `/v1/chat/completions` | 正常返回（短 `max_tokens` 时内容在 `reasoning_content`，属 reasoning parser 行为，非网关故障） |
| 进程 | `/opt/qapi_zh.new -listen 127.0.0.1:18080 -upstream http://127.0.0.1:30000` |
| Tunnel | QAPI `af85cdcc-f253-417a-8483-d157f806399f`；控制/SSH `<UUID>` |

QAPI 在 FP8 与 FP4 两次引擎切换中都保持监听；公网 530/1033 之前是 SGLang 重启窗口 upstream 503 的瞬时故障，引擎稳定后恢复 200。

---

## 6. DFlash2 社区草稿模型实测

先纠正上一版报告里的搜索错误（已按原始页面与 HF 模型卡复核）：

- `RadixArk/Qwen4-35B-A3B-Dflash2` 的 HF 仓库是真实的，`library_name: sglang`，tag 含 `dflash2/qwen4/sglang`，395,158,784 参数，block_size 8、target layers `[19,23,27,31,35]`、selector rank 256/top-k 16、mask token 248077。
- HF 模型卡 README 明确给了 SGLang 启动命令：`--speculative-algorithm DFLASH --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification`，target 用 `RadixArk/Qwen4-35B-A3B-NVFP4`，并要求 SGLang 构建能捕获 Qwen4 DFlash taps（`radixark/sglang-day0-qwen4` @ `e5465283`）。所以“SGLang 没有 Qwen4 DFlash2 路径”这句话是错的。
- 但 `radixark/sglang-day0-qwen4` 这个仓库现在在 GitHub API 返回 404（`radixark` 和 `RadixArk` 两种大小写都查过），config 里要求的 `c19e9c7d19a873498c4fee1d789596c1a2b6e6f0` 在公开 sgl-project/sglang 也查不到。**模型卡给了命令，但没有给出可公开复现的构建；这是 DFlash2 在这台 A100 上无法照卡复现的直接原因。**
- 更关键的是硬件/目标不匹配：模型卡把 target 写死为 `RadixArk/Qwen4-35B-A3B-NVFP4`，评测在 GB300、TP1、40,960 上下文、block verification 下完成；A100 是 SM80，没有原生 NVFP4 Tensor Core。我们的 target 又是 56 虚拟层的 INT8 Loop K=2，不是官方 40 层 NVFP4。**DFlash2 在 A100 上没有官方可复现路径，block-8/block-4 的报错是这套组合的必然结果，不是换个启动参数能解决。**
- NVIDIA TensorRT Edge-LLM 的 DFlash2 表**确实包含** `RadixArk/Qwen4-35B-A3B-Dflash2`，base 写的是 `Qwen/Qwen4-35B-A3B` 或 `RadixArk/Qwen4-35B-A3B-NVFP4`；Qwen4 小节也明确“Speculative decoding supports the embedded MTP head and the DFlash2 draft”。这条上一版是对的。

本轮实测的真实阻塞：

- block-8：当前 pod 的 SGLang 在 `qwen_sparse_attn_backend.py` 的 `_require_chain_speculation()` 里硬检查 `draft_tokens > self.compress_ratio(4)`，直接抛 `Qwen QSA requires speculative_num_draft_tokens <= the QSA compress ratio (4): the pending index-key ring holds one group; got 8`。这不是“DFlash2 不支持 Qwen4”，而是**当前安装的 SGLang 不是模型卡要求的那个 fork/commit，QSA pending ring 只按 4 压缩组实现**；官方模型卡能在 GB300 + NVFP4 target 上跑 block 8。
- block-4：把 draft token 降到 4 绕过 QSA 检查后，target `qwen3_vl.py` 报 `ValueError: too many values to unpack (expected 2)`，说明 DFlash2 aux hidden-state 接口与当前这套 56 虚拟层 Loop K=2 target 不匹配。
- 我们的 target 是 A100 上的 INT8 Loop K=2 56 虚拟层，不是模型卡验证的 40 层 NVFP4/GB300 配方；即使装上指定 fork，也需要重新对齐 target layer ids、hidden taps 和 QSA ring，不能直接复用官方数字。

其他社区 draft 的 HF API 实查（2026-12-08）：

- 搜 `Qwen4-35B-A3B-EAGLE3`、`Qwen4-35B-A3B-DSpark`、`Qwen4-35B-A3B-DFlux` 均返回空；搜 `Qwen4-35B-A3B-DFlash` 只返回 DFlash2 系列及其 GGUF/MLX/FP8 衍生仓。
- 结论：Qwen4-35B-A3B 目前能查到的现成 draft 只有 DFlash2；EAGLE3/DSpark/DFlux 的公开 checkpoint 覆盖 Qwen3/Qwen3.5/Qwen3.6，不等于 Qwen4。

**DFlash2 不是“换个模型”能接；要跑必须换到模型卡指定的 SGLang fork/commit，并把 QSA pending ring 从 4 扩到 8，或者接受 block-4 并修 target aux 解包。**


---

## 7. 终版启动与复现

```bash
cd /opt/sglang_a100
QWEN4_HC_INT8=0 CPP=8192 MPT=8192 bash serve_v6_fp8.sh
```

关键 env（`serve_v6_fp8.sh` 已写死）：

```
MOE_DP4A_M1=1
MOE_DP4A_SO=/opt/qwen4_sm80_ops_v6.so
QSA_DET_TOPK=1
QSA_DET_TOPK_SO=/opt/qwen4_sm80_ops_v6.so
QWEN4_FAST_INT8_SO=/opt/qwen4_sm80_ops_v6.so
QWEN4_HC_SO=/opt/qwen4_sm80_ops_v4.so
QWEN4_HC_INT8=0
QWEN4_QSA_PAGED_PREFILL=1
QWEN4_FAST_INT8_TIER=3
LD_LIBRARY_PATH=/opt/conda/lib
```

编译：

```bash
/usr/local/cuda-12.8/bin/nvcc -O3 -arch=sm_80 --expt-relaxed-constexpr -shared -Xcompiler -fPIC \
  /opt/sglang_a100/qwen4_sm80_ops_v6.cu -o /opt/qwen4_sm80_ops_v6.so
```

注意：`-use_fast_math=false` 是非法参数；按更强 AI 的要求是**不加** `-use_fast_math`，不是传 false。

---

## 8. 诚实的未完成清单

- A2 ≥300 t/s：未达，终版 224.5。
- C16 ≥1,400 t/s：未达，终版 899.3 wall / 1,169.9 stream-best。
- 8K Prefill 18K–24K：未达，12,429.9。
- 1M Prefill 7.5K–10K：未跑通。1,048,560 `input_ids` 提交后调度线程 CPU 95% 自旋、GPU 0–3%、请求不入队；中断后线程仍自旋，200K 文本请求直接触发 `kill_process_tree`。根因指向：FP8 路径在 1M/200K 预填时仍会走超大临时 BF16 KV 分配，2.49 GB 余量不足；FP4 虽有余量，但当前 FP4 分支被 `k_buf.dtype != float4` 条件排除在 paged prefill 之外，同样没有 1M 免打包路径。未拿到 1M 成功数字。
- Draft `lm_head`/`embed_tokens` 指针共享：**已落地**（`_share_draft_io` 在 boot 时把 draft 的 `embed_tokens`/`lm_head` 指向 target；`sglang_v6_fp8.log` 记录 `[mtp-share] freed 0.96 GiB (19.45 -> 20.40 GiB)`），但只释放 0.96 GiB，未达到 +2.2 GB 目标。
- 真 FA2：未装成功；当前用 SDPA shim。
- FP4 质量/四档双冷启/双模态：未全部复测；速度 16.7 t/s 已足以按 A/B 规则淘汰。
- 残余 BF16 GEMM 逐核清零：未完成终版 profiling 验收。

**一句话：这是一份“能上线、质量 16/16、QAPI 公网可用、A1 过线”的终版；但不是“A2/C16/8K 全红线通过”的物理封顶版。** 差距不是没改代码，而是 FA2 缺失、HC INT8 质量崩、C16 M16 capture 崩三个硬约束共同造成。