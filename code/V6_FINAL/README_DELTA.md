# DELTA_V6_FINAL_20261207

这是相对 `BUNDLE_A100_Qwen4_20261207.tar.gz` 的**增量包**：只包含本轮新增/修改过的文件，基线包里未改动的文件不在内。

## 终版结论（先看）

- 终版选型：**FP8 KV**（`available_gpu_mem=2.49 GB`，质量 16/16，QAPI 公网 200）。
- A2 224.4/224.5 t/s、C16 899.3 wall / 1,169.9 stream-best、8K Prefill 12,429.9 tok/s，均未到更强 AI 红线。
- FP4 显存 5.35 GB、1M+CPP=16384 成立，但 A2 仅 16.7 t/s，按 A/B 98% 规则淘汰。
- `QWEN4_HC_INT8=1` 实测质量 5/16，终版必须 `0`。
- 1M Prefill 未跑通：调度线程 CPU 自旋、GPU 0–3%，200K 文本请求触发 `kill_process_tree`。
- 真 FA2 未装成，当前 QSA decode 走 `patches/flash_attn/__init__.py` 的 SDPA shim。

## 目录

- `kernel/qwen4_sm80_ops_v6.cu` — v6 SM80 融合核源码（TopK / MoE / Dense / HC / FP4 解压 / RMSNorm+Quant）。
- `kernel/qwen4_sm80_ops_v6.so` — 已用 CUDA 12.8 编好的 SM80 库（1.5 MB）。
- `patches/` — 本轮实际部署到 SGLang venv 的完整 Python 文件：
  - `qwen_sparse_attn_backend.py`：Paged Prefill + FP4→BF16 分支（终版无 QSA 计时探针）。
  - `qwen4_fast_int8.py`：v6 默认库、`patch_mm` M1–4、Draft `eh_proj/fc` 覆盖、HC INT8 量化入口。
  - `hc_mix.py`：HC INT8 融合（终版 `QWEN4_HC_INT8=0` 时不启用）。
  - `hyperconnection.py`：`QWEN4_HC_INT8` 分支。
  - `kv_cache_hook.py`：`QWEN4_SM80_FP4_FA2=1` 时放行 KV4 断言。
  - `w8a8_int8.py`：MoE dp4a 路由（最终为 `1<=M<=8`）。
  - `flash_attn/__init__.py` — 本机没有真 FA2 时的 **SDPA 兼容 shim**（CUDA Graph 安全，供 QSA decode 使用）。
- `scripts/` — `serve_v6_fp8.sh`、`serve_v6_fp4_new.sh`、`serve_v6_dflash.sh`、`serve_v6_dflash4.sh`。
- `tests/` — `test_v6_kernels.py`、`perf_probe_v6.py`、`run_quality_16.py`。
- `docs/Qwen4_A100_v7_FINAL.md` — 终版实测与裁定。
- `logs/` — 关键实测 JSON/原始输出。

## 部署（pod 路径）

```bash
tar -xzf DELTA_V6_FINAL_20261207.tar.gz -C /

# 关键落点
cp kernel/qwen4_sm80_ops_v6.cu /opt/sglang_a100/
cp kernel/qwen4_sm80_ops_v6.so /opt/qwen4_sm80_ops_v6.so
cp patches/qwen_sparse_attn_backend.py /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/
cp patches/qwen4_fast_int8.py /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/
cp patches/hc_mix.py /opt/sglang-venv/lib/python3.11/site-packages/sglang/kernels/ops/gemm/
cp patches/hyperconnection.py /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/
cp patches/kv_cache_hook.py /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/arg_groups/
cp patches/w8a8_int8.py /opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/quantization/
cp patches/flash_attn/__init__.py /opt/sglang-venv/lib/python3.11/site-packages/flash_attn/__init__.py
cp scripts/*.sh /opt/sglang_a100/
```

编译命令：

```bash
/usr/local/cuda-12.8/bin/nvcc -O3 -arch=sm_80 --expt-relaxed-constexpr -shared -Xcompiler -fPIC \
  /opt/sglang_a100/qwen4_sm80_ops_v6.cu -o /opt/qwen4_sm80_ops_v6.so
```

注意：`-use_fast_math=false` 是非法 nvcc 参数；正确做法是**不传** `-use_fast_math`。

稳定生产启动（本报告终版）：

```bash
cd /opt/sglang_a100
QWEN4_HC_INT8=0 CPP=8192 MPT=8192 bash serve_v6_fp8.sh
```

关键 env（脚本内已写死）：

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

## 验收红线

```bash
cd /opt/sglang_a100
python test_v6_kernels.py          # 期望 ALL_OK
python perf_probe_v6.py            # A2/C16
python run_quality_16.py           # 期望 16/16，HC 必须关闭
```

## 已知未完成

- A2 ≥300、C16 ≥1,400、8K Prefill ≥18K：未达。
- 1M Prefill：未跑通，见 `docs/Qwen4_A100_v7_FINAL.md` 第 2.3 节。
- Draft `lm_head`/`embed_tokens` 指针共享：未落地。
- 真 FA2：未装成，当前 shim。
- FP4 质量/四档双冷启/双模态：未全部复测，速度 16.7 t/s 已按规则淘汰。
