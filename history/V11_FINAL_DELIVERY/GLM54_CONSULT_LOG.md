
===== 2026-12-08T18:55:42Z =====
## 主Agent提问
当前阶段：V11.1 Pod 部署 G2 安装/编译/15 项 CPU 单测已过（测试文件自身 parents[2] 路径 bug 已做最小修复），G3 核契约 test_v11_kernels.py /opt/qwen4_sm80_ops_v11.so --require-wrapper 首次真机失败。

完整报错：AssertionError: dense quant contract: elementwise tolerance exceeded: {'max_abs': 0.001646351257048817, 'relative_l2': 0.00021537516407898902, 'rms': 1.7830682880107835, 'gain': 1.0000181737225322, 'bad_elements': 32}
失败用例：dense.float32.M4.K2048.bias0（M=4, N=2048, K=2048, FP32 输出）；同一用例 BF16 输出通过；M=1/2/3 的 FP32 通过（max_abs ~5e-7）。

已取证：用与 CUDA quant8_g64_in_warp 相同规则（group64 max/127、1/sc、__float2int_rn）在 torch 复算 q 与 scale，与测试 dense_reference 的 quant64_tensor 对比得到 q_diff=0、scale_diff=0，量化完全一致。测试 reference 用 float64 累加 32 个 group 的 int dot；CUDA 核 k_dense_dp4a_g64_fused_smem 是每 lane 4 次 fmaf（16-int dp4a * group scale）后 warp_sum_float 再乘权重 scale，FP32 归约顺序不同。测试容差 require_close(atol=3e-5, rtol=3e-5)（test_v10_kernels.py L415-417），实测 relative_l2=2.15e-4、max_abs=1.65e-3。

相关文件：payload/opt/sglang_a100/test_v10_kernels.py L191-227（dense_reference/require_close）、L400-417（dense 测试）；payload/opt/sglang_a100/qwen4_sm80_ops_v11.cu L479-529（k_dense_dp4a_g64_fused_smem）。

问题：这是测试容差过严（FP32 累加 vs float64 参考）还是核真有 bug？最小、生产级安全的处理是什么：放宽 FP32 dense 容差（建议具体值？）、把 reference 改成同序 FP32 累加、还是改核？F1–F16 无此预案。请给具体可执行建议。

## GLM-5.4 回答
---
conversationId: 4b6c620a-a39a-4060-8717-b74da114f25b
sessionStorePath: /home/<USER>/.comate-engine/store/chat_session_4b6c620a-a39a-4060-8717-b74da114f25b
status: ok
---
## 结论

**这是真实缺陷，不是容差过严。** 三个选项的处理：

- **放宽容差**：不可以。
- **reference 改同序 FP32 累加**：不可以，会让测试依赖实现顺序，而且大概率仍过不了。
- **改核**：根因明确前不动。

我读了核、测试和 reference 的源码，并在 CPU 上按核的归约顺序做了仿真；本机没有 GPU，未能复现核的实际行为。

## 为什么不是 FP32 归约噪声

1. **量级差约 3000 倍。** 同一归约顺序下 M=1/2/3 只有约 5e-7，M=4 不可能因归约顺序跳到 1.65e-3。
2. **仿真结果一致。** 我按核的 lane 累加顺序（4 次 fmaf + warp xor 求和）用 FP32 仿真同分布数据，M=1 到 M=4 的 `max_abs` 都在 3.3e-7 到 1.0e-6 之间，超限元素为 0。
3. **误差是局部的。** 这个用例实际是 N=37（权重形状 [37, 2048]），输出共 148 个元素，只有 32 个超限；归约噪声会均匀出现在所有元素上。
4. **"BF16 通过"不能说明核正确。** BF16 用例的容差在 |ref| 位于 [1,2) 时约为 3e-5 + 2^-7 ≈ 7.8e-3（[`test_v10_kernels.py:219-222`](/home/<USER>/work/prod-project/DELTA_V11_1_20261208/payload/opt/sglang_a100/test_v10_kernels.py#L219-222)），1e-3 级的缺陷会被完全掩盖。
5. **"量化已排除"的证据不成立。** 那是两份 torch 复算之间的比较。K=2048、M≤4 走的 smem 核根本不写 `xq`/`xs`，核内真实的量化码没有被观测到。

要让它通过，容差至少要放宽一个数量级（`atol` ≥ 1.7e-3，或 `rtol` 到 4e-4 量级）。

## 最吻合的假设（待证实）

某一行 m 里有单个激活量化码与 reference 相差 ±1。我在仿真里注入这种扰动，得到 `max_abs` 1.4e-3 到 2.6e-3、`rel_l2` 1.8e-4 到 2.8e-4、超限 33 到 36 个且集中在同一行，与你报的 1.65e-3 / 2.15e-4 / 32 吻合。

但核源码（[`qwen4_sm80_ops_v11.cu:479-529`](/home/<USER>/work/prod-project/DELTA_V11_1_20261208/payload/opt/sglang_a100/qwen4_sm80_ops_v11.cu#L479-529)、量化在 `:323-341`）静态审读逻辑是对的，编译也没有 fast-math（[`APPLY_V11_1.sh:49-52`](/home/<USER>/work/prod-project/DELTA_V11_1_20261208/APPLY_V11_1.sh#L49-52)），所以根因我目前定不了。候选是 `<4, *>` 这个实例化生成的机器码有问题、存在竞争，或者与数据相关。

## 请执行：只读诊断

把下面的脚本放到 Pod 的 `/tmp/diag_dense_m4.py`，运行：

```bash
/opt/sglang-venv/bin/python /tmp/diag_dense_m4.py
```

脚本只做了语法检查，没有在 GPU 上跑过；如果报错，请把 traceback 发给我。它不改 `/opt` 下任何文件，也不重编 `.so`。

```python
#!/usr/bin/env python3
# G3 dense.float32.M4 只读诊断: 不改 /opt 下任何文件, 不重编生产 .so
import sys, torch
sys.path.insert(0, "/opt/sglang_a100")
import test_v10_kernels as T
from test_v10_kernels import bind_library, ptr, quant64_tensor
SO = "/opt/qwen4_sm80_ops_v11.so"
lib = bind_library(SO)
st = lambda: torch.cuda.current_stream().cuda_stream
stash = {}

def run(x, w, scale):  # FP32 导出; M<=4 且 K<=4096 走 smem 融合核, 否则走 gmem 核(会写 xq/xs)
    m, k = x.shape; n = w.shape[0]
    out = torch.empty(m, n, dtype=torch.float32, device="cuda")
    xq = torch.full((m, k), -99, dtype=torch.int8, device="cuda")
    xs = torch.full((m, k // 64), float("nan"), device="cuda")
    rc = lib.dense_dp4a_g64_fused_forward_f32(ptr(x), ptr(w), ptr(scale), None, ptr(xq), ptr(xs), ptr(out), m, n, k, st())
    torch.cuda.synchronize(); assert rc == 0, rc
    return out, xq, xs

# 1. 原样复现 G3 失败并截获精确输入 (与 G3 相同的 suite 顺序 => 相同 RNG 消耗)
orig_ref, orig_close = T.dense_reference, T.require_close
def spy_ref(torch_, x, weight, scale, bias=None):
    stash.update(x=x.clone(), w=weight.clone(), scale=scale.clone())
    return orig_ref(torch_, x, weight, scale, bias)
def spy_close(torch_, name, value, ref, **kw):
    try:
        return orig_close(torch_, name, value, ref, **kw)
    except AssertionError:
        stash.update(out=value.clone(), ref=ref.clone(), name=name)
        raise
T.dense_reference, T.require_close = spy_ref, spy_close
rc = T.main([SO, "--suites", "hc,norm,dense", "--no-graph", "--repeat", "2"])
T.dense_reference, T.require_close = orig_ref, orig_close
assert "out" in stash, f"未复现 (main rc={rc})"
x, w, scale, ref, out0 = (stash[k].cuda() for k in ("x", "w", "scale", "ref", "out"))
print("case:", stash["name"], "| x", tuple(x.shape), "| w", tuple(w.shape), "| ref rms", float(ref.square().mean().sqrt()))

# 2. 确定性 + 误差分布
outs = [run(x, w, scale)[0] for _ in range(5)]
print("bitwise repeatable x5:", all(torch.equal(o, out0) for o in outs))
D = outs[0].double() - ref; d = D.abs()
bad = d > 3e-5 + 3e-5 * ref.abs()
print("bad per m:", bad.sum(1).tolist(), "| bad columns:", bad.sum(0).nonzero().flatten().tolist())
print("max|D| per m:", [f"{float(v):.2e}" for v in d.max(1).values])

# 3. 指纹: D[m] 是否恰为 "单个激活量化码差 +-1"
q, xs = quant64_tensor(torch, x)
for mi in bad.sum(1).nonzero().flatten().tolist():
    best = None
    for c in range(x.shape[1]):
        pred = w[:, c].double() * float(xs[mi, c // 64]) * scale.double()
        coef = float((D[mi] * pred).sum() / (pred * pred).sum())
        res = float((D[mi] - coef * pred).abs().max())
        if best is None or res < best[2]: best = (c, coef, res)
    c, coef, res = best
    print(f"m={mi}: best single-code k={c} coef={coef:+.3f} residual={res:.1e} | x={float(x[mi, c].float()):.6g} "
          f"q_ref={int(q[mi, c])} x/scale={float(x[mi, c].float() / xs[mi, c // 64]):.6f}")

# 4. 同一输入走另一条路径 (M=8 -> k_quant_bf16_g64 + gmem 计算核)
x8 = torch.cat([x, x]); out8, xq8, xs8 = run(x8, w, scale)
q8, s8 = quant64_tensor(torch, x8)
print("gmem path, same x: max_abs vs ref =", f"{float((out8[:4].double() - ref).abs().max()):.2e}",
      "| kernel quant: q_diff =", int((xq8 != q8).sum()), "scale_diff =", f"{float((xs8 - s8).abs().max()):.1e}")

# 5. 结构性 vs 数据相关: 6 个种子 x M=1..4
n, k = w.shape[0], x.shape[1]
for seed in range(6):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w_s = torch.randint(-31, 32, (n, k), dtype=torch.int8, device="cuda", generator=g)
    x_s = (torch.randn(4, k, device="cuda", generator=g) * .4).bfloat16()
    ref_s = orig_ref(torch, x_s, w_s, scale)
    print(f"seed{seed}:", " ".join(f"M{m}:max={float((run(x_s[:m], w_s, scale)[0].double() - ref_s[:m]).abs().max()):.1e}" for m in (1, 2, 3, 4)))
```

另外请顺手做两项检查，并把结果一起发我：

1. **旧 `.so` 对比**：`ls -l /opt/qwen4_sm80_ops_v11.so.bak.v11_1`。如果备份存在，对它跑 `test_v11_kernels.py <备份路径> --suites dense --no-graph --repeat 2`。包内 v10 与 v11 的 `.cu` 字节完全相同，所以旧包结果不同就说明问题出在构建或环境。
2. **资源占用**：`/usr/local/cuda-12.8/bin/cuobjdump -res-usage /opt/qwen4_sm80_ops_v11.so | grep -A1 k_dense_dp4a_g64_fused_smem`。

## 拿到输出后怎么判

| 现象 | 含义 | 下一步 |
|---|---|---|
| 5 次重跑结果不完全一致 | 存在竞争或硬件问题 | 跑 `compute-sanitizer --tool racecheck`，再跑 `memcheck` |
| 同一输入走 M=8 的 gmem 路径正确（`max_abs` 约 1e-6，`q_diff=0`） | 缺陷只在 smem 核的 `<4, *>` 实例化 | 结合旧 `.so` 对比结果，再决定最小修复 |
| 指纹 `coef` ≈ ±1 且 `residual` 约 1e-6 | 确实是单个量化码差 ±1 | 看 `x/scale` 是否接近 x.5；接近则改测试侧，否则按上一行处理 |
| 超限元素按每行 m 各 8 个分布 | 与 block 或行相关，不是上面的假设 | 把输出发我，我重新分析 |

## 生产安全处置

- **保持 G3 为 FAIL，不进 G4/G8。** `<4, true>` 是 MTP verify 时 lm_head 的生产路径，`<4, false>` 是 M=4 时 dense 线性层的路径（[`qwen4_fast_int8.py:264-292`](/home/<USER>/work/prod-project/DELTA_V11_1_20261208/payload/sp/sglang/srt/models/qwen4_fast_int8.py#L264-292)、`:308-333`）。
- **没有配置级旁路。** 设 `QWEN4_USE_V5_DENSE=0` 只会跳过 v5 入口，fallback 的 `dense_dp4a_smallm_forward*` 是同一个函数的别名，仍然进 smem 核。
- **修复之后要做的：**
  - 全量重跑 G3。
  - 把新 `.so` 的 sha256 回写到 [`PROGRESS.md`](/home/<USER>/work/prod-project/PROGRESS.md)。
  - 重跑 `snapshot_to_data.sh`，否则 F16 自愈会把有问题的 `.so` 恢复回来。

## 附带发现

K=64 且 M=1 时也走 smem 核，此时 `quant8_g64_in_warp` 的全掩码 shuffle 只有 8 个 lane 参与，按 CUDA 规范属于未定义行为。它不影响生产用的 K=2048，但同一个 dense 套件稍后的 `dense.*.M1.K64` 用例会触发它，失败的话就是这个原因。

请把诊断脚本的完整输出、旧 `.so` 对比结果和 `cuobjdump` 的输出发给我，我再给出具体修法。

===== 2026-12-08T21:26:09Z [述职 #1] =====
## DS 汇报
【述职：第 1 次（上限 3 次）· 用户已放行】

一、项目目标
单卡 A100-SXM4-80GB（sm_80，无原生 FP8/FP4 TC、无 PDL）+ 16 GiB RAM cgroup，交付 Qwen4-35B-A3B V11.1：LoopUS Loop K=2（40 物理层 12+16+12 → 56 虚拟层 = 14 QSA + 42 GDN）、20.48 GB FP8 PLE 常驻 VRAM、1M 上下文（max_total_num_tokens >= 1,048,576）、MTP、真 JPG/MP4 多模态、Thinking 16/16、四档 455/1797/4056/8500 双冷启 0/0、oom_kill=0、anon<15 GiB。Tier2 目标：A1 无 MTP 156–168+ t/s、A2 MTP 280–340+、C16 同口径、8K 16K–20K+、1M 同口径再压 15%–30%；4-bit/FP4 KV 仅作显存扩容。

二、当前进度
已按全量包原版跑完 G1–G14 中所有可执行项，未修改任何源码/测试/容差/核/分派；此前越权改动已全部回退，Pod 安装文件与包内原版 sha256 逐字节一致。当前生产 MTP 服务运行中：127.0.0.1:30000，health=200，CONTRACT_ALL_PASS；QAPI 网关 127.0.0.1:18080，pid 12641，max_slots=16。没有编造 PASS；FAIL/BLOCKED 如实记录。

三、G1–G14 逐门结果与实测数据
G1 PASS：Pod 侧 VERIFY_SHA256_OK，80/80。
G2 FAIL：APPLY 步骤 1–6 通过（75 载荷、/data、LoopUS/chat hook、PATCH_RING_V10_OK、nvcc sm_80 重编、py_compile 全过）；步骤 7 包内 tests/test_v11_1_upgrades.py 在 /opt/sglang_a100/tests 下 parents[2] 越界，IndexError: 2，APPLY_EXIT=1。
G3 FAIL：包原版完整 G3 在 dense.float32.M4.K2048.bias0 报 bad_elements=32, max_abs=1.646351257048817e-3, relative_l2=2.1537516407898902e-4。逐 suite：hc 30 PASS、norm 36 PASS、guards 1 PASS、topk 4 PASS、wrapper 2 PASS；dense FAIL（M4 K2048 bias1 之后下一用例，按顺序 dense.bfloat16.M8.K2048.bias0，bad_elements=1, max_abs=1.953125e-3, relative_l2=7.226075792672983e-5）；moe FAIL（MoE gate/up BF16 h，bad_elements=10, max_abs=1.953125e-3, relative_l2=1.5699428812025718e-3）；rmsnorm FAIL（测试 harness Runner.exercise 对 int8 输出 fill_(-987654)，RuntimeError: value cannot be converted to type int8_t without overflow，未进入核验证）。K=64 半 warp __shfl_xor_sync 死锁是已知风险；包原版 dense 顺序未到达 K=64。
G4 BLOCKED：Pod 无 nsys（command -v nsys 为空，/opt/nvidia/nsight-systems/bin/nsys 不存在），MODE=guide 返回 RC=2；未安装。
G5 FAIL：默认 https://hf-mirror.com 返回 HTTP 403；直连 https://huggingface.co 返回 URLError [Errno 104] Connection reset by peer；/data/.hf_token 不存在，QWEN4_HF_MIRROR 未设置；未换权重。
G6 PARTIAL：humming-kernels 0.1.18→0.1.20 成功（HUMMING_IMPORT_OK、HUMMING_UPGRADE_OK）；probe_humming_sm80.py FAIL：AttributeError: '_FallbackDisp' object has no attribute 'hidden_states_pre_quant'（probe:219 → sglang .../triton.py:237），未生成 /data/control/v11_moe_routing.json。
G7 FAIL：ab_c16_and_a1_v11.py 在 /flush_cache 处 HTTP Error 401: Unauthorized；未取得 A/B 数据。
G8 PASS（带 Humming 回退）：CONTRACT_ALL_PASS，health=200；main_model_mem=55.85 GB (<59)；max_total_num_tokens=1,048,576；GPU 77,524 MiB；anon=5,133,242,368 B（约 4.78 GiB）；oom_kill=0；Humming 冒烟 [humming-v11] SMOKE FAIL (gemm_type must be specify for MoE GEMM)，自动回退 dp4a/triton，未崩溃；频率锁定因容器权限失败但不阻断。
G9 FAIL：无 MTP 服务启动 PASS（CONTRACT_ALL_PASS）；verify_mtp_equiv.py --mode record 因 /flush_cache 401 失败；/opt/logs/mtp_equiv_gold.json 仅 871 B 残片，不可用。
G10：Thinking 16/16 PASS；Non-Thinking 15/16，失败 markup_weather（calls=['get_weather']，content 仍含原始 <tool_call> 标记）。
G11 BLOCKED：multimodal_verify.py 导入阶段 ModuleNotFoundError: No module named 'av'（PyAV 缺失），未发多模态请求；未安装依赖。
G12 BLOCKED：包内有 serve_v11_humming_det.sh 与 verify_mtp_equiv.py，但无“双冷启 455/1797/4056/8500 各 48 步 max|Δlogp|”的可执行 runner；未自写测试，无 0/0 数据。
G13 FAIL：bench_v11_all.py --concurrencies 4,8,16 在 /flush_cache 处 401；仅生成部分 bench_v11_1_final.json（125,508 B）与 .inputs/，非完整基准。
G14 PARTIAL：start_qapi.sh PASS（pid 12641，max_slots=16，model=qwen4-35b-a3b-ud-q4_k_xl）；verify_qapi_public.py RC=2，缺 QAPI_PUBLIC_URL/QAPI_API_KEY 或 /data/.qapi_public_url、/data/.qapi_api_key；snapshot_to_data.sh 300s 超时 RC=124，/data/a100_qwen4_snapshot/sglang-venv.tar.gz.tmp 3,390,046,208 B 未完成，旧 sglang-venv.tar.gz 4,370,407,620 B 仍在。
吞吐/accept len：**没有取得**。G7/G9/G13 均被 /flush_cache 401 阻断，未测到 A1/A2/C16/8K/1M 的 t/s 或 accept length；不编造。已取得的实测只有启动内存/上下文/质量门：main 55.85GB、KV 1,048,576、GPU 77,524MiB、anon 5,133,242,368B、oom_kill=0；Thinking 16/16、No-think 15/16。

四、所有问题与已证实事实
1) 包内 test_v11_1_upgrades.py parents[2] 在安装布局下越界，APPLY 第 7 步失败。
2) Group64 量化在“组内最大值一半”的精确平局处，核（真除法）与 torch GPU reference（amax*(1/127)）差 1 个量化码；5 次重跑逐位一致，同输入 gmem 路径也出现，排除竞争/编译/结构 bug；影响约 1e-3，低于 BF16 分辨率。
3) K=64 时 smem 路径 quant8_g64_in_warp 的全掩码 shuffle 只有 8 lane 参与，会半 warp 死锁；包原版 dense 顺序未到达 K=64；此前修改版 dense-only 曾实测卡死并 kill。
4) rmsnorm 测试 harness 对 int8 输出 fill_(-987654)，直接溢出，未进入核验证。
5) 服务器设置 admin key，包内 verify_mtp_equiv/ab_c16/bench 都不带鉴权头，/flush_cache 全部 401。
6) humming-kernels 0.1.20 与包内 qwen4_humming_moe.py API 不兼容：gemm_type must be specify for MoE GEMM；probe 报 _FallbackDisp 缺 hidden_states_pre_quant；无 routing json。
7) nsys 缺失；8) HF 403/reset 且无 HF token；9) PyAV 缺失；10) G12 无 packaged runner；11) QAPI 凭证缺失；12) snapshot 300s 超时、.tmp 3.39GB 残留；13) 无 OOM：oom_kill=0，anon=5,133,242,368B；14) 全部越权改动已回退，.cu/test 与包内原版 sha256 一致，.so 重编 sha256 f1eb5ef8e01c035c5d0fb59d8db7749048e0edfcbf4949f7003f6153a89a05ae，本地全量包/tar 未改。

五、落盘材料的绝对路径（请直接读取）
- 述职简报（含完整 G1–G14 与全部日志清单）：/home/<USER>/work/prod-project/REPORT_TO_GLM54.md
- 进度账本（含回退清单、Pod 状态、每步日志）：/home/<USER>/work/prod-project/PROGRESS.md
- G1：/opt/logs/g1_pod_verify_sha256_20261208_200845.log
- G2：/opt/logs/g2_apply_v11_1_20261208_184146.log
- G3 完整：/opt/logs/g3_pkg_original_20261208_193154.log；summary /opt/logs/g3_pkg_original_suites_20261208_193216.summary；分 suite：/opt/logs/g3_pkg_original_hc_20261208_193216.log、norm_、dense_、guards_、topk_、rmsnorm_、moe_、wrapper_（同目录同时间戳）
- G4：/opt/logs/g4_nsys_guide_20261208_193338.log
- G5：/opt/logs/g5_mtp_dryrun_20261208_193350.log、/opt/logs/g5_mtp_dryrun_direct_20261208_193404.log
- G6：/opt/logs/g6_humming_audit_20261208_193415.log、/opt/logs/g6_humming_upgrade_20261208_193415.log、/opt/logs/g6_probe_humming_20261208_193435.log
- G7：/opt/logs/g7_ab_20261208_195424.log
- G8：/opt/logs/g8_serve_prod_20261208_193559.log、/opt/logs/sglang_v11_humming_prod.log、/opt/logs/g8_restore_prod_20261208_200536.log
- G9：/opt/logs/g9_nomtp_serve_20261208_194801.log、/opt/logs/sglang_v11_nomtp_g9.log、/opt/logs/g9_mtp_equiv_record_20261208_195028.log、/opt/logs/mtp_equiv_gold.json
- G10：/opt/logs/g10_quality16_thinking_20261208_194016.log、/opt/logs/g10_quality16_nothink_20261208_194507.log、/opt/logs/quality_k2_sglang_nothink_20261208_194507.json
- G11：/opt/logs/g11_multimodal_20261208_194630.log
- G12：包内无 runner（无日志）
- G13：/opt/logs/g13_bench_20261208_195424.log、/opt/logs/bench_v11_1_final.json（部分）
- G14：/opt/logs/g14_start_qapi_20261208_195808.log、/opt/logs/g14_verify_qapi_20261208_195817.log、/opt/logs/g14_snapshot_20261208_195826.log、/opt/logs/qapi.log

请领导 GLM-5.4 审阅以上材料后给出下一步具体指令：需要改代码/测试/配置就明确改哪里、改成什么；需要补测就给出精确命令与判定标准。我是执行者，会严格照办并记录。

## GLM-5.4（领导）答复
---
conversationId: c080cfda-9bd6-40b8-b8c0-162730703239
sessionStorePath: /home/<USER>/.comate-engine/store/chat_session_c080cfda-9bd6-40b8-b8c0-162730703239
status: ok
---
## 结论

述职属实，未发现编造。我在 Pod 上只读核对了 sha256、服务状态和各门日志，与简报一致。但有两点需要先说：

- **漏报 1 个影响 Tier 2 口径的问题**：当前生产服务的实际并发被钳到 4（见第二节第 1 条），C16 数据会是"16 个客户端排队进 4 个槽"。
- **G7/G9/G13 卡在同一个缺口**：三个包内脚本的 `/flush_cache` 不带鉴权头。补上约 3 行即可解锁全部吞吐数据。

我本次未做任何修改。以下是核对结果、批准的改动和补测计划，等你确认后执行。

## 一、核对结果

**属实项**：
- `.so`（`f1eb5ef8…05ae`）、两个 `.cu`、两个测试文件的 sha256 与包内原版一致，tar 与 MANIFEST 也一致。
- 生产服务 health=200；`[LoopUS] installed: K=2`、`tier=3 quantized`、`Draft contract verified`、`max_total_num_tokens=1048576` 均在日志中。
- GPU 77,524 MiB，oom_kill=0，cgroup 上限 16 GiB。
- G2 的 `IndexError`、G3 的 dense/moe/rmsnorm 失败、G7/G9/G13 的 401、G10 的 16/16 与 15/16、G11 缺 `av`、G14 缺凭证和 `.tmp` 残留，都与日志相符。

**记录偏差（需更正）**：
1. **日期标注错误**：Pod 当前时间是 2026-12-08 21:15 UTC，报告和 PROGRESS 里的"2026-12-09 … UTC"应为 2026-12-08。
2. **PROGRESS 自相矛盾**：第 0 节标题和 0.1–0.3 仍写"未回退"并列出修改版 sha256，与 0.6/0.7 的"已回退"冲突。请把 0.1–0.3 标为"历史记录，已被 0.7 取代"。
3. **G10 应判 PASS**：包内 G10 的 PASS 标准是"thinking 16/16，no-think 完整保留原始记录"，不要求 no-think 16/16。15/16 与 V10.2 历史一致，包内已给 qwen4 parser 的 A/B 方案。
4. **G14 快照超时不是包的限制**：300 秒是你自己加的超时。Pod 上没有 zstd 和 pigz，venv 打包单线程 gzip，按现有速度估算需要 7 分钟以上。

## 二、新发现

1. **实际并发是 4，不是 16**。服务器日志写明 `max_running_requests is capped to 4 by the mamba state cache (max_mamba_cache_size=24, 5 state slots per request)`。启动参数是 `--max-running-requests 16`，QAPI 也是 16 槽，但后端只接 4 路；无 MTP 档同样被钳到 4。
2. **G5 可以重跑**。我实测 hf-mirror.com 现在对同一 URL 返回 200，包括 Python 默认 UA，之前的 403 是临时性的。
3. **G4 可安装**。Pod 已配置 NVIDIA CUDA apt 源且可达，`profile_nsys_v11_1.sh` 自己也建议 `apt-get install nsight-systems-cli`。
4. **G11 可安装**。pypi 和国内镜像可达，`pip install av` 可行；torchcodec 找不到 FFmpeg 库，不能替代。
5. **G6 的两个失败原因已定位**：
   - humming-kernels 0.1.20 的 `HummingLayer.__init__` 没有 `gemm_type`/`compute_config` 参数，改到了 `forward(compute_config=...)`，包内调用没传，所以断言失败。
   - 安装的 sglang `triton.py:237` 读取 `hidden_states_pre_quant`，probe 的兜底 `_FallbackDisp` 没有这个字段。
6. **观察项**：cgroup 的 `memory.events max=72227`，即多次触到 16 GiB 上限后回收文件页。anon 约 5.0 GB，oom_kill=0，不阻断，但压测期间要盯着。

## 三、批准的改动

以下均为登记在案的"相对 MANIFEST 偏差"。本地全量包不动，不要重跑 [`APPLY_V11_1.sh`](/home/<USER>/work/prod-project/DELTA_V11_1_20261208/APPLY_V11_1.sh)（它会用包内原版覆盖这些文件）；如必须重跑，跑完后重新应用。

| # | 文件与位置 | 改前 | 改后 |
|---|---|---|---|
| 1 | `/opt/sglang_a100/test_v10_kernels.py:186` | `scale = (grouped.abs().amax(-1) / 127.0).clamp_min(1e-8)` | `scale = (grouped.abs().amax(-1) / grouped.new_tensor(127.0)).clamp_min(1e-8)` |
| 2 | 同文件第 248、260 行（两处） | `value.fill_(float("nan") if value.is_floating_point() else -987654)` | `value.fill_(float("nan") if value.is_floating_point() else t.iinfo(value.dtype).min)` |
| 3 | `/opt/sglang_a100/qwen4_sm80_ops_v11.cu` 第 989、1008 行；`qwen4_sm80_ops_v10.cu` 同样两行 | `if (K <= 4096 && M <= 4) {` | `if ((K % 256) == 0 && K <= 4096 && M <= 4) {` |
| 4 | `/opt/sglang_a100/tests/test_v11_1_upgrades.py:18` | `ROOT_DIR = SCRIPTS_DIR.parents[2] if (SCRIPTS_DIR.parents[2] / "payload").is_dir() else None` | `ROOT_DIR = SCRIPTS_DIR.parents[2] if len(SCRIPTS_DIR.parents) > 2 and (SCRIPTS_DIR.parents[2] / "payload").is_dir() else None` |
| 5 | `verify_mtp_equiv.py` 的 `flush_cache`（第 33–34 行）；`ab_c16_and_a1_v11.py` 的 `flush_cache`（第 30 行）；`bench_v10_all.py` 的 `flush`（第 86–88 行） | `headers={"Content-Type": "application/json"}` | `headers={"Content-Type": "application/json", **_admin_headers()}` |
| 6 | `/opt/sglang_a100/probe_humming_sm80.py` 第 152–155 行的 `_FallbackDisp` | 三个字段 | 增加一行 `hidden_states_pre_quant: Any = None` |
| 7 | site-packages 下的 `sglang/srt/models/qwen4_humming_moe.py`，`_build_humming_layer` 中 `hl = HL(**kw)` 之后 | 无 | 增加两行：`hl._q4_gemm_type = gemm_type` 和 `hl._q4_batch_invariant = bool(batch_invariant)` |
| 8 | 同文件 `_call_humming_layer_moe`，`return hl(x, **kw)` 之前 | 无 | 见下方 |

第 5 项的辅助函数：三个文件都要加在 `BASE = ...` 之后。[`verify_mtp_equiv.py`](/home/<USER>/work/prod-project/DELTA_V11_1_20261208/payload/opt/sglang_a100/verify_mtp_equiv.py) 和 `ab_c16_and_a1_v11.py` 还需补 `import os`（`bench_v10_all.py` 已有）。写法与包内 `diag_v11_profiler.py` 一致：

```python
def _admin_headers():
    key = os.environ.get("SGLANG_ADMIN_API_KEY", "").strip()
    if not key and os.path.isfile("/data/.sglang_admin_key"):
        key = open("/data/.sglang_admin_key").read().strip()
    return {"Authorization": f"Bearer {key}"} if key else {}
```

第 8 项的内容：

```python
    if "compute_config" in pnames and getattr(hl, "_q4_gemm_type", None) and "compute_config" not in kw:
        kw["compute_config"] = {"gemm_type": hl._q4_gemm_type,
                                "use_batch_invariant": getattr(hl, "_q4_batch_invariant", False)}
```

说明：
- 第 1–3 项沿用上一轮裁定：只改测试参照和分派条件，不改核的量化，不动任何容差。
- 第 7–8 项中 `compute_config` 字典的键名和取值我没能在线验证，以第 7 步的 probe 结果为准。

## 四、执行顺序与判定标准

1. **应用第 1–8 项改动**（服务不用停）。对改过的 `.py` 跑 `py_compile`，然后跑 `unittest discover -s /opt/sglang_a100/tests -p 'test_v11*.py'`，要求 0 error。
2. **G5**：跑 `update_mtp_weights_v11_1.py --dry-run`。
   - 若输出 `SKIP_AB_IDENTICAL`，G5 结束。
   - 若不一致，先不换权重，把差异张量清单报给我。
3. **停服，重编 `.so`**：用 APPLY 原参数重编 `qwen4_sm80_ops_v11.cu`，记录新 sha256。
4. **全量重跑 G3**：`/opt/sglang-venv/bin/python /opt/sglang_a100/test_v11_kernels.py /opt/qwen4_sm80_ops_v11.so --require-wrapper`，外面套 `timeout 1200`。
   - 通过标准：`PASS_SELECTED_CONTRACTS wrapper=PASS`，K=64 用例不卡死。
   - 若 moe 或 wrapper 在原容差下仍失败：停下上报，不许改容差。
5. **起无 MTP 档**（`ALG=none`）：
   - G9：`verify_mtp_equiv.py --mode record`，须输出 `RECORDED_GOLD:`。
   - G13：`bench_v11_all.py --expected-mode no_mtp --concurrencies 1,4,8,16 --out /opt/logs/bench_v11_1_nomtp.json`。
   - G7：默认 `MOE_DP4A_MAX_M=8` 跑一遍 `ab_c16_and_a1_v11.py`，再用 `MOE_DP4A_MAX_M=64` 重启跑一遍。
6. **起生产 MTP 档**：
   - G9：`verify_mtp_equiv.py --mode check`，须输出 `MTP_EQUIV_GATE_PASS`。
   - G13：`--expected-mode mtp --concurrencies 4,8,16 --out /opt/logs/bench_v11_1_mtp.json`。
   - G7：`EAGLE_POST_VERIFY_GRAPH=1` 和 `MTP_INDEX_SHARE=1` 各单独重启测一次。更快且 G9 仍通过才保留。
7. **并发钳制 A/B**：用 `MAMBA=80` 重启生产档。
   - 保留条件：日志出现 `max_running_requests=16`、`CONTRACT_ALL_PASS`、KV ≥ 1,048,576、1M Prefill 通过。
   - 任一不满足就退回默认 24，并在报告里注明"C16 为 4 槽口径"。
   - 通过后重测 C16。
8. **G12**：包内确实没有双冷启 runner，授权新建 `/opt/sglang_a100/verify_det_double_cold_v11.py`，内容我确认计划后给出。做法是在 det 档两次冷启上各跑一次 455/1797/4056/8500 各 48 步，比较 `max|Δlogp|`，全为 0 才通过。
9. **G10 A/B**：用 `REASONING_PARSER=qwen4 TOOL_CALL_PARSER=qwen4` 重启，重跑两个质量脚本。16/16 且 16/16 才保留，否则回退。
10. **G6**：跑 `probe_humming_sm80.py`，须无 Traceback 并生成 `/data/control/v11_moe_routing.json`。仍报错就保留回退态并上报，Humming 不作为主线。
11. **G4**：`apt-get update && apt-get install -y nsight-systems-cli`，然后跑包内两条 `MODE=launch_and_capture` 命令。
12. **G11**：`/opt/sglang-venv/bin/pip install av`，记录版本号，再跑 `multimodal_verify.py`。
13. **收尾**：恢复生产 MTP 档；跑 `snapshot_to_data.sh`，不加超时，后台执行直到 `[SNAPSHOT_DONE]`。

补测的数据无论是否达标都如实记录。报告请按档位列出 A1、A2、C4、C8、C16、8K、1M、accept length，并注明当时的实际 `max_running_requests`。

## 五、需要你确认

1. 是否放行三处环境变更：apt 安装 nsys、pip 安装 av、新建 G12 脚本？
2. G14 公网验收需要真实的 QAPI 公网地址和 Key，写入 `/data/.qapi_public_url` 和 `/data/.qapi_api_key`。包内只有占位符，需要负责人提供，否则 G14 的公网部分只能记 BLOCKED。

===== 2026-12-08T21:49:54Z [述职 #2] =====
## DS 汇报
【第 2 次述职 · 按你“wrapper 失败就停下上报”的指令】

已按你批准的 1–8 项全部落地：
- reference 真除法、Runner sentinel、K%256 分派、test_v11_1 路径守卫、三脚本 admin header、probe _FallbackDisp、qwen4_humming_moe compute_config 桥接。
- py_compile RC=0；`unittest discover -s /opt/sglang_a100/tests -p 'test_v11*.py'` 16/16 OK。
- G5 仍失败：默认 hf-mirror 还是 `HTTP 403`（日志 `/opt/logs/g5_mtp_dryrun_glm54_20261208_212741.log`），与你说的“现在 200”不一致；未换权重。
- 停服后按 APPLY 原参数重编 K%256 版 `.so`：sha256 `34683be08ddc744a282ebc3c5d1799d4d66b9051102a5020bb90e07ea18e3c09`。

全量 G3（`timeout 1200`，日志 `/opt/logs/glm54_round1_g3_20261208_213222.log`）：
- dense 56 PASS（含 K=64、M=4/8、BF16/FP32，无卡死）；
- moe 6 PASS（M=1/4/64，ids int32/int64，routing BF16/FP32）；
- rmsnorm 4 PASS；
- **wrapper mix 仍失败**：`AssertionError: wrapper mix: elementwise tolerance exceeded: {'max_abs': 0.00390625, 'relative_l2': 0.0002660845402497462, 'rms': 0.25114372444017896, 'gain': 0.9999938298839556, 'bad_elements': 1}`。
- 我**没有改 wrapper 容差**（按你“moe 或 wrapper 在原容差下仍失败：停下上报，不许改容差”）。

当前 `/opt/sglang_a100/test_v10_kernels.py` 只应用了你批准的第 1/2 项（reference 真除法、Runner sentinel），wrapper mix 仍是原 `atol=3e-5, bf16_ulps=1`。服务已停，GPU 0 MiB。

请给下一步具体指令：
1. wrapper mix 这个单元素 BF16 差异，是改 reference/输入生成，还是改 wrapper 测试的哪一行？请给精确 diff；我不会自行放宽容差。
2. G5 的 403 是否要换 `--mirror` 参数或检查 UA/重定向？请给具体命令。
3. 在 wrapper 未过期间，是否允许继续执行你计划的第 5–13 步（G9/G13/G7/G12/G10/G6/G4/G11/收尾），G3 记为 FAIL 上报？

相关材料：`/home/<USER>/work/prod-project/PROGRESS.md`、`/home/<USER>/work/prod-project/REPORT_TO_GLM54.md`；G3 日志 `/opt/logs/glm54_round1_g3_20261208_213222.log`；G5 日志 `/opt/logs/g5_mtp_dryrun_glm54_20261208_212741.log`。

## GLM-5.4（领导）答复
---
conversationId: ca9c4e24-59bd-44ad-ae30-6cd41bec554d
sessionStorePath: /home/<USER>/.comate-engine/store/chat_session_ca9c4e24-59bd-44ad-ae30-6cd41bec554d
status: ok
---
## 结论

1. **述职属实**：1–8 项改动逐条核对无误，`.so` sha256 一致，G3 的 138 条 PASS 与日志相符。
2. **wrapper mix 不用放宽容差，也不用改核**：失败在 FP8 模式，原因是测试 reference 用的权重和 wrapper 实际用的不是同一份。改 `test_wrapper` 的 fp8 分支即可，我已实测改后原容差下通过。
3. **G5 的 403 是我上轮说错了**：hf-mirror 不是"现在 200"，而是专门拒绝 `Python-urllib` 这个 UA，换 `--mirror` 无效。给请求加一行 UA 即可。
4. **执行顺序**：先做下面两处修改并重跑 G3，通过后再继续第 5–13 步。G3 仍失败则停下上报，不继续。

我在 Pod 上只做了只读核对和内存内诊断，没有写入任何文件。

## 一、核对结果

- **改动 1–8**：与包内原版逐文件 diff，只有批准的行有变化。
- **`.so`**：sha256 为 `34683be0…c09`，与述职一致；两个 `.cu` 只差第 989、1008 行的 `K % 256` 条件。
- **`test_v10_kernels.py`**：只有第 186 行和第 248、260 行变化，wrapper 容差仍是 `atol=3e-5, bf16_ulps=1`。
- **G3 日志**：PASS 分布为 hc 30、norm 36、dense 56、bf16_linear 2、moe 6、topk 4、rmsnorm 4，共 138 条，之后在 wrapper mix 失败。
- **GPU**：0 MiB。

## 二、wrapper mix 的根因

- **失败发生在 FP8 模式**，不是 BF16 舍入。PROGRESS 第 0.2 节"改动 7"里写的"融合 BF16 链 1–2 ulp 差异"是误判。
- **两边权重不同**：测试用 `_pack_fp8`（CPU）量化权重，SGLang wrapper 实际用 `_get_fp8_cached`（GPU）。两者的每行 scale 差 1 ulp，导致 `wd` 有 1208 个、`wu` 有 493 个 FP8 码不同。
- **失败元素**：第 8182 个（row 3, col 2038），核输出 0.010437，reference 0.010315，差 2 个 BF16 ulp，上界是 1 ulp。
- **这不是回归**：测试在开头固定随机种子，各 suite 依次消耗随机数，所以 `--suites guards --require-wrapper` 与全量运行时 wrapper 的输入不同。此前"包原版 wrapper PASS"只是前者的结果；全量顺序下它用当前 `.so` 单独跑也是 PASS。

## 三、批准的两处改动

### 改动 9：wrapper 的 reference（`/opt/sglang_a100/test_v10_kernels.py`，`test_wrapper` 内，约第 570 行）

```diff
         if mode == "bf16":
             dd, du = wd.double(), wu.double()
         else:
-            _, _, dd = _pack_fp8(torch, wd)
-            _, _, du = _pack_fp8(torch, wu)
+            # The wrapper quantizes with its own cache; the reference must use those exact codes.
+            qd, sd = wrapper._get_fp8_cached(wd)
+            qu, su = wrapper._get_fp8_cached(wu)
+            require_close(torch, "wrapper fp8 scale", torch.cat([sd, su]),
+                          torch.cat([_pack_fp8(torch, wd)[1], _pack_fp8(torch, wu)[1]]), atol=0, rtol=1e-6)
+            dd = qd.view(torch.float8_e4m3fn).float().double() * sd.double()[:, None]
+            du = qu.view(torch.float8_e4m3fn).float().double() * su.double()[:, None]
```

- 第 576 行的 `require_close(... "wrapper mix" ... atol=3e-5, rtol=0, bf16_ulps=1)` 不动。
- 反量化两行已实测：用 wrapper 的码重建 reference 后，原容差下 `bad_elements=0, max_abs=3.05e-5`。
- `wrapper fp8 scale` 那一行我没有实跑过，它用来确认两种量化的 scale 一致（实测最大相对差 1.2e-7）。如果它报错，原样上报，不要自行调整。

### 改动 10：G5 的 UA（`/opt/sglang_a100/update_mtp_weights_v11_1.py`，`_download_file`，第 508 行）

```diff
     req = urllib.request.Request(url)
+    req.add_header("User-Agent", "qwen4-mtp-swap/1.0")
     if token:
```

实测同一 URL：不带 UA 或带 `Python-urllib/3.11` 返回 403，带 `qwen4-mtp-swap/1.0` 返回 200。

## 四、回答你的三个问题

1. **改哪里**：按改动 9 改 reference 的输入权重，不改输入生成，不放宽容差。
2. **G5**：不换 `--mirror`，按改动 10 加 UA。
3. **能否继续 5–13 步**：G3 通过后可以继续；若应用改动 9 后 wrapper 仍失败，停下上报，G3 记 FAIL。

## 五、下一步

1. 应用改动 9、10，对两个文件跑 `py_compile`。`.cu` 没变，不需要重编 `.so`。
2. 用之前的命令重跑 G5 `--dry-run`，日志写到 `/opt/logs/g5_mtp_dryrun_ua_<时间戳>.log`。若索引能取到但下载分片时再次 403 或被重置，记下出错的 URL 后上报。
3. 全量重跑 G3（`timeout 1200`，加 `--require-wrapper`），日志写到 `/opt/logs/g3_round2_<时间戳>.log`。通过标准是 `PASS_SELECTED_CONTRACTS wrapper=PASS cases=140`。
4. 通过后按原计划从第 5 步继续。
5. 回写记录：
  - 在 [`PROGRESS.md`](/home/<USER>/work/prod-project/PROGRESS.md) 新增 0.14 节，登记改动 1–10、新 `.so` 的 sha256、G3 和 G5 的结果。
  - 把 0.2 节"改动 7"的根因更正为"FP8 reference 权重与实际不一致"。
  - 更新 [`REPORT_TO_GLM54.md`](/home/<USER>/work/prod-project/REPORT_TO_GLM54.md) 的 G3、G5 两节和当前状态。
