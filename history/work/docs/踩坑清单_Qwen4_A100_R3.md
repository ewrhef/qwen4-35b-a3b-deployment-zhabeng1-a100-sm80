# 踩坑清单（R3 增量，P53–P61）

- P53：`--mem-fraction-static` 下调不代表 KV 变大；它缩小静态池总量，KV 反降（MF0.91→1,026,880，MF0.905→999,040），只有 headroom 变大。1M 预填要的是 headroom。
- P54：1M 预填 OOM 第一现场是 GDN `chunk_gated_delta_rule_fwd_h` 的 128 MiB workspace，不是 QSA；修法 MF0.93 + CPP8192。
- P55：`serve_r3.sh` 把 ALG 写死 none 会吞掉 `ALG=EAGLE`，MTP 静默不生效（bs1 104.9 与无投机同速）。
- P56：虚拟化 A100 的 CUDA Graph 单节点开销 5–8 µs，小 kernel 数量就是生命；每层 3 个 `.to().contiguous()` 会变成几十 µs 空泡。
- P57：`hc_combine` 单 CTA 一行（4×2048）8.4 µs 全串行；拆 4 分支 CTA 可望 1.5–2 µs。
- P58：自研 HC 核 cos 0.9999987 数值过关，但 profiler device_time（0.2 µs）与图内 15.9 µs/call 矛盾，该环境 profiler 不可信，一律以图内 113 次总时为准。
- P59：`int8_scaled_mm` 的 mat_b 必须 `w.T` 列主序视图，out_dtype 只收 Half/BFloat16；fp32 logits 走 `dense_dp4a_smallm_forward_f32`。
- P60：`qwen4_fast_int8` 必须按名字白名单（只 `layers.`，排除 `visual.`），否则视觉塔 188 module 被误量化。
- P61：patch `Column/Row/ReplicatedParallelLinear.forward` 必须保留 `(output, bias)` 元组语义；`MergedColumnParallelRepeatedLinear` 返回单 tensor，混了会 `too many values to unpack`。
- P62（MTP）：真实 EAGLE 开启后 draft KV 与 target KV 平分池子，MF0.918 时 max_total_num_tokens 从 1,138,176 掉到 **581,696**；「MTP + 1M KV」在 80 GB 上物理不可兼得（除非给 draft 窗口单独限额）。MTP 实测 bs1 **202 t/s**、C16 **1,113 t/s**，但 KV<1M，只能作极速副档。

## R4 新增

- **P63（致命门禁）**：`hc_mix.py::fused_hc_mix_supported()` 在 `enable_deterministic_inference=True` 时直接 `return False`——自研的零原子确定性 small-M 核（rows≤8/bf16/K%2048==0）因此永远进不了主链，DET 档只能退回 torch 五核链（每层 ~17 µs）。放行条件式补丁后 bs1 106.8→121.0。任何“自研核已写好但没提速”的现象，先查 supported() 门禁，再查是否进图。
- **P64（小 N 反证）**：`index_qk_proj`（N=640）转 INT8 后 bs1 117.9 < 121.0：小 N GEMM 上自研 dp4a（80 block）×每层 2 次量化核，反而不如 cuBLAS 64x64 单核；量化只对 N≥2048 的层划算。
- **P65（批次抖动，非虚拟化）**：实卡 A100-SXM4-80GB（Serial 1322822015112 / VBIOS 92.00.9E.00.03 / PCI 3D:00.0 / MIG Disabled / 400 W 上限 / 无降频事件）。同配置两次冷启 bs1 121.0 vs 110.7、C16 919.4 vs 891.2，差异未归因，按“冷启批次”记录；跨窗口只比趋势。
- **P66（scheduler SIGSEGV）**：512 token 预填时 scheduler_0 曾 exit -11（`_execute_extend` 栈），随后 watchdog 清理；重启即恢复，未复现。长请求验收前后需核对进程存活。
