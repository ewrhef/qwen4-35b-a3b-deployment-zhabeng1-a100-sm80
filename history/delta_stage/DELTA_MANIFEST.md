# DELTA_VS_BUNDLE_A100_Qwen4_20261207

Baseline: `BUNDLE_A100_Qwen4_20261207.tar.gz`  
Baseline sha256: `7944ec33d18065e2b305ecf172358c3555a16231cc261b464db0232e5d8c99dc`  
Baseline files: 570


## Changed files (same path, different content)

- `docs/Qwen4-35B-A3B_单卡A100_最完美部署方案.md`
- `docs/踩坑清单_Qwen4_A100.md`
- `logs/qapi.log`
- `scripts/bench.py`

## Added files (not present in bundle)

- `docs/Qwen4_A100_v6_FINAL.md`
- `docs/R6_FINAL_STATUS_20261207.md`
- `docs/v5_doc.md`
- `kernel/qwen4_sm80_ops_v5.so`
- `logs/bench_mtp1m_a2.out`
- `logs/bench_mtp1m_final.json`
- `logs/bench_mtp1m_final.out`
- `logs/bench_prefill_exact.json`
- `logs/bench_w4_vs_i8.out`
- `logs/det_final_fp8_c1.json`
- `logs/det_final_fp8_c1.out`
- `logs/det_final_fp8_c2.json`
- `logs/det_final_fp8_c2.out`
- `logs/det_mtp1m_final_c1.json`
- `logs/det_mtp1m_final_c1.out`
- `logs/det_mtp1m_final_c2.json`
- `logs/det_mtp1m_final_c2.out`
- `logs/det_mtpfix_c1.json`
- `logs/det_mtpfix_c1.out`
- `logs/det_mtpfix_c2.json`
- `logs/det_mtpfix_c2.out`
- `logs/fp4_boot.out`
- `logs/fp4_boot2.out`
- `logs/fp4_recover.out`
- `logs/fp4_recover2.out`
- `logs/mtp1m_boot.out`
- `logs/mtp1m_boot10_cpp8k.out`
- `logs/mtp1m_boot11_cpp4k.out`
- `logs/mtp1m_boot12_mf96.out`
- `logs/mtp1m_boot13_g1.out`
- `logs/mtp1m_boot14_vlm64.out`
- `logs/mtp1m_boot15_fp8pack.out`
- `logs/mtp1m_boot16_m24.out`
- `logs/mtp1m_boot17_cpp16k.out`
- `logs/mtp1m_boot18_cpp8k.out`
- `logs/mtp1m_boot2.out`
- `logs/mtp1m_boot3.out`
- `logs/mtp1m_boot4.out`
- `logs/mtp1m_boot5.out`
- `logs/mtp1m_boot6.out`
- `logs/mtp1m_boot7_c2.out`
- `logs/mtp1m_boot8_detfix.out`
- `logs/mtp1m_boot9_detfix_c2.out`
- `logs/perf_fp4.out`
- `logs/perf_mtp1m.out`
- `logs/perf_mtp1m_fp8pack.out`
- `logs/perf_mtp1m_m24.out`
- `logs/perf_probe2.json`
- `logs/perf_w4a8_b1.out`
- `logs/perf_w4a8_b2.out`
- `logs/prefill1m_cpp4k.out`
- `logs/prefill1m_cpp8k_fp8.out`
- `logs/prefill1m_fp8pack.out`
- `logs/prefill1m_mtp1m_final.out`
- `logs/prefill32k_cpp8.out`
- `logs/prefill_mtp1m_final.out`
- `logs/prof_w4a8_b2_d1.json`
- `logs/prof_w4a8_b2_d1.out`
- `logs/prof_w4a8_d1.out`
- `logs/quality_final_fp8pack.out`
- `logs/quality_fp4.json`
- `logs/quality_fp4.out`
- `logs/quality_k2_sglang.json`
- `logs/quality_mtp1m_final.out`
- `logs/quality_w4a8_b1.json`
- `logs/quality_w4a8_b1.out`
- `logs/quality_w4a8_b2.json`
- `logs/quality_w4a8_b2.out`
- `logs/sglang_mtp1m.log`
- `logs/test_v5.out`
- `logs/v5_compile.log`
- `logs/v5s_compile.log`
- `logs/w4a8_b1.out`
- `logs/w4a8_b2.out`
- `patches/flashinfer_sampling.cuh`
- `patches/flashinfer_sampling.cuh.cuda128.original`
- `patches/qsa_kernel.py`
- `patches/qwen4_fast_int8.py`
- `patches/qwen4_w4a8.py`
- `patches/qwen_sparse_attn_backend.py`
- `scripts/analyze_cpuops.py`
- `scripts/analyze_extid.py`
- `scripts/analyze_gemm_src.py`
- `scripts/analyze_prof.py`
- `scripts/analyze_prof2.py`
- `scripts/analyze_prof3.py`
- `scripts/analyze_prof4.py`
- `scripts/analyze_prof5.py`
- `scripts/bench_c4c8.py`
- `scripts/bench_prefill_exact.py`
- `scripts/bench_v3_v4.py`
- `scripts/bench_w4_vs_i8.py`
- `scripts/dbg_topk.py`
- `scripts/det_cmp_all.py`
- `scripts/det_dump4k_flush.py`
- `scripts/det_dump_all.py`
- `scripts/dp4a_check.sh`
- `scripts/dp4a_perf.sh`
- `scripts/fastphase.sh`
- `scripts/final2.sh`
- `scripts/final3.sh`
- `scripts/final4.sh`
- `scripts/fix_debug_insert.py`
- `scripts/gdet.sh`
- `scripts/gdet2.sh`
- `scripts/gdet4.sh`
- `scripts/gdet5.sh`
- `scripts/gdet6.sh`
- `scripts/gtest.sh`
- `scripts/mtp_retest.sh`
- `scripts/mtp_retest2.sh`
- `scripts/mtp_retest3.sh`
- `scripts/multimodal_verify.py`
- `scripts/pack_delta_r3.sh`
- `scripts/pack_delta_r4.sh`
- `scripts/patch_debug_bf16.py`
- `scripts/patch_hc.py`
- `scripts/patch_hc2.py`
- `scripts/patch_hc3.py`
- `scripts/patch_hc_combine.py`
- `scripts/patch_hc_kernel.py`
- `scripts/patch_hc_mix_det.py`
- `scripts/patch_index_qk.py`
- `scripts/patch_mm_gemv.py`
- `scripts/patch_mm_intercept.py`
- `scripts/patch_moe_v3_smallm.py`
- `scripts/patch_port_fast_int8.py`
- `scripts/patch_qsa_det_topk.py`
- `scripts/perf_mtp.py`
- `scripts/perf_probe.py`
- `scripts/perf_probe2.py`
- `scripts/qualphase.sh`
- `scripts/qwen4_sm80_ops.cu`
- `scripts/qwen4_sm80_ops_v3.cu`
- `scripts/qwen4_sm80_ops_v4.cu`
- `scripts/qwen4_sm80_ops_v5.cu`
- `scripts/r4_driver.sh`
- `scripts/r4prof.sh`
- `scripts/r5_driver.sh`
- `scripts/r6a_driver.sh`
- `scripts/r7_scan.sh`
- `scripts/r7b_start.sh`
- `scripts/r8_mm.sh`
- `scripts/r9_ab.sh`
- `scripts/revert_index_qk.sh`
- `scripts/run_quality_16.py`
- `scripts/serve_final.sh`
- `scripts/serve_final_v6.sh`
- `scripts/serve_fp4.sh`
- `scripts/serve_mtp.sh`
- `scripts/serve_mtp_1m.sh`
- `scripts/serve_r3.sh`
- `scripts/serve_w4a8.sh`
- `scripts/test_dense_perf.py`
- `scripts/test_gemv.py`
- `scripts/test_hc.py`
- `scripts/test_hc_combine.py`
- `scripts/test_hc_combine_prof.py`
- `scripts/test_hc_graph.py`
- `scripts/test_hc_mix_prof.py`
- `scripts/test_lmhead_f32.py`
- `scripts/test_topk_wire.py`
- `scripts/test_v3.py`
- `scripts/test_v3_big.py`
- `scripts/test_v5.py`
- `scripts/tier_scan.sh`
- `scripts/tier_scan2.sh`

## Unchanged/reused files

71 files skipped because sha256 matched bundle.


## Key configuration/state changes

- FP8 1M+MTP final baseline: `stage3` 1,048,576 KV, A2 246.7/246.9/243.9 t/s, C16 1415.9 t/s, quality 16/16, four-level DET 0/0, 1M prefill 3,795 tok/s.
- W4A8 Group-64 branch: v5 CUDA compiled; Boot-1 KV 1,128,768 / A1 119.3 / C16 773.0; Boot-2 KV 1,572,352 / A1 117.3 / C16 742.9; quality 16/16; not 1M+MTP, not A2>=300.
- FP4 probe: `fp4_mx_block16` + `--attention-backend triton`; 1,048,576 KV, quality 16/16, bs1 ~16 t/s, C16 226.3 t/s; not native Qwen4 NVFP4; decode dequant penalty.
- QSA fixes: `pack_qsa_prefill_kv` no `output_dtype=q.dtype` (native fp8 packed KV); `QSA_TOPK_TORCH_MAX_ROWS=16384` fixes n8500.
- FlashInfer JIT CUDA12.8 fix: replace `cuda::maximum<>` / `cuda::minimum<>` in `sampling.cuh` with local `MaxReduceOp/MinReduceOp` functors; CUDA13-only header no longer breaks CUDA12.8 JIT.
- QAPI: skystar relay listening 127.0.0.1:18080 upstream 30000; Cloudflare `<GATEWAY_HOST>`; service was blocked by the above JIT crash; relay remains up.


## Engine crash root cause

SGLang scheduler crashed on the first non-greedy QKV/MTP request, inside `eagle_utils.py -> _apply_joint_top_k_top_p -> flashinfer.top_p_renorm_probs`, during FlashInfer JIT build. The JIT used `/usr/local/cuda-12.8/bin/nvcc` while the bundled FlashInfer headers contain CUDA 13 CCCL `cuda::maximum<>` / `cuda::minimum<>`; CUDA 12.8 headers do not define them. This is a **toolchain/header mismatch**, not OOM and not a model-weight problem. A secondary crash path also hit `sgl_kernel` speculative-sampling JIT with the same `cuda::maximum` symbol. Greedy perf tests bypassed this path, which is why they passed before the QAPI request exposed it.


## Apply notes

1. Backup current site-packages files.
2. Copy `patches/qwen4_w4a8.py`, `patches/qwen4_fast_int8.py`, `patches/qwen_sparse_attn_backend.py`, `patches/qsa_kernel.py` to their SGLang paths.
3. Copy `patches/flashinfer_sampling.cuh` over FlashInfer header; keep `patches/flashinfer_sampling.cuh.cuda128.original` for rollback.
4. Clear `/root/.cache/sglang/jit/sm80/sgl_kernel_jit_speculative_sampling_4_True` and `/root/.cache/sglang/.cache/flashinfer/0.7.4/80/cached_ops/sampling` before retest.
5. Start with `scripts/serve_mtp_1m.sh` for the FP8 1M+MTP baseline; `scripts/serve_fp4.sh` for the FP4 probe; `scripts/serve_w4a8.sh` for W4A8.


## Additional files in this tarball (generated after the manifest snapshot)
- `README_DELTA.md`
- `qapi/README.md`
- `qapi/qapi_zh.new` (6,418,692 B; current skystar relay binary)
- `SHA256SUMS` (complete per-file hash list)
