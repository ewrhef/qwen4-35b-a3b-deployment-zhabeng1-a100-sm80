# V10.4 全量包逐文件索引（不是全文记忆）

> 生成时间：2026-12-08 21:50 CST。用途：把“文件在哪里、是什么、关键符号是什么”放进可检索记忆；**不代表模型已逐字记住全文**。全文留在磁盘，按路径/行号回查。

- 包根：`/home/user/Doubao/chats/38458829649402114/v10_4_full/DELTA_V10_ULTIMATE_20261208`
- 文件数：53
- 总字节：1088377

## 1. 文件清单

| # | 文件 | 字节 | 行 | 类型 | SHA256（前16） | 关键符号（前12） |
|---:|---|---:|---:|---|---|---|
| 1 | `00_MISSION_BRIEF_V10.md` | 7044 | 93 | md | `87933dc366862d9c` | ALG |
| 2 | `APPLY_V10.sh` | 2997 | 62 | sh | `fd2cea1df19c7368` | ROOT, TSV |
| 3 | `FILES.tsv` | 10073 | 48 | tsv | `b3244299964d8406` |  |
| 4 | `MANIFEST.sha256` | 5846 | 48 | sha256 | `6610ad2048fb9e81` |  |
| 5 | `VERIFY_SHA256.sh` | 104 | 5 | sh | `72871abb5419624f` |  |
| 6 | `payload/moe_cfg/E=256,N=1024,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True.json` | 2326 | 1 | json | `6690e7afa6150e72` |  |
| 7 | `payload/moe_cfg/E=256,N=1024,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down.json` | 2326 | 1 | json | `6690e7afa6150e72` |  |
| 8 | `payload/moe_cfg/E=256,N=2048,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True.json` | 2326 | 1 | json | `6690e7afa6150e72` |  |
| 9 | `payload/moe_cfg/E=256,N=2048,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down.json` | 2326 | 1 | json | `6690e7afa6150e72` |  |
| 10 | `payload/moe_cfg/E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True.json` | 2326 | 1 | json | `6690e7afa6150e72` |  |
| 11 | `payload/moe_cfg/E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down.json` | 2326 | 1 | json | `6690e7afa6150e72` |  |
| 12 | `payload/opt/sglang_a100/apply_loopus_port.py` | 4671 | 126 | py | `b6eb426364132062` | HERE, PORT_SRC, HOOK_MARK, HOOK_END, HOOK, SC_MARK, SC_ANCHOR, SC_ADD, patch_qwen4, patch_serving_chat, main |
| 13 | `payload/opt/sglang_a100/autotune_moe_v10.py` | 7047 | 188 | py | `0abf10a2d6bb6fd3` | _bootstrap_offline_sglang_exec, _FallbackTopKOut, _make_topk_output, _make_dispatch, CFG_DIR, DEV, CANDS_SMALL, CANDS_LARGE, BUCKETS |
| 14 | `payload/opt/sglang_a100/bench_prefill_exact.py` | 2915 | 76 | py | `a18f1361f3de4f8d` | CACHE, post, tokenize, build_ids, run, main |
| 15 | `payload/opt/sglang_a100/bench_v10_all.py` | 12414 | 306 | py | `45f69012fae52148` | BASE, post, flush, get_server_info, _extract_ttft, gen_one, PowerMonitor, median_run, run_concurrent, make_ids, run_prefill, sample_power_and_mem |
| 16 | `payload/opt/sglang_a100/bootstrap_from_data.sh` | 1599 | 37 | sh | `d68a7736a571b334` | SNAP |
| 17 | `payload/opt/sglang_a100/build_fa2_split256.sh` | 2443 | 55 | sh | `2cc2eeb5e722ac01` | BUILD, MAX_JOBS |
| 18 | `payload/opt/sglang_a100/diag_v10_ground_truth.py` | 5804 | 146 | py | `e94dc40a868d545a` | BASE, find_sglang_pids, dump_proc_environ, find_latest_log, dump_log_truth, run_bs1_profile, main |
| 19 | `payload/opt/sglang_a100/fast_fetch_model.py` | 3300 | 95 | py | `2068ce68ee129aa9` | REPO, BASE, DST, MAN, WORKERS, CHUNK, drop_cache, fetch_one, main |
| 20 | `payload/opt/sglang_a100/k2r_v10.sh` | 5616 | 120 | sh | `f11b7fddcf70ca5b` | ALG, CTX, CGBS, EXTRA, LOG, SPEC, MRRARG, CGBSARG, FAIL |
| 21 | `payload/opt/sglang_a100/model_files.json` | 10860 | 398 | json | `562589bc1d96eff5` |  |
| 22 | `payload/opt/sglang_a100/multimodal_verify.py` | 3788 | 88 | py | `d299009684cb0cd8` | OUT, b64, chat |
| 23 | `payload/opt/sglang_a100/patch_ring_v10.py` | 10547 | 242 | py | `827daebe44dcb1a0` | ROOT, FILES, sub_once |
| 24 | `payload/opt/sglang_a100/prepare_int8_model.py` | 4404 | 103 | py | `d64c08491265d842` | link_dir, main |
| 25 | `payload/opt/sglang_a100/prepare_loop_model.py` | 2977 | 78 | py | `4422a7fb99f01fc8` | main |
| 26 | `payload/opt/sglang_a100/probe_fp4_kv_sm80.py` | 7492 | 159 | py | `2ba69763caaa58ed` | _decode_fp4_scale, _ref_extract_fp4_to_bf16, main |
| 27 | `payload/opt/sglang_a100/probe_humming_sm80.py` | 9337 | 228 | py | `56aa4557c7bd661b` | _bootstrap_offline_sglang_exec, _FallbackTopKOut, _make_topk_output, _make_dispatch |
| 28 | `payload/opt/sglang_a100/qwen4_sm80_ops_v10.cu` | 72746 | 1759 | cu | `57b38f1e2d41a73e` |  |
| 29 | `payload/opt/sglang_a100/run_quality_16.py` | 10453 | 256 | py | `b08e5a923b3e9c99` | OUT, TOOLS, MARKUP_SYS, post, get, chat, tc_name, tc_args, run, t_health, t_tool_weather_single, t_tool_weather_zh |
| 30 | `payload/opt/sglang_a100/run_quality_16_nothink.py` | 10518 | 257 | py | `aad6ccf934f1d883` | OUT, TOOLS, MARKUP_SYS, post, get, chat, tc_name, tc_args, run, t_health, t_tool_weather_single, t_tool_weather_zh |
| 31 | `payload/opt/sglang_a100/serve_v10_fp8_baseline.sh` | 2078 | 45 | sh | `85d981edeb19c2a5` | ALG, CTX, EXTRA |
| 32 | `payload/opt/sglang_a100/serve_v10_peak_fp4.sh` | 2481 | 55 | sh | `39c5a995003b224f` | CTX, MRR, MAXBS, MAMBA, CGBS, KV_DTYPE, ALG, CTX, EXTRA |
| 33 | `payload/opt/sglang_a100/snapshot_to_data.sh` | 1564 | 49 | sh | `c4327a9d73e27f85` | SNAP |
| 34 | `payload/opt/sglang_a100/start_a100_named_tunnel.sh` | 4286 | 98 | sh | `dfa5c75dc8562736` | CF_TOKEN_FILE |
| 35 | `payload/opt/sglang_a100/start_qapi.sh` | 1011 | 33 | sh | `529ef07d20d89def` |  |
| 36 | `payload/opt/sglang_a100/test_v10_kernels.py` | 12110 | 238 | py | `f0dbcb1f443658f3` | cos, check |
| 37 | `payload/opt/sglang_a100/verify_mtp_equiv.py` | 9239 | 234 | py | `8489b7937a919b9a` | BASE, post, flush_cache, get_server_info, build_prompts, _extract_output_ids, sample_one, compare_pair, _is_mtp_active, main |
| 38 | `payload/opt/sglang_a100/verify_qapi_public.py` | 4472 | 112 | py | `c6be0aa82cda9877` | BASE, KEY, MIN_POOL, MODEL, get, chat, b64, main |
| 39 | `payload/sp/flashinfer/data/include/flashinfer/sampling.cuh` | 106744 | 2517 | cuh | `3f1ceae67f661b28` |  |
| 40 | `payload/sp/sglang/kernels/ops/gemm/hc_mix.py` | 17343 | 548 | py | `85b4f5ddbbc73270` | _hc_max_rows, _grid_barrier, _hc_mix_persistent_kernel, _get_counters, _deterministic_inference, fused_hc_mix_supported, _hc_so_path, _hc_lib, _stream_of, _get_t2, _get_sa, _get_fp8_cached |
| 41 | `payload/sp/sglang/srt/arg_groups/kv_cache_hook.py` | 51699 | 1106 | py | `69d80d584e0f7d8c` | handle_nvfp4_prefill_kv_dequant_dtype, handle_mxfp8_kv_cache_compatibility, handle_platform_kv_cache_dtype_compatibility, handle_kv4_compatibility, handle_indexer_kv_cache_compatibility, handle_prefill_only_disable_kv_cache, handle_cache_compatibility, handle_unified_memory_pool, _validate_unified_memory_dcp, ASYMMETRIC_KV_BACKENDS, draft_rows_refusal, _validate_unified_sparse_attention |
| 42 | `payload/sp/sglang/srt/layers/attention/qsa/kernel.py` | 19246 | 532 | py | `09974ffdee072ba2` | average_pool_qsa_keys, _qsa_canonical, _qsa_det_lib, _qsa_det_topk_cuda, _qsa_topk_torch_on, _qsa_topk_torch, qsa_fast_topk, torch_expand_qsa_block_indices, _expand_qsa_block_indices_kernel, triton_expand_qsa_block_indices, _gather_qsa_compressed_keys_kernel, gather_qsa_compressed_keys |
| 43 | `payload/sp/sglang/srt/layers/attention/qsa/qsa_indexer.py` | 33748 | 838 | py | `0b22ebb21083b7dd` | _qsa_prefill_row_chunk_size, QSAIndexer |
| 44 | `payload/sp/sglang/srt/layers/attention/qwen_sparse_attn_backend.py` | 107817 | 2505 | py | `1adcfe24148345ff` | _v6_lib, _flatten_qsa_kv_cache, _npu_sparse_attention, _resolve_trtllm_sparse_decode, _resolve_flash_attn_varlen_func, _gather_cp_kv, QwenSparseAttnMetadata, QSAMTPSharedSparseIndices, QSAStepView, QSAPoolView, QwenSparseAttnBackend, QwenSparseMultiStepDraftBackend |
| 45 | `payload/sp/sglang/srt/layers/hyperconnection.py` | 27979 | 694 | py | `0d82157b62148d8e` | _qwen4_hc_combine_fast_enabled, _qwen4_hc_max_rows, _qwen4_hc_combine_norm_fuse_enabled, _qwen4_hc_gate_fuse_enabled, _qwen4_hc_combine, _hc_gate_stream, HyperConnectionConfig, GroupedGemmaRMSNorm, HyperConnectionBase, GatedResidual |
| 46 | `payload/sp/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py` | 13797 | 400 | py | `e06d1452821f8b25` | _get_cuda_shared_memory_per_block_optin, _use_low_smem_fp8_default, _is_det_inference, get_config_file_name, get_moe_configs, _moe_force_cfg, get_default_config, try_get_optimal_moe_config, get_config_dtype_str |
| 47 | `payload/sp/sglang/srt/layers/quantization/w8a8_int8.py` | 26666 | 668 | py | `f63c5852fd015baa` | _qwen4_w4a8_helpers, W8A8Int8Config, W8A8Int8LinearMethod, W8A8Int8MoEMethod |
| 48 | `payload/sp/sglang/srt/model_executor/model_runner.py` | 116134 | 2806 | py | `03c0dcf1f1d0c63d` | SamplingPrewarmResult, _prefill_cuda_graph_allows_context_parallel, ModelRunnerOutput, resolve_draft_attention_backend, ModelRunner, _is_block_fp8, _gather_block_fp8_linear |
| 49 | `payload/sp/sglang/srt/models/qwen4_fast_int8.py` | 20507 | 559 | py | `50e7dd3c5be4703b` | _lib, _lib5, _tier, _mm_weight_kn, patch_mm, _want, quantize_module_, _buffers, _lm_buffers, _fast_linear, _lm_head_f32, _mk_patch |
| 50 | `payload/sp/sglang/srt/models/qwen4_humming_moe.py` | 6818 | 202 | py | `ef9018a975264fab` | humming_mode, humming_min_m, _probe_humming_apis, _try_native_sglang_humming, _try_direct_humming_layer, maybe_prepare_humming_layer, run_humming_moe |
| 51 | `payload/sp/sglang/srt/models/qwen4_loopus_port.py` | 31682 | 711 | py | `090ca5776dfdc823` | ckpt_path, loop_k, _GroupedRMSNorm, _SelectiveGate, _shallow_module, _clone_layer, loop_geometry, _expand_layers, qsa_layer_ids, gdn_layer_count, Qwen4LoopUSRuntime, inspect_merge |
| 52 | `payload/sp/sglang/srt/speculative/eagle_worker_v2.py` | 94716 | 2192 | py | `d70f9f7f3fba5567` | _select_spec_graph_runner_cls, _qsa_index_share_requested, EagleDraftWorker, EAGLEWorkerV2 |
| 53 | `payload/sp/torch/utils/cpp_extension.py` | 147289 | 3328 | py | `835cc0681ac56026` | IS_WINDOWS, IS_MACOS, IS_LINUX, LIB_EXT, EXEC_EXT, CLIB_PREFIX, CLIB_EXT, SHARED_FLAG, TORCH_LIB_PATH, SUBPROCESS_DECODE_ARGS, MINIMUM_GCC_VERSION, MINIMUM_MSVC_VERSION |

## 2. 逐文件首行与符号

### `00_MISSION_BRIEF_V10.md`

- 类型：md；行数：93
- 首行：`> 发给执行 Agent 的单一指挥文件。所有代码与补丁已预置在本增量包内，禁止从头摸索、禁止绕过 5 秒硬熔断门。`
- 符号：ALG

### `APPLY_V10.sh`

- 类型：sh；行数：62
- 首行：`set -euo pipefail`
- 符号：ROOT, TSV

### `FILES.tsv`

- 类型：tsv；行数：48
- 首行：`/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/E=256,N=1024,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_`
- 符号：（无顶层 def/class/常量）

### `MANIFEST.sha256`

- 类型：sha256；行数：48
- 首行：`6690e7afa6150e7290d361fbd1dc93e5104efaaf58c8ce2314ab681c6a3ea612  payload/moe_cfg/E=256,N=1024,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True.json`
- 符号：（无顶层 def/class/常量）

### `VERIFY_SHA256.sh`

- 类型：sh；行数：5
- 首行：`set -euo pipefail`
- 符号：（无顶层 def/class/常量）

### `payload/moe_cfg/E=256,N=1024,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True.json`

- 类型：json；行数：1
- 首行：`{"1": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}, "2": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K`
- 符号：（无顶层 def/class/常量）

### `payload/moe_cfg/E=256,N=1024,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down.json`

- 类型：json；行数：1
- 首行：`{"1": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}, "2": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K`
- 符号：（无顶层 def/class/常量）

### `payload/moe_cfg/E=256,N=2048,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True.json`

- 类型：json；行数：1
- 首行：`{"1": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}, "2": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K`
- 符号：（无顶层 def/class/常量）

### `payload/moe_cfg/E=256,N=2048,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down.json`

- 类型：json；行数：1
- 首行：`{"1": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}, "2": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K`
- 符号：（无顶层 def/class/常量）

### `payload/moe_cfg/E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True.json`

- 类型：json；行数：1
- 首行：`{"1": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}, "2": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K`
- 符号：（无顶层 def/class/常量）

### `payload/moe_cfg/E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB,dtype=int8_w8a8,per_channel_quant=True_down.json`

- 类型：json；行数：1
- 首行：`{"1": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 1, "num_warps": 4, "num_stages": 3}, "2": {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K`
- 符号：（无顶层 def/class/常量）

### `payload/opt/sglang_a100/apply_loopus_port.py`

- 类型：py；行数：126
- 首行：`"""Install the LoopUS recurrent-depth port into an installed sglang tree.`
- 符号：HERE, PORT_SRC, HOOK_MARK, HOOK_END, HOOK, SC_MARK, SC_ANCHOR, SC_ADD, patch_qwen4, patch_serving_chat, main

### `payload/opt/sglang_a100/autotune_moe_v10.py`

- 类型：py；行数：188
- 首行：`"""30-second live SM80 A100 Triton MoE Autotuner for M in {64..16384}.`
- 符号：_bootstrap_offline_sglang_exec, _FallbackTopKOut, _make_topk_output, _make_dispatch, CFG_DIR, DEV, CANDS_SMALL, CANDS_LARGE, BUCKETS

### `payload/opt/sglang_a100/bench_prefill_exact.py`

- 类型：py；行数：76
- 首行：`import json, sys, time, urllib.request, os, random, string`
- 符号：CACHE, post, tokenize, build_ids, run, main

### `payload/opt/sglang_a100/bench_v10_all.py`

- 类型：py；行数：306
- 首行：`"""Unified single-configuration V10 benchmark suite.`
- 符号：BASE, post, flush, get_server_info, _extract_ttft, gen_one, PowerMonitor, median_run, run_concurrent, make_ids, run_prefill, sample_power_and_mem, main

### `payload/opt/sglang_a100/bootstrap_from_data.sh`

- 类型：sh；行数：37
- 首行：`set -euo pipefail`
- 符号：SNAP

### `payload/opt/sglang_a100/build_fa2_split256.sh`

- 类型：sh；行数：55
- 首行：`set -euo pipefail`
- 符号：BUILD, MAX_JOBS

### `payload/opt/sglang_a100/diag_v10_ground_truth.py`

- 类型：py；行数：146
- 首行：`"""1-command read-only ground-truth diagnostic for running SGLang V10 Pod server.`
- 符号：BASE, find_sglang_pids, dump_proc_environ, find_latest_log, dump_log_truth, run_bs1_profile, main

### `payload/opt/sglang_a100/fast_fetch_model.py`

- 类型：py；行数：95
- 首行：`"""Fast parallel model downloader (6 streams, no artificial 80M throttle, periodic fadvise)."""`
- 符号：REPO, BASE, DST, MAN, WORKERS, CHUNK, drop_cache, fetch_one, main

### `payload/opt/sglang_a100/k2r_v10.sh`

- 类型：sh；行数：120
- 首行：`set -u`
- 符号：ALG, CTX, CGBS, EXTRA, LOG, SPEC, MRRARG, CGBSARG, FAIL

### `payload/opt/sglang_a100/model_files.json`

- 类型：json；行数：398
- 首行：`[`
- 符号：（无顶层 def/class/常量）

### `payload/opt/sglang_a100/multimodal_verify.py`

- 类型：py；行数：88
- 首行：`import base64, json, os, time, urllib.request`
- 符号：OUT, b64, chat

### `payload/opt/sglang_a100/patch_ring_v10.py`

- 类型：py；行数：242
- 首行：`"""Idempotent pending-ring capacity patch (SGLang #51009/#54413, V10).`
- 符号：ROOT, FILES, sub_once

### `payload/opt/sglang_a100/prepare_int8_model.py`

- 类型：py；行数：103
- 首行：`"""Virtual model dir for Avesed/Qwen4-35B-A3B-INT8-W8A8, loadable by SGLang 1.0.0.`
- 符号：link_dir, main

### `payload/opt/sglang_a100/prepare_loop_model.py`

- 类型：py；行数：78
- 首行：`"""Write an SGLang virtual model dir whose config declares the EXPANDED LoopUS stack.`
- 符号：main

### `payload/opt/sglang_a100/probe_fp4_kv_sm80.py`

- 类型：py；行数：159
- 首行：`"""Boot 0 probe for SM80 FP4 KV Cache route:`
- 符号：_decode_fp4_scale, _ref_extract_fp4_to_bf16, main

### `payload/opt/sglang_a100/probe_humming_sm80.py`

- 类型：py；行数：228
- 首行：`"""3-minute offline SM80 audit & PK benchmark for humming-kernels 0.1.18 + sgl_kernel 0.4.11.`
- 符号：_bootstrap_offline_sglang_exec, _FallbackTopKOut, _make_topk_output, _make_dispatch

### `payload/opt/sglang_a100/qwen4_sm80_ops_v10.cu`

- 类型：cu；行数：1759
- 首行：`DEV float warp_sum_float(float v) {`
- 符号：（无顶层 def/class/常量）

### `payload/opt/sglang_a100/run_quality_16.py`

- 类型：py；行数：256
- 首行：`import json, sys, urllib.request, urllib.error, re, subprocess, tempfile, os`
- 符号：OUT, TOOLS, MARKUP_SYS, post, get, chat, tc_name, tc_args, run, t_health, t_tool_weather_single, t_tool_weather_zh, t_tool_search, t_tool_calc, t_tool_multiturn, t_tool_no_call, _parse_markup_calls, _markup, t_markup_weather, t_markup_search, t_markup_calc, t_markup_zh, t_markup_parallel, t_code_binary_search, t_code_closure, t_math, t_identity

### `payload/opt/sglang_a100/run_quality_16_nothink.py`

- 类型：py；行数：257
- 首行：`import json, sys, urllib.request, urllib.error, re, subprocess, tempfile, os`
- 符号：OUT, TOOLS, MARKUP_SYS, post, get, chat, tc_name, tc_args, run, t_health, t_tool_weather_single, t_tool_weather_zh, t_tool_search, t_tool_calc, t_tool_multiturn, t_tool_no_call, _parse_markup_calls, _markup, t_markup_weather, t_markup_search, t_markup_calc, t_markup_zh, t_markup_parallel, t_code_binary_search, t_code_closure, t_math, t_identity

### `payload/opt/sglang_a100/serve_v10_fp8_baseline.sh`

- 类型：sh；行数：45
- 首行：`set -u`
- 符号：ALG, CTX, EXTRA

### `payload/opt/sglang_a100/serve_v10_peak_fp4.sh`

- 类型：sh；行数：55
- 首行：`set -u`
- 符号：CTX, MRR, MAXBS, MAMBA, CGBS, KV_DTYPE, ALG, CTX, EXTRA

### `payload/opt/sglang_a100/snapshot_to_data.sh`

- 类型：sh；行数：49
- 首行：`set -euo pipefail`
- 符号：SNAP

### `payload/opt/sglang_a100/start_a100_named_tunnel.sh`

- 类型：sh；行数：98
- 首行：`set -e`
- 符号：CF_TOKEN_FILE

### `payload/opt/sglang_a100/start_qapi.sh`

- 类型：sh；行数：33
- 首行：`set -u`
- 符号：（无顶层 def/class/常量）

### `payload/opt/sglang_a100/test_v10_kernels.py`

- 类型：py；行数：238
- 首行：`"""Offline self-verification suite for /opt/qwen4_sm80_ops_v10.so.`
- 符号：cos, check

### `payload/opt/sglang_a100/verify_mtp_equiv.py`

- 类型：py；行数：234
- 首行：`"""MTP-greedy vs No-MTP-greedy token equivalence gate (catches #51009/#54413 ring bugs).`
- 符号：BASE, post, flush_cache, get_server_info, build_prompts, _extract_output_ids, sample_one, compare_pair, _is_mtp_active, main

### `payload/opt/sglang_a100/verify_qapi_public.py`

- 类型：py；行数：112
- 首行：`"""End-to-end public QAPI gateway acceptance test (https://<GATEWAY_HOST>).`
- 符号：BASE, KEY, MIN_POOL, MODEL, get, chat, b64, main

### `payload/sp/flashinfer/data/include/flashinfer/sampling.cuh`

- 类型：cuh；行数：2517
- 首行：`struct MaxReduceOp {`
- 符号：（无顶层 def/class/常量）

### `payload/sp/sglang/kernels/ops/gemm/hc_mix.py`

- 类型：py；行数：548
- 首行：`"""Fused HC low-rank mix + combine_rmsnorm for SM80 A100 (V10 Ultimate).`
- 符号：_hc_max_rows, _grid_barrier, _hc_mix_persistent_kernel, _get_counters, _deterministic_inference, fused_hc_mix_supported, _hc_so_path, _hc_lib, _stream_of, _get_t2, _get_sa, _get_fp8_cached, _hc_smallm, fused_hc_mix_with_gate, fused_hc_combine_rmsnorm, fused_hc_combine_rmsnorm_from_sa, _hc_int8_lib, fused_hc_mix_int8, fused_hc_mix

### `payload/sp/sglang/srt/arg_groups/kv_cache_hook.py`

- 类型：py；行数：1106
- 首行：`"""Server-argument resolution for KV-cache dtype and pool compatibility."""`
- 符号：handle_nvfp4_prefill_kv_dequant_dtype, handle_mxfp8_kv_cache_compatibility, handle_platform_kv_cache_dtype_compatibility, handle_kv4_compatibility, handle_indexer_kv_cache_compatibility, handle_prefill_only_disable_kv_cache, handle_cache_compatibility, handle_unified_memory_pool, _validate_unified_memory_dcp, ASYMMETRIC_KV_BACKENDS, draft_rows_refusal, _validate_unified_sparse_attention, handle_page_major_kv_layout, validate_prefill_only_disable_kv_cache_args

### `payload/sp/sglang/srt/layers/attention/qsa/kernel.py`

- 类型：py；行数：532
- 首行：`"""CUDA kernels and tensor transforms for simple QSA."""`
- 符号：average_pool_qsa_keys, _qsa_canonical, _qsa_det_lib, _qsa_det_topk_cuda, _qsa_topk_torch_on, _qsa_topk_torch, qsa_fast_topk, torch_expand_qsa_block_indices, _expand_qsa_block_indices_kernel, triton_expand_qsa_block_indices, _gather_qsa_compressed_keys_kernel, gather_qsa_compressed_keys, expand_qsa_block_indices, qsa_sparse_attention, qsa_sparse_attention_reference

### `payload/sp/sglang/srt/layers/attention/qsa/qsa_indexer.py`

- 类型：py；行数：838
- 首行：`"""QSA indexer for Qwen4-Exp checkpoints."""`
- 符号：_qsa_prefill_row_chunk_size, QSAIndexer

### `payload/sp/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`

- 类型：py；行数：2505
- 首行：`"""Sparse-attention backend for Qwen4-Exp models with an indexer.`
- 符号：_v6_lib, _flatten_qsa_kv_cache, _npu_sparse_attention, _resolve_trtllm_sparse_decode, _resolve_flash_attn_varlen_func, _gather_cp_kv, QwenSparseAttnMetadata, QSAMTPSharedSparseIndices, QSAStepView, QSAPoolView, QwenSparseAttnBackend, QwenSparseMultiStepDraftBackend

### `payload/sp/sglang/srt/layers/hyperconnection.py`

- 类型：py；行数：694
- 首行：`import os`
- 符号：_qwen4_hc_combine_fast_enabled, _qwen4_hc_max_rows, _qwen4_hc_combine_norm_fuse_enabled, _qwen4_hc_gate_fuse_enabled, _qwen4_hc_combine, _hc_gate_stream, HyperConnectionConfig, GroupedGemmaRMSNorm, HyperConnectionBase, GatedResidual

### `payload/sp/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe_triton_config.py`

- 类型：py；行数：400
- 首行：`from __future__ import annotations`
- 符号：_get_cuda_shared_memory_per_block_optin, _use_low_smem_fp8_default, _is_det_inference, get_config_file_name, get_moe_configs, _moe_force_cfg, get_default_config, try_get_optimal_moe_config, get_config_dtype_str

### `payload/sp/sglang/srt/layers/quantization/w8a8_int8.py`

- 类型：py；行数：668
- 首行：`from __future__ import annotations`
- 符号：_qwen4_w4a8_helpers, W8A8Int8Config, W8A8Int8LinearMethod, W8A8Int8MoEMethod

### `payload/sp/sglang/srt/model_executor/model_runner.py`

- 类型：py；行数：2806
- 首行：`"""ModelRunner runs the forward passes of the models."""`
- 符号：SamplingPrewarmResult, _prefill_cuda_graph_allows_context_parallel, ModelRunnerOutput, resolve_draft_attention_backend, ModelRunner, _is_block_fp8, _gather_block_fp8_linear

### `payload/sp/sglang/srt/models/qwen4_fast_int8.py`

- 类型：py；行数：559
- 首行：`"""Qwen4 in-place INT8 quantization of the dense backbone + lm_head (GPU, zero disk I/O).`
- 符号：_lib, _lib5, _tier, _mm_weight_kn, patch_mm, _want, quantize_module_, _buffers, _lm_buffers, _fast_linear, _lm_head_f32, _mk_patch, patch_linears, patch_lm_head, quantize_hc_modules, _debug_dump_bf16, apply_all, _quantize_expert_3d_bf16_chunked, quantize_draft_moe_, _hook_mtp_cls, patch_mtp_class

### `payload/sp/sglang/srt/models/qwen4_humming_moe.py`

- 类型：py；行数：202
- 首行：`"""SM80 Humming 0.1.18 MoE adapter for Qwen4-A100 (V10 Ultimate).`
- 符号：humming_mode, humming_min_m, _probe_humming_apis, _try_native_sglang_humming, _try_direct_humming_layer, maybe_prepare_humming_layer, run_humming_moe

### `payload/sp/sglang/srt/models/qwen4_loopus_port.py`

- 类型：py；行数：711
- 首行：`"""LoopUS recurrent depth (K passes) for SGLang 1.0.0 Qwen4-Exp -- **virtual layers**.`
- 符号：ckpt_path, loop_k, _GroupedRMSNorm, _SelectiveGate, _shallow_module, _clone_layer, loop_geometry, _expand_layers, qsa_layer_ids, gdn_layer_count, Qwen4LoopUSRuntime, inspect_merge, _fix_fused_in_proj_cache, _graph_safe, _disable_moe_dual_stream, _widen, _install_forward, _find_inner_model, install, _patch_init, _patch_load_weights, install_loader_hook

### `payload/sp/sglang/srt/speculative/eagle_worker_v2.py`

- 类型：py；行数：2192
- 首行：`import contextlib`
- 符号：_select_spec_graph_runner_cls, _qsa_index_share_requested, EagleDraftWorker, EAGLEWorkerV2

### `payload/sp/torch/utils/cpp_extension.py`

- 类型：py；行数：3328
- 首行：`import copy`
- 符号：IS_WINDOWS, IS_MACOS, IS_LINUX, LIB_EXT, EXEC_EXT, CLIB_PREFIX, CLIB_EXT, SHARED_FLAG, TORCH_LIB_PATH, SUBPROCESS_DECODE_ARGS, MINIMUM_GCC_VERSION, MINIMUM_MSVC_VERSION, MINIMUM_CLANG_VERSION, _get_build_extension, __getattr__, _nt_quote_args, _find_cuda_home, _find_rocm_home, _find_sycl_home, _join_rocm_home, _join_sycl_home, _wrap_compiler, _windows_quote, _shell_join, ABI_INCOMPATIBILITY_WARNING, WRONG_COMPILER_WARNING, CUDA_MISMATCH_MESSAGE, CUDA_MISMATCH_WARN, CUDA_NOT_FOUND_MESSAGE, ROCM_HOME, HIP_HOME, IS_HIP_EXTENSION, ROCM_VERSION, CUDA_HOME, CUDNN_HOME, SYCL_HOME, WINDOWS_CUDA_HOME, BUILT_FROM_SOURCE_VERSION_PATTERN, COMMON_MSVC_FLAGS, MSVC_IGNORE_CUDAFE_WARNINGS

## 3. 阅读状态（诚实）

- 已读：`00_MISSION_BRIEF_V10.md`、`APPLY_V10.sh`、`FILES.tsv`、`MANIFEST.sha256`；`payload/opt/sglang_a100` 的脚本批次 1–3 读过一部分，但被上下文压缩打断，不能算全文。
- 未读：本索引中列出的全部源码文件、CUDA 文件、JSON 配置的逐行内容。本文件只做索引，不做“已读”声明。
