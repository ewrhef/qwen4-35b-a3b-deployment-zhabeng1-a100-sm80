#!/usr/bin/env python3
"""Patch flash_api.cpp so a forward-only build has no unresolved splitkv/bwd symbols.
Split-KV is deliberately disabled (num_splits forced to 1); backward is stubbed.
This is a temporary correctness-first build for Boot 1; split-KV can be restored later
by compiling the flash_fwd_split_* sources.
"""
import shutil, sys
p = "/opt/build/flash_attn-2.8.3/csrc/flash_attn/flash_api.cpp"
s = open(p, "r", encoding="utf-8").read()
if "PATCHED_NOSPLIT_FWD" in s:
    print("ALREADY_PATCHED")
    sys.exit(0)
shutil.copy2(p, p + ".bak.nosplit")

start = s.index("void run_mha_fwd(")
end = s.index("// Find the number of splits", start)
new_fwd = '''// PATCHED_NOSPLIT_FWD: force the non-split forward kernel.
// The split-KV source files are intentionally omitted from this build.
void run_mha_fwd(Flash_fwd_params &params, cudaStream_t stream, bool force_split_kernel=false) {
    params.num_splits = 1;
    FP16_SWITCH(!params.is_bf16, [&] {
        HEADDIM_SWITCH(params.d, [&] {
            BOOL_SWITCH(params.is_causal, Is_causal, [&] {
                run_mha_fwd_<elem_type, kHeadDim, Is_causal>(params, stream);
            });
        });
    });
}

'''
s = s[:start] + new_fwd + s[end:]

start = s.index("void run_mha_bwd(")
end = s.index("std::vector<at::Tensor>\nmha_bwd", start)
new_bwd = '''// PATCHED_NO_BWD: inference-only build. Never call backward.
void run_mha_bwd(Flash_bwd_params &params, cudaStream_t stream) {
    TORCH_CHECK(false, "backward disabled in forward-only build");
}

'''
s = s[:start] + new_bwd + s[end:]
open(p, "w", encoding="utf-8").write(s)
print("PATCH_OK")
