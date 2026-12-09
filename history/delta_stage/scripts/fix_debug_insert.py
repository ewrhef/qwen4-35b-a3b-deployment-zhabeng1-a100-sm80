import py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py"
s=open(P).read()
BAD='''    if n:
        patch_linears()
        patch_lm_head()
    _debug_dump_bf16(model)
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        logger.info("[fast_int8] tier=%d quantized %d modules; free VRAM now %.2f GiB",
                    tier, n, free / 2**30)
    return n'''
GOOD='''    if n:
        patch_linears()
        patch_lm_head()
        gc.collect()
        torch.cuda.empty_cache()
        free, total = torch.cuda.mem_get_info()
        logger.info("[fast_int8] tier=%d quantized %d modules; free VRAM now %.2f GiB",
                    tier, n, free / 2**30)
    _debug_dump_bf16(model)
    return n'''
assert BAD in s, "pattern not found"
s=s.replace(BAD,GOOD,1)
open(P,"w").write(s)
py_compile.compile(P,doraise=True)
print("fixed")
