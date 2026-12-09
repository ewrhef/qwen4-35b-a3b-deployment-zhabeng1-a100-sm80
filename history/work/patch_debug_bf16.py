import py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_fast_int8.py"
s=open(P).read()
if "QWEN4_FAST_INT8_DEBUG" in s:
    print("already"); raise SystemExit
ANCHOR='''def apply_all(model, allow_lm_head=True):'''
NEW='''def _debug_dump_bf16(model):
    import os as _os
    if _os.environ.get("QWEN4_FAST_INT8_DEBUG", "0") != "1":
        return
    tot = 0.0
    for n, m in model.named_modules():
        w = getattr(m, "weight", None)
        if w is None or not hasattr(w, "dim") or w.dim() != 2:
            continue
        if str(w.dtype) != "torch.bfloat16":
            continue
        mb = w.numel() * 2 / (1024 * 1024)
        if mb < 1.0:
            continue
        tot += mb
        logger.info("[bf16-scan] %-70s %8.2f MB  shape=%s", n, mb, tuple(w.shape))
    logger.info("[bf16-scan] TOTAL bf16 2D weights >=1MB: %.2f MB", tot)


def apply_all(model, allow_lm_head=True):'''
assert ANCHOR in s
s = s.replace(ANCHOR, NEW, 1)
# call at end of apply_all: find the return True in apply_all
OLD2 = '''    patch_lm_head()
'''
if OLD2 in s:
    s = s.replace(OLD2, OLD2 + '''    _debug_dump_bf16(model)
''', 1)
open(P,"w").write(s)
py_compile.compile(P,doraise=True)
print("debug hook installed")
