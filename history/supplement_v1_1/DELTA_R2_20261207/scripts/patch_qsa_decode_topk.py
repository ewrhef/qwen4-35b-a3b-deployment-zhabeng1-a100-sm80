import shutil, io, sys, os

P = "/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/attention/qsa/qsa_indexer.py"
BAK = "/data/control/qsa_indexer.py.bak.detdecode"
if not os.path.exists(BAK):
    shutil.copy2(P, BAK)

src = open(P).read()
old = """        use_fast_topk = (
            not _is_npu
            and q.is_cuda
            and self.block_topk == 512
            and not is_batch_invariant_mode_enabled()
        )"""
new = """        import os as _os
        use_fast_topk = (
            not _is_npu
            and q.is_cuda
            and self.block_topk == 512
            and not is_batch_invariant_mode_enabled()
            and _os.environ.get("QSA_DECODE_TOPK_TORCH", "0") != "1"
        )"""
if new in src:
    print("already patched")
elif old not in src:
    print("PATTERN NOT FOUND"); sys.exit(1)
else:
    open(P, "w").write(src.replace(old, new, 1))
    print("patched ok")

# verify compile
import py_compile
py_compile.compile(P, doraise=True)
print("py_compile ok")
