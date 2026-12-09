import shutil, os, py_compile
P="/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/models/qwen4_loopus_port.py"
BAK="/data/control/qwen4_loopus_port.py.bak.fastint8"
if not os.path.exists(BAK): shutil.copy(P,BAK)
s=open(P).read()
old="""        out = orig(self, weights)
        try:
            install(self)
        except Exception:
            logger.exception("[LoopUS] install failed")
            raise
        return out"""
assert old in s
new="""        out = orig(self, weights)
        try:
            install(self)
        except Exception:
            logger.exception("[LoopUS] install failed")
            raise
        try:
            from sglang.srt.models.qwen4_fast_int8 import apply_all, patch_mtp_class
            patch_mtp_class()
            apply_all(self)
        except Exception:
            logger.exception("[fast_int8] in-place quantization failed")
        return out"""
s=s.replace(old,new,1)
open(P,'w').write(s); py_compile.compile(P,doraise=True); print("port patched")
