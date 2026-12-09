#!/usr/bin/env python3
"""编译 zb1_ops（nvcc -O3 sm_80）→ /data/zb1/ext/zb1_ops.so。源码 sha 未变则跳过。需先 source /data/zb1/toolchain.env。"""
import glob, hashlib, os, shutil, sys
from torch.utils.cpp_extension import load
here = os.path.dirname(os.path.abspath(__file__))
src = [os.path.join(here, "zb1_ops.cpp"), os.path.join(here, "zb1_ops.cu")]
h = hashlib.sha256(b"".join(open(s, "rb").read() for s in src)).hexdigest()[:16]
out = "/data/zb1/ext/zb1_ops.so"; stamp = out + ".src_sha"
os.makedirs("/data/zb1/ext/build", exist_ok=True)
if os.path.exists(out) and os.path.exists(stamp) and open(stamp).read().strip() == h and "--force" not in sys.argv:
    print("ZB1_EXT_UP_TO_DATE", out, h); sys.exit(0)
os.environ.setdefault("MAX_JOBS", "2")
os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"
load(name="zb1_ops", sources=src, build_directory="/data/zb1/ext/build", is_python_module=False, verbose=True,
     extra_cflags=["-O3"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_80,code=sm_80", "-lineinfo", "--ptxas-options=-v"])
so = glob.glob("/data/zb1/ext/build/zb1_ops*.so")
assert so, "no .so produced"
shutil.copy(so[0], out); open(stamp, "w").write(h)
print("ZB1_EXT_BUILT", out, h)
