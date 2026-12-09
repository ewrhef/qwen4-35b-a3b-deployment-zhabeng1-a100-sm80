#!/usr/bin/env python3
"""v1.2：PLE file 后端前置探测（只读）。打印 CUDA 属性 88/100、驱动版本、cgroup 内存、/opt 可用空间，写 /data/zb1/results/ITER_01/diag/ple_probe.json。"""
import ctypes, json, os, shutil
out = {}
try:
    c = ctypes.CDLL("libcuda.so.1"); c.cuInit(0); d = ctypes.c_int(); c.cuDeviceGet(ctypes.byref(d), 0)
    for a in (88, 100):
        v = ctypes.c_int(); r = c.cuDeviceGetAttribute(ctypes.byref(v), a, d); out[f"attr{a}"] = v.value if r == 0 else f"rc{r}"
except Exception as e:
    out["cuda_err"] = repr(e)
for k, p in (("driver", "/proc/driver/nvidia/version"), ("cgroup_mem_max", "/sys/fs/cgroup/memory.max")):
    try: out[k] = open(p).read().strip()[:200]
    except Exception as e: out[k] = repr(e)
out["opt_free_gib"] = round(shutil.disk_usage("/opt").free / 2**30, 1)
out["verdict_hint"] = "file backend allowed" if out.get("attr88") == 1 else "GPU cannot read pageable memory -> file backend will be refused (hardware/driver, not config)"
os.makedirs("/data/zb1/results/ITER_01/diag", exist_ok=True)
json.dump(out, open("/data/zb1/results/ITER_01/diag/ple_probe.json", "w"), indent=1)
print("[ple_probe]", json.dumps(out, ensure_ascii=False))
