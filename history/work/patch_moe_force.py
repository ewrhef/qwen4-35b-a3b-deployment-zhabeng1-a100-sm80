#!/usr/bin/env python3
"""Patch SGLang fused_moe_triton_config.py so /tmp/moe_force.json overrides the
per-shape MoE kernel config at runtime (no restart needed per candidate)."""
import sys

P = ("/opt/sglang-venv/lib/python3.11/site-packages/sglang/srt/layers/moe/"
     "moe_runner/triton_utils/fused_moe_triton_config.py")

HELPER = '''
_MOE_FORCE_CACHE = None


def _moe_force_cfg():
    """Runtime override: if /tmp/moe_force.json exists, use it as the MoE cfg."""
    global _MOE_FORCE_CACHE
    try:
        fp = "/tmp/moe_force.json"
        if not os.path.exists(fp):
            return None
        st = os.stat(fp).st_mtime_ns
        if _MOE_FORCE_CACHE is not None and _MOE_FORCE_CACHE[0] == st:
            return _MOE_FORCE_CACHE[1]
        cfg = json.load(open(fp))
        _MOE_FORCE_CACHE = (st, cfg)
        print("[MOE-FORCE] cfg=%s" % (cfg,), flush=True)
        return cfg
    except Exception:
        return None

'''


def main():
    s = open(P).read()
    if "_moe_force_cfg" in s:
        print("already patched")
        return
    s = s.replace("def get_default_config(", HELPER + "\ndef get_default_config(", 1)
    old = ('    if get_exec().deterministic.enable_deterministic_inference:\n'
           '        config = {\n'
           '            "BLOCK_SIZE_M": 64,')
    new = ('    _f = _moe_force_cfg()\n'
           '    if _f is not None:\n'
           '        return _f\n' + old)
    if old not in s:
        print("FAIL: anchor not found")
        sys.exit(1)
    s = s.replace(old, new, 1)
    open(P, "w").write(s)
    print("PATCHED")


main()
