#!/usr/bin/env python3
"""V11 wrapper for kernel contract verification defaulting to /opt/qwen4_sm80_ops_v11.so."""
import os
import sys
from test_v10_kernels import main

if __name__ == "__main__":
    argv = list(sys.argv[1:])
    if not argv or argv[0].startswith("-"):
        so = "/opt/qwen4_sm80_ops_v11.so" if os.path.exists("/opt/qwen4_sm80_ops_v11.so") else "/opt/qwen4_sm80_ops_v10.so"
        argv = [so] + argv
    raise SystemExit(main(argv))
