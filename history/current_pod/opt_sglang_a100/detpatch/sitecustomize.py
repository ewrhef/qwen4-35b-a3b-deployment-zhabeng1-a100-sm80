import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
try:
    import torch
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("[SITE] deterministic algorithms ON (warn_only)", flush=True)
except Exception as e:
    print("[SITE] failed:", e, flush=True)
