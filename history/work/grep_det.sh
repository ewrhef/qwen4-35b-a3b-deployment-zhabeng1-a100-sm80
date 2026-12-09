set +e
SP=/opt/sglang-venv/lib/python3.11/site-packages/sglang
echo "=== batch_invariant defs ==="
grep -rn "def is_batch_invariant_mode_enabled\|batch_invariant" $SP/srt --include=*.py | head -20
echo "=== env vars named ==="
grep -rhoE "SGLANG_[A-Z0-9_]*(DETERMIN|INVARIAN|TOPK|DSA)[A-Z0-9_]*" $SP --include=*.py | sort -u | head -40
echo "=== server_args flags ==="
grep -n "deterministic\|batch-invariant\|dsa-topk-backend\|dsa_topk_backend\|topk-backend" $SP/srt/server_args.py | head -30
echo "=== fast_topk call sites ==="
grep -rn "fast_topk_v2\|fast_topk\b" $SP --include=*.py | head -20
echo "=== qwen4 model files ==="
ls $SP/srt/models/ | grep -i qwen4
echo "=== moe runner backends ==="
grep -n "class MoeRunnerBackend" -A 20 $SP/srt/layers/moe/utils.py | head -30
