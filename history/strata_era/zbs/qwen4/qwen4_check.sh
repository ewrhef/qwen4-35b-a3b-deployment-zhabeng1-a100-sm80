#!/bin/bash
# Qwen4 release detector - four independent signals.
# Prints "HIT ..." lines when released; "COMMUNITY ..." for quantized repos; "NO_HIT" otherwise.
# Works on both the control VM and the GPU pod (only needs curl + python3).
set -u
BASE="${QWEN4_BASELINE:-/data/qwen4/baseline.txt}"
HIT=0
say(){ printf '%s\n' "$*"; }

# 1) GitHub QwenLM org: a new Qwen4 repo is the most reliable release signal.
GH=$(timeout 15 curl -s -m 12 'https://api.github.com/orgs/QwenLM/repos?sort=updated&per_page=50' 2>/dev/null | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin)
    print(" ".join(r.get("name","") for r in d))
except Exception:
    pass' 2>/dev/null)
for n in $GH; do
  case "$n" in *[Qq]wen4*) say "HIT github QwenLM/$n"; HIT=1;; esac
done

# 1b) Direct repo probes: immune to the unauthenticated GitHub API rate limit.
for n in Qwen4 Qwen4-27B Qwen4-Max; do
  c=$(timeout 5 curl -s -o /dev/null -w '%{http_code}' -m 4 "https://github.com/QwenLM/$n" 2>/dev/null)
  [ "$c" = "200" ] && { say "HIT github_repo QwenLM/$n"; HIT=1; }
done
# 1c) Direct HF model probes, also rate-limit free.
for id in Qwen/Qwen4-27B Qwen/Qwen4-27B-FP8 Qwen/Qwen4; do
  c=$(timeout 5 curl -s -o /dev/null -w '%{http_code}' -m 4 "https://hf-mirror.com/api/models/$id" 2>/dev/null)
  [ "$c" = "200" ] && { say "HIT hf_model $id"; HIT=1; }
done

# 2) ModelScope candidate ids (official sync is fastest there).
for id in Qwen4-27B Qwen4-27B-FP8 Qwen4-27B-Instruct Qwen4-27B-AWQ Qwen4-27B-GPTQ-Int4 Qwen4-27B-GGUF Qwen4-35B-A3B Qwen4-Flash Qwen4-Flash-Next Qwen4-Max Qwen4-Plus Qwen4; do
  c=$(timeout 6 curl -s -o /dev/null -w '%{http_code}' -m 5 "https://modelscope.cn/api/v1/models/Qwen/$id" 2>/dev/null)
  [ "$c" = "200" ] && { say "HIT modelscope Qwen/$id"; HIT=1; }
done

# 3) hf-mirror author=Qwen latest list (catches any naming).
LATEST=$(timeout 12 curl -s -m 10 'https://hf-mirror.com/api/models?author=Qwen&sort=lastModified&direction=-1&limit=20' 2>/dev/null | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin)
    print("\n".join(m.get("id","") for m in d))
except Exception:
    pass' 2>/dev/null)
FIRST=$(printf '%s\n' "$LATEST" | grep -v '^$' | head -1)
PREV=$(head -1 "$BASE" 2>/dev/null || true)
if [ -n "$FIRST" ] && [ "$FIRST" != "$PREV" ]; then
  say "NEW hf latest: $FIRST (prev: ${PREV:-none})"
  mkdir -p "$(dirname "$BASE")" 2>/dev/null && printf '%s\n' "$FIRST" > "$BASE" 2>/dev/null
fi
if printf '%s\n' "$LATEST" | grep -qi 'qwen4'; then
  printf '%s\n' "$LATEST" | grep -i 'qwen4' | while read -r id; do say "HIT hf $id"; done
  HIT=1
fi

# 4) Community quantized Qwen4 repos (useful the moment NVIDIA A100-friendly INT8/W8A8 exists).
CS=$(timeout 15 curl -s -m 12 'https://hf-mirror.com/api/models?search=Qwen4-27B&limit=100&sort=lastModified&direction=-1' 2>/dev/null | python3 -c '
import json,sys,re
try:
    d=json.load(sys.stdin)
    for m in d:
        i=m.get("id","")
        if re.search(r"(?i)(awq|int8|w8a8|gptq|exl3|fp8|gguf|nvfp4|mlx)", i):
            print(i)
except Exception:
    pass' 2>/dev/null)
if [ -n "$CS" ]; then
  say "COMMUNITY $CS"
  # 占位仓只有 README 不算发布；查到 >=1GB 的 safetensors 才叫“社区真权重”
  n=0
  for repo in $CS; do
    n=$((n+1))
    [ "$n" -gt 6 ] && break
    cnt=$(timeout 10 curl -s -m 8 "https://hf-mirror.com/api/models/$repo/tree/main?recursive=true" 2>/dev/null | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin)
    print(sum(1 for f in d if f.get("type")=="file" and f.get("path","").endswith(".safetensors") and (f.get("size") or 0) > 1000000000))
except Exception:
    print(0)' 2>/dev/null)
    if [ "${cnt:-0}" -gt 0 ] 2>/dev/null; then
      say "HIT community_weights $repo safetensors_ge_1g=$cnt"
      HIT=1
      break
    fi
  done
fi

[ "$HIT" = "0" ] && say NO_HIT
exit 0