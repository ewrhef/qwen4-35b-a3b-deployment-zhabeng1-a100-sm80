#!/bin/bash
# Qwen4 发布检测：四路交叉。命中即打印 HIT 行；无命中打印 NO_HIT
BASE=/home/<USER>/zbs/tools/qwen4_baseline.txt
HIT=0
say(){ echo "$1"; }
# 1) GitHub QwenLM 组织：出现 Qwen4 仓库
GH=$(timeout 20 curl -s -m 15 "https://api.github.com/orgs/QwenLM/repos?sort=updated&per_page=30" 2>/dev/null | \
     python3 -c "import json,sys
try:
 d=json.load(sys.stdin); print(' '.join(r['name'] for r in d))
except Exception: print('')" )
for n in $GH; do case "$n" in Qwen4*|*qwen4*) say "HIT github QwenLM/$n"; HIT=1;; esac; done
# 2) ModelScope 候选 ID
for id in Qwen4-27B Qwen4-27B-Instruct Qwen4-27B-FP8 Qwen4-27B-BF16 Qwen4-27B-AWQ Qwen4-Flash Qwen4-Flash-Next Qwen4-Max Qwen4-Plus Qwen4; do
  C=$(timeout 10 curl -s -o /dev/null -w "%{http_code}" -m 8 "https://modelscope.cn/api/v1/models/Qwen/$id" 2>/dev/null)
  [ "$C" = "200" ] && { say "HIT modelscope Qwen/$id"; HIT=1; }
done
# 3) hf-mirror 官方作者最新模型（与基线比较）
LATEST=$(timeout 15 curl -s -m 12 "https://hf-mirror.com/api/models?author=Qwen&sort=lastModified&direction=-1&limit=5" 2>/dev/null | \
     python3 -c "import json,sys
try:
 d=json.load(sys.stdin); print(d[0]['id'])
except Exception: print('')" )
PREV=$(cat "$BASE" 2>/dev/null | head -1)
[ -n "$LATEST" ] && [ "$LATEST" != "$PREV" ] && { say "NEW hf latest: $LATEST (prev: ${PREV:-none})"; echo "$LATEST" > "$BASE"; }
case "$LATEST" in *Qwen4*|*qwen4*) say "HIT hf $LATEST"; HIT=1;; esac
# 4) 社区量化（hf-mirror 搜索）
CS=$(timeout 20 curl -s -m 15 "https://hf-mirror.com/api/models?search=Qwen4-27B&limit=20" 2>/dev/null | \
     python3 -c "import json,sys
try:
 d=json.load(sys.stdin)
 print(' '.join(m['id'] for m in d if any(k in m['id'].lower() for k in ('awq','int8','gptq','exl3','fp8','gguf','nvfp4'))))
except Exception: print('')" )
[ -n "$CS" ] && { say "COMMUNITY $CS"; }
[ "$HIT" = "0" ] && say "NO_HIT"
exit 0
