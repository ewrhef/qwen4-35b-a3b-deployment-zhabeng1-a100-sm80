#!/bin/bash
# ZB1.2 取证脚本（只读：不停服务、不改任何文件、不打印密钥），约 3 分钟。
# 输出：/data/zb1/zb12_evidence.tar.gz 及 .sha256。驱动在跑也可以直接执行。
set -u
R=/data/zb1/results/ITER_01; L=/data/zb1/logs; O=/data/zb1/zb12_ev
P=/opt/sglang-venv/bin/python; SP=/opt/sglang-venv/lib/python3.11/site-packages
rm -rf $O; mkdir -p $O/runs

# ---- 0. 当前状态
{ date; echo "== driver"; cat /data/zb1/driver_step.txt 2>/dev/null; tail -60 /data/zb1/driver.log 2>/dev/null
  echo "== health"; curl -s -m5 -o /dev/null -w "health=%{http_code}\n" http://127.0.0.1:30000/health
  echo "== mem"; grep -E '^anon ' /sys/fs/cgroup/memory.stat; cat /sys/fs/cgroup/memory.events
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv
  echo "== disk"; df -h /opt /data
  echo "== 包版本"; head -3 /data/zb1/ITER_01/CHANGES_1_2.md 2>/dev/null || echo "v1.2 未换"; } > $O/00_status.txt 2>&1

# ---- 1. 全部结果（小文件）
cp $R/T*.json $O/ 2>/dev/null
for d in $R/runs/*/; do t=$(basename "$d"); mkdir -p $O/runs/$t
  for f in summary.json launch.json active.json bench.json kl_vs_ref.json selfcons.json eval.txt; do cp "$d/$f" $O/runs/$t/ 2>/dev/null; done; done
for x in patches_applied microbench profile diag qapi toolchain preflight snap final; do cp -r $R/$x $O/ 2>/dev/null; done

# ---- 2. 失败项报错原文（dp4a / hc2 / humming / plefile / w4a8 / tokfix）
for t in dp4a hc2 humming plefile w4a8 tokfix; do
  f=$L/sglang_$t.log; [ -f "$f" ] && grep -nE -B3 -A30 'Traceback|Error|FAIL|error:' "$f" | tail -250 > $O/err_$t.txt
done
ls -la $L > $O/logs_ls.txt 2>&1

# ---- 3. 真 FA2 构建日志（C++20 版）
find /data/zb1 /opt -maxdepth 4 \( -iname '*fa2*.log' -o -iname '*flash*build*.log' \) 2>/dev/null | while read f; do
  { echo "== $f"; grep -nE 'error|Error' "$f" | head -80; echo "-- tail"; tail -40 "$f"; } >> $O/fa2_build_err.txt; done
$P -c "import flash_attn,sys;print('flash_attn',flash_attn.__version__,flash_attn.__file__)" > $O/fa2_installed.txt 2>&1

# ---- 4. PLE：GPU 能否读 pageable 内存（属性 88=1 才行）
$P - > $O/ple_attr.txt 2>&1 <<'EOF'
import ctypes; c=ctypes.CDLL('libcuda.so.1'); c.cuInit(0); d=ctypes.c_int(); c.cuDeviceGet(ctypes.byref(d),0)
for a in (88,100):
    v=ctypes.c_int(); r=c.cuDeviceGetAttribute(ctypes.byref(v),a,d); print('attr',a,'rc',r,'val',v.value)
EOF
{ cat /proc/driver/nvidia/version; nvidia-smi -q | grep -iE 'Driver Version|Addressing Mode'; } >> $O/ple_attr.txt 2>&1

# ---- 5. 草稿 MoE 配置（bf16 E=256,N=512 是否缺）与 tokenizer 文件
ls $SP/sglang/srt/layers/moe/moe_runner/triton_utils/configs/triton_3_8_0/ 2>/dev/null | grep 'E=256' > $O/moe_cfg_ls.txt
grep -hoE "Config file not found at [^,]*" $L/*.log 2>/dev/null | sort | uniq -c > $O/moe_cfg_missing.txt
ls -la /opt/models/qwen4-int8-loop2/ | grep -iE 'token|vocab|merges|chat_template' > $O/tokenizer_files.txt 2>&1

# ---- 6. 引擎支持哪些 parser
f=$(grep -rl "class ReasoningParser" $SP/sglang 2>/dev/null | head -1); echo "$f" > $O/parsers.txt
[ -n "$f" ] && grep -oE '"[a-z0-9_\-]+"\s*:' "$f" | sort -u >> $O/parsers.txt
f=$(grep -rl "class FunctionCallParser" $SP/sglang 2>/dev/null | head -1); [ -n "$f" ] && { echo "== tool $f"; grep -oE '"[a-z0-9_\-]+"\s*:' "$f" | sort -u; } >> $O/parsers.txt

# ---- 7. radix：生产请求的 cached-token 命中情况（最近 300 条 prefill 行）
LAST=$(ls -t $L/sglang_*.log 2>/dev/null | head -1)
[ -n "$LAST" ] && { echo "== $LAST"; grep -E "Prefill batch" "$LAST" | tail -300; } > $O/radix_prefill_lines.txt
ps -o pid=,args= -C qapi_zh 2>/dev/null | sed -E 's/(-api-key[ =])[^ ]+/\1<REDACTED>/g; s/(key|token|secret)=[^ ]+/\1=<REDACTED>/gI' > $O/qapi_args.txt

# ---- 8. 出网能力（决定 Strata loop adapter、草稿训练框架、图片 URL 能不能在 Pod 上拿到）
for u in https://hf-mirror.com https://huggingface.co https://www.modelscope.cn https://pypi.org/simple/ https://mirrors.aliyun.com/pypi/simple/ https://github.com https://golang.google.cn https://www.baidu.com/img/flexible/logo/pc/result.png; do
  echo "$u $(curl -s -m8 -o /dev/null -w '%{http_code} %{time_total}s' $u)"; done > $O/net.txt 2>&1
$P -m pip index versions specforge >> $O/net.txt 2>&1 | head -3

# ---- 9. Strata 相关文件 Pod 上还在不在（loop 金标准对照要用）
{ ls -d /opt/strata* /opt/*strata* 2>/dev/null; find /opt /data -maxdepth 4 \( -iname '*Loop.safetensors' -o -iname '*.gguf' \) 2>/dev/null | head -20; } > $O/strata_files.txt

# ---- 10. 密钥自检，命中的文件直接删掉
grep -rlE 'sk-[A-Za-z0-9_\-]{16,}|BEGIN [A-Z ]*PRIVATE KEY|eyJ[A-Za-z0-9_\-]{40,}|gh[pousr]_[A-Za-z0-9]{30,}' $O 2>/dev/null | while read f; do echo "removed $f" >> $O/_redacted.txt; rm -f "$f"; done

tar czf /data/zb1/zb12_evidence.tar.gz -C /data/zb1 zb12_ev && sha256sum /data/zb1/zb12_evidence.tar.gz | tee /data/zb1/zb12_evidence.tar.gz.sha256
ls -lh /data/zb1/zb12_evidence.tar.gz
