#!/bin/bash
# verify_slo.sh — 不变量 + 性能门槛校验（不是快照，是断言）
#
# 两类断言：
#   A. 不变量：从模型文件 / 物理约束推导，与当前状态无关
#   B. 性能门槛：固定基准实测，低于阈值立即失败（能抓到"配置被静默改坏"）
#
# 用法: bash /data/scripts/verify_slo.sh
PASS=0; FAIL=0
ok()   { printf "  ✅ %-42s %s\n" "$1" "$2"; PASS=$((PASS+1)); }
bad()  { printf "  ❌ %-42s %s\n" "$1" "$2"; FAIL=$((FAIL+1)); }
chk()  { if eval "$2" >/dev/null 2>&1; then ok "$1" "$3"; else bad "$1" "$3"; fi; }

echo "===== A. 不变量 ====="

# A1: 草稿训练值（config）必须等于启动参数（模型是真相）
DC=$(python3 -c "import json;print(json.load(open('/opt/models/coder390/dflash2/DFlash2-BF16/config.json'))['dflash_config']['block_size'])" 2>/dev/null)
AB=$(grep -oE '\-\-speculative-dflash-block-size [0-9]+' /data/scripts/supervise.sh | awk '{print $2}')
AD=$(grep -oE '\-\-speculative-num-draft-tokens [0-9]+' /data/scripts/supervise.sh | awk '{print $2}')
chk "A1 草稿训练 block == 启动 block" "[ '$DC' = '$AB' ]" "config=$DC args=$AB"

# A2: 实跑日志里的 block 也必须等于（防止参数没生效）
LB=$(grep -a 'DFLASH draft runner' /data/logs/sglang.log | tail -1 | grep -oE 'block_size=[0-9]+' | cut -d= -f2)
chk "A2 运行时 block == 训练 block" "[ '$LB' = '$DC' ]" "log=$LB config=$DC"

# A3: 草稿 token 数不得超过 block
chk "A3 draft_tokens <= block" "[ '$AD' -le '$AB' ]" "n=$AD block=$AB"

# A4: 上下文必须装得下（池 >= 声明上下文）
POOL=$(curl -s -m 5 http://127.0.0.1:18080/status | grep -oE '"pool_tokens":[0-9]+' | cut -d: -f2)
CTX=$(grep -oE '\-\-context-length [0-9]+' /data/scripts/supervise.sh | awk '{print $2}')
chk "A4 KV 池 >= 声明上下文" "[ ${POOL:-0} -ge ${CTX:-1} ]" "pool=$POOL ctx=$CTX"

# A5: mamba 槽位 >= 5 × 并发（每个请求占 5 个）
MS=$(grep -oE '\-\-max-mamba-cache-size [0-9]+' /data/scripts/supervise.sh | awk '{print $2}')
MR=$(grep -oE '\-\-max-running-requests [0-9]+' /data/scripts/supervise.sh | awk '{print $2}')
chk "A5 mamba 槽 >= 5 × 并发" "[ ${MS:-0} -ge $(( ${MR:-0} * 5 )) ]" "slots=$MS req=$MR 需要$(( ${MR:-0} * 5 ))"

# A6: 量化方式必须与模型 config 一致
QM=$(python3 -c "
import json;c=json.load(open('/opt/models/coder390/INT8/W8A8-512k/config.json'))
t=c.get('text_config',c);print((c.get('quantization_config') or t.get('quantization_config') or {}).get('quant_method',''))" 2>/dev/null)
chk "A6 量化方式与模型一致" "grep -q 'w8a8_int8' /data/scripts/supervise.sh && echo '$QM' | grep -q compressed" "model=$QM args=w8a8_int8"

# A7: 多模态必须开启（用户要求）
chk "A7 多模态开启" "grep -q '\-\-enable-multimodal' /data/scripts/supervise.sh" "enable-multimodal"

# A8: 隧道必须 4+4
Q=$(grep -c 'Registered tunnel connection' /data/logs/cf_quic.log 2>/dev/null || echo 0)
H=$(grep -c 'Registered tunnel connection' /data/logs/cf_h2.log 2>/dev/null || echo 0)
chk "A8 QUIC 4 条"  "[ $Q -eq 4 ]" "quic=$Q"
chk "A9 HTTP2 4 条" "[ $H -eq 4 ]" "http2=$H"

# A10: 入口进程齐全
chk "A10 guardian 在跑" "pgrep -f '[g]uardian.sh'" ""
chk "A11 nxec 通道在听"  "ss -lnt 2>/dev/null | grep -q ':2222 '" ""
chk "A12 引擎在跑"      "pgrep -f '[s]glang.launch_server'" ""

echo
echo "===== B. 性能门槛（固定基准，低于阈值即失败） ====="
read -r CODE SHORT LONG COPY <<< "$(python3 - <<'PY'
import json,time,urllib.request,statistics
B='http://127.0.0.1:18080'
def gen(mt,p):
    b=json.dumps({'model':'skystar-67-helium','messages':[{'role':'user','content':p}],'max_tokens':mt,'chat_template_kwargs':{'enable_thinking':False}}).encode()
    r=urllib.request.Request(B+'/v1/chat/completions',data=b,headers={'Content-Type':'application/json'})
    t0=time.time(); d=json.load(urllib.request.urlopen(r,timeout=400)); dt=time.time()-t0
    return d['usage']['completion_tokens'], dt
gen(50,'热身')
code=['写一个 Python 快速排序实现，带注释','写一个带重试的 HTTP 客户端类','实现 LRU 缓存','写一个 CSV 解析函数','实现二叉树的层序遍历']
c=statistics.median([gen(400,p)[0]/gen(400,p)[1] for p in code])
s=statistics.median([gen(128,p)[0]/gen(128,p)[1] for p in ['用一句话解释光速。','写个快排。','解释三次握手。']])
l=gen(800,'写800字技术说明')[0]/gen(800,'写800字技术说明')[1]
code2='def f(x):\n    return x * 2 + 1\n\n\n'
cp=('文件内容如下：\n\n'+code2*400+'\n把 f 改成 x*3+1，然后原样输出整个文件（800 行都要）。')
gen(30,cp); k=gen(1200,cp)[0]/gen(1200,cp)[1]
print('%.1f %.1f %.1f %.1f'%(c,s,l,k))
PY
)"
# 阈值按已验证的最优值下浮 15%（防止静默退化，同时容忍机器波动）
chk "B1 代码生成 >= 148" "[ $(echo "$CODE >= 148" | bc 2>/dev/null || echo 0) -eq 1 ]" "实测 $CODE"
chk "B2 短问答   >= 90"  "[ $(echo "$SHORT >= 90" | bc 2>/dev/null || echo 0) -eq 1 ]" "实测 $SHORT"
chk "B3 长文     >= 48"  "[ $(echo "$LONG >= 48" | bc 2>/dev/null || echo 0) -eq 1 ]" "实测 $LONG"
chk "B4 复制型   >= 214" "[ $(echo "$COPY >= 214" | bc 2>/dev/null || echo 0) -eq 1 ]" "实测 $COPY"

echo "===== 通过 $PASS / 失败 $FAIL ====="
exit $([ $FAIL -eq 0 ] && echo 0 || echo 1)
