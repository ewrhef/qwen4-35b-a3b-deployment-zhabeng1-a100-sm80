# 接手补充文档（2026-10-30 19:00）

> 补充 `ALL_HISTORY_2026-10-30.md` 与 `FAILURES.md`，只写**还没被记录**的东西。
> 与前面文档冲突时，以本文件为准（更新）。

---

## 1. 最重要：主机派发墙（量化救不了 1000）

### 1.1 源码事实（已核实，路径在 pod `/opt/exllamav3-master/`）

```
gated_delta_net.py:1302   "the entire layer in one call, replayed through an internal CUDA graph
                            per (bsz, seqlen, ...)"                    ← GDN 层：整层一张图
mla_attn.py:1036          "Graph-captured C++ path for the whole decode block
                            (projections through o_proj as one replayed CUDA graph)"  ← 注意力整块一张图
block_sparse_mlp.py:74    "three-launch BC_GatedMLP graph"             ← MoE 三启动一张图
model.py:461              "for module in self.modules:"                ← 每 token 仍过 40 次 Python 循环
```

**结论：exllamav3 的 CUDA Graph 是「按层/按站点」抓的，不是「整步一张图」。**
每 token 固定发生 40 次 Python 层迭代 + 40 次图重放调用。

### 1.2 这意味着什么（关键推论）

```
单流 tok/s ≈ 1 / (主机每 token 派发时间 + GPU 每 token 计算时间)
GPU 侧：约 1.2-2 ms（带宽下限）
主机侧：40 层 × 每次迭代 Overhead，实测待测，估计 2-10 ms（4 核）

若主机 8 ms/前向：
  纯 AR 上限 ≈ 100-125 tok/s
  投机 A=4   ≈ 400-500 tok/s
  投机 A=8   ≈ 800-1000 tok/s
→ 单流 1000 需要「主机每前向 ≤1ms 且 A≥8」或「主机成本被批处理摊薄」
```

### 1.3 三个可 A/B 的开关（默认已开图）

```
EXL3_GRAPHS=0   关掉全部图捕获（退化为逐 kernel 发射）
EXL3_BC_GDN=0   只关 GDN 图路径
EXL3_BC_MLA=0   只关 MLA 图路径
```

### 1.4 量化完成后必须做的三项测量（15 分钟，决定生死）

```bash
# ① 单流：wall time/token 与 GPU 忙时间
#    生成 256 token，同时 nvidia-smi 每 100ms 采一次 util
#    判据：GPU util < 50% 且 wall >> GPU 时间 → 确认主机受限

# ② 对照：EXL3_GRAPHS=0 再跑一次，看图到底省了多少主机时间

# ③ 批处理：batch 1 / 8 / 16 下 per-seq 与聚合 tok/s
#    若 per-seq 基本不掉而聚合线性涨 → 主机成本被摊薄，聚合冲高可行
```

### 1.5 若确认主机受限，三条出路（按代价排序）

```
① 榨投机：MTP / hybrid_draft_tokens，把 A 拉到 6-10（同一引擎内唯一办法）
② 批处理：单流被锁死时，用并发把聚合吞吐做上去（但这不是"单流 1000"）
③ 换引擎：vLLM / SGLang 的 decode 是「整步一张图」，主机开销低一个量级；
   代价是要 AWQ/FP8/INT4 权重，需另一条量化路线（EXL3 权重它们读不了）
```

---

## 2. 兼容目录的两个坑（今天踩了两次，都导致量化启动失败）

```
坑 A：w45-body-src 必须有 model.safetensors.index.json
      否则前缀补丁（qwen4_exp.py）判定不了，报
      "Required tensor model.language_model.embed_tokens.weight not found"

坑 B：w45-body-src 必须包含全部 14 个分片软链
      mkcompat.py 跑得太早（当时只有 11 片）会漏掉 model-00012..14，
      报 "Required tensor model.layers.0.attn_hyper_connection.hc_norm.weight not found"
      —— 注意这个张量其实在 model-00011 里，说明缺片时的报错会误导人
```

**正确顺序**：权重全部 ALL_DONE → 再跑 `mkcompat.py` → 检查 `ls w45-body-src | grep -c safetensors` 必须 = 16（14 分片 + index + 其它）。

---

## 3. 容器里没有 rsync（备份必须用 cp）

```
$ which rsync → 不存在
备份循环正确写法：
  setsid nohup bash -c 'while true; do cp -au /opt/work_body/qtensors/. /data/work_backup/; sleep 300; done' &
```

`/data/work_backup` 目前有 **13 个模块（5.6GB）**，是容器回收后唯一的恢复资产。

---

## 4. 当前真实状态（2026-10-30 19:00）

```
通道       正常（ping 200）
量化       **job state 已失效，从头重跑**；qtensors 只有 2 个模块
           当前 convert PID 68767（etime 约 1 分钟），anon 5.8GB
备份       /data/work_backup 有 13 个模块（上一轮的成果，可用）
权重       /opt/models/w45-bf16 完整 14 片 85GB（sha256 逐片通过）
环境       torch 2.10.0+cu128 + exllamav3(EXL_OK) + 补丁三处生效
MTP        /opt/models/q36-mtp 两分片 + config 齐全；头产物未生成（被删）
服务脚本   /data/tools/serve_exl3.py（真批处理 + /stats）等已就位
```

### 为什么 job state 会失效

```
external kill（kill -9）发生在「保存检查点」附近时，job 状态文件被判无效，
下次启动打印 "Creating new job" 并从头开始。
今天已发生 3 次（我两次误杀 + 一次重启尝试），累计损失约 4 小时进度。
→ 铁律：量化一旦开跑，任何情况下不许 kill；要停就等它跑完或自然失败。
```

### 用备份恢复（如果容器回收或 job 又失效）

```bash
cp -a /data/work_backup/. /opt/work_body/qtensors/
ls /opt/work_body/qtensors | wc -l     # 应 ≥13
sync
setsid nohup /data/tools/run_guarded.sh 12582912 /data/logs/body9.log \
  /opt/venv-exl/bin/python /opt/exllamav3-master/convert.py \
  -i /opt/models/w45-body-src -o /opt/models/w45-exl3 -w /opt/work_body \
  -b 4.0 -hb 5 -cr 64 -cc 1024 -hreg 0.01 -cpi 45 >/dev/null 2>&1 &
# 启动后立刻看日志：出现 "Creating new job" = 又从零开始；出现 "Resuming" = 接上了
```

---

## 5. MTP 头：产物没了，命令在此

```bash
# 前置（/opt/models/q36-mtp 已有 2 分片 + index + config + preprocessor，共 5.7GB）
ls /opt/models/q36-mtp/
# model-00025-of-00026.safetensors  model-00026-of-00026.safetensors
# model.safetensors.index.json      config.json  preprocessor_config.json

# 转换（约 40 分钟，产出 427MB，峰值 anon 2.4GB）
mkdir -p /data/artifacts
/data/tools/run_guarded.sh 6291456 /data/logs/mtp_conv.log \
  /opt/venv-exl/bin/python /opt/exllamav3-master/util/convert_mtp.py \
  -m /opt/models/q36-mtp -mb 4 -o /data/artifacts/mtp.safetensors

# 使用：放进模型目录，起服务时加 -mtp
cp /data/artifacts/mtp.safetensors /opt/models/w45-exl3/
# serve_exl3.py 参数：-mtp -ndt 4（2/4/6 三档实测接受率）
```

**注意**：MTP 转换会与量化抢 GPU（实测把量化拖慢近 2 倍）。**必须等量化结束后再跑。**

---

## 6. 量化完成后的完整收尾序列（按顺序，别跳）

```bash
# 1) 判完成
ls /opt/models/w45-exl3/*.safetensors | wc -l      # ≥2

# 2) 模型目录准备：tokenizer 软链 + MTP 头 + ple 开关
bash /data/tools/prep_model.sh
/opt/venv-exl/bin/python /data/tools/enable_ple.py /opt/models/w45-exl3/config.json

# 3) PLE：两条路，任选
#    a) BF16（已验证可用）：rename_ple_bf16.py 生成 19.99GB 表
/opt/venv-exl/bin/python /data/tools/rename_ple_bf16.py
#    b) 更快的 trellis（5GB）：util/convert_ngram.py 反复 -r 续跑到 5GB，再 rename_ngram.py

# 4) 加载自检（30 秒出结论）
/opt/venv-exl/bin/python /data/tools/loadtest.py /opt/models/w45-exl3

# 5) 依赖
/opt/venv-exl/bin/pip install fastapi uvicorn transformers

# 6) 起服务（127.0.0.1:8100）
PORT=8100 /opt/venv-exl/bin/python /data/tools/serve_exl3.py \
  -m /opt/models/w45-exl3 -cs 32768 -cq 8 >> /data/logs/serve.log 2>&1 &

# 7) 冒烟 + 基准 + 接受率
curl -s localhost:8100/health
python3 /data/tools/bench.py http://127.0.0.1:8100
curl -s localhost:8100/stats
```

---

## 7. 未解决 / 需要后来者决策

```
1. 单流 1000 是否物理可行 —— 取决于第 1.4 节三项测量，尚未做（量化没完成）
2. 若主机受限确认，是否转 vLLM/SGLang（代价：要另一套量化权重）
3. PLE 用 BF16（19.99GB，磁盘流式）还是 trellis（5GB，进 page cache）——建议 trellis
4. /data 只有 30GB，最终模型（约 23GB）与 PLE（20GB）无法同时落盘，需选择
```

---

## 8. 一句话给接手的人

```
所有材料都在，缺的只有两样：跑完的量化产物、以及一次诚实的主机耗时测量。
不要相信任何"应该能到 1000"的说法，先测 wall vs GPU，再谈数字。
```
