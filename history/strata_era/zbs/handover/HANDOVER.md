# 接手文档（2026-10-29 05:50 定稿）

> 给下一个接手的人/模型：**先看这一份，再按需读其它文档。**
> 30 分钟内可恢复到"能干活"的状态。

---

## 一、当前真实状态（别假设，先验证）

```
机器    A100-SXM4-80GB，容器配额 16GiB 内存 / 4 核 CPU（cgroup memory.max=17179869184, cpu.max=400000/100000）
        注意：free/nproc 显示的是宿主机（1003GB/128核），与容器无关
磁盘    overlay 1.1TB 可用；/data JuiceFS 30GB（可写）
通道    命名隧道 https://<GATEWAY_HOST>  →  依赖容器内 cloudflared（当前大概率已断）
容器    最后一次已知事件：主体量化 OOM → 容器被回收 → /opt 可能已清空（需验证）
```

**接手第一件事**：验证 `/opt` 里还剩什么，不要相信任何"应该还在"。

```bash
ls /opt/models/ 2>/dev/null; du -sh /opt/models/* 2>/dev/null; ls -d /opt/venv-* 2>/dev/null; pgrep -af 'convert|x4|cloudflared' | head
```

---

## 二、如何恢复访问（最优先）

### 2.1 隧道 + 执行通道（两条独立进程）

**token（240 字符，务必分段写入，长串经过终端会被截断）**

```bash
printf %s 'eyJhIjoiOGM2Y2U3MDFjZTE4YzAwNTgxNGE5MDViZmM5NWM3MT' > /tmp/tok
printf %s 'giLCJ0IjoiMTkzMmVkOTgtMjZhMi00YzIwLWFjZTUtZmNhMjNl' >> /tmp/tok
printf %s 'ZWI5Y2IwIiwicyI6IjI2R2N3R2tEQkpFQ1B0MWdGakp2ZzAxdE' >> /tmp/tok
printf %s 'NpbVZMbS9DRnV5NFR6K3QrYmx5b1d1MGZCOHpkU09HVW04STI3' >> /tmp/tok
printf %s 'R0psNXJ1UjdXMmJvQnhCcFpxUGZVcDVRPT0ifQ==' >> /tmp/tok
wc -c /tmp/tok    # 必须是 240
```

**执行通道 x.py**（HTTP exec，端口 2222）：

```bash
setsid nohup bash -c 'while true; do python3 /opt/tools/x.py 5870ol >/dev/null 2>&1; sleep 2; done' </dev/null >/dev/null 2>&1 &
```

**cloudflared**：

```bash
setsid nohup bash -c 'while true; do /opt/tools/cloudflared tunnel --no-autoupdate run --token-file /tmp/tok >> /tmp/cf.log 2>&1; sleep 5; done' </dev/null >/dev/null 2>&1 &
```

验证：`curl -s https://<GATEWAY_HOST>/ping` → `{"ok":true}`
执行：`curl -s -X POST https://<GATEWAY_HOST>/x/5870ol --data-binary 'echo hi'`

### 2.2 DNS（国内网络，UDP 53 被封，必须 DoT 阿里）

```bash
# /home/<USER>/zbs/handover/kit/dotdns.py 就是现成实现（UDP/TCP 53 → <IP>:853, SNI dns.alidns.com）
printf 'nameserver 127.0.0.1\nnameserver <IP>\noptions timeout:2 attempts:2\n' > /etc/resolv.conf
```
验证：`getent ahostsv4 pypi.org`

### 2.3 执行通道服务端源码（x.py，866 字节）

```python
import http.server as h,subprocess as s,json
T='5870ol'
class H(h.BaseHTTPRequestHandler):
 def do_POST(self):
  if self.path!='/x/'+T: self.send_error(404); return
  try: d=self.rfile.read(int(self.headers.get('Content-Length') or 0))
  except Exception: d=b''
  try:
   r=s.run(['bash','-lc',d.decode('utf-8','ignore')],capture_output=True,text=True,timeout=3600)
   o=json.dumps({'rc':r.returncode,'out':r.stdout[-200000:]+r.stderr[-20000:]}).encode()
  except Exception as e: o=json.dumps({'rc':-1,'out':str(e)}).encode()
  self.send_response(200);self.send_header('Content-Length',str(len(o)));self.end_headers();self.wfile.write(o)
 def do_GET(self):
  self.send_response(200);self.send_header('Content-Length','11');self.end_headers();self.wfile.write(b'{"ok":true}')
 def log_message(self,*a):pass
h.ThreadingHTTPServer(('127.0.0.1',2222),H).serve_forever()
```
> **坑**：默认 `protocol_version` 是 HTTP/1.0，Cloudflare 对 POST 发 `Expect: 100-continue` 时可能 502；
> 若遇 502，在 class 里加一行 ` protocol_version="HTTP/1.1"`。

---

## 三、目标与路线（用户定的，不要擅自改）

### 3.1 主目标：Qwen4-27B 发布即部署（最高优先）

```
官方发布 → 4 小时内完成部署并投产
禁止自量化（社区会出 AWQ/INT8/GPTQ/EXL3）
BF16 禁止作为部署档位；INT8 是 A100 上最优档，但只等社区成品
```

**发布检测（四路交叉，脚本已写）**：`/home/<USER>/zbs/tools/qwen4_check.sh`
```
① GitHub api.github.com/orgs/QwenLM/repos?sort=updated   （新仓库出现=发布，与命名无关，最可靠）
② ModelScope 逐个候选 ID（Qwen4-27B / -Instruct / -FP8 / Qwen4-Flash / Qwen4-Max…，200=已上架）
③ hf-mirror author=Qwen 列表变化
④ 社区量化仓库（搜 Qwen4-27B + AWQ/INT8/GPTQ/EXL3/FP8/GGUF）
```
**只有真命中才唤醒**（`qwen4_watch.sh` 后台常驻，NO_HIT 静默）。

### 3.2 次目标：Whittle-45B（MoE，3B 激活）EXL3 实验

```
目的：验证单流能否冲 1000 tok/s（Dense 27B 物理上到不了，只有 MoE 可以）
状态：两次跑到 ~5GB 产物后 OOM 丢失；属于可选，不影响主目标
```

### 3.3 Qwen4-27B 已知信息（详细见 QWEN4.md）

```
· 上一代 Qwen3.8-27B：Dense 27B，64 层，hidden 5120，FFN 17408，48 GDN + 16 全注意力，
  原生 262144 上下文，原生视觉塔，有 MTP 头（FP8 仓库自带 mtp.safetensors）
· Qwen4-27B（推断）：同 hidden 5120，第 4 层换 QSA，四路 HyperConnection 残差 + Sigmoid 门控，有 MTP
· 历史实测（coder390 = Qwen3.8-27B 微调 + 作者 INT8 + NEXTN MTP）：
  单流 109.9 tok/s（MTP）/ 174 tok/s（DFlash 最优），TTFT 120-131ms，C20 聚合 366 tok/s，KV 池 753K
```

---

## 四、必须遵守的规则（全文在 RULES.md）

1. **资源只看 cgroup**：memory.max=16GiB、cpu.max=4 核；free/nproc 是宿主机
2. **三道防线先于重活**：通道看护 + 内存守卫（RSS>13GB 杀进程）+ 60 秒巡检
3. **内存大户绝不并行**：量化一次只跑一个（16GiB 容器，两个就 OOM）
4. **长任务巡检 ≤60 秒**，同时查通道/进程/产出；异常立刻报"故障"
5. **GitHub 资产走镜像**：`https://gh-proxy.com/<github url>`（实测 pod 上 21MB/s）
6. **优先预编译，不源码编译**：exllamav3 源码编译 70 分钟 vs 镜像下 wheel 1 分钟
7. **下载通道**：hf-mirror（pod 139MB/s）优先，ModelScope 兜底（官方同步但慢）
8. **禁止手打/手抄 base64**；载荷由工具生成并 md5 校验；优先 printf 明文
9. **杀进程按端口找 owner**，先杀看护循环再杀进程，杀完验证端口空闲
10. **称呼用户为"您"**；提问先回答再动手；不擅自降级

---

## 五、接手后 30 分钟的标准动作

```
T+0   ls /opt/models; ls -d /opt/venv-*; pgrep -af convert        ← 判断还剩什么
T+2   恢复通道（第二节）：写 token → 起 x.py → 起 cloudflared（都带 while true 循环）
T+5   装三层看护 + kill 测试：
        · kill cloudflared → 5 秒自动重连
        · kill x.py → 2 秒自动重启
        · 长任务外挂 RSS 守卫（>13GB 杀进程）
T+10  按状态二选一：
        A) 环境还在 → 继续 45B 量化（/opt/pipeline2.sh，注意先改 ngram 参数，见第六节）
        B) 环境没了 → 重下权重（dl_hfm.py，90GB@139MB/s≈11分钟）+ 装 wheel（gh-proxy）
T+20  起服务（/opt/serve_exl3.py 是写好的 OpenAI 兼容服务，需 fastapi+uvicorn）
T+30  实测并记录：单流/预填/并发/带宽 → 写进 OPS.md
```

---

## 六、已知坑（每条都踩过，别再踩）

| 坑 | 现象 | 正确做法 |
|---|---|---|
| 量化 chunk 不整除 | `size of tensor a (758750) must match b (781250)` | **真实行数 39,040,000**（不是 config 写的 39,062,500）→ 用 `--limit_rows 39040000 --chunk_rows 610000` |
| ngram 文件 key 前缀不符 | `--ngram_file does not contain model.layers.1.ple.ple_embedding...` | 把 `model.ngram_embedding` 改名为 `model.layers.1.ple.ple_embedding.ngram_embedding`（/opt/rename_ngram.py） |
| ROW_DIM 写死 160 | `expected 160-D embedding rows, got 256` | 补丁 **两处都要打**：site-packages 和 `/opt/exllamav3-master`（convert.py 从源码目录导入） |
| 张量前缀 | `model.language_model.embed_tokens` not found | 用兼容层 config（`Qwen4ExpForConditionalGeneration` + `text_config`）+ 前缀探测补丁 |
| token 长串被终端截断 | cloudflared 秒退、日志报 invalid token | 分段 printf 写 `/tmp/tok`，`wc -c` 必须 240，再用 `--token-file` |
| 多行粘贴被插乱码 | 命令里出现 `> ` | 一律单行或逐行粘 |
| wheel 文件名 | `Invalid wheel filename (wrong number of parts)` | 必须用完整 PEP 427 文件名 |
| 索引缺失 | 缺 config.json/index.json 时量化直接失败 | 本地从分片 header 重建 index（/opt/mkindex.py） |

---

## 七、文件清单

| 文件 | 作用 |
|---|---|
| `handover/HANDOVER.md` | **本文档，入口** |
| `handover/RULES.md` | 铁律（最高优先级，动手前必读） |
| `handover/OPS.md` | 权威运维文档（§60 重建手册、§62 环境、§63 事故） |
| `handover/QWEN4.md` | Qwen4 全量资料（架构/引擎/历史 27B 实测/部署预案） |
| `handover/QWEN4_SWITCH.md` | 切换清单 + 验收阈值 |
| `handover/POSTMORTEM.md` | 12 小时全量复盘（34 项错误） |
| `handover/BOOTSTRAP.md` | 新机器建通道（DoT/执行通道/cloudflared/看护） |
| `handover/kit/` | 27B 部署套件（10_install / 20_download / 30_prepare_model / 40_launch / 50_qapi / memcalc / dotdns / guardian） |
| `tools/qwen4_check.sh`、`tools/qwen4_watch.sh` | Qwen4 发布检测与静默唤醒 |
| pod 上 `/opt/`（若还在） | patch_rowdim.py、patch_prefix.py、mkindex.py、rename_ngram.py、pipeline2.sh、serve_exl3.py、dl_any.py、dl_hfm.py |

---

## 八、给接手的最后一句话

```
这台机器只有 16GiB 内存、4 核。
量化 35B 模型是贴着内存极限跑的，所以才需要"RSS>13GB 主动杀进程"的守卫。
所有失败都不是因为难，而是因为顺序错了：先跑重活、后装防线。
先把防线装好，再干活。
```
