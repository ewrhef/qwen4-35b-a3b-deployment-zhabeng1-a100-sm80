# Qwen4 到手后的切换清单

## 0. 先确认这五件事（决定能不能照搬）
| 项 | 为什么要问 |
|---|---|
| **总参数 / 激活参数** | 决定显存与量化档位；MoE 会大幅改变吞吐特征 |
| **原生上下文** | 我们要求 512K 可用；不够就得靠 YaRN（记得同时改 YaRN factor 与 `context-length`） |
| **架构** | 有没有 linear-attention/GDN？有才需要 mamba slots；纯 attention 则不需要 |
| **chat template 的推理档位** | 是否只接受低档位（我们踩过 `max/high → 400` 的坑） |
| **是否配套草稿模型** | 没有 draft 就没有投机解码，decode 会退到 ~50 tok/s |

## 1. 装环境（套件已封装）
```bash
bash /root/kit/10_install.sh          # SGLang 0.5.22 + torch + CUDA13 补丁
bash /root/kit/20_download.sh         # 改 deploy.env 里的模型仓库名
python3 /root/kit/30_prepare_model.py # 生成各量化档位 + 512K 目录 + identity 模板
bash /root/kit/40_launch.sh
bash /root/kit/50_qapi.sh
```
`deploy.env` 里需要改的：`MODEL_REPO` / `SANITIZED_NAME` / `NATIVE_CTX` / `TARGET_CTX` / `DRAFT_*`。

## 2. 量化档位怎么选（用 `memcalc.py` 先算）
```
python3 kit/memcalc.py --params <B> --layers <L> --kv-heads <H> --head-dim <D> --ctx 524288
```

**铁律：A100 上一律 INT8（W8A8），禁止用 BF16 部署。**

决策顺序：
1. **默认且唯一首选：W8A8 INT8**（A100 的 INT8 张量核吞吐是 BF16 的 2×，权重 28GB，
   KV 池比 BF16 大一倍，实测最优）
2. 显存不够再考虑 W4A16 / EXL3 4bpw（省显存，但 A100 无原生 INT4 核，解码要反量化）
3. ~~BF16~~ **禁止作为部署档位**：55GB 权重把 KV 池榨干、吞吐只有 INT8 一半，
   只允许出现在"精度对照实验"里，且必须您明确批准

> 历史教训：早期套件里写了"BF16 放得下就直接 BF16"，那是错的——
> 在 A100 上 BF16 不但更慢（无 FP8 核、BF16 张量核只有 INT8 一半），
> 还会让 KV 池从 753K 掉到 200K 级别。已改。

## 3. 验收（必须与 `BASELINE.md` 对比，退化就回滚）
```bash
python3 bench2.py --tokens 20000 --max-tokens 128 --conc 1 --rounds 2 --label qwen4_c1
python3 bench2.py --tokens 2000  --max-tokens 128 --conc 16 --label qwen4_c16
python3 bench2.py --tokens 30000 --max-tokens 128 --conc 1 --rounds 2 --label qwen4_30k
python3 eval_set.py http://127.0.0.1:8000 qwen4_think_on     # THINK=0 再跑一次
python3 compat_matrix.py http://127.0.0.1:18080
```
判据：
| 指标 | 不低于 |
|---|---|
| C1 decode @20K | 130 tok/s（有 draft 时）/ 50（无 draft） |
| 30K 冷首字 | 6 s |
| 30K 热首字 | 0.5 s |
| C16 总吞吐 | 210 tok/s |
| 代码题 | 8/8（思考关）/ 7/8（思考开） |
| 推理题 | 3/3（思考开） |
| 兼容性矩阵 | 15/15 |

## 4. qapi 侧不用改的部分
中文错误层、effort 归一化（含 off/none）、等待提示（品牌行 + 双换行）、
yulin 优先级倾斜、端点白名单、日志轮转、SSE 保活（真实空 chunk）、
超长 prompt 前置 400 —— 全部与模型无关，直接复用 `kit/qapi_zh.linux-amd64`。

## 5. 需要重新生成的东西
| 文件 | 生成方式 |
|---|---|
| `identity/chat_template.jinja` | `30_prepare_model.py` 会按新模板注入品牌行（4 处 system header） |
| DFlash2 草稿 | 仅当新模型需要独立草稿时；旧的 27B 草稿不可复用 |
| `W8A8_SHA256SUMS` | `30_prepare_model.py` 生成 |

## 6. 已知的坑（新模型同样适用）
- DFLASH：`--speculative-num-draft-tokens` 必须等于 `--speculative-dflash-block-size`，否则启动即 ValueError
- `chunked-prefill-size` 超过 8192 容易 OOM（attention L²）
- 超池 prompt 会把调度器卡死 → qapi 的 `-pool-guard` 必须先顶上
- 客户端断开不会自动中止上游（SGLang 0.5.22 已知问题 #45842）→ PID 里僵尸生成要盯
- cloudflared 在无 IPv6 的 Pod 上必须 `--edge-ip-version 4`，否则连接器起不来

## 新机部署必踩的 5 个坑（2026-10-24 实测，已在 kit 里修好）

| # | 症状 | 根因 | 修法 |
|---|---|---|---|
| 1 | `curl` 报 Could not resolve / 时通时断 | Pod 内 **UDP 53 到公网 DNS 全被封**，只有集群 DNS（也不稳） | 装 `dotdns.py`：本地 127.0.0.1:53 → `<IP>:853`（DoT，实测通），resolv.conf 指向本地 |
| 2 | 6.3MB 二进制传过去只剩 3.9/5.2MB | WebSocket 桥接大文件丢帧 | 别传二进制：装 Go（aliyun 镜像）在机上编译 |
| 3 | flashinfer JIT 报 `ninja: not found` | ninja 在 venv 里，PATH 没有 | 启动脚本 PATH 前置 `/opt/venv-sglang/bin` |
| 4 | `30_prepare_model.py` 报 SyntaxError | 脚本直接 `exec()` bash 格式的 deploy.env | 已改为逐行解析 + 去行尾注释 |
| 5 | 隧道连接器起不来 / precheck hard_fail | **TCP 7844 被封**（QUIC 的 UDP 7844 通） | `--protocol quic`；SSH 的 quick tunnel 也用它 |

## Qwen4 到手后的执行顺序（约 40 分钟）

```bash
# 1. DNS（先做，否则后面全卡）
python3 /root/dotdns.py &   # 或从 kit 拷
printf "nameserver 127.0.0.1\nnameserver <IP>\noptions timeout:2 attempts:2 ndots:5\n" > /etc/resolv.conf

# 2. 改 deploy.env（仓库名 / 上下文 / 档位）
vi /root/kit/deploy.env

# 3. 一键装 + 下 + 准备 + 起
bash /root/kit/10_install.sh
bash /root/kit/20_download.sh
/opt/venv-sglang/bin/python /root/kit/30_prepare_model.py
bash /root/kit/40_launch.sh
bash /root/kit/50_qapi.sh      # 注意用 /root/qapi/run_zh.sh 的完整参数版

# 4. 隧道 + 公网
bash /root/cf_supervise.sh

# 5. 验收（对照 BASELINE.md）
python3 /root/bench2.py --tokens 20000 --max-tokens 200 --conc 1 --rounds 1
python3 /root/compat_matrix.py http://127.0.0.1:18080
python3 /root/idtest3.py
```

## Qwen4 需要重新确认的 5 件事
1. 总参数 / 激活参数（决定量化档位，用 `memcalc.py` 先算）
2. 原生上下文（是否够 512K，不够要配 YaRN）
3. 架构是否支持 ms-swift / LLaMA-Factory 训练（会影响后续微调）
4. 有没有配套草稿模型（没有则 decode 退回 ~50 tok/s）
5. chat template 的推理档位（可能又只认 xhigh/medium/low）
