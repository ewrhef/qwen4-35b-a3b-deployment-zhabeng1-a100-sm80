# 铁律 · Qwen3.8-27B 极速部署（2026-10-29 本会话）

> 本文件是本会话用血换来的硬约束。与 handover/RULES.md 同级有效；冲突时以本文实测为准。
> 工作区：handover/RULES_2026-10-29_QWEN38_SPEED.md；pod：/data/docs/RULES_2026-10-29_QWEN38_SPEED.md

## 0. 目标与环境

- 目标：官方 Qwen3.8-27B，单流 tok/s 最高、并发吞吐最大、TTFT 最快；对外 <GATEWAY_HOST>。
- 机器：nb-6603f3c547fd256b9a42e5492af2dd83-0，A100-SXM4-80GB；cgroup 16GiB 内存 / 4 核（nproc=128 是宿主机）；/data 30G；overlay 1.3T；驱动 595.91.07；CUDA 12.6。
- 通道：nxec 127.0.0.1:2222（token 5870ol）+ quick tunnel；命名隧道 <GATEWAY_HOST> -> 127.0.0.1:8890。
- A100 是主资源；CPU/内存是附赠的。任何 CPU 重的方案直接淘汰。

## 1. 镜像源（用户强制，最高优先级）

**所有下载与安装必须走镜像；禁止依赖默认源。** 这是本会话硬规定，不是优化项。

| 用途 | 必须使用 | 实测/说明 |
|---|---|---|
| HuggingFace 权重/API | https://hf-mirror.com | 30-50MB/s；直连 HF 不可用 |
| pip 安装 | https://pypi.tuna.tsinghua.edu.cn/simple | PyPI 直连慢；清华源正常。备选 https://repo.huaweicloud.com/repository/pypi/simple |
| GitHub 源码/发布 | https://gh-proxy.com/https://github.com/... | 直连约 0.07MB/s |
| GitHub raw | https://gh-proxy.com/https://raw.githubusercontent.com/... | 同上 |
| npm（如需） | https://registry.npmmirror.com | 备用 |
| GitHub API | api.github.com 可直连（限流 60/h），不用于大文件 | |

规则细节：
1. pip install 必须显式写 -i 镜像，并在脚本里写死，不许依赖环境默认值。
2. hf / huggingface_hub 必须 export HF_ENDPOINT=https://hf-mirror.com。
3. 大文件下载先测 10MB 速度，低于 5MB/s 立即换源（RULES §53.4）。
4. 镜像下载同样要精确 size 校验 + 新文件名，禁止 curl -C -。
5. 记录每个包的来源，写进日志，便于复现。

## 2. 已证事实（配置 -> 数字）

| 配置 | 结果 | 备注 |
|---|---|---|
| EXL3 3.5bpw + DFlash2，默认线程（202 threads） | 6.5 tok/s | torch 默认按 nproc=128 起线程，4 核配额被自旋打爆 |
| 同上，OMP=1 | 98-99 tok/s | 线程 12；当前基线 |
| 同上，OMP=4 | 104.8 tok/s | 略优 |
| EXL3 + 无投机（AR），OMP=1 | 49 tok/s（20.4ms/步） | |
| EXL3 + MTP（内置） | 97 tok/s | 与 DFlash2 同速 |
| EXL3 + DFlash2 + cq8（int8 KV） | 6.6 tok/s | 病态组合，黑名单 |
| 改 GDN not spec_step 门 | 98.6（无变化） | 已回滚 |
| 流式 vs 非流式 | 50.5 vs 48.6 | SSE 不是瓶颈 |

### 2.1 归因（更正版）

- 50ms 采样：生成期 GPU 95% 时间利用率 95-96%、290W（GPU 不是空闲）。
- 客户端 token 间隔 p50=0.1ms、p90=33ms：每步吐 4-5 token，步间隔约 33ms。
- accept 约 2.5；有效带宽 = 15.3GB / 33ms 约 460GB/s = A100 峰值 23%。
- 结论：瓶颈是 EXL3 trellis 内核 + GDN 在 sm80 的效率，以及低接受长度；不是 CPU 派发（此前 0% 利用率的判断是粗采样伪影，作废）。

## 3. 铁律

1. 性能结论四件套齐全：tok/s、step 时间、accept、GPU util/有效带宽。缺一项不许下结论。
2. GPU 采样必须 <=50ms 并看功率；默认粒度会漏 burst，粗采样会把 GPU-bound 误判成 CPU-bound（本会话已犯）。
3. torch 进程必须显式钉线程：OMP_NUM_THREADS=1（或 4），同步 MKL/OPENBLAS/NUMEXPR；禁止默认线程启动（6.5 tok/s 教训）。
4. 一次只改一个变量；改前记录基线（数值+命令+日志路径），改后必须对照。
5. 病态组合黑名单：cq8 + DFlash2（6.6 tok/s）。见到就停。
6. 禁止 curl -C - 续传：本次 shard2 被污染成 6.93GB（应为 6.81GB）。一律新文件名 + 精确 size 校验。
7. 禁止 pkill 模式匹配自身命令行：本会话三次 rc=-15 自杀。按端口取 PID（ss -lntp | grep -oP 'pid=....'）或 [x]，且命令体不得出现明文被匹配串。
8. 预编译优先：exllamav3 1.6.5 官方 release 有 cp312+cu128+torch2.10.0 wheel；装 wheel 用完整 PEP 427 文件名，短名 exl3.whl 会被 pip 拒绝。
9. 500 的物理账先算：tok/s = accept / (权重GB / 有效带宽TB/s)。27B@3.5bpw=15.3GB；500 tok/s 且 accept=4.6 需步时 9.2ms、有效带宽 1.66TB/s（83% 峰值）。
10. 引擎评估先量有效带宽：EXL3 在 A100 实测 460GB/s；SGLang INT8+DFlash 旧机约 1.1TB/s（174 tok/s）。带宽差 2.4 倍，换引擎优先于调参。
11. 长任务后台化 + <=60s 巡检；同步 HTTP 调用 <=100s，超时转后台文件轮询。
12. 只认实测：DFlash2 官方 accept 4.4 是 H200+BF16；本机 EXL3 实测 accept 约 2.5。宣传数字只能当上限参考。
13. 镜像源强制（见第 1 节）：任何安装/下载脚本不写镜像 = 违规。

## 4. 500 的可达性

- 通用代码/短问：现实上限约 300-400 tok/s（需 1.1-1.3TB/s + accept 4+）。
- 复制/重复型：可达 500+（accept 高）。
- EXL3+exllamav3 现状：76-105 tok/s；不换内核/引擎到不了 500。
- 候选：SGLang 0.5.22（整步 CUDA Graph、INT8/INT4、DFLASH/EAGLE3）。

## 5. 本轮部署清单（进行中）

- SGLang 0.5.22 安装：清华源，torch 2.14.1 + sglang-kernel 0.4.9（纯 wheel，不编译）。
- 权重：Qwen3.8-27B INT8 W8A8（30.4GB，含 mtp）、INT4 W4A16（19.7GB，含 mtp）、DFlash2 BF16（3.6GB）、EAGLE4 头（6.2GB）。
- 启动参数沿用旧机生产配置：w8a8_int8、kv fp8_e4m3、flashinfer attention/mamba、page 64、disable-prefill-cuda-graph、enable-multimodal、DFLASH n=8/block=8。
- 调参顺序：max-running 16->32/64、mamba slots、cuda-graph-max-bs-decode、chunked-prefill、INT8 vs INT4、DFlash vs EAGLE3。

## 6. 待办

- [ ] SGLang 安装完成并验证 torch/cuda。
- [ ] INT8 + DFlash2 起服务，四件套基线。
- [ ] C8/C16/C32 聚合、TTFT 冷/热 5K/30K。
- [ ] INT4 与 EAGLE3 对照。
- [ ] <GATEWAY_HOST> 公网 200 + 1M 边界。
