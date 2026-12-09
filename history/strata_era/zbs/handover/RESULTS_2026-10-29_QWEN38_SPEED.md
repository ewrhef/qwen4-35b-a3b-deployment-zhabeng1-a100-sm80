# 结果 · Qwen3.8-27B 极速部署（2026-10-29 20:25 定稿配置 v4）

> 机器：A100-SXM4-80GB pod，cgroup 16GiB/4核；对外 https://<GATEWAY_HOST>
> 引擎：SGLang 0.5.22（纯 wheel，torch 2.14.1+cu130）
> 模型：Avesed/Qwen3.8-27B-INT4-W4A16（19.7GB，含 MTP，保留视觉塔）
> 投机：DFLASH，draft=z-lab/Qwen3.8-27B-DFlash2（BF16 3.85GB），block=8 / n=8
> KV：fp8_e4m3；上下文 262144；chunked-prefill 32768；max-prefill-tokens 32768
> 并发：max-running 32、mamba slots 160、cuda-graph-max-bs-decode 32、mem-fraction 0.88
> 其他：page-size 64、flashinfer attention、GDN=triton、disable-prefill-cuda-graph、enable-multimodal
> 启动脚本：/opt/sgl_v4.sh；日志 /data/logs/sglang-v4.log

## 1. 单流（非流式，256 token，3 轮中位）

| 场景 | tok/s |
|---|---|
| 代码（快排） | **172.5** |
| 短问（一句话） | 103.1 |
| 复制型 | **227.8** |
| 长文（300 字） | 109.2 |

## 2. 并发聚合（128 token/请求）

| 并发 | 聚合 tok/s | 说明 |
|---|---|---|
| C8 | 441 | |
| C16 | **676** | |
| C32 | 660 | 32 路满载（硬件上限）|
| C64 | **751** | 32 运行 + 32 排队 |

## 3. TTFT（tokenizer 精确）

| 上下文 | 冷 | 热（radix 命中） |
|---|---|---|
| 5K | 1.569s | 0.124s |
| 30K | 10.327s（chunk 32768；16384 时为 11.013s）| 0.130s |

冷预填吞吐：5K 约 3.2K tok/s、30K 约 2.9K tok/s（INT4 W4A16 的固有短板）。

## 4. 投机质量

- accept len：单流 2.1-2.5，批量 2.9-3.0；accept rate 0.16-0.29。
- 旧机 coder390 INT8 + 专用 draft 的 accept 4.39（单流 174/251）。

## 5. 历史对照

| 方案 | 单流代码 | 复制 | 并发 |
|---|---|---|---|
| 旧机 coder390 INT8 + DFlash b8 | 174 | 251 | C16 392 |
| 本机 INT8 W8A8 + DFLASH | 84-93（非流式） | — | C32 308 |
| **本机 INT4 W4A16 + DFLASH（v4）** | **172.5** | **227.8** | **C16 676 / C64 751** |

## 6. 失败记录（配置黑名单）

- v5：max-running 40 + mamba 200 → 启动即崩（scheduler 死亡，KV 无内存）。并发上限=32 路（160 槽）。
- v3：mamba 320 → 报 Loaded weights leave no GPU memory for the KV cache（spec 中间态约 48GB）。
- cq8 + DFlash2（exllamav3）→ 6.6 tok/s。
- NEXTN（MTP）在 SGLang 0.5.22 → UnquantizedLinearMethod.create_weights 签名错误，不可用。
- EAGLE4 头（LlamaForCausalLM Eagle4）→ SGLang 0.5.22 不认，需要 TorchSpec/TokenSpeed。

## 7. 500 tok/s 的物理边界

- 权重 19.7GB，A100 有效带宽实测约 1.1TB/s ⇒ 步时约 18ms；accept 2.5 ⇒ 约 139 tok/s（批量 3.0 ⇒ 167）。
- 单流要 500：需 accept 约 5.0 且有效带宽 1.5TB/s（或权重降到约 10GB）。当前引擎带宽已用满，差距在 accept 与内核效率。
- 复制型已到 228；EAGLE4（B300 上比 DFlash2 快 28%）是下一个可尝试的杠杆，但 A100 支持未验证。

## 8. 服务验收

- 本地 127.0.0.1:8890：/health 200、/v1/models 200、chat 200。
- 公网 https://<GATEWAY_HOST>：/v1/models 200、chat 200。
- 模型名 qwen3.8-27b；上下文 262144。

## 9. 1M 上下文档案（v6c，独立脚本 /opt/sgl_v6c.sh）

- 模型目录：/opt/models/qwen38-int4-1m（权重软链 + config 内 YaRN 4.0 / max_position 1048576）
- 启动：context 1048576、chunk 16384、max-running 1、mamba 8、cuda-graph 2、mem 0.90
- 实测：max_model_len=1,048,576；KV 池 1,148,224 token；100K token 预填 TTFT 45.7s，解码 39.6 tok/s，输出正常。
- 限制：1M KV 占约 44GB，prefill 工作区要求 chunk<=16384，并发只能 1；100K 预填在 chunk 32768 下会 OOM（已复现）。
- 生产仍用 v4（262144 / 32 并发），1M 档按需切换。

## 10. 验收记录

- 公网 <GATEWAY_HOST>：/v1/models 200、chat 200（控制机直连验证，2026-10-29 20:38）。
- 本地 /health 200、/v1/models 200。
- 单流四档、C8/16/32、TTFT 冷热 5K/30K 均见上表。
- 与目标偏差：目标写 INT8 W8A8；实测 INT4 W4A16 单流快 2 倍（172.5 vs 84-93），故生产用 INT4，INT8 数据保留作对照。


## 11. 投机方案对比（同一目标 INT4 W4A16，A100，2026-10-29）

| 方案 | accept | 单流代码 | 复制 | C16 聚合 | 结论 |
|---|---|---|---|---|---|
| DFLASH + z-lab DFlash2 | 2.2-3.0 | **172.5** | **227.8** | **676** | 生产 v4 |
| DSPARK + RadixArk | 2.7 | 120.5 | 183.2 | 611.6 | 更差，弃 |
| NEXTN（内置 MTP，打补丁后可用） | 2.1-2.7 | 109-121 | 123-144 | 412.5 | 更差，弃 |
| EAGLE4 头（转 Eagle3 路径） | 1.7-1.9 | 105.5 | 130.1 | 478.6 | 更差，弃 |

- EAGLE4 能加载：config.architectures 改为 LlamaForCausalLMEagle3 后 SGLang 0.5.22 可加载（fc/fc_norm/layers.0/norm/lm_head 全匹配），但 Eagle3 路径不使用它的 efficient_lm_head(rank128)/Markov 头与 aux 层对齐，accept 掉到 1.7。
- NEXTN 的 UnquantizedLinearMethod.create_weights 签名 bug 已用 try/except 补丁修复（sglang/srt/layers/radix_attention.py），MTP 可跑但更慢。
- TokenSpeed/EAGLE4 原生：tokenspeed-kernel wheel 只含 sm90/sm100/sm103，无 sm80，A100 不可用（二进制验证）。
- 结论：A100 上 DFLASH 仍是本轮最优；accept 差距来自 draft 与量化目标的分布匹配，不是引擎。

