# ZB1_ITER_01 实施范围与预期收益（草案，2026-12-09 21:40，待用户确认）
基线（A 级）：单流 思考 30K 147 t/s；68K 思考 105–142 t/s，accept len 2.05–2.75/4；C16 1,087（V6 尺子）；KV 800K fp8 10.68GB；启动剩 3.51GB；693tok prefill(69K cached) 889 tok/s；读 BW 1.04–1.26 TB/s（峰值 ~2.0）

## A 魔改全部生效（基于 PULL2 真实源码打补丁，每项加 [ZB1-ACTIVE] 生效日志）
A1 dp4a MoE M1：修 _dp4a_buffers 缺失 + 开 MOE_DP4A_M1 → draft decode/小 M 提速，单流 +3–8%
A2 draft MoE N=512 配置缺失 → 现场 tune 生成 json → 单流 +3–6%
A3 HC：新写 Triton 融合 HC kernel（不依赖 nvcc），替换 v4.so 路径；112 次/forward ×13.5us → 目标 ≤4us → 单流 +8–12%，C16 +5–10%
A4 fast tokenizer + 多模态预 tokenize 路径 → 长输入 TTFT 降秒级（30K/1M 输入 CPU 时间）
A5 shared-experts-fusion、prefill graph A/B（开得通就开）→ +0–5%
A6 Humming MoE 接入 qwen4_exp.py MoE forward（Triton fallback）→ C16/prefill +5–15%（把握低）
A7 W4A8 专家 A/B（+KL）→ decode +15–30% 若质量过关（把握低-中）
A8 TIER 0/1/2/3 速度+KL → 定质量/速度点（降智排查）
A9 FA2 实为 sdpa-shim → 核实长上下文 prefill 是否走 SDPA，换真 FA2 kernel 或 flashinfer 路径

## B 投机解码（单流最大杠杆）
B1 loop2 自蒸馏 MTP v1：生产模型生成思考数据(~5M tok)+dump 隐藏态 → 微调 MTP 头 → accept 2.4→3.2–3.6；再试 steps 4/5/6 → 单流 +30–45%（把握中）。注：基于当前 LoopUS K=2；ZB2 换 Strata loop 后用同一管线重训
B2 ngram/suffix 辅助草稿（代码/工具回显）A/B

## C 显存→KV/并发
C1 PLE→NVMe（--ple-offload-backend file + page cache 预热 + 行缓存），条件：decode/prefill 不掉速（掉>1%不上）→ 腾 ~20GB → KV 800K→~2.3M 或 1M+C32
C2 FP4 KV（真 FA2/flashinfer 路径）A/B + KL → KV 容量 ×2
C3 mamba 槽/草稿显存核算，ctx 1M/1.5M/2M 启动实测

## D Prefill
D1 修“每 chunk 重打包历史 KV”+paged prefill 生效 → 多轮增量 prefill 889 tok/s → 目标 5K+，TTFT <1s
D2 CPP/MPT 4096→8K/16K（用 C1 腾的显存）→ 8K prefill +30–50%，1M 188s→130–150s

## E QAPI 重写（Go）
保前缀不改写（radix 命中）、SSE 零拷贝直通、连接池/HTTP2、body 空闲超时、修 effort:none 400、图片 URL 网关侧转 base64、模型名、指标；先跑 18081 A/B 再切 → 多轮首字 <1s、0 卡死（跨洋链路另需港中转，ZB2）

## F 基础设施（非收益，必须）
快照+恢复演练、watchdog、统一真实口径 bench、KL 脚本、结果 JSON

## ITER_01 后预期（整体，非乘法叠加）
单流思考 147→190–230；C16 1,087→1,400–1,700；KV 800K→≥2M 池；多轮 TTFT <1s；1M prefill →130–150s
## 推 ZB2：Strata loop 移植+草稿重训、DFlash2 适配 loop、MoE M16/M32 定制 kernel、HC 整层融合、港中转
预计停机 8–10h（B1 数据+训练约 3–4h，可与 A/B 矩阵交错）
