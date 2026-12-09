# coder390 单流 200 tok/s 交付说明（2026-10-30）

## 1. 结论（全部实测）

> 注：表中 `wall` 指**含 TTFB 的吞吐（tok/s）**，`steady` 指首尾 chunk 之间的稳态吞吐；两者均为 tok/s，不是秒。

| 项 | 数值 | 条件 |
|---|---|---|
| 代码 raw 512 | **214.3 tok/s**（wall 214.3 / steady 224.5） | INT4 + DFlash **b12/n12**，graph bs4 |
| 代码 2048 | 200.6–202.9 | 同上（b12 下略降） |
| chat 代码（thinking off） | **215.2** | system 直出 |
| chat 长跑 180 次 | **180/180，avg 203.1**（169.3–205.5） | 454s |
| 30 分钟长跑 300 次 | **0 失败**，code 201.6 / algo 157.5 / prose 67.6 | 1003s |
| 热 TTFT | **0.10–0.14s**（短上下文）/ 100K **0.22–0.37s** / **256K ≈0.5s（0.49–0.57）** | 同前缀命中 |
| 冷预填 5K / 20K / 100K | **1.53 / 6.4 / 45.7s**（20K 实测波动 4.9–6.8） | INT4, chunk 8192, 2026-10-30 复测 |
| 冷预填 256K | **184.9–186.7s** | 精确 tokenizer，chunk 6144/8192 |
| 上下文 | 467,692 token 冷预填 515s，512K 可用 | pool 862,272 |
| qapi 损耗 | <0.5%（203.7–204.9 vs 204.6–205.3） | 本地 18080 |

## 2. 生产配置

- 引擎：`/data/scripts/run_c390_int4_full.sh`
  - 模型 `/opt/models/coder390-int4-fixed`（W4A16 pack-quantized，修补 BF16 in_proj_a/b）
  - `--quantization compressed-tensors`、ctx 524288、mem-fraction 0.92
  - DFlash **b12/n12**、flashinfer、`--cuda-graph-max-bs-decode 4`、chunk 8192（pool 738,240）
- qapi：`/data/scripts/run_qapi_c390.sh`（18080，max-slots 1，notice pad 0 / wait 0.5s）
- 日志：`/data/logs/sglang_i4final*.log`、`qapi_c390.log`

## 3. 回滚

- W8A8 生产：`/data/scripts/run_c390_final.sh`（141 tok/s，256K 冷 ≈148s）
- 改 chunk：`run_c390_int4_c6.sh`（6144，长上下文更快）/ `run_c390_int4_c4.sh`（4096）
- qapi 回滚：把 `-notice-pad-bytes 1400 -wait-notice-after 3s` 改回

## 4. 公网

- 主：https://<GATEWAY_HOST>（Cloudflare tunnel，会间歇 000：CF 侧会主动断连）
- 备：cloudflared quick tunnel（URL 会变，`public_guard` 写入 /data/public_url.txt）
- 当前可用地址：见 /data/public_url.txt

## 5. 未达成与边界（实测证据）

- **散文 200**：DFlash 78–85、DSpark 98–100、官方 incoai 82.8–85.2；accept 1.4–1.8。
  - 200 需要 accept ≥3.5（17.6ms/步）或 ≥5.4（27ms/步）；
  - DFlash2 训练 recipe 未开源；`speculators` 训练需 hidden states（数百 GB）+ 多卡，本机不可行。
- **256K 冷预填“远低于 2–3 分钟”**：A100 上 4bit 最好 187s，W8A8 148s（80% FP16 MFU 已是物理上限）。
- 外部 wall：受跨境 WAN 限制 97–136 tok/s（内部 212.5）。

## 6. 升级路径

1. H100/H200：TTFT 可到 60–70s 量级；prose accept 不变。
2. 训练 prose draft（DFlash2 recipe 开源后）：需多卡 + 数据。
3. 直连出口/VPS：去掉 Cloudflare 波动，外部 wall 可接近内部。
## 7. 公网访问现状（2026-10-30 23:40）

- 主通道 `https://<GATEWAY_HOST>`（Cloudflare tunnel）：时通时断，慢时 10–30s，快时 1–2s；
- 备用 1：localhost.run（`*.lhr.life`），URL 每几分钟轮换，当前地址由 agent 每轮告知；
- 备用 2：serveo（`*.serveousercontent.com`），同样轮换；
- 本地 `127.0.0.1:18080` 始终正常；外部 wall 受 WAN 限制（TTFB 1.5–3s）。
- 根本解法：固定域名/VPS/修复 CF 账号侧，详见 §6.12。