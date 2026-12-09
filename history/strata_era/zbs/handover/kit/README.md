# Coder390 / Qwen4-27B 一类 27B 混合 GDN 模型：单卡部署套件

来源：A100 80GB 上一次完整落地验证（2026-10）。换机器只改 `deploy.env`。

## 快速开始（新机器）

```bash
cp deploy.env.example deploy.env   # 按卡型改 TIER / DRAFT_* / MAMBA_SLOTS / MEMFRAC
python3 memcalc.py                 # 先算账，确认 512K 放得下
sudo bash 10_install.sh            # venv + sglang 0.5.22 + CUDA13 补丁
bash 20_download.sh                # hf-mirror 下载 + SHA256
python3 30_prepare_model.py        # 512K YaRN 配置 + draft 转 BF16
bash 40_launch.sh                  # 起服务（带看护）
bash 50_qapi.sh                    # 中文中转（gzip 开）
```

## 档位选择：按卡型

| 卡 | 档位 | 体积 | draft | 说明 |
|---|---|---:|---|---|
| **A100 (sm80)** | `INT8/W8A8` | 28.3 GiB | 自制 BF16 | INT8 张量核 2× BF16，A100 上最快最省；代价：作者声明只保证 vLLM，SGLang 实测可用 |
| H100/H200 | `FP8` | 31.4 GiB | 原厂 FP8 | 原生 FP8 核，SGLang 官方支持 |
| B200/GB200 | `NVFP4/W4A16` | 19.2 GiB | 原厂 FP8 | 原生 FP4 |

分数差（GPQA/MMLU/LCB）：BF16 714 vs FP8 718 vs W8A8 716 —— **在采样噪声内，不要按分数选档，按卡型选**。

## 显存账（必读）

```
预算 = 显存 × mem-fraction
KV   = 预算 - 权重 - draft权重 - mamba池
mamba池 = slots × (ssm 76MB + conv 5MB + spec中间态 113MB×(draft_tokens/6))
```

- `slots / 5 = 并发上限`（每个请求占 5 个 slot）
- **spec 中间态是最贵的开销**：n=6/104 slot 时 11.8 GiB，n=8 时 15.7 GiB；它是 KV 的竞争对手
- 512K 上下文需要 ≈ 540K KV token ≈ 21 GiB
- **必须留 ≥3 GiB 余量**，否则长预填（128K/256K）会 OOM

用 `memcalc.py` 先验算，别拍脑袋。

## 踩过的坑（全部实测）

| # | 坑 | 现象 | 修法 |
|---|---|---|---|
| 1 | Pod 内 pip 默认源是阿里云镜像 | `NameResolutionError` 装不上 | `PIP_INDEX_URL` 指清华/华为云 |
| 2 | CUDA 13 删了 `cuda::maximum` / `cub::Max` | flashinfer JIT 编译失败，表现为 **draft graph 捕获"卡死"**（其实 nvcc 在报错） | 打补丁换成自定义 functor（10_install.sh 第 4 步） |
| 3 | HuggingFace Xet CAS | 镜像返回 401 | `HF_HUB_DISABLE_XET=1` |
| 4 | DFLASH 的 n 与 block 必须相等 | `ValueError: ... must match`，服务起不来，看护无限重启 | 两个都设同一个数 |
| 5 | `chunked-prefill-size 32768` | 30K prompt 直接 OOM（全注意力 L² 矩阵 24×32768²×2B ≈ 51GB） | 用 8192 |
| 6 | `--enable-linear-replayssm-spec` | 想省 spec 中间态，但**只支持 KDA 模型**，GDN 会被拒 | 无解，只能调 n / slots |
| 7 | 思考模式 + 小 `max_tokens` | 客户端只看到空回复（预算被思维链吃光） | 让客户端给足 max_tokens，或中转层设地板 |
| 8 | Cloudflare quick tunnel 域名解析到不可达边缘 IP | 看起来"隧道死了"，实际换个 anycast IP 就通 | 客户端 DNS 钉到可用边缘 IP |
| 9 | 工具调用偶发写成正文 `[tool xxx] args: {...}` | 客户端解析不出 tool_calls | 模型漂移，不是 parser 问题；用官方 XML 格式 + `qwen3_coder` |

## 实测基线（A100 80GB，W8A8 + DFlash2 n=6，20 并发，512K）

| 场景 | 结果 |
|---|---|
| 30K 冷首字 | 5.94 s |
| 30K 热首字（前缀缓存） | 0.36 s |
| 128K 冷首字 | 40.8 s |
| 256K 冷首字 | 150.6 s |
| 单路 decode（30K） | 93.6 tok/s（n=8 时 106） |
| 16 并发总吞吐 | 159.6 tok/s |

**物理上限提醒**：27.8B 稠密模型 256K 预填 ≈ 1.26e16 FLOPs，A100 INT8 峰值 624 TOPS ⇒ 理论 20 秒，实际 150 秒。换 H100（FP8 核）可望到 60–80 秒，仍到不了 10 秒。

## 换 Qwen4-27B 时要注意

1. 先看 `config.json`：还是 `Qwen3_5ForConditionalGeneration` + 48/16 混合 GDN，这套参数可直接复用
2. 若变成纯注意力，mamba 相关参数全部去掉，并发只受 KV 限制（能吃满 64 路）
3. 若 draft 结构变了，`--speculative-num-draft-tokens` 必须重新对齐 block size
4. 先用 `memcalc.py` 算账，再按 `10→50` 顺序跑
