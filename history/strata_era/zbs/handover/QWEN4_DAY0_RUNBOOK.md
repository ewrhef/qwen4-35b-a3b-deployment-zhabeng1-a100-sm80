# Qwen4-27B Day-0 运行手册

> 目的：发布后按顺序照做，每一步都有验收判据，不靠记忆、不靠临场判断。
> 前置：本手册假设 pod 已开机、`/data` 完整（tools + scripts 都在）。
> 总耗时目标：40 分钟到"有非空回复"，2 小时到"有验收数字"。

---

## 步骤 0：开机后先恢复通道（2 分钟）

```bash
bash /data/scripts/boot.sh
# 预期输出：dotdns=1 x.py=1 cf=1
#                         ping=200
```

判据：`ping=200`。不是 200 就停，先修通道，不要往下走。

---

## 步骤 1：确认发布与仓库 ID（1 分钟）

```bash
bash /home/<USER>/zbs/tools/qwen4_check.sh
```

可能输出 `HIT <repo_id>` 或 `NO_HIT`。

- `NO_HIT` → 停止，不要猜仓库名去下载。
- `HIT` → 记下 repo_id，进入步骤 2。

手工复核（两条都要看）：

```bash
curl -s 'https://api.github.com/orgs/QwenLM/repos?sort=updated&per_page=5' | grep '"name"'
curl -s "https://hf-mirror.com/api/models?author=Qwen&limit=10&sort=lastModified" | grep '"id"'
```

---

## 步骤 2：列仓库文件，确认四件事（3 分钟）

```bash
python3 - <<'PY'
import json, urllib.request
repo = "<HIT 的 repo_id>"
d = json.load(urllib.request.urlopen(f"https://hf-mirror.com/api/models/{repo}/tree/main"))
tot = 0
for f in d:
    sz = f.get("size") or 0; tot += sz
    if sz > 50_000_000 or f["path"].endswith((".json", ".jinja")):
        print(f"{sz/1e9:8.2f} GB  {f['path']}")
print("TOTAL", round(tot/1e9, 1), "GB", "files", len(d))
PY
```

必须确认：

| # | 确认项 | 怎么看 | 影响 |
|---|---|---|---|
| 1 | 是否有 FP8 / INT8 官方量化仓库 | 是否有 `-FP8` / `-INT8` / `-AWQ` 后缀的兄弟仓库 | 决定档位（见步骤 3） |
| 2 | 是否带 `mtp.safetensors` | 文件列表里搜 mtp | 有 → 可以白拿官方投机解码 |
| 3 | 权重总量 | TOTAL | >80GB 就装不进 80GB 显存，必须量化 |
| 4 | config.json 里的上下文/层数/专家数 | 步骤 3 下载后读 | 决定 KV 池与 mamba slots |

---

## 步骤 3：定量化档位（1 分钟，规则固定）

```
官方有 INT8/W8A8  → 用它（A100 最优，RULES §209）
官方只有 FP8      → 用 FP8，但预期单流比 INT8 慢 20-30%（A100 无原生 FP8 核）
官方只有 BF16     → 禁止直接部署（RULES §209：BF16 不得作为部署档位）
                    → 需等社区 INT8/AWQ，或按 Whittle 那套自己量化（本轮已证明风险极高）
```

> 这一条不许临场改。用户明确要求：不降级、BF16 不上生产。

---

## 步骤 4：下载（INT8 约 28GB，hf-mirror 约 15 分钟）

```bash
python3 /data/tools/dlw.py            # 改脚本里的 REPO 与目标目录
# 或：
# HF_ENDPOINT=https://hf-mirror.com /opt/venv-sglang/bin/python -c "from huggingface_hub import snapshot_download; ..."
```

判据：每个分片 sha256 通过 + 文件数与仓库列表一致（dlw.py 自带校验）。

速度红线：<5MB/s 立刻换通道（ModelScope 兜底）。

---

## 步骤 5：环境（若 pod 是新开的）

```bash
python3 -m venv /opt/venv-sglang
/opt/venv-sglang/bin/pip install -i https://pypi.org/simple torch==2.10.0
# SGLang 版本按 Qwen4 官方 cookbook 指定（QWEN4.md §3），不要用旧版本硬顶
/opt/venv-sglang/bin/pip install "sglang[all]==<cookbook 指定版本>"
```

判据：`python -c "import sglang; print(sglang.__version__)"` 与 cookbook 一致。

---

## 步骤 6：读 config，算显存账（3 分钟）

```bash
python3 - <<'PY'
import json
c = json.load(open("/opt/models/<dir>/config.json"))
t = c.get("text_config") or c
for k in ("num_hidden_layers","hidden_size","num_attention_heads","num_key_value_heads",
          "head_dim","num_experts","num_experts_per_tok","moe_intermediate_size",
          "max_position_embeddings","mtp_num_hidden_layers","ple_layer_ids"):
    print(k, t.get(k))
PY
```

然后按 §9.3 的公式算：

```
权重 = 参数量 × bpw / 8
KV   = 2 × layers × kv_heads × head_dim × ctx × bytes_per_elem
留给 KV = 80GB − 权重 − 2~4GB 工作区
```

判据：KV 池 ≥ 上下文 × 1.2（留 20% 余量），否则降上下文或提高量化压缩。

---

## 步骤 7：起服务（5 分钟）

```bash
# 关键参数（其余沿用 QWEN4.md §8.1 的历史生产配置）
--model-path /opt/models/<dir>
--quantization <w8a8_int8 | fp8 | 自动>
--context-length 524288
--kv-cache-dtype fp8_e4m3
--mem-fraction-static 0.85        # 先保守，稳了往 0.92 试
--max-running-requests 20
--chunked-prefill-size 8192
--disable-prefill-cuda-graph      # 切记：开启会让 TTFT +0.7s
--enable-multimodal               # 若该模型支持视觉
# 若有 MTP 头：
--speculative-algorithm NEXTN --speculative-num-draft-tokens 4
```

判据：`/healthz` `/readyz` `/v1/models` 全 200。

---

## 步骤 8：冒烟（2 分钟，缺一不可）

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"<name>","messages":[{"role":"user","content":"说四个字"}],"max_tokens":16}'
```

必须：`choices[0].message.content` 非空。空内容 = 没起来，不许往下走。

---

## 步骤 9：验收（每项 3 轮取中位，20 分钟）

| 项 | 命令要点 | 通过标准 |
|---|---|---|
| C1 单流 | 128 tok ×10 | 记录数字，与 QWEN4.md §8.2 基线对比 |
| C16 聚合 | 512 tok ×16 | 聚合 tok/s |
| C20 | 400 tok ×20 | 0 失败 |
| 预填 | 30K / 100K 冷预填 | 冷/热各一次 |
| 上下文 | 512K 边界 | 能接住且不 OOM |
| 稳定性 | 10 次 /readyz + 观察 1 小时 | 无 OOM |

---

## 步骤 10：调优顺序（只改一个变量，每组 3 轮）

```
1. mem-fraction-static 0.85 → 0.90 → 0.92（盯 OOM）
2. 投机：num-draft-tokens 4 → 6（看接受长度，掉了就回 4）
3. cuda-graph-max-bs-decode：覆盖到并发数
4. chunked-prefill-size：8192 保平安，不要贪 16384
5. KV dtype：fp8_e4m3（已验证有效），不要退回 bf16
```

---

## 失败处理（不用问我，按这个查）

| 现象 | 第一步 | 第二步 |
|---|---|---|
| 起不来，报架构不支持 | 查 SGLang 版本 vs cookbook | 升级到 cookbook 指定版本 |
| 起不来，报 kernel 缺函数 | 查 sgl-kernel 与 sglang 配套 | 按 BOOTSTRAP.md 换镜像 |
| OOM | 降 mem-fraction、降上下文、降 max-running-requests | 查 mamba slots 是否超 |
| 输出空 | 查 chat template 档位（§9.8 第 5 项） | 换 enable_thinking 参数 |
| 速度明显低于历史基线 | 先 `POST /flush_cache`，再怀疑配置 | 查接受长度是否腰斩（block 不一致） |

---

## 一句话

```
文档、脚本、坑、阈值都在。Day-0 唯一需要我做的判断是：
官方给了什么档位 → 按步骤 3 的表走 → 剩下的都是执行。
```
