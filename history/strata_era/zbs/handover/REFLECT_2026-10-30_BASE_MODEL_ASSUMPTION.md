# 反思：凭假设认定基座，没核对 model card（2026-10-30）

## 一、事实

```
我做的事：
  1. 在 goal 的 D① 里写下"MTP 嫁接：下 Qwen3.6-35B-A3B 的 model-00025/26 → convert_mtp.py"
  2. 并按这个假设执行过：下 5.7GB 分片、跑 convert_mtp 产出 427MB mtp.safetensors
  3. 从头到尾没有核对过 Whittle-45B 的基座到底是哪一个

您一问："Whittle-45B 的基座不是 Qwen3.8 吗 怎么是这个？"
我才去查 config。
```

## 二、证据现状（已核实的部分）

```
config.json:
  architectures      ['Qwen4ExpForCausalLM']
  model_type         qwen4_exp_text
  hidden_size        2048
  num_hidden_layers  40
  num_attention_heads 16 / kv heads 2 / head_dim 256
  num_experts        256 / top 8 / moe_inter 512
  mtp_num_hidden_layers 1        ← 配置里声明有 1 层 MTP
  ple_layer_ids      [2]
  max_position_embeddings 262144
仓库名: logic65/Whittle-Qwen-3.8-45B-A3B    ← 名字里的 3.8 指 Qwen3.8 代
```

**结论：`qwen4_exp` 架构 + 名字里的 3.8 + 262K 上下文，都指向 Qwen3.8 代（Qwen4 架构预览），不是 Qwen3.6。**

## 三、错在哪

### 1. 把"早期笔记里的结论"当事实
早期会话里写过"基座 Qwen3.6-35B-A3B 有 19 个 MTP 张量"，我没有在用到它之前做一次交叉核对
（model card 的 `base_model`、同代官方仓库列表、config 参数对比）。笔记是易失记忆，不该直接当依据。

### 2. 顺序反了（同一个老毛病）
正确顺序是：**先核对基座 → 再决定嫁接来源 → 再下载 → 再转换**。
我做的是：先决定来源 → 下载 5.7GB → 转换 → 产出 427MB，再被问才发现可能错。
这与 POSTMORTEM §2.2「先干重活后读源码」是同一类错误，只是场景从代码换成模型谱系。

### 3. 代价
```
下载 5.7GB + 转换约 40 分钟 + 存储 427MB
如果是错的，这 40 分钟和这 5.7GB 全白费
```

## 四、正确做法（写成流程）

任何跨模型嫁接/借用组件（MTP 头、草稿模型、tokenizer、embedding）之前，必须做三项核对，
并把核对结果写进回复：

```
① model card：api/models/<repo> 的 cardData.base_model 是否有值
② config 对比：architectures / hidden_size / num_layers / num_experts / head_dim
   与被借用模型是否一致（不一致就不借）
③ 同代性：优先取**同一代、同一架构、参数规模最接近**的官方仓库里的组件
   （本例：应从 Qwen3.8 代的 MoE 版本取 MTP，而不是 Qwen3.6）
```

## 五、本次要立刻补做的核对（待执行）

```
1. 拉 Whittle 的 model card，确认 base_model 字段
2. 列出 Qwen3.8 代所有仓库，找带 mtp.safetensors 的（历史规律：官方把 MTP 头只放进 FP8 仓库）
3. 对比候选 MTP 的 config：hidden 2048 / 256 专家 / 40 层 是否与 Whittle 一致
4. 只有第 3 步全对，才允许下分片转换
```

## 六、新增铁规（已写入 RULES.md）

```
嫁接/借用任何模型组件前，必须先核对 model card 的 base_model + config 参数一致性，
并在回复里写出核对结果。未核对就下载或转换 = 明知故犯。
```

## 七、给后续 AI 的提醒

```
这个项目里"笔记里的结论"多次被当成事实，导致重复劳动：
  · 基座是哪一代（本文）
  · ROW_DIM 是 160 还是 256（实测才知道是 256）
  · chunk_rows 能否整除（算才知道是 39040000 而非 39062500）
规矩：凡是能从文件/接口读到的，一律现读，不许引用记忆。
```
