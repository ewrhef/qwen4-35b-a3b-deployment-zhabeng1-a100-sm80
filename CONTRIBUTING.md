# 参与贡献 / Contributing

欢迎接着把这张 A100 炸到极限。这个仓库的价值不在“能跑”，而在**每个结论都有口径、有日志、有回退方案**。

## 提交前必须做

1. **跑脱敏自查**：

   ```bash
   python scripts/check_secrets.py
   ```

   任何凭据、token、私钥、内网域名、真实公网 IP、个人目录路径都不允许进入仓库。

2. **附上实验口径**：至少写清楚
   - GPU / 驱动 / 引擎版本 / 模型版本 / 量化方式
   - 接口（`/generate` 还是 `/v1/chat/completions`）
   - 是否开思考、输入长度、输出长度、预热次数、采样次数
   - 原始日志或 JSON（脱敏后）

3. **给出可信度等级**（A/B/C/D，定义见 `HISTORY.md` 顶部）。只贴最好看的数字会被要求补测。

4. **补丁要可回退**：说明基线 commit/版本、修改文件、`APPLY` 与 `RESTORE` 方法。

## 不接受

- 模型权重、LoRA/adapter、GGUF、编译产物、厂商二进制
- 未授权的第三方源码（尤其是 Strata 上游源码、商业引擎代码）
- 任何形式的凭据、内网地址、个人数据
- 只改数字不改口径的“优化”

## 推荐方向

见 `GOAL.md` 的 8 轮路线和 `VERDICTS.md` 的待测项：

- Loop2 定版：Strata 官方 loop 移植 + 逐 token/KL 对齐
- DFlash2 适配 loop；wide draft（>4）
- HC 融合 kernel（combine + norm + down 单核）
- MoE：M16/M32 CUDA Graph capture、Triton autotune、Humming 真实 PK
- 显存换并发：FP4 KV 真 FA2 重测、PLE NVMe、C32/C48
- 1M prefill：paged prefill、chunk 策略
- QAPI：radix 命中率、`effort:none` 400、香港/国内反代
- vLLM / 其他引擎的限时同口径对比

## 文档风格

- 中文为主，数字和路径用代码格式；
- 结论先行，证据在后；
- 失败实验也要写：**怎么失败的、排除了什么、下次怎么测**。这个仓库里一半的价值来自失败记录。
