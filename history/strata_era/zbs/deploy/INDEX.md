# 接管包索引（换机 / 换模型时的入口）

## 目录

| 路径 | 内容 |
|---|---|
| `deploy/kit/deploy.env` | **唯一配置源**：仓库、档位、上下文、并发、显存参数 |
| `deploy/kit/memcalc.py` | 显存预算计算器，部署前先算账 |
| `deploy/kit/10_install.sh` | venv + SGLang 0.5.22 + CUDA13 flashinfer 补丁 |
| `deploy/kit/20_download.sh` | hf-mirror 下载 + SHA256 校验 |
| `deploy/kit/30_prepare_model.py` | 512K YaRN 配置 + DFlash2 draft 转 BF16 |
| `deploy/kit/40_launch.sh` | 生成看护脚本并起服务 |
| `deploy/kit/50_qapi.sh` | 中文中转编译 + 守护 |
| `deploy/kit/README.md` | 运行手册：档位选择、显存账、9 个坑、实测基线、Qwen4 注意事项 |
| `identity_chat_template.jinja` | 品牌身份模板（system 段注入 46 字） |
| `run_w8a8_dflash.sh` / `supervise.sh` | 当前生产在用的启动脚本 + 看护 |
| `W8A8_SHA256SUMS` | 权重校验清单 |
| `qapi/*.go` | 中文中转源码（含 gzip / 中文错误 / 图片裁剪 / 预热） |
| `prompts/` | 已验证的生成提示词 |
| `out/` | 两个生成产物 |

## 换 Qwen4-27B 时的最小动作

1. `deploy.env` 改 `REPO`（和 `TIER`）
2. `python3 memcalc.py` 验算 512K 放不放得下
3. 看新模型 `config.json`：还是混合 GDN 就沿用；变纯注意力就把 mamba 参数全删，并发能吃满
4. 按 `10 → 20 → 30 → 40 → 50` 顺序跑
5. draft 结构若变了，`DRAFT_N` 和 `DRAFT_BLOCK` 必须相等

## 一句话
这套参数是在 A100 80GB 上跑通并实测过的；换卡先改 `TIER`（A100→INT8/W8A8，H100→FP8，B200→NVFP4），再算账，再起服务。
