# 脱敏说明 / Sanitization Report

本仓库是 `ZHABENG1` 项目历史产出的**脱敏版**。原始工作目录包含真实 Pod 地址、SSH 私钥、隧道 token、API key、个人聊天记录、模型权重和大量二进制；这些内容**没有**进入本仓库。

我们遵循两条原则：

1. **能公开的技术产出尽量全量保留**（文档、源码、补丁、脚本、基准、日志、复盘）；
2. **任何可能被直接滥用的凭据、身份、内网拓扑、个人数据一律移除或替换**。

---

## 一、完全移除（不进入仓库）

| 类别 | 原始内容 | 原因 |
|---|---|---|
| SSH 私钥 | `ACCESS/ssh/id_ed25519`、PuTTY `.ppk`、Strata 时期 VPS 密钥 | 直接登录凭据 |
| 隧道 token | Cloudflare control/qapi/qapi2 tunnel token、`/data/.cf_token` | 可接管隧道 |
| API key / 密码 | `.sglang_admin_key`、`qapi.token`、`.qapi_api_key`、`.ssh_root_pw`、各类 `.env` | 直接调用/登录凭据 |
| Cloudflare 账户凭据 | `ACCESS/cloudflare/cert.pem`、API token | 账户级权限 |
| `ACCESS/` 整个目录 | 连接方式、凭据索引 | 包含以上全部 |
| 环境变量快照 | `process/environ.txt` | 含运行时 token |
| 原始聊天记录 | `USER_MESSAGES_VERBATIM.md`、`MAIN_AGENT_TRANSCRIPT_SLIM.md`、agent trajectory、`.sessions/` | 个人原话、路径、命令历史，无法可靠逐条脱敏 |
| 模型权重 / adapter | `.pt`、`.safetensors`、`.gguf`、INT8 shards | 体积巨大且受模型许可约束 |
| 编译产物 / 二进制 | `.so`、`cloudflared`、`qapi_zh`、`wstunnel`、`go1.22.tar.gz` | 平台相关、不可审计 |
| 第三方上游源码树 | Strata-main、llama.cpp 完整树、venv、node_modules | 许可证与体积 |
| Strata 专有源码 | `loop_adapter.cu/.hpp`、`kvpool/verify.cpp`、`strata_rebuild_src/` | 非本项目的专有实现，不在开源范围 |
| 原始压缩包 | 所有 `.tar.gz` / `.zip` / `.7z` / 分卷 handoff | 与目录内容重复，且可能含未脱敏原件 |
| 原始校验清单 | `MANIFEST.sha256`、`SHA256SUMS`、`*.sha256` | 脱敏后哈希已失效，避免误导 |
| 大体积 profiler trace | `*.trace.json.gz`、`prof_v9/` | 二进制，无法脱敏，且非必要 |
| 基准语料 `corpus.txt` | 9.6MB 第三方代码/路径拼成的语料 | 含其他项目用户名与路径，许可证不明 |

> 原始未脱敏档案仍只保存在项目所有者本地，**没有**上传到任何公共位置。

## 二、替换 / 打码（保留结构，去掉身份）

| 类型 | 替换为 | 示例 |
|---|---|---|
| 公网网关域名 | `<GATEWAY_HOST>` | `qapi.<redacted>.lol` → `<GATEWAY_HOST>` |
| SSH 隧道域名 | `<POD>` / `<QUICK_TUNNEL_HOST>` | `a100-<redacted>`、`*.trycloudflare.com` |
| 公网 / 内网 IPv4、IPv6 | `<IP>` | 除 `127.0.0.1`、`0.0.0.0` 外全部替换 |
| 平台内网域名 | `<INTERNAL_HOST>` | 内部训练平台与其内部服务域名 |
| Pod 主机名 | `<POD_HOSTNAME>` | `tj-7df0b...` |
| 用户名 / 家目录 | `<USER>` | `C:\Users\<name>`、`/home/<name>` |
| SSH / SCP 目标 | `<USER>@<HOST>` | 保留命令结构，去掉主机 |
| 隧道 / connector UUID | `<UUID>` | 仅在相关上下文替换 |
| 邮箱 | `<EMAIL>` | 仅替换常见个人邮箱域名 |
| GitHub / GitLab token | `<REDACTED_GITHUB_TOKEN>` | `ghp_...`、`github_pat_...`、`glpat-...` |
| OpenAI / 通用 API key | `<REDACTED_API_KEY>` | `sk-...` |
| HuggingFace token | `<REDACTED_HF_TOKEN>` | `hf_...` |
| AWS / 阿里云 / GCP / Slack | `<REDACTED_*_KEY>` | `AKIA...`、`LTAI...`、`AIza...`、`xox...` |
| Bearer / JWT | `<REDACTED>` | `Authorization: Bearer ...` |
| 命令行密钥 | `<REDACTED>` | `--token ...`、`--api-key ...` |
| HTTPS 查询参数密钥 | `<REDACTED>` | `?token=...`、`?api_key=...` |
| SSH 公钥 | `<SSH_PUBLIC_KEY>` | `ssh-ed25519 AAAA...` |
| 私钥块 | `<REDACTED_PRIVATE_KEY>` | `-----BEGIN ... PRIVATE KEY-----` |

## 三、保留的内容

- 全部核心技术文档：GOAL / RULES / PROGRESS / VERDICTS / HISTORY / ENV / REQUIREMENTS / PROTOCOL / INDEX
- 全部 SGLang 修改文件、自研 CUDA 算子、启动/测速/质量脚本
- QAPI Go 网关源码
- 各版本 DELTA 包、ZB1_ITER_01 迭代包
- Pod 拉回的真实源码快照（仅文本）
- 基准 JSON、运行日志、事故复盘、验证证据
- 已脱敏的交接包与历史文档

## 四、自动化流程

1. **规则化清洗**：构建时对每个文本文件执行 30+ 条正则替换（凭据、域名、IP、路径、公钥）。
2. **白名单扩展名**：只收录文本类文件；二进制按扩展名排除。
3. **路径黑名单**：`ACCESS/`、`ssh/`、`agent_records/`、`strata_session_projcache/`、`venv/`、`node_modules/`、`strata_rebuild_src/` 等整目录排除。
4. **二次独立复扫**：对生成后的仓库重新扫描 GitHub token、`sk-`、`hf_`、AWS/GCP/阿里云/Slack key、私钥头、项目网关域名、内网域名、`C:\Users\<name>`、`/home/<name>`、非回环 IP、SSH 公钥、Cloudflare token。
5. **人工抽查**：对高频替换文件、配置文件、启动脚本、日志做上下文抽查。

复扫结果：以上高风险模式**全部为 0 命中**（截至 2026-12-10）。

## 五、已知残留与风险提示

- 文档中仍可能出现**公开的**项目名、模型名、GitHub 链接、论文链接、通用域名（如 `github.com`、`huggingface.co`）。
- 历史日志里可能有**已被替换的占位符**（`<IP>`、`<USER>` 等），不影响阅读，但无法直接复制运行。
- 个别第三方文档自带作者名、示例路径（如 `/home/foo`），属于公开资料原文。
- 脱敏是**规则 + 人工**，不是数学证明。若你发现任何遗漏的敏感信息，请开 issue 或私下联系维护者，我们会立即处理并重新发布。
- **曾经在聊天/日志中出现过的 token 应视为已泄露**。如果你是本项目相关凭据的持有者，请立即轮换：GitHub token、Cloudflare tunnel token、SGLang admin key、QAPI key、SSH key。

## 六、给二次分发者

如果你要基于本仓库再发布：

1. 先跑 `python scripts/check_secrets.py`；
2. 不要把你自己的 `.env`、权重、日志原件直接提交；
3. 保留 `NOTICE` 中的第三方许可说明；
4. 引用历史性能数字时，**连口径和可信度等级一起引用**。

## 七、v1.2 final 镜像（2026-12-10 追加）

- 新增 `iterations/ZB1_ITER_01_v1_2_final/`，来源 `ZB1_ITER_01_v1_2_final.tar.gz`（sha256 `5bd5bd38…`，2,999,692 B，101 文件 / 100 MANIFEST 条目）。
- **移除** `data/corpus.txt`（9.6MB 第三方代码/路径语料，含其他项目用户名）；需要复现基准时用 `bin/build_corpus.py` + 自备语料重建。
- **替换** 项目网关域名（`<GATEWAY_HOST>`）、个人路径（`<USER>`）、非回环 IP（`<IP>`）。
- **重新生成** `MANIFEST.sha256`，只覆盖镜像文件；原包哈希见 `PACKAGE_PROVENANCE.md`。
- 新增 `history/zb12_evidence/`，来源 `ZB12_EVIDENCE.tar.gz`（sha256 `f5e8d9a3…`，314,717 B），共 261 个文本文件；已做同样的域名/路径/IP 替换。
- 公开镜像中的 QAPI 默认域名已被替换，直接上 Pod 前请改回你自己的域名。
