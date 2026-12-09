# V11.1 新执行 Agent 现场入口、脱敏凭证路径、模型镜像与恢复速查手册

> **彻底脱敏约定**：所有密码、Token、API Key、SSH 公钥及公网真实域名均**严禁硬编码进脚本或文档**，统一存放在 Pod 持久化目录 `/data/` 下由脚本按环境变量或路径自动读取。若需发给外部 AI 审计，本目录可直接整体打包发送。

---

## 1. 服务端点、网关与持久化配置路径

| 服务组件 | 监听 / 读取方式 | 鉴权与环境变量 / 凭证路径 | 启动与验证脚本 |
|---|---|---|---|
| **SGLang 推理后端 (本地)** | `http://127.0.0.1:30000` | Profiler 接口读取 `SGLANG_ADMIN_API_KEY`，未设时自动读取或生成随机 32 位密钥至 **`/data/.sglang_admin_key`** (`chmod 600`) | `bash /opt/sglang_a100/serve_v11_humming_prod.sh` |
| **QAPI 网关二进制** | `/opt/qapi_zh.new` → `http://127.0.0.1:18080`（代理 `127.0.0.1:30000`） | 并发槽位 `${QAPI_MAX_SLOTS:-16}` | `bash /opt/sglang_a100/start_qapi.sh` |
| **公网 API 主域名 (HTTPS)** | `<YOUR_PUBLIC_API_URL>`（优先读 `QAPI_PUBLIC_URL`，否则读 **`/data/.qapi_public_url`**） | `QAPI_API_KEY`（或 **`/data/.qapi_api_key`**）；模型别名 `qwen4-35b-a3b-ud-q4_k_xl` | `/opt/sglang-venv/bin/python /opt/sglang_a100/verify_qapi_public.py` |
| **Node 级 `nsys` 性能诊断** | 输出 `/opt/logs/nsys_v11_1_<TAG>.txt` | 自动启用 `PROFILE_CUDA_GRAPH=1`（`--enable-profile-cuda-graph`） | `TAG=a1_nomtp ALG=none MODE=launch_and_capture bash /opt/sglang_a100/profile_nsys_v11_1.sh` |

---

## 2. Pod SSH 与 Cloudflare 具名隧道凭证路径（全在 `/data` 持久盘）

- **SSH Alias / 主机名**：`<POD>`（经 `cloudflared` TCP-over-HTTP/2 隧道）
- **Root 密码文件**：`/data/.ssh_root_pw`（`start_a100_named_tunnel.sh` 自动读取并 `chpasswd`，若不存在则生成随机密码落盘）
- **SSH 公钥导入文件**：**`/data/.ssh_authorized_keys`**（每行一个公钥；脚本启动时去重追加至 `/root/.ssh/authorized_keys`，脚本自身不内嵌任何个人公钥）
- **Cloudflare 具名隧道 Token 文件位置**（不硬编码）：
  1. `/data/.cf_token`
  2. `/data/scripts/control_tunnel.token`
- **隧道域名显示标识**：`CF_TUNNEL_DOMAIN` 环境变量（仅作日志展示）
- **Cloudflare 隧道二进制备份**：`/data/cloudflared`（运行 `--protocol http2` 走 TCP 443）
- **隧道与 SSH 重建脚本**：`/opt/sglang_a100/start_a100_named_tunnel.sh`

首次在 Pod 初始化以上脱敏文件示例：
```bash
echo "https://<YOUR_PUBLIC_API_URL>" > /data/.qapi_public_url
echo "<YOUR_QAPI_KEY>"               > /data/.qapi_api_key
cat /root/.ssh/authorized_keys     >> /data/.ssh_authorized_keys
chmod 600 /data/.qapi_api_key /data/.ssh_authorized_keys /data/.sglang_admin_key
```

---

## 3. 模型权重、官方 `e45bb95` MTP 更新与下载镜像

| 资产 | 仓库 / 本地路径 | 备注 |
|---|---|---|
| **主底座模型（W8A8 INT8）** | HF Repo: **`Avesed/Qwen4-35B-A3B-INT8-W8A8`** | 磁盘约 `61.02 GB`；20 个分片（含旧版 MTP） |
| **官方 `main` 最新 MTP 热更新** | HF Repo: **`Qwen/Qwen4-35B-A3B`** commit **`c93e56b88723044caa5fb44d752795e41f7a0cc8`** | `2026-12-08 06:25 UTC`（`e45bb95` 为前一提交）。`--dry-run` 对比本地/远端 `mtp.*` 逐张量 SHA256（一致则跳过 A/B）；回执记录下载分片 SHA256，可 `--rollback`；换后必测 accept length、A2 并过 `verify_mtp_equiv`：<br>`python /opt/sglang_a100/update_mtp_weights_v11_1.py --dry-run` |
| **HF 访问镜像 / 可选 Token** | `QWEN4_HF_MIRROR=https://hf-mirror.com` | Token 读 `HF_TOKEN` 或 `/data/.hf_token`；低内存下载：`fast_fetch_model.py`（`posix_fadvise`） |
| **本地原始模型目录** | `/opt/models/qwen4-int8-w8a8` | 未展开 Loop 虚拟层 |
| **Loop K=2 部署目录** | `/opt/models/qwen4-int8-loop2` | 40 物理层（12+16+12）展开 56 虚拟层（12+16×2+12） |
| **LoopUS K=2 适配器** | `/opt/sglang-loopus/adapter/loopus_adapter.pt` (`131,738,915 B`) | 环境变量 `SGLANG_QWEN4_LOOPUS_CKPT` 必指此处 |
| **可选社区 4-bit 扩容权重** | `Brian6145/Qwen4-35B-A3B-AWQ-INT4` (~43 GB) | 仅作高并发/2M **显存扩容**候选（Loop+AWQ 需重过 16/16 质量门） |

---

## 4. 环境工具路径、持久化目录与一键恢复

- **Python 虚拟环境**：`/opt/sglang-venv/bin/python`（Python `3.11`）
- **CUDA 工具链**：`CUDA_HOME=/usr/local/cuda-12.8`，`/usr/local/cuda-12.8/bin/nvcc`（`sm_80`）
- **自研 `.so`**：`/opt/qwen4_sm80_ops_v11.so`（同步软链 `v10.so` / `v8.so` / `v6.so`）
- **持久化工作目录 (`/data`，30 GB 持久卷，重置不丢)**：
  - `/data/humming_cache/` — Humming NVRTC JIT 编译缓存（`HUMMING_CACHE_DIR`）
  - `/data/control/v11_moe_routing.json` — `probe_humming_sm80.py` 生成的按 M 最优后端路由表
  - `/data/a100_qwen4_snapshot/` — 完整环境+真 FA2+V11.1 补丁+适配器备份（`bash /opt/sglang_a100/snapshot_to_data.sh`）
- **容器被重置后 `<60s` 一键恢复**：
  ```bash
  bash /data/a100_qwen4_snapshot/bootstrap_from_data.sh
  ```
- **核心日志与 Trace 输出目录 (`/opt/logs`, `/tmp/sgl_prof`)**：
  - 启动日志：`/opt/logs/sglang_<TAG>.log`
  - Profiler Trace：`/tmp/sgl_prof`（含启用 `PROFILE_CUDA_GRAPH=1` 时的 `graph_capture_profile/`）
  - `nsys` 摘要：`/opt/logs/nsys_v11_1_<TAG>.txt`
  - 探针与基准：`/opt/logs/probe_humming_sm80.json`、`/opt/logs/bench_v11_1_final.json`
