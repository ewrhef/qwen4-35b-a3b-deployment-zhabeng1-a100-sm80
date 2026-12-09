# V11 新执行 Agent 现场入口、地址、密钥文件、模型镜像与恢复速查手册

> **给全新接手执行 Agent 的一页纸速查表**。注意：具体密码/Token 原文严禁硬编码进脚本，全部存储在 Pod 持久化目录 `/data/` 下；本文列出所有 **端点 URL、端口、默认测试密钥、持久化凭证路径、SSH/隧道恢复方法与模型仓库地址**。

---

## 1. 服务端点、网关与接口地址

| 服务组件 | 监听 / 访问地址 | 认证 Key / 默认环境变量 | 启动与验证脚本 |
|---|---|---|---|
| **SGLang 推理后端 (本地)** | `http://127.0.0.1:30000` | Profiler 管理接口鉴权：`SGLANG_ADMIN_API_KEY`（默认 `profkey123`，`Bearer profkey123`） | `bash /opt/sglang_a100/serve_v11_humming_prod.sh` |
| **QAPI 网关二进制** | `/opt/qapi_zh.new` → `http://127.0.0.1:18080`（上游转发到 `127.0.0.1:30000`） | 无 | `bash /opt/sglang_a100/start_qapi.sh` |
| **公网 API 主域名 (HTTPS)** | **`https://<GATEWAY_HOST>`**（经 Cloudflare 具名隧道暴露 `18080`） | `QAPI_API_KEY`（测试脚本默认 `sk-qapi`，可按 Pod 实际网关配置覆盖）；模型别名 `qwen4-35b-a3b-ud-q4_k_xl` | `/opt/sglang-venv/bin/python /opt/sglang_a100/verify_qapi_public.py` |
| **QAPI 健康接口** | `https://<GATEWAY_HOST>/readyz` 与 `/v1/models` | 同上 | `MIN_POOL=1048576` |

> **V11 网关并发提示**：`start_qapi.sh` 默认已将 `-max-slots` 从旧版 `1` 改为 `${QAPI_MAX_SLOTS:-16}`（匹配 SGLang `MRR=16`）。若要单槽严格排队测试可设 `QAPI_MAX_SLOTS=1`。

---

## 2. Pod SSH 与 Cloudflare 具名隧道凭证路径（在 `/data` 持久盘）

- **SSH Alias / 主机名**：`<POD>`（经 `cloudflared` TCP-over-HTTP/2 隧道）
- **Root 密码文件（自动生成并持久保存）**：`/data/.ssh_root_pw`（`start_a100_named_tunnel.sh` 启动时自动读取并调用 `chpasswd`）
- **SSH 公钥文件**：`/root/.ssh/authorized_keys`（含桌面机 `dlamd@desktop-8pdq8ud` 与控制端 `<USER>@spacebunny-tg` ed25519 公钥）
- **Cloudflare 具名隧道 (`example.com`) Token 文件位置**（按优先级读取，不硬编码）：
  1. `/data/.cf_token`
  2. `/data/scripts/control_tunnel.token`
- **Cloudflare 隧道二进制备份**：`/data/cloudflared`（复制至 `/usr/local/bin/cloudflared`，运行加 `--protocol http2` 走 TCP 443）
- **隧道与 SSH 重建脚本**：`/opt/sglang_a100/start_a100_named_tunnel.sh`

---

## 3. 模型权重、LoopUS 适配器与下载镜像

| 资产 | 仓库 / 本地路径 | 备注 |
|---|---|---|
| **主底座模型（W8A8 INT8）** | HF Repo: **`Avesed/Qwen4-35B-A3B-INT8-W8A8`** | 磁盘约 `61.02 GB`；20 个分片 |
| **国内高速下载镜像** | `QWEN4_HF_MIRROR=https://hf-mirror.com` | `/opt/sglang-venv/bin/python /opt/sglang_a100/fast_fetch_model.py`（6 线程 + `posix_fadvise`，不爆 16 GiB 容器内存） |
| **本地原始模型目录** | `/opt/models/qwen4-int8-w8a8` | 未展开 Loop 虚拟层 |
| **Loop K=2 部署目录** | `/opt/models/qwen4-int8-loop2` | 由 `prepare_int8_model.py` + `prepare_loop_model.py --k 2 --start 12 --end 27` 生成；必带 `chat_template.jinja` 软链 |
| **LoopUS K=2 适配器** | `/opt/sglang-loopus/adapter/loopus_adapter.pt` (`131,738,915 B`) | 环境变量 `SGLANG_QWEN4_LOOPUS_CKPT` 必指此处 |
| **可选社区 4-bit 权重** | `Brian6145/Qwen4-35B-A3B-AWQ-INT4` (~43 GB) | 仅当 `w4a8` 原地转换质量未过 16/16 且 `df -h` 有 ≥48 GB 空间时考虑 |

---

## 4. 环境工具路径、持久化目录与一键恢复

- **Python 虚拟环境**：`/opt/sglang-venv/bin/python`（Python `3.11`）
- **CUDA 工具链**：`CUDA_HOME=/usr/local/cuda-12.8`，`/usr/local/cuda-12.8/bin/nvcc`（`sm_80`）
- **自研与 V11 `.so`**：`/opt/qwen4_sm80_ops_v11.so`（软链兼容 `/opt/qwen4_sm80_ops_v10.so` 与 `v8.so`）
- **持久化工作目录 (`/data`，30 GB 持久卷，重置不丢)**：
  - `/data/humming_cache/` — Humming NVRTC JIT 编译缓存（`HUMMING_CACHE_DIR`）
  - `/data/control/v11_moe_routing.json` — `probe_humming_sm80.py` 生成的按 M 最优后端路由表
  - `/data/a100_qwen4_snapshot/` — 完整环境+真 FA2+V11 补丁+适配器备份（`bash /opt/sglang_a100/snapshot_to_data.sh`）
- **容器被重置后 `<60s` 一键无痛恢复**：
  ```bash
  bash /data/a100_qwen4_snapshot/bootstrap_from_data.sh
  ```
- **核心日志与 Trace 输出目录 (`/opt/logs`, `/tmp/sgl_prof`)**：
  - 启动日志：`/opt/logs/sglang_<TAG>.log`
  - Profiler Trace：`/tmp/sgl_prof`（`diag_v11_profiler.py --profile` 只认新生成 trace）
  - 探针结果：`/opt/logs/probe_humming_sm80.json` 与 `/data/control/v11_moe_routing.json`
  - 网关日志：`/opt/logs/qapi.log`
