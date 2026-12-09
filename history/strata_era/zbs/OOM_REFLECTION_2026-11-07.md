# OOM 事故反思与防复发方案（2026-11-07）

## 0. 结论

- 这次 OOM 是我在生产 Pod 上全核编译 Strata 导致的容器内存 OOM，不是 GPU 显存 OOM。
- 后果是**全 Pod 重建，/opt 全部丢失**；不是“重启服务”能恢复。
- 我不能承诺“绝对永不 OOM”，但可以把 OOM 限制在**构建子 cgroup**，让它杀不到生产服务；同时让关键数据永远有第二副本。
- 如果重要的唯一数据没有备份就丢了，**没有任何技术能恢复**；唯一解法是事前 3-2-1。

## 1. 事故事实

- 构建命令：packaging/build_cuda_linux.sh
- 脚本内：cmake --build ... -j "$(nproc)"
- 编译目标：174 个 CUDA/C++ 目标
- 容器 cgroup：16GiB，无 swap（历史记录多次确认）
- 当时仍在跑 llama/qapi，GPU 占用约 79GB
- 结果：cgroup OOM → OOM killer 杀编译进程，并连 cloudflared/qapi/llama 一起杀 → 公网/控制 530/1033 → 平台全 Pod 重建
- 历史同类记录：
  - HANDOVER_FINAL.md：生产已不存在，/opt 随容器丢失
  - handover/OPS.md:376-377：OOM killer 连 cloudflared/sshd 一起杀，容器被回收
  - handover/POSTMORTEM_2026-10-26.md:16-18：引擎/qapi/cloudflared 全部被杀，/opt 丢失
- 这不是第一次：handover/FAILURES.md 记录 OOM 类 14 条、容器回收 5 次。

## 2. 根因

1. 在**生产容器**内编译，编译和推理共享 16GiB cgroup；
2. 使用 -j nproc 全核并行，没有限制并行度；
3. 没有嵌套 cgroup/内存上限，编译峰值直接打到容器上限；
4. 没有 earlyoom/oom_score_adj 保护 cloudflared/qapi/llama；
5. 没有构建前检查 memory.max/memory.current/memory.events；
6. 把 /opt 当成了可靠存储，63GB 模型和构建产物没有第二副本。

## 3. 能不能以后不再 OOM

**不能承诺绝对零 OOM；能承诺的是：构建 OOM 不再波及生产，关键数据永远有副本。**

硬措施（按优先级）：

### A. 构建隔离（最重要）

- 首选：**独立构建机**（内存 >= 32-64GB），编完只拷贝二进制到生产 Pod；
- 次选：生产 Pod 上构建时，先停 llama/qapi/cloudflared，只保留 SSH/控制；
- 再次：把构建放进**嵌套 cgroup**，设置 MemoryMax=8G、MemorySwapMax=0；
  - 构建 OOM 只杀构建 cgroup，不杀生产；
  - 需要 cgroup v2 委派；没有 systemd 时用系统级 cgroup 目录或 prlimit/ulimit。

### B. 限制编译并行

- 构建脚本硬编码 -j "$(nproc)"，必须改成 -j 1 或 -j 2；
- 外层再套 nice -n 19；
- 任何 CUDA 编译都不允许和推理同时跑；
- 如果只能用生产 Pod：-j1，并在另一个终端盯 memory.current。

### C. 内存保护

- 构建前检查：
  cat /sys/fs/cgroup/memory.max
  cat /sys/fs/cgroup/memory.current
  cat /sys/fs/cgroup/memory.events
- 给 cloudflared/qapi/llama 设置 oom_score_adj=-1000（需要权限），让 OOM 优先杀编译进程；
- 配 earlyoom/systemd-oomd，阈值例如 85%，只杀最大内存进程；
- 不用轮询式“护栏”等 OOM 前才动作；必须硬限制。

### D. 构建前检查清单

1. cgroup 上限和当前 anon/文件缓存；
2. 是否还有推理服务在跑；
3. 并行度是否 <=2；
4. 是否有嵌套 cgroup/ulimit；
5. 构建日志和内存采样是否已开；
6. 关键产物是否有第二副本；
7. 失败回滚路径是否明确。

## 4. 数据可靠性：/opt 跑最快的，/data 备份重要的

用户规则（历史已多次强调）：

- /opt 是运行盘，硬盘速度最快，模型、引擎、qapi、构建/运行目录都允许且优先放 /opt；
- 重要的小文件必须在 /data 备份；
- /data 只有 30G，装不下 83.86GB 模型；模型不能整份备份到 /data，按“可复现资产”处理。

数据分级：

- A 类：唯一且重要的小文件（配置、启动脚本、qapi 源码/补丁、验收记录、checksum、manifest、下载脚本）
  - /opt 运行用 + /data 备份 + 本地控制机/远程 Git，至少 3 份；
- B 类：昂贵但可复现（模型权重 83.86GB、Strata 资产）
  - 主副本放 /opt（最快）；/data 放 manifest、sha256、下载脚本、来源 URL；
  - 丢失后按 manifest 从 HF 镜像重下并校验，不把 83GB 塞进 30G 的 /data；
- C 类：可重建（构建目录、二进制）
  - /opt 构建/运行；编完把二进制、BUILD.json、版本信息复制到 /data 或本地；源码/commit/构建命令记入文档。

规则：

- 允许 /opt 当**运行和模型主副本**，因为它最快；
- 不允许“唯一重要文件只在 /opt”且没有 /data/本地副本；
- 模型这种超大资产靠 manifest + HF 源恢复，不靠 /data 整份拷贝；
- 任何高风险操作（全核编译、量化、profiler、批量转换）前先做 manifest + 重要文件备份；
- 备份必须验证可恢复，不是只看文件存在；
- 重要产物写 checksum，恢复后校验。

## 5. 如果重要数据已经丢了怎么办

1. 立刻停止写入，不要覆盖现场；
2. 列清单：丢了什么、哪些有副本、哪些可重下/重建；
3. 从本地控制机、/data、HF、远程 Git 逐项恢复；
4. 模型从 HF 镜像重下，按 manifest 校验；
5. 配置/脚本从本地和 Git 恢复；
6. 构建产物重编；
7. 如果没有第二副本且源不可重下：**数据不可恢复**，只能如实报告并重建。

这就是为什么事前备份是唯一答案。

## 6. 这次恢复顺序

1. 新 Pod，确认 cgroup/磁盘/GPU；
2. 先恢复 cloudflared/control；
3. 下载 SC117 IQ3_S（83.86GB，hf-mirror）+ mmproj + MTP；
4. 低并行重建 llama.cpp b12144 sm80；
5. 恢复 qapi/512K/4槽/MTP4；
6. 生产恢复后再做 Strata，构建放独立机或 -j1 严格限内存；
7. Strata 编译前先停推理，编完产物立即备份。

## 7. 我对这次事故的责任

- 我明知道 16GiB cgroup 的历史 OOM，还在生产 Pod 上用 -j nproc；
- 我没有先停推理，没有嵌套 cgroup，没有 earlyoom；
- 我把 /opt 当成了可靠存储，没有给模型/构建产物做第二副本；
- 这不是“意外”，是流程错误。

以后不允许：
- 在生产容器全核编译；
- 无内存上限跑 CUDA 构建；
- 把 /opt 当唯一副本；
- 出事后再用“重启就好”解释。