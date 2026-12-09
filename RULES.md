# RULES —— 硬纪律（违反任何一条，本轮作废）

## A. 防 OOM（最高优先级）
1. Pod 主机内存是 **cgroup 16GiB，swap=0**。只看 `/sys/fs/cgroup/memory.stat` 里的 `anon` 和 `memory.events` 里的 `oom_kill`，**不要看 `memory.current`**（它包含 page cache）。
2. **OOM 的后果是平台回收整个容器，`/opt` 全部清空**（176GB 环境加模型，恢复要几小时，算力按小时计费）。`/data`（30GB JuiceFS）会保留。
3. 必须一直开着迭代包里的守护脚本：`anon > 13GiB` 或 GPU 空闲显存 < 1GiB 时，**只杀压测客户端**，绝不杀引擎、sshd、cloudflared。
4. **不在 Pod 上做并行编译**：nvcc、FA2、Humming JIT 一律 `MAX_JOBS≤2`，`.so` 优先在包里预编译好。
5. 加载模型一律 `--model-loader-extra-config '{"enable_multithread_load": false}'`。
6. **显存余量低于 6GB 时禁止跑全量并发压测**（1M+MTP 余量 1.2GB 时跑压测，就是 12/08 整机重建的原因）。
7. 下载、编译、推理三者不能同时进行。

## B. 生产保护
8. 停生产每次不超过 3 分钟，并且自动恢复。重启引擎前先确认 QAPI `inflight=0`。
9. 每次重启前清理残留进程并确认 GPU 显存 <1000MiB。**不要用 `pkill -f sglang`**，它会把执行命令的 shell 自己也杀掉。按 `/proc/*/cmdline` 精确匹配 PID。
10. 不杀 sshd、cloudflared 和控制隧道（`1932ed98…`）。
11. 长任务一律 `setsid nohup … < /dev/null &`，然后用短命令轮询，避免 SSH 断开导致任务中断。

## C. 执行 agent 的边界
12. 只执行迭代包。**不改包里的代码、测试、阈值、启动参数**。
13. 报错原样记录：命令、完整输出、时间点、`nvidia-smi`、anon。然后按 MISSION 里写的失败处理执行，通常是回滚并继续下一步，不要自己修。
14. 交回原始 JSON 和日志，不交“总结性结论”。结论由总控 AI 下。
15. 跑脚本前先校验 sha256，不一致就停止。
16. 所有结果写到 `/data/zb1/results/ITER_NN/`，本轮结束后打包成回执包。不要写在 `/opt/logs` 下，那里会随容器重建丢失。

## D. 测量纪律
17. 速度一律用基础包 `scripts/` 里的统一测速脚本；同一会话内**基线和新配置交替跑**，每项至少 3 次取中位数，先预热。
18. 口径必须标注：接口（chat 或 generate）、是否思考、输入类型（real 或 syn）、输入长度、输出长度、并发数、MTP 参数。
19. 所有成绩都记录。没有“性能门”，但不能挑着报。

## E. 凭据
20. 凭据只放在 `ACCESS/` 或 Pod 的 `/data/`，不打印到日志、聊天或报告里。查看进程时不要打印 cloudflared 的 args，里面带 token。
