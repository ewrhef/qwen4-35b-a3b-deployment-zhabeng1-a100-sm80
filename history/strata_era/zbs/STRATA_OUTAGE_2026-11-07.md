# Strata 部署事故与低影响构建（2026-11-07）

## 事故

- 全核 cmake 构建（-j nproc）把 Pod 压垮；
- qapi/control 均为 530，Cloudflare tunnel 连接数为 0；
- 当前无远程入口，需要云控制台重启 Pod。

## 恢复顺序

1. 云控制台重启/重开 Pod；
2. 恢复 llama/qapi：/opt/iq3s/scripts/boot_sc117.sh，再启动 watchdog；
3. 确认 llama/qapi 200，再继续构建。

## 低影响构建

- 构建脚本硬编码 -j nproc，必须改小；
- 使用 /home/<USER>/zbs/strata_build_lowimpact.sh；
- 它会把 -j nproc 改成 -j 4，并用 nice -n 19；
- 不要在全核构建时保留 llama/qapi 在线；
- build-cuda12 已配置成功，可增量续编；
- 日志 /opt/iq3s/logs/strata_build.log。

## 教训

- 编译类任务必须限制并行度、nice；
- 不能把线上推理和全核 CUDA 编译混在一起；
- 构建前先确认有可用控制通道和回滚。
