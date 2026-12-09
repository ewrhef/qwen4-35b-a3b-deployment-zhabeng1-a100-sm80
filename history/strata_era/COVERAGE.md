# 覆盖范围（COVERAGE）· 2026-12-06 23:5x 修订

> 原则：**能装的都装**；装不下的**逐文件列清单**（`INVENTORY_home_2026-12-06.tsv`，32.8 万行，含 packed=YES/PARTIAL/NO）。

## 100% 在包内
`zbs/`（工作区全量）· `~/.dsh/`（含 204 个会话日志）· `~/.ssh/` · `~/.cloudflared/` · 家目录顶层 34 个文件

## 本次新增（extra_home/）
`.config`、`.skillhub`、`.pki`、`data`、`qoder2api-hub`、`qwen32b-relay`、`rubik-observatory`、`snowluma-docker`、`e2e-voice`、`cve-audit`、`stxiaohuanxiong`、`astrbot`（配置 + `data/*.json/db`，**不含** `data/temp` 976 M）、`.hermes`（配置/日志/cache，**不含** `hermes-agent` 962 M 与 `bin` 86 M）、`测试`、`闲聊`、`voice-clone`、`opencode2api`、`downloads`、`bin`、`.cua-driver`、`.qoder`（配置/日志，**不含** `bin` 201 M）、`tools`（`index.mjs`+config，**不含** go/node 工具链 357 M）、systemd user units、`crontab.<USER>.txt`

## 未入包（可重建，清单可查）
`.cache` 3.7 G（pip/uv/playwright/puppeteer 缓存）· `.local` 1.5 G（用户级安装）· `.npm` 324 M · `go-cache` 141 M · `go` 213 M · `toolchain` 297 M · `astrbot/data/temp` 976 M（临时媒体）· `.hermes/hermes-agent` 962 M（依赖）· `.hermes/bin` 86 M · `.qoder/bin` 201 M · `proxy` 的 sing-box 二进制 197 M · `tools` 的 go/node 357 M

## 明确不在包内
pod 的 `/opt`、`/data`（按用户指令只写 `04_pod接手手册.md`，不连不传不动）；控制机 `/opt/lightvela/dsh`（DSH 安装本体，可重装）

## 补齐方法
```bash
tar -czf ~/xxx.tar.gz -C ~ .cache      # 需要哪个目录就单独打
```
