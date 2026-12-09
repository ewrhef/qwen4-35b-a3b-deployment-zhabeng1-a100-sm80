# restore/ — 无 GPU 也能跑的验证件

这台机器没有 GPU，所以 GPU 那一侧验不了。但 qapi（用户直接摸到的那一层）是纯 Go 二进制，可以用假引擎在 CPU 上完整验。

## 用法

```bash
cd /home/<USER>/zbs/restore
bash verify_qapi.sh
```

输出 16 项 PASS/FAIL，最后一行 `QAPI_CONTRACT_OK` 或 `QAPI_CONTRACT_FAIL`。

## 它验什么

- `/healthz` 200、`/v1/models` 广播 coder390 + 524288
- 品牌只加一条 system，不动用户消息
- SSE gzip、`data: [DONE]`、reasoning_content 与 content 分离
- 3s 等待提示（`wait-notice-after`）带品牌注入
- `notice-pad-bytes=1400` 把首帧撑到 1635 字节（`<!--…-->` 填充）
- `pool-guard` 对超池 prompt 返回 400 且不转发

## 它顺带暴露的依赖面

qapi 需要引擎提供：`GET /health`、`GET /get_server_info`（取 `max_total_num_tokens`）、`POST /tokenize`。
换 SGLang 版本或换模型时，这三个端点必须还在，否则 pool-guard 会退化成字符估算（fail-open）。

## 已知不同步

现役二进制（`../handover/kit/qapi_zh.linux-amd64`，10-26）打的是 `/v1/chat/completions/render`；
磁盘源码（`../qapi/main_zh.go`，10-27）已改成 `/tokenize`。**源码 build 出来 ≠ 现役二进制。**
重建设生产前，先决定用哪个版本，别混用。

## 文件

| 文件 | 说明 |
|---|---|
| `verify_qapi.sh` | 契约测试主脚本 |
| `mock_upstream.py` | 假 SGLang 引擎；`MOCK_DELAY` 模拟首 token 延迟，`MOCK_POOL` 改池大小 |
| `diag.sh` | 单项诊断（等待提示 / pool-guard） |
