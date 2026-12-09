# ZB1_ITER_01 v1.2 final（公开镜像）

这是 ZB1 第 1 轮迭代的 v1.2 最终包。执行前请先读：

**`FINAL_HANDOFF_1_2.md`** —— 总控 AI 最后一次更新，定义了换包、插入任务、判定规则、T28 上线自查和结果模板。

## 快速校验

```bash
sha256sum -c MANIFEST.sha256 --quiet && echo MIRROR_OK
```

## 注意

- 本镜像移除了 `data/corpus.txt`，并用你自己的语料重建（见 `data/README.md`，若存在）。
- 网关域名与个人路径已脱敏，QAPI 源码中的默认域名也已被替换；上 Pod 前请改回你自己的域名。
- 原包 sha256：`5bd5bd38…`，详见 `PACKAGE_PROVENANCE.md`。
- 运行时验收（T00–T31、T28 浸泡）必须在 A100 Pod 上按交接书执行；本仓库不包含权重和凭据。
