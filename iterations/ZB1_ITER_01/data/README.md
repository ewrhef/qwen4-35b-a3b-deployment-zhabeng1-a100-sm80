# 关于 `corpus.txt`

原始迭代包里的 `data/corpus.txt`（约 9.6 MB）是一份由第三方项目代码、日志和路径拼接而成的测试语料，包含其他项目的用户名和目录结构，**不适合公开分发**，因此已从本仓库移除。

需要复现 `bench_zb1.py` / KL 检查时，请自己构建等价语料：

- 要求：纯文本、UTF-8、总 token 数 **> 1,100,000**（用生产模型 tokenizer 计）；
- 建议混合：中文技术文档、Python/CUDA/Go 代码、长文问答、真实业务文本；
- 构建命令：

  ```bash
  TOKENIZER=/opt/models/qwen4-int8-loop2 python bin/build_corpus.py
  ```

  脚本会生成 `/data/zb1/cache/corpus_ids.npy`，bench 和 KL 工具共用。

注意：换语料后历史绝对分数不可直接比较，请同时报告语料规模与 tokenizer。
