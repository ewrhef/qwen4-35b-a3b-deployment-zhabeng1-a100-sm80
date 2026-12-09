# ZB1_ITER_01 v1.2 —— 收口修复版（2026-12-10，总控 AI）

v1.2 不加新功能。目标：把历史上做过、但没生效或起不来的魔改，凡是根因已经在**生产真实源码**上确认的，全部修通；根因还不清楚的，只补取证，不瞎改。
所有源码改动都在 `patches/zb12_patch.py`：逐字匹配 12/09 从 Pod 拉回的真实文件，原文不是恰好出现 1 次就整项放弃；改前备份为 `.bak.zb12_<名>`，改后做语法检查，失败自动还原，可用 `--revert` 一键还原。已在生产文件的副本上演练过：打补丁、重复打（幂等）、还原，还原后逐字节一致。**仍然没有在 A100 上跑过。**

## 修了什么
| # | 问题 | 根因（A 级，看过源码/报错原文） | 修法 | 影响 |
|---|---|---|---|---|
| R1 | **生产 bug：QSA pending ring 步长不一致** | pool / metadata / qsa_indexer / graph_metadata 是 V10 ring 版（每请求 16 槽），`qwen_sparse_attn_backend.py` 被 V6 补丁覆盖回旧版，4 个调用点没传 `ring_size`，按 4 槽算。eager 路径（prefill、多轮 extend）和 CUDA graph 路径读写的不是同一批槽位：每次 prefill 后第一个压缩组的索引 key 用错成员；并发时请求 r 的 4 步长槽位和请求 r/4 的 16 步长区域重叠、互相覆盖 | 4 处补传 `self.token_to_kv_pool.qsa_pending_ring_size`（与 V10 原版一致） | **生产常驻改动**。可能是“偶尔降智”的来源之一，长上下文、多轮、高并发时更明显 |
| R2 | draft>4 起不来（s4d5/s5d6/s6d7） | 生产 backend 里没有 V11.1 的 wide-draft 闸门，`draft_tokens > 4` 一律报错 | 移植 V11.1 闸门：`QWEN4_QSA_ALLOW_WIDE_DRAFT=1` 且 ring ≥ draft+4 才放行（ring=16 → draft≤12）。三个档已加上该变量 | 默认关，只在这三个档开 |
| R3 | tokmap16k/32k 起不来 `size of scales_b is not matched` | TIER≥1 把 target lm_head 原地量化成 INT8（248320 行各一个 scale）；FR-Spec 只按热词把 weight 裁成 16K/32K 行，scale 没裁 | INT8 时按热词行把 weight 和 scale 一起取出，反量化成 BF16 交给草稿（64/128MB）；草稿 head 和 target 是同一个对象时直接报错 | 只在 tokmap 档生效 |
| R4 | w4a8 起不来 `qwen4_sm80_ops_v5.so: cannot open` | Pod 12/08 重建后 v5.so 丢了，代码写死要它 | `apply.sh w4a8so` 用历史原版 `qwen4_sm80_ops_v5.cu`（3 份副本 sha 一致 5b5e49f7…）按当年命令重编，并检查 3 个导出符号 | 只在 w4a8 档生效 |
| R5 | w4a8 档必判 NOT_ACTIVE | v1.1 要求的 `[ZB1-ACTIVE] w4a8` 源码里从不打印（**我的 bug**） | 改成 FORBID “pack failed”/“cannot open shared object” | |
| R6 | Humming `gemm_type must be specify for MoE GEMM` | humming-kernels 0.1.20 的 MoE 前向要求 gemm_type，原代码只在构造时传 | 前向签名有 gemm_type 就传 `indexed`；没有就先调，报错提到 gemm_type 再带上重试，并把真实签名写进日志 | 只在 humming 档 |
| R7 | plefile 起不来 | ①v1.1 只写了 `--ple-offload-backend file`，没开 `--ple-offload-embedding`、没指定目录（**我的 bug**）②file 后端要求 GPU 能读 pageable 内存（CUDA 属性 88），不满足加载时就拒绝 | 补全参数，表放 `/opt/zb1_ple`（本地 NVMe，不能放 /data 网络盘）；启动前先跑 `bin/ple_probe.py` 记录属性 88 | 属性 88=0 就是硬件/驱动不支持，判真死；Pod 只有 16GiB 内存装不下 20.5GB 表，就算能起，按“不许掉速”也大概率不过 |
| R8 | k2s3d6 起不来 | 树形草稿（topk=2）和 replayssm、QSA target verify 都不兼容，只支持链式 | **判死，不再跑** | |

## 没修的（根因不清楚，这一轮只取证）
- **T10 dp4a**：补了头文件后仍 FAILED，我手上没有报错原文。必须交回 `patches_applied/dp4a.txt` 全文和自检输出。
- **T11 HC v2**：能编、自检过，但 LOSS（比旧 kernel 慢）。不上线，需要 T25 的逐 kernel 耗时拆解再优化。
- **T04/T09/T17 真 FA2**：等 C++20 版编译结果。
- **T07 tokenizer**：等 first_diff。

## 执行顺序（T25 跑完后插入，然后再 T27→T28→T29）
```bash
Z=/data/zb1/ITER_01; R=/data/zb1/results/ITER_01; PY=/opt/sglang-venv/bin/python
# 0) 换包：解到临时目录，sha256sum -c MANIFEST.sha256 全过再替换；旧包留作 /data/zb1/ITER_01_old_v11
# 1) R1/R2：生产 bug 修复（常驻），然后重建基线
bash $Z/patches/apply.sh zb12ring                         # 必须看到 ZB12RING_APPLIED
cp -r $R/runs/base $R/runs/base_pre_zb12                    # 旧基线留档，不删
bash $Z/bin/eval_profile.sh base full && bash $Z/bin/rekl.sh
grep -c "ZB1-ACTIVE\] zb12ring" $R/runs/base/server.log    # 必须 ≥1
#    base 起不来 → $PY $Z/patches/zb12_patch.py ring --revert，再 eval_profile.sh base full，记 diag/zb12ring.md，后面 2) 跳过
# 2) T19 重跑
for t in s4d5 s5d6 s6d7; do bash $Z/bin/eval_profile.sh $t quick; done      # 然后 end T19 DONE --attempts 2
# 3) T18 重跑
bash $Z/patches/apply.sh tokmaphead && for t in tokmap16k tokmap32k; do bash $Z/bin/eval_profile.sh $t quick; done   # end T18
# 4) T16 重跑
bash $Z/patches/apply.sh w4a8so && bash $Z/bin/eval_profile.sh w4a8 quick   # end T16
# 5) T15 重跑
bash $Z/patches/apply.sh humming && bash $Z/bin/eval_profile.sh humming quick   # 自检不过就 FAILED，附 patches_applied/humming.txt
# 6) T21 重跑
bash $Z/bin/eval_profile.sh plefile full          # 先看 diag/ple_probe.json 的 attr88；=0 时 BROKEN 是硬件原因，notes 写明
# 7) T10 只取证：patches_applied/dp4a.txt 全文进结果包
```
预计 2–2.5 小时。所有 `.bak.zb12_*` 备份和 `diag/` 一律进结果包。

## 对结果判读的影响
- R1 改的是生产常驻代码，所以 **1) 之后的 base 是新基线**，T28 的 final 和它比。1) 之前的各档数据是在有 bug 的底座上测的，照常保留，但要对照 `runs/base_pre_zb12` 看。
- 新旧 base 的 selfcons（decode 与 prefill 两条路径的一致率）和 dNLL 是 R1 有没有效果的直接证据：一致率应持平或升高。
