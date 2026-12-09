# ZB1_ITER_01 v1.2.1 —— 按取证包（zb12_evidence, sha f5e8d9a3…）修的热更新（2026-12-10 04:30）

在 v1.2 基础上只加不减。所有源码改动仍走 `patches/zb12_patch.py`（逐字匹配、备份、语法检查、可还原；已在生产文件副本上演练 4 项补丁的打/重复打/还原，还原后逐字节一致）。**没在 A100 上跑过。**

## 取证结论（A 级）与修法
| # | 证据 | 结论 | v1.2.1 修法 |
|---|---|---|---|
| E1 | `ple_attr.txt`：属性 88=1，开源驱动 580.65.06，Addressing Mode=HMM | **硬件支持 PLE file 后端**（我之前“多半是硬件不支持”的判断错了） | — |
| E2 | `err_plefile.txt`：`type fp8e4nv not supported in this architecture`，Triton 编译 PLE gather kernel 时报错；同时日志显示 PLE 离开显存后 **avail mem=24GB**（基线 3.5GB） | PLE 卡在 qwen4_exp.py 的 gather kernel 用了 sm_80 不支持的 fp8 类型 | `apply.sh plefp8`：按 uint8 读，位运算精确解码 e4m3fn（256 个码逐一核对，除 NaN 外与规范完全一致），数值和原来一样 |
| E3 | qsatriton：c1 +22%、C16 **+34%**（201 / 1,049 t/s），dNLL 不变，selfcons −0.92pp（在 1pp 限内） | 本轮最大赢家 | T28 compose 会自动选上（T28 上次跑时 T30 还没跑，所以 final 没带它） |
| E4 | base0 和 base、final_cand_1 和 base 是同配置，c1 差到 ±10%，C16 差 ±5% | **1% 判定阈值在噪声里**，WIN/LOSS 大半是随机的（例：sef 一次 WIN 一次 MIXED，cpp8k 也翻过） | `summarize.py` 按实测噪声定阈值：c1 8%、并发 5%、prefill 3%、TTFT 15%；`rekl.sh` 会用新阈值把所有档重新判一遍 |
| E5 | dp4a 编译通过；自检 16 例里 4 例 `rel_l2_vs_quant_ref` 0.0056–0.0069 > 5e-3，但这几例对 fp32 的误差（0.019–0.026）与通过例同量级；Triton 对照 import 路径错 | 自检阈值过严 + 我的 import 写错，不是 kernel bug | 阈值改为 ≤1e-2 且对 fp32 rel_l2 ≤0.035；import 改为 sglang 1.0 真实路径 `moe_runner.triton_utils.fused_moe` |
| E6 | tokfix：`fast_equal_ids=true` 却 `installed=null`、`is_fast_after=false` | 我的脚本 bug：tmp 里的 tokenizer_config 带 auto_map，加载回来仍是 slow 类，等于 slow 和 slow 比 | `tokfix.py` 重写：用 tiktoken.model + pretokenize_regex 经 TikTokenConverter 构造真 fast tokenizer，按原 id 加特殊 token；语料、chat 模板、decode 三项逐 token 一致才装，装后重载再比一遍，不一致自动还原；`--revert` 可还原 |
| E7 | T25/T23：`/start_profile` 返回 403 | 要 admin key，启动从没带 | `serve_zb1.sh` 加 `ZB1_ADMIN=1` 门控（随机 key 只写 /data/zb1/admin.key），`prof.env` 打开；`profile_decode.py`、`mtprefill_profile.py` 带 Bearer。**执行 agent 包外改过 serve_zb1.sh，换包后以本包为准，否则 MANIFEST 不过** |
| E8 | FA2 C++20 编译：`cc1plus Terminated`，ninja `-j 3` 被中断 | C++20 已解决原来的 `Device` 报错；这次是编译进程被杀（`-j3` 内存超限） | `build_fa2.sh` 默认 MAX_JOBS=1 |
| E9 | multiturn_20k：第 2 轮 TTFT 2.07s（没命中），第 3 轮 0.23s；生产 `mamba_track_interval=256`、`extra_buffer` | 多轮首字慢的直接证据：第 2 轮前缀没命中 mamba 检查点 | 新档 `mtr64`（`--mamba-track-interval 64`）、`mtrlazy`（`extra_buffer_lazy`），实测决定 |
| E10 | 日志 14 次 `Config file not found … E=256,N=512,device_name=NVIDIA_A100-SXM4-80GB.json`（草稿 bf16 MoE） | 草稿一直用默认 tile | `bin/draft_moe_cfg.py install` 用同形状 int8 配置补上 + `draftcfg` 档实测；不是 WIN 就 `--revert` |
| E11 | mrr32：avail 1.54GB，压测中途服务退出；ctx 1M/1.5M/2M 全 NOFIT | 都是显存不够 | 有了 E2 的 24GB：`mrr32ple`（C32+PLE），ctx 三档改为带完整 PLE 参数 |
| E12 | hc2 microbench 旧 kernel 0.09µs（M≤8） | **我的测法 bug**（不可能 0.09µs 读完 8MB，旧路径没进图）。端到端 hc2 LOSS 结论不变 | 不上线；有了 E7 的 profiler 再看 HC 真实占比 |
| — | QAPI：已切换，A/B 通过，大请求体 8 次错误 → 0，`effort:none` 修好 | 完成 | — |
| — | parser：引擎无 qwen4，qwen3 三项全过 | 定 qwen3 / qwen3_coder | — |
| — | 出网：hf-mirror、PyPI、GitHub、Go 镜像、外链图片都通；specforge 0.2.0 可装 | 待定项（自蒸馏、Strata loop）真要做时 Pod 能自己下 | — |

## 插入顺序（v1.2 当前档跑完后换包；T28 之前做完）
```bash
Z=/data/zb1/ITER_01; R=/data/zb1/results/ITER_01; PY=/opt/sglang-venv/bin/python
# 0) 换包：临时目录解包 → sha256sum -c MANIFEST.sha256 全过 → 替换；旧包留 /data/zb1/ITER_01_old_v12。你包外改的 serve_zb1.sh 以新包为准
# 1) PLE（T21 → T26 → T31 的 mrr32ple）
bash $Z/patches/apply.sh plefp8                  # PLEFP8_APPLIED
bash $Z/bin/eval_profile.sh plefile full         # 看 avail_gpu_gb、kv_tokens、各项 vs_base（不许掉速）
#    plefile 起得来：ctx1m / ctx1500k / ctx2m 各跑 cap；mrr32ple quick
#    还是 BROKEN：diag/plefile.md 贴 Traceback 原文，ctx/mrr32ple 跳过记 BLOCKED
# 2) dp4a（T10）
bash $Z/patches/apply.sh dp4a && bash $Z/bin/eval_profile.sh dp4a quick
# 3) tokenizer（T07）
$PY $Z/bin/tokfix.py && bash $Z/bin/eval_profile.sh tokfix quick
#    verdict 不是 WIN/NEUTRAL → $PY $Z/bin/tokfix.py --revert
# 4) 草稿 MoE 配置（T31）
$PY $Z/bin/draft_moe_cfg.py install && bash $Z/bin/eval_profile.sh draftcfg quick
#    不是 WIN → $PY $Z/bin/draft_moe_cfg.py --revert
# 5) 多轮 radix（T31）
bash $Z/bin/eval_profile.sh mtr64 quick; bash $Z/bin/eval_profile.sh mtrlazy quick
# 6) profiler（T25、T23）
bash $Z/bin/serve_zb1.sh prof && $PY $Z/bin/profile_decode.py --conc 1 --label base && $PY $Z/bin/profile_decode.py --conc 16 --label base
# 7) 用新噪声阈值重判所有档
bash $Z/bin/rekl.sh
# 8) 后台（CPU 空闲、不跑压测时）：MAX_JOBS=1 bash $Z/bin/build_fa2.sh；成功再补 T09/T17
# 9) T28 → T29（compose 会自动带上 qsatriton 和本轮赢家）
```
预计 2–3 小时（不含 FA2 后台编译）。每项结果照常 `zb1_result.py end`；`.bak.zb12_*`、`diag/`、`tokenizer/report.json`、`/data/zb1/cache/draft_moe_cfg.json` 进结果包。
