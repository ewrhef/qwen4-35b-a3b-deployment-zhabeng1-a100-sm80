# ZB1_ITER_01 v1.1 改动（12/10 02:00，基于 ITER_01 中途结果修代码）
| 文件 | 修了什么 | 对应问题 |
|---|---|---|
| bin/install_nvcc.sh | 自动补 cuBLAS/cuSPARSE/cuRAND/cuSOLVER 头文件、ninja、jq | T10/T11 `cusparse.h` 缺失、T03 缺 ninja、缺 jq |
| bin/build_fa2.sh | 下载 sdist，把 setup.py 的 -std=c++17 改成 c++20 再强制源码编译 | T04 `Device is undefined`（torch 2.14 头需要 C++20） |
| bin/moe_cfg_fix.py | 新增 `--revert`；TASKS T08 不是 WIN 就自动回滚 | T08 复制的配置常驻、prefill −19% 带坏 base |
| bin/bench_zb1.py | 并发档（MRR>16）quick 级别也测 C32 | T20 mrr24/32 只测 C16 必然 LOSS |
| bin/tokfix.py | 编码不一致时记录第一处差异 | T07 NOT_ACTIVE 原因不明 |
| patches/apply.sh qsatriton + profiles/qsatriton.env + 新任务 T30 | QSA 稀疏层 decode 改走 SGLang 自带 Triton kernel，绕开 shim | T04/T09 FA2 编不出来时的替代 |
| bin/compose_final.py | final 组合纳入 qsatriton | |
| tasks.json / TASKS.md | T24 只要求 qwen3；新增 T30 | 引擎无 qwen4 parser |

## 在已经跑到一半的 Pod 上怎么用
1. 同步新包（MANIFEST 校验），驱动当前档跑完再换。
2. T26 跑完后暂停驱动，依次补做：
   - T08 回滚判断：`[ "$(jq -r .verdict runs/moecfg/summary.json)" = WIN ] || python bin/moe_cfg_fix.py --revert`；回滚了就 `eval_profile.sh base full && rekl.sh`
   - `bash bin/install_nvcc.sh`（补头文件，幂等）
   - 重跑 T10、T11、T15（--attempts 2）
   - T20：重跑 mrr24、mrr32（quick 现在含 C32）
   - T30：qsatriton
   - 可选（CPU 空闲时后台）：T04 重新 `build_fa2.sh`；成功再做 T09、T17
   - T07：`python bin/tokfix.py` 重跑一次拿 first_diff
3. 然后 T27 → T28 → T29。
