# ZB1.1 热补丁（只改执行顺序和测法，不改包内任何文件，MANIFEST 照常通过）

## H1 重跑 T10/T11/T15 必须放在 T28 之前（最重要）
T28 只从“已测完的赢家”里组合 final 档。放到 T29 之后重跑，就算成功也上不了线。
- 驱动跑完 T26 后暂停，依次执行：
  ```bash
  bash $Z/patches/apply.sh dp4a    && bash $Z/bin/eval_profile.sh dp4a quick
  bash $Z/patches/apply.sh hc2     && bash $Z/bin/eval_profile.sh hc2 quick
  bash $Z/patches/apply.sh humming && bash $Z/bin/eval_profile.sh humming quick
  ```
  每项按结果用 `zb1_result.py end T10/T11/T15 ... --attempts 2` 重新记账（自检不过照样 FAILED，附 patches_applied/<名>.txt）。
- T15 重跑前先把 `microbench/humming.json` 的 `error` 字段原文贴进 notes。
- 然后再继续 T27 → T28 → T29。

## H2 查 T08 有没有把基线带坏
T08 复制进去的 MoE 配置是常驻的，T09 之后的 base 都带着它；T08 实测 prefill −19%、c1 −5.9%。
- 对比 `runs/base0/summary.json` 与 `runs/base/summary.json` 的 headline。
- 若新 base 的 `prefill_8k_tps` 或 `c1_short_tps` 比 base0 低 3% 以上：按 `moecfg/report.json` 里每条 action，删掉 `missing` 路径上由 `copied_from` 复制出来的文件，然后 `eval_profile.sh base full` + `rekl.sh`，T08 notes 写“已回滚”。
- 差距在 3% 以内：判为噪声，保留，notes 记下两组数字。
- 必须在 T28 之前做完（T28 以 base 为比较对象）。

## H3 T20 的 LOSS 是我的测法问题，重测
quick 级别只测 c1 和 C16，测不到 C24/C32，而 mrr24/mrr32 为了腾 mamba 槽又把上下文降到了 700K/600K，所以在 C16 上只会“输”。
- 重跑：`eval_profile.sh mrr24 full`、`eval_profile.sh mrr32 full`（full 含 c32，验收器接受 full 代替 quick），然后重新 `end T20 DONE`。
- notes 里写清 c32_tps 与 base 的 c32_tps 对比。

## H4 BROKEN 档全部取证（ZB2 据此修，不要自己改包）
对 w4a8、tokmap16k、tokmap32k、s4d5、s5d6、s6d7、k2s3d6 每一档：
```bash
for t in w4a8 tokmap16k tokmap32k s4d5 s5d6 s6d7 k2s3d6; do
  echo "===== $t"; cat /data/zb1/results/ITER_01/runs/$t/launch.json
  grep -nE "Traceback|Error|error|OOM|out of memory|capped|assert" /data/zb1/results/ITER_01/runs/$t/server.log | tail -25
done > /data/zb1/results/ITER_01/broken_evidence.txt 2>&1
```
`broken_evidence.txt` 会进结果包。

## H5 现在就回传中途结果
把 `/data/zb1/results/ITER_01/T*.json`、`runs/*/summary.json`、`runs/*/launch.json`、`broken_evidence.txt`、`microbench/*.json` 打成小包发回，总控 AI 提前分析。

## H6 环境补丁要留痕
T03 notes 里补一句：手动补装/链接了 ninja、jq、cusparse/cublas/curand dev 头文件（路径写清），以后 ZB2 的 install_nvcc.sh 会直接带上。
