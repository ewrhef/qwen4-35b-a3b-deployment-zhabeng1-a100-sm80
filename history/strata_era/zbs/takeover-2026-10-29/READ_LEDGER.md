# 逐字阅读台账（2026-10-29）

## 已逐字读完（全部行，非跳读）

### handover/（22 个根文件，全部）
ALL_HISTORY_2026-10-30(605) · RULES(523) · OPS(3828/68章) · FAILURES(194/92条) ·
HR_2026-10-30(297) · HANDOVER(199) · HANDOVER_NOW_2026-10-30(208) · POSTMORTEM(383) ·
POSTMORTEM_2026-10-26(215) · QWEN4(1128) · QWEN4_DAY0_RUNBOOK(208) · QWEN4_SWITCH(119) ·
BOOTSTRAP(294) · BASELINE(73) · OPTIMIZATION_LOG(67) · MATURE_PROXY_AUDIT(89) · RECOVERY(59) ·
RULES_2026-10-29_QWEN38_SPEED(60) · REFLECT×3(各约80) · restore_all.sh(46) ·
bench2.py(84) · compat_matrix.py(54) · eval_set.py(111) · gen_one.py(55) · convert_dflash_bf16.py(38)

### handover/kit/（全部，含 .bak）
README(74) · deploy.env(32) · deploy.env.bak(27) · 10_install(40)+bak(40) · 20_download(21)+bak(21) ·
30_prepare_model(72) · 40_launch(65)+bak(65) · 50_qapi(26)+bak(26) · 00_recover(89)+bak(76) ·
05_restore_all(60) · boot(44) · guardian(75) · nxec.py(64) · dotdns.py(66) · memcalc.py(37) ·
envcheck(40) · verify_slo(87) · baseline_check(68) · verify_perf(65) · deploy_new_pod(85) ·
tmux_tunnel(17) · fast_rebuild(31) · wb3.js(54) · wsbridge.py(24) · strip_test.go(92) · go.mod(3)

### handover/qapi/（全部）
errors_zh.go(95) · warm.go(258) · go.mod(3) · main_zh.go(2514)

### main_zh.go 四个版本全部读完
- zbs/qapi/main_zh.go          3335 行（最新）
- handover/kit/main_zh.go      3247 行
- zbs/qapi/main_zh.go.bak      2616 行
- handover/qapi/main_zh.go     2514 行（= deploy/kit/main_zh.go，同 69397 字节）

### tools/（全部文本文件）
nx.sh(5) · nx_asc.sh(18) · nx_b.sh(18) · qwen4_check.sh(36) · qwen4_watch.sh(14) ·
qwen4_baseline.txt(1) · memguard2.sh(32) · guardian.sh(23) · preflight.sh(41) ·
tunnel_named.sh(27) · dl_model.sh(41) · run_zh.sh(26) · supervise_nb.sh(33) ·
asc_deploy.sh(72) · sgl45_deploy.sh(78) · vllm45_deploy.sh(60) · vllm45_fp8.sh(63) ·
nb_optimize.sh(53) · quant_fp8.py(163) · quant_fp8_v2.py(174) · quant_fp8_v3.py(180) ·
wb.js(33) · wb2.js(54) · wb3.js(54) · wexec.js(16) · wexec.py(25) · wsbridge.js(56) ·
t.js(12) · t2.js(10) · t3.js(9) · package.json(5) · package-lock.json(33) ·
cf_creds.b64(10) · 「50_000_000]」(0，空文件)

### deploy/（全部文本文件）
INDEX.md(31) · bench.py(103) · bench2.py · compat_matrix.py · eval_set.py · gen_one.py ·
convert_dflash_bf16.py · inspect_dflash.py(13) · install_sglang.sh(13) ·
make_identity_template.py(16) · recover_tunnel.sh(18) · run_w8a8_base.sh(29) ·
run_w8a8_dflash.sh(41) · supervise.sh(15) · w4_fix_step1(51) · w4_fix_step2(44) · w4_fix_step3(45) ·
kit/20_download.sh(21) · kit/30_prepare_model.py(57) · kit/40_launch.sh(58) · kit/go.mod(3) ·
kit/README.md · kit/deploy.env · kit/00_recover.sh · kit/10_install.sh · kit/50_qapi.sh ·
kit/memcalc.py · kit/main_zh.go（同 handover/qapi）

### prompts/（全部 4 个）
p1_rainy_konbini.txt(5) · p2_pelican_svg.txt(1) · p2b_pelican_svg.txt(15) · rubiks-schlegel-prompt.md(385)

### out/（2/3）
pelican.svg(330) · rainy_konbini.clean.html(489)

## 尚未逐字读（如实列出，不隐瞒）

| 路径 | 大小 | 性质 |
|---|---|---|
| out/rainy_konbini.html | 28.5 KB | 与 .clean.html 同源的未清理版 |
| projects/rubiks/ （整个目录） | 文本约 480 KB | 魔方 WebGL2 应用实现（另一项任务） |
| tools/node_modules/ws/* | 约 110 KB | 第三方库 npm 包 |
| tools/__pycache__/*.pyc | 约 39 KB | Python 字节码，非文本 |
| kit/qapi_zh.linux-amd64、deploy/kit/qapi_zh.linux-amd64 | 7.19 MB / 6.32 MB | 编译后二进制 |
| projects/rubiks/.git/objects/pack/*.pack | 8.79 MB | git 对象包，二进制 |
| projects/rubiks/test/browser/out/*.png 等 | 约 8.4 MB | 截图产物 |
| out/rubiks-scrambled.png | 774 KB | 图片 |

## rubiks 目录内文本文件（如需继续读，按此清单）
build.js(1641) · LICENSE(1072) · prompt.md(36229) · index.html(203362，构建产物) ·
src/algs.js(1675) · src/app.js(47823) · src/cube.js(16695) · src/geometry.js(3806) ·
src/glutil.js(5588) · src/graph.js(30062) · src/index.template.html(10076) ·
src/renderer.js(30193) · src/solver.js(30048) · src/style.css(27287) ·
test/test-cube.js(4094) · test/test-graph.js(6985) · test/test-solver.js(3378) ·
test/browser/e2e.js(34000)
