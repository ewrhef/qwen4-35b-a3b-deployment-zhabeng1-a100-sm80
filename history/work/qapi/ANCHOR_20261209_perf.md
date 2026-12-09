# 锚点 2026-12-09 QAPI 性能极致优化（进行中）
目标：切完 loop2 生产后，QAPI 代码性能最极致 + 零 bug。
已定事实：
- 生产 QAPI：pod /data/qapi/qapi_zh（sha 81b968bf... leakfix 版），PID 42760，127.0.0.1:18080，upstream 30000。
- 429 根因已修：bodyLim.acquire 后 5 处提前 return 不 release → 慢上传断连泄漏 8 槽后恒 429。修法 sync.OnceFunc(s.bodyLim.release) + defer + 手动 releaseBody()。二进制 sha 81b968bf581aa6490f5b5270141c5cf02e1a7172a9bce261537cc58179de4ea5。
- 新 bug 实锤：ZCode effort:"none" → QAPI normalizeEffort off 分支 → 上游 SGLang 400 "conflict thinking settings: enable_thinking=False reasoning_effort='low'"。即 empty_model_response 根因。修复方向：off 时必须删掉 reasoning_effort（不能留 low），或 enable_thinking 与 reasoning_effort 二选一不冲突。
- 性能大头：请求体每笔走 8-10 次独立 json.Unmarshal+Marshal（normalizeReasoning/normalizeRoles/normalizeSystemOrder/applyDefaultEffort/normalizeMaxTokens/normalizeEffort/stripInjectedNotices/injectBrandSafe/applyPriority/trimHistoryImages，另有 isStreamReq/requestedEffort 各自再解一次）。100KB body ≈ 10 次全量 parse+serialize。方向：合并单次 Unmarshal → map 上依次施加全部变换 → 单次 Marshal。
- 必须保行为等价：各 normalize 函数语义逐一比对；改完 18081 测试口验证后再换 18080；替换备份 qapi_zh.bak-20261209-gzip2（= leakfix 前 gzip2）。
- 源码：vps/handoff_all_2026-12-06/zbs/qapi/main_zh.go；编译 GOPROXY=off go build -trimpath -ldflags '-s -w'；gofmt 干净。
- SSH：ssh -F work/ssh/config -o ControlMaster=no -o ControlPath=none <POD>；禁止 pkill -f 模糊匹配（自杀断连）。
- loop2/引擎（勿动）：C8+radix，PID 39653/39797，/data/logs/sglang_mtp1m_c8radix.log，EAGLE NEXTN STEPS=3 TOPK=1 DRAFT=4。

## 转向 2026-12-09 10:2x
用户：loop2 模型精度有问题，切回 C16 V6，完全和 V6 一模一样，交付生产；然后 SSH 通道优化到 200ms 内。当前引擎 C8+radix loop2（PID 39797）待切。
