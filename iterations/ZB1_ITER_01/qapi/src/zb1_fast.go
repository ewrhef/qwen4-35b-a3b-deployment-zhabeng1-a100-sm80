package main

// ZB1 热路径优化（2026-12-09）。对原 main_zh.go 只做定点替换，所有接口与行为保持不变，除以下明确修复：
//   1. 请求体规范化：旧版 normalizeReasoning/Roles/SystemOrder/DefaultEffort/MaxTokens/Effort/StripNotices/
//      Priority 各自做一次完整 json.Unmarshal+Marshal，isStreamReq/requestedEffort/fitPromptBudget 再各解析一次，
//      100KB 请求约 12 次全量解析。现在：一次 Unmarshal → map 上依次变换 → 无改动则原样转发，有改动只 Marshal 一次。
//   2. effort=none/off 修复：旧版写 reasoning_effort="low" 同时 enable_thinking=false，SGLang 判冲突返回 400
//      （客户端看到 empty_model_response）。现在关思考时删除所有 reasoning_effort。
//   3. 嵌套 reasoning.effort 不再依赖 body 里恰好出现 "reasoning_effort" 字样才规范化（旧版 "max" 会漏到模板报 400）。
//   4. SGLang 没有 /v1/chat/completions/render：前缀预热每个请求都白打一次 404 并多解析一次 body，首次 404 后永久关闭。
//   5. 反向代理拷贝缓冲走 sync.Pool（64KB），SSE 长流不再每请求分配；JSON 输出不做 HTML 转义（更快更小，语义不变）。
//   6. GC：默认 GOGC=400 + 软内存上限 2GiB（可被 GOGC/GOMEMLIMIT 环境变量覆盖），大请求体下 GC 次数降一个量级。
// 另（见 main_zh.go 中 “ZB1：” 注释）：limiter.acquireWait 由 2s 轮询改为阻塞等待；上传限流由立刻 429 改为排队 30s；
// 图片字幕器只在 trim-history-images 打开时运行（否则每张图白跑一次 400 token 的 GPU 生成）。

import (
	"bytes"
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
	"os"
	"runtime/debug"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"
)

var renderUnsupported atomic.Bool

type bodyPrep struct {
	effort string
	stream bool
	m      map[string]any
}

func marshalNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	out := buf.Bytes()
	if n := len(out); n > 0 && out[n-1] == '\n' {
		out = out[:n-1]
	}
	return out, nil
}

var noticeMarkers = [][]byte{[]byte("自然算力"), []byte("算力节点"), []byte("正在排队"), []byte("（前面还有"), []byte("（当前无排队")}

func hasNoticeMarker(b []byte) bool {
	for _, mk := range noticeMarkers {
		if bytes.Contains(b, mk) {
			return true
		}
	}
	return false
}

// prepareBody 等价于旧版 handleProxy 中对 /v1/chat/completions 与 /v1/completions 的整条规范化链。
func (s *server) prepareBody(r *http.Request, path string, b []byte) ([]byte, bodyPrep) {
	var p bodyPrep
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil || m == nil {
		p.stream = bytes.Contains(b, []byte(`"stream":true`))
		return b, p
	}
	chat := path == "/v1/chat/completions"
	if chat {
		p.effort = requestedEffortMap(m)
	}
	changed := false
	if normalizeReasoningMap(m) {
		changed = true
	}
	if normalizeRolesMap(m) {
		changed = true
	}
	if normalizeSystemOrderMap(m) {
		changed = true
	}
	if applyDefaultEffortMap(m, s.defaultEffort) {
		changed = true
	}
	if normalizeMaxTokensMap(m, s.maxOut, s.minMax) {
		changed = true
	}
	if normalizeEffortMap(m) {
		changed = true
	}
	if hasNoticeMarker(b) {
		if n := stripInjectedNoticesMap(m); n > 0 {
			changed = true
			slog.Info("injected notice text stripped", "lines", n)
		}
	}
	if s.priorityKey != "" && strings.EqualFold(bearer(r), s.priorityKey) {
		m["priority"] = s.priorityVal
		changed = true
		slog.Info("priority boosted", "key", "owner", "priority", s.priorityVal, "path", r.URL.Path)
	}
	out := b
	if changed {
		if nb, err := marshalNoEscape(m); err == nil {
			out = nb
		} else {
			var m2 map[string]any
			if json.Unmarshal(b, &m2) == nil {
				m = m2
			}
		}
	}
	if (chat && s.brandText != "") || s.trimImages {
		cur := out
		if chat {
			cur = injectBrandSafe(cur, s.brandText)
		}
		if s.trimImages {
			var n int
			cur, n = s.trimHistoryImages(cur)
			if n > 0 {
				slog.Info("history images trimmed", "count", n)
			}
		}
		if !bytes.Equal(cur, out) {
			var m2 map[string]any
			if json.Unmarshal(cur, &m2) == nil {
				m = m2
			}
			out = cur
		}
	}
	p.m = m
	if v, ok := m["stream"].(bool); ok {
		p.stream = v
	}
	return out, p
}

func requestedEffortMap(m map[string]any) string {
	if v, ok := m["reasoning_effort"].(string); ok {
		return v
	}
	if ctk, ok := m["chat_template_kwargs"].(map[string]any); ok {
		if v, ok := ctk["reasoning_effort"].(string); ok {
			return v
		}
	}
	return ""
}

func normalizeReasoningMap(m map[string]any) bool {
	changed := false
	if v, ok := m["reasoning_effort"].(string); ok {
		if n, ok := mapEffort(v); ok && n != v {
			m["reasoning_effort"] = n
			changed = true
		}
	}
	if ctk, ok := m["chat_template_kwargs"].(map[string]any); ok {
		if v, ok := ctk["reasoning_effort"].(string); ok {
			if n, ok := mapEffort(v); ok && n != v {
				ctk["reasoning_effort"] = n
				changed = true
			}
		}
	}
	return changed
}

func normalizeRolesMap(m map[string]any) bool {
	msgs, ok := m["messages"].([]any)
	if !ok {
		return false
	}
	changed := false
	for _, item := range msgs {
		msg, ok := item.(map[string]any)
		if !ok {
			continue
		}
		role, ok := msg["role"].(string)
		if !ok {
			continue
		}
		var mapped string
		switch strings.ToLower(strings.TrimSpace(role)) {
		case "system", "user", "assistant", "tool":
			continue
		case "developer", "system_prompt", "instructions":
			mapped = "system"
		case "human":
			mapped = "user"
		case "ai":
			mapped = "assistant"
		case "function":
			mapped = "tool"
		default:
			mapped = "user"
		}
		slog.Warn("role normalized", "from", role, "to", mapped)
		msg["role"] = mapped
		changed = true
	}
	return changed
}

func normalizeSystemOrderMap(m map[string]any) bool {
	msgs, ok := m["messages"].([]any)
	if !ok {
		return false
	}
	var sys []string
	out := make([]any, 0, len(msgs))
	seenNonSys := false
	moved := false
	for _, it := range msgs {
		msg, ok := it.(map[string]any)
		if !ok {
			out = append(out, it)
			continue
		}
		role, _ := msg["role"].(string)
		if strings.EqualFold(role, "system") {
			if seenNonSys {
				moved = true
			}
			if txt := strings.TrimSpace(messageText(msg["content"])); txt != "" {
				sys = append(sys, txt)
			}
			continue
		}
		seenNonSys = true
		out = append(out, msg)
	}
	if len(sys) == 0 {
		return false
	}
	if !moved && len(sys) == 1 {
		return false
	}
	m["messages"] = append([]any{map[string]any{"role": "system", "content": strings.Join(sys, "\n\n")}}, out...)
	slog.Info("system message hoisted", "count", len(sys))
	return true
}

func applyDefaultEffortMap(m map[string]any, mode string) bool {
	mode = strings.TrimSpace(mode)
	if mode == "" || strings.EqualFold(mode, "auto") {
		return false
	}
	offMode := strings.EqualFold(mode, "off")
	if s, ok := m["reasoning_effort"].(string); ok && strings.TrimSpace(s) != "" {
		return false
	}
	if ctk, ok := m["chat_template_kwargs"].(map[string]any); ok {
		if _, ok := ctk["enable_thinking"]; ok {
			return false
		}
		if s, ok := ctk["reasoning_effort"].(string); ok && strings.TrimSpace(s) != "" {
			return false
		}
	}
	ctk, ok := m["chat_template_kwargs"].(map[string]any)
	if !ok {
		ctk = map[string]any{}
		m["chat_template_kwargs"] = ctk
	}
	if offMode {
		ctk["enable_thinking"] = false
	} else {
		ctk["reasoning_effort"] = mode
		ctk["enable_thinking"] = true
	}
	return true
}

func normalizeMaxTokensMap(m map[string]any, maxOut, minOut int) bool {
	if maxOut <= 0 {
		return false
	}
	keys := []string{"max_tokens", "max_completion_tokens"}
	eff := -1.0
	for _, key := range keys {
		if v, ok := m[key].(float64); ok && (eff < 0 || v < eff) {
			eff = v
		}
	}
	if eff < 0 {
		return false
	}
	if int(eff) > maxOut {
		slog.Warn("max_tokens clamped", "field", "max_tokens/max_completion_tokens", "requested", int(eff), "clamped", maxOut)
		eff = float64(maxOut)
	} else if minOut > 0 && int(eff) < minOut && thinkingOn(m) {
		slog.Warn("max_tokens raised", "field", "max_tokens/max_completion_tokens", "requested", int(eff), "raised", minOut)
		eff = float64(minOut)
	}
	changed := false
	for _, key := range keys {
		if v, ok := m[key].(float64); ok && v != eff {
			m[key] = eff
			changed = true
		}
	}
	return changed
}

func isOffEffort(v string) bool {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "off", "none", "disabled", "disable", "false", "0", "":
		return true
	}
	return false
}

// normalizeEffortMap：语义同旧版 normalizeEffort，唯一改动是关思考时删除 reasoning_effort（修 400 冲突）。
func normalizeEffortMap(m map[string]any) bool {
	changed := false
	off := false
	fix := func(holder map[string]any, key string) bool {
		v, ok := holder[key]
		if !ok {
			return false
		}
		sv, ok := v.(string)
		if !ok {
			return false
		}
		if isOffEffort(sv) {
			delete(holder, key)
			off = true
			changed = true
			return true
		}
		mapped, known := mapEffort(sv)
		if !known {
			mapped = "xhigh"
		}
		if !strings.EqualFold(strings.TrimSpace(sv), mapped) {
			holder[key] = mapped
			changed = true
		}
		return false
	}
	fix(m, "reasoning_effort")
	if rs, ok := m["reasoning"].(map[string]any); ok {
		if fix(rs, "effort") && len(rs) == 0 {
			delete(m, "reasoning")
		}
	}
	if ctk, ok := m["chat_template_kwargs"].(map[string]any); ok {
		fix(ctk, "reasoning_effort")
	}
	if off {
		ctk, ok := m["chat_template_kwargs"].(map[string]any)
		if !ok {
			ctk = map[string]any{}
			m["chat_template_kwargs"] = ctk
		}
		delete(ctk, "reasoning_effort")
		delete(m, "reasoning_effort")
		ctk["enable_thinking"] = false
		changed = true
	}
	return changed
}

func stripInjectedNoticesMap(m map[string]any) int {
	msgs, ok := m["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return 0
	}
	removed := 0
	clean := func(v string) string {
		lines := strings.Split(v, "\n")
		kept := make([]string, 0, len(lines))
		for _, ln := range lines {
			if isInjectedNoticeLine(ln) {
				removed++
				continue
			}
			kept = append(kept, ln)
		}
		if len(kept) == len(lines) {
			return v
		}
		out := strings.Join(kept, "\n")
		for strings.Contains(out, "\n\n\n") {
			out = strings.ReplaceAll(out, "\n\n\n", "\n\n")
		}
		return strings.TrimSpace(out)
	}
	for i, it := range msgs {
		msg, ok := it.(map[string]any)
		if !ok {
			continue
		}
		if role, _ := msg["role"].(string); !strings.EqualFold(role, "assistant") {
			continue
		}
		if v, ok := msg["content"].(string); ok {
			msg["content"] = clean(v)
		}
		for _, f := range []string{"reasoning_content", "reasoning"} {
			if v, ok := msg[f].(string); ok {
				msg[f] = clean(v)
			}
		}
		msgs[i] = msg
	}
	if removed > 0 {
		m["messages"] = msgs
	}
	return removed
}

// estimateTokensBytes 与 estimateTokens 逐字符等价，但不把整个 body 复制成 string。
func estimateTokensBytes(b []byte) int64 {
	var cjk, ascii, other int
	for i := 0; i < len(b); {
		c := b[i]
		if c < 0x80 {
			ascii++
			i++
			continue
		}
		r, size := utf8.DecodeRune(b[i:])
		i += size
		switch {
		case r >= 0x2E80 && r <= 0x9FFF, r >= 0x3040 && r <= 0x30FF, r >= 0xAC00 && r <= 0xD7AF,
			r >= 0xF900 && r <= 0xFAFF, r >= 0xFF00 && r <= 0xFFEF:
			cjk++
		default:
			other++
		}
	}
	return int64(float64(cjk)*0.67 + float64(ascii)/4.0 + float64(other)*0.5)
}

// fitPromptBudgetFast 语义同 fitPromptBudget，复用 prepareBody 已解析的 map。
func (s *server) fitPromptBudgetFast(w http.ResponseWriter, body []byte, p bodyPrep) ([]byte, bool) {
	if !s.poolGuard || len(body) == 0 || p.m == nil {
		return body, true
	}
	pool := s.poolTokens.Load()
	if pool <= 0 {
		return body, true
	}
	pm := p.m
	wantOut := int64(0)
	outKey := "max_tokens"
	for _, k := range []string{"max_tokens", "max_completion_tokens", "max_output_tokens"} {
		if v, ok := pm[k].(float64); ok && v > 0 {
			wantOut = int64(v)
			outKey = k
			break
		}
	}
	est := estimateTokensBytes(body)
	probeFailed := false
	if float64(est) > float64(pool)*0.75 {
		if n, err := s.countPromptTokens(body); err == nil && n > 0 {
			est = int64(n)
		} else {
			probeFailed = true
			slog.Warn("token count via tokenize failed", "est", est, "err", err)
		}
	}
	const safety = int64(1024)
	allowed := pool - est - safety
	if allowed < 256 {
		if probeFailed {
			slog.Warn("prompt may exceed the pool but cannot be counted exactly; letting the engine decide",
				"est", est, "pool", pool)
			return body, true
		}
		slog.Warn("prompt does not fit", "prompt_tokens", est, "pool", pool)
		writeOpenAIError(w, http.StatusBadRequest,
			fmt.Sprintf("上下文放不下：提示词约 %d token，KV 池仅 %d。已尝试裁剪历史仍不足，请缩短输入。", est, pool),
			"invalid_request_error")
		return body, false
	}
	if wantOut > allowed {
		pm[outKey] = allowed
		nb, err := marshalNoEscape(pm)
		if err != nil {
			return body, true
		}
		slog.Info("max_tokens clamped to fit KV pool",
			"prompt_tokens", est, "want_out", wantOut, "clamped_to", allowed, "pool", pool)
		return nb, true
	}
	return body, true
}

const zb1BufSize = 64 << 10

var zb1Pool = sync.Pool{New: func() any {
	b := make([]byte, zb1BufSize)
	return &b
}}

// zb1BufPool 实现 httputil.BufferPool。
type zb1BufPool struct{}

func (zb1BufPool) Get() []byte { return *(zb1Pool.Get().(*[]byte)) }

func (zb1BufPool) Put(b []byte) {
	if cap(b) < zb1BufSize {
		return
	}
	b = b[:zb1BufSize]
	zb1Pool.Put(&b)
}

func zb1TuneRuntime() {
	if os.Getenv("GOGC") == "" {
		debug.SetGCPercent(400)
	}
	if os.Getenv("GOMEMLIMIT") == "" {
		debug.SetMemoryLimit(2 << 30)
	}
	slog.Info("zb1 runtime tuned", "gogc_env", os.Getenv("GOGC"), "gomemlimit_env", os.Getenv("GOMEMLIMIT"))
}
