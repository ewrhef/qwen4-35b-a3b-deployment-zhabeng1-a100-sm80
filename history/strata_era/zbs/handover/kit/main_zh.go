package main

import (
	"math"
	"strconv"
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"regexp"
	"runtime/debug"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	providerName = "NATURAL COMPUTING POWER"
	studioName   = "自然算力计算机科技工作室"
	modelBrand   = "skystar-67-helium"
)

type limiter struct {
	slots    chan struct{}
	inflight atomic.Int64
	rejected atomic.Int64
}

func newLimiter(n int) *limiter { return &limiter{slots: make(chan struct{}, n)} }

func (l *limiter) acquire() bool {
	select {
	case l.slots <- struct{}{}:
		l.inflight.Add(1)
		return true
	default:
		l.rejected.Add(1)
		return false
	}
}

func (l *limiter) release() { <-l.slots; l.inflight.Add(-1) }

type recRW struct {
	http.ResponseWriter
	status     int
	bytes      int64
	firstWrite time.Time
	errSeen    atomic.Bool
}

func (r *recRW) WriteHeader(code int) {
	if r.status == 0 {
		r.status = code
	}
	r.ResponseWriter.WriteHeader(code)
}

func (r *recRW) Write(p []byte) (int, error) {
	if r.status == 0 {
		r.status = 200
	}
	if r.firstWrite.IsZero() {
		r.firstWrite = time.Now()
	}
	n, err := r.ResponseWriter.Write(p)
	if err != nil {
		r.errSeen.Store(true)
	}
	r.bytes += int64(n)
	return n, err
}

func (r *recRW) Flush() {
	if f, ok := r.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

type retryRT struct {
	base        http.RoundTripper
	attempts    int
	backoff     time.Duration
	maxModelLen int
}

var inputTokRe = regexp.MustCompile(`contains at least (\d+) input tokens`)

func rewriteMaxTokens(req *http.Request, newMax int) ([]byte, bool) {
	if req.GetBody == nil {
		return nil, false
	}
	rc, err := req.GetBody()
	if err != nil {
		return nil, false
	}
	defer rc.Close()
	b, err := io.ReadAll(rc)
	if err != nil {
		return nil, false
	}
	var m map[string]any
	if json.Unmarshal(b, &m) != nil {
		return nil, false
	}
	changed := false
	for _, k := range []string{"max_tokens", "max_completion_tokens"} {
		if _, ok := m[k].(float64); ok {
			m[k] = newMax
			changed = true
		}
	}
	if !changed {
		m["max_tokens"] = newMax
	}
	out, err := json.Marshal(m)
	if err != nil {
		return nil, false
	}
	slog.Warn("max_tokens adjusted to fit context window", "new_max_tokens", newMax)
	return out, true
}

func (rt *retryRT) RoundTrip(req *http.Request) (*http.Response, error) {
	canRetry := req.Body == nil || req.GetBody != nil
	var lastErr error
	for i := 0; i < rt.attempts; i++ {
		r := req.Clone(req.Context())
		if i > 0 && req.Body != nil {
			if req.GetBody == nil {
				if lastErr != nil {
					return nil, lastErr
				}
				return nil, fmt.Errorf("upstream retryable error and request body is not replayable")
			}
			body, err := req.GetBody()
			if err != nil {
				return nil, err
			}
			r.Body = body
		}
		resp, err := rt.base.RoundTrip(r)
		if resp != nil && resp.StatusCode == http.StatusBadRequest && rt.maxModelLen > 0 && req.GetBody != nil {
			bodyBytes, rdErr := io.ReadAll(resp.Body)
			resp.Body.Close()
			if rdErr == nil {
				if strings.Contains(string(bodyBytes), "maximum context length") {
					if m := inputTokRe.FindStringSubmatch(string(bodyBytes)); len(m) == 2 {
						inTok, _ := strconv.Atoi(m[1])
						if newMax := rt.maxModelLen - inTok - 8; newMax > 0 {
							if nb, ok := rewriteMaxTokens(req, newMax); ok {
								retryReq := req.Clone(req.Context())
								retryReq.Body = io.NopCloser(bytes.NewReader(nb))
								retryReq.ContentLength = int64(len(nb))
								retryReq.GetBody = func() (io.ReadCloser, error) {
									return io.NopCloser(bytes.NewReader(nb)), nil
								}
								if r2, err2 := rt.base.RoundTrip(retryReq); err2 == nil {
									r2.Header.Set("X-Max-Tokens-Adjusted", strconv.Itoa(newMax))
									return r2, nil
								}
							}
						}
					}
				}
				resp.Body = io.NopCloser(bytes.NewReader(bodyBytes))
			}
		}
		retryable := err != nil || resp.StatusCode == 502 || resp.StatusCode == 503 || resp.StatusCode == 504
		if !retryable || !canRetry || i == rt.attempts-1 {
			if resp != nil {
				resp.Header.Set("X-Retry-Count", strconv.Itoa(i))
			}
			if err != nil {
				return nil, err
			}
			return resp, nil
		}
		lastErr = err
		if resp != nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}
		time.Sleep(rt.backoff * time.Duration(1<<i))
	}
	return nil, lastErr
}

type gzipRW struct {
	http.ResponseWriter
	ae      string
	gz      *gzip.Writer
	on      bool
	decided bool
	sse     bool
}

func newGzipRW(w http.ResponseWriter, ae string, compressSSE bool) *gzipRW {
	return &gzipRW{ResponseWriter: w, ae: ae, sse: compressSSE}
}

func (g *gzipRW) decide() {
	if g.decided {
		return
	}
	g.decided = true
	if !strings.Contains(strings.ToLower(g.ae), "gzip") || g.Header().Get("Content-Encoding") != "" {
		return
	}
	ct := strings.ToLower(g.Header().Get("Content-Type"))
	if strings.Contains(ct, "octet-stream") {
		return
	}
	if strings.Contains(ct, "text/event-stream") && !g.sse {
		return
	}
	g.on = true
	g.Header().Del("Content-Length")
	g.Header().Set("Content-Encoding", "gzip")
	g.Header().Add("Vary", "Accept-Encoding")
}

func (g *gzipRW) WriteHeader(code int) { g.decide(); g.ResponseWriter.WriteHeader(code) }

func (g *gzipRW) Write(p []byte) (int, error) {
	if !g.decided {
		g.WriteHeader(200)
	}
	if !g.on {
		return g.ResponseWriter.Write(p)
	}
	if g.gz == nil {
		g.gz = gzip.NewWriter(g.ResponseWriter)
	}
	n, err := g.gz.Write(p)
	g.gz.Flush()
	if f, ok := g.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
	return n, err
}

func (g *gzipRW) Flush() {
	if g.gz != nil {
		g.gz.Flush()
	}
	if f, ok := g.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (g *gzipRW) Close() error {
	if g.gz != nil {
		return g.gz.Close()
	}
	return nil
}

func (g *gzipRW) Compressed() bool { return g.on }

type sseRW struct {
	http.ResponseWriter
	hb     time.Duration
	isSSE  bool
	mu     sync.Mutex   // 状态锁
	wmu    sync.Mutex   // 网络写锁（帧必须整帧写出）
	last   time.Time
	done   chan struct{}
	closed atomic.Bool
	wrote  atomic.Bool

	// 首 token 等待提示：超过 waitAt 还没有任何上游数据，就在
	// reasoning_content 里推一条状态；真数据到来后不再推。
	start    time.Time
	waitAt   time.Duration
	queueAt  time.Duration
	waitMsg  string
	queueMsg string
	noticed  bool
	queued   bool
	gotFirst bool
	hold     time.Duration
	padTo    int
	anthropic bool
	timer     *time.Timer
	waitTimer *time.Timer
	queueTimer *time.Timer
	beatOnce sync.Once
	ridTag   string
	modelTag string
	queueDetail func() string
}

func newSSERW(w http.ResponseWriter, hb time.Duration) *sseRW {
	return &sseRW{ResponseWriter: w, hb: hb, done: make(chan struct{}), last: time.Now(), start: time.Now()}
}

// WriteHeader 对 200 + SSE 会先挂起 hold 时长：上游如果在这段时间内就吐出
// 首个字节（或直接报错），走原生路径；否则由我们自己把 SSE 头发出去，
// 这样等待期也能推状态提示。
func (s *sseRW) WriteHeader(code int) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.wrote.Load() {
		return
	}
	s.emitHeader(code)
}

// armNotice 在请求刚进来时启动计时器：hold 之后上游还没回响应头，就由
// qapi 先把 SSE 头写出去，之后的等待期才能继续推 reasoning_content 提示。
func (s *sseRW) armNotice() {
	if s.hold <= 0 {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.timer != nil || s.wrote.Load() {
		return
	}
	s.timer = time.AfterFunc(s.hold, func() {
		s.mu.Lock()
		defer s.mu.Unlock()
		if s.wrote.Load() {
			return
		}
		s.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		s.Header().Set("Cache-Control", "no-cache, no-transform")
		s.Header().Set("X-Accel-Buffering", "no")
		s.emitHeader(http.StatusOK)
	})
	// 提示按"收到请求"起算，精确到点触发，不再依赖心跳 tick 的粒度
	if s.waitAt > 0 {
		s.waitTimer = time.AfterFunc(s.waitAt, func() {
			s.mu.Lock()
			defer s.mu.Unlock()
			if s.gotFirst || s.noticed || s.closed.Load() {
				return
			}
			if !s.wrote.Load() {
				s.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
				s.Header().Set("Cache-Control", "no-cache, no-transform")
				s.Header().Set("X-Accel-Buffering", "no")
				s.emitHeader(http.StatusOK)
			}
			s.noticed = true
			msg := s.waitMsg
			s.mu.Unlock()
			s.writeNotice(msg)
			s.mu.Lock()
		})
	}
	if s.queueAt > 0 {
		s.queueTimer = time.AfterFunc(s.queueAt, func() {
			s.mu.Lock()
			defer s.mu.Unlock()
			if s.gotFirst || s.queued || s.closed.Load() {
				return
			}
			s.queued = true
			qmsg := s.queueMsg
			s.mu.Unlock()
			if s.queueDetail != nil {
				qmsg = strings.TrimSpace(qmsg) + "\n\n" + s.queueDetail()
			}
			s.writeNotice(qmsg)
			s.mu.Lock()
		})
	}
}

// emitHeaderLocked 用于已经持有 s.mu 的调用点
func (s *sseRW) emitHeaderLocked() {
	if s.wrote.Load() {
		return
	}
	code := http.StatusOK
	if s.timer != nil {
		s.timer.Stop()
		s.timer = nil
	}
	s.emitHeader(code)
}

func (s *sseRW) isSSECandidate() bool {
	return strings.Contains(strings.ToLower(s.Header().Get("Content-Type")), "text/event-stream") ||
		strings.Contains(strings.ToLower(s.Header().Get("content-type")), "text/event-stream")
}

func (s *sseRW) emitHeader(code int) {
	if s.timer != nil {
		s.timer.Stop()
		s.timer = nil
	}
	s.wrote.Store(true)
	if strings.Contains(strings.ToLower(s.Header().Get("Content-Type")), "text/event-stream") {
		s.isSSE = true
		s.Header().Set("Cache-Control", "no-cache")
		s.Header().Set("X-Accel-Buffering", "no")
	}
	s.wmu.Lock()
	s.ResponseWriter.WriteHeader(code)
	if s.isSSE && s.hb > 0 {
		s.beatOnce.Do(func() { go s.beat() })
	}
	s.wmu.Unlock()
	s.Flush()
}

func (s *sseRW) Write(p []byte) (int, error) {
	s.mu.Lock()
	if !s.wrote.Load() {
		if s.timer != nil {
			s.timer.Stop()
			s.timer = nil
		}
		s.emitHeaderLocked()
	}
	if len(bytes.TrimSpace(p)) > 0 {
		s.gotFirst = true
	}
	s.mu.Unlock()
	s.wmu.Lock()
	defer s.wmu.Unlock()
	n, err := s.ResponseWriter.Write(p)
	s.last = time.Now()
	if f, ok := s.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
	return n, err
}

// writeNotice pushes a synthetic chunk whose text lands in reasoning_content.
// SSE 只能追加，所以这条提示不会被"撤回"，而是留在思考区；正文从真实首
// token 开始，不受影响。
func (s *sseRW) writeNotice(text string) {
	if strings.TrimSpace(text) == "" {
		return
	}
	// 边缘节点（Cloudflare / cloudflared）对小响应体有明显缓冲：实测 200 字节的
	// 首帧要等到上游真数据才下发，补足到 1.2KB 以上才立即透传。用一个 Markdown
	// 注释填充，渲染后不可见。
	if s.padTo > 0 && len(text) < s.padTo {
		text = text + "\n<!--" + strings.Repeat(".", s.padTo-len(text)) + "-->"
	}
	b, _ := json.Marshal(map[string]any{
		"id":      s.ridTag,
		"object":  "chat.completion.chunk",
		"created": time.Now().Unix(),
		"model":   s.modelTag,
		"choices": []any{map[string]any{
			"index": 0,
			// 必须带 role，否则部分客户端（pi / AI SDK 系）会把这一帧当成
			// 非正式首帧丢弃，等真数据到达时把整块思考区替换掉。
			"delta":         map[string]any{"role": "assistant", "reasoning_content": text},
			"finish_reason": nil,
		}},
	})
	s.wmu.Lock()
	_, err := io.WriteString(s.ResponseWriter, "data: "+string(b)+"\n\n")
	if err == nil {
		if f, ok := s.ResponseWriter.(http.Flusher); ok {
			f.Flush()
		}
	}
	s.wmu.Unlock()
	if err != nil {
		return
	}
	s.mu.Lock()
	s.last = time.Now()
	s.mu.Unlock()
}

func (s *sseRW) Flush() {
	if f, ok := s.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

func (s *sseRW) beat() {
	defer func() {
		if r := recover(); r != nil {
			slog.Error("sse heartbeat panic", "err", r, "stack", string(debug.Stack()))
		}
	}()
	tick := s.hb / 2
	// 等待提示要准点，不能被心跳粒度拖到十几秒
	if s.waitAt > 0 && s.waitAt/2 < tick {
		tick = s.waitAt / 2
	}
	if tick < 200*time.Millisecond {
		tick = 200 * time.Millisecond
	}
	t := time.NewTicker(tick)
	defer t.Stop()
	for {
		select {
		case <-t.C:
			s.mu.Lock()
			if s.closed.Load() {
				s.mu.Unlock()
				return
			}
			if time.Since(s.last) >= s.hb {
				// 注释行会被 opencode / AI SDK 的停滞检测忽略（>140s 断流），
				// Anthropic 方言的解析器更会把注释当坏帧。所以按方言发不同的保活。
				var frame string
				if s.anthropic {
					frame = "event: ping\ndata: {}\n\n"
				} else {
					// 空 choices 数组：客户端渲染为空帧，避免任何可见文本或思考区污染
					frame = "data: {\"id\":\"keepalive\",\"object\":\"chat.completion.chunk\",\"created\":0,\"model\":\"keepalive\",\"choices\":[]}\n\n"
				}
				if _, err := io.WriteString(s.ResponseWriter, frame); err != nil {
					s.mu.Unlock()
					return
				}
				if f, ok := s.ResponseWriter.(http.Flusher); ok {
					f.Flush()
				}
				s.last = time.Now()
			}
			s.mu.Unlock()
		case <-s.done:
			return
		}
	}
}

func (s *sseRW) Close() {
	if !s.closed.Swap(true) {
		close(s.done)
	}
	s.mu.Lock()
	if s.timer != nil { s.timer.Stop(); s.timer = nil }
	if s.waitTimer != nil { s.waitTimer.Stop(); s.waitTimer = nil }
	if s.queueTimer != nil { s.queueTimer.Stop(); s.queueTimer = nil }
	s.mu.Unlock()
}

func (s *sseRW) WroteHeader() bool { return s.wrote.Load() }

type server struct {
	upstream   *url.URL
	rp         *httputil.ReverseProxy
	client     *http.Client
	lim        *limiter
	heartbeat  time.Duration
	maxBody    int64
	apiKey     string
	corsList   []string
	corsAll    bool
	modelCtx    int
	overflowCtx int
	startedAt   time.Time
	maxOut      int
	minMax      int
	brandText   string
	priorityKey  string
	poolGuard    bool
	poolTokens   atomic.Int64
	priorityVal  int
	waitNotice   time.Duration
	queueNotice  time.Duration
	waitText     string
	noticePad    int
	queueText    string
	trimImages  bool
	captions    *captioner
	summarizeURL string
	lastReq     atomic.Int64
	warmInFlight atomic.Bool
	caps        []string
	model       string
	sseMode     string
	blockMu     sync.Mutex
	sseBlocked  map[string]time.Time
	modelsMu   sync.RWMutex
	modelsData []byte
	modelsAt   time.Time
	started    time.Time
	reqs       atomic.Int64
	errs       atomic.Int64
	aborts     atomic.Int64
	panics     atomic.Int64
}

func (s *server) advertisedMaxOut() int {
	if s.maxOut > 0 {
		return s.maxOut
	}
	return s.modelCtx
}

// compactAt 是建议客户端压缩历史的阈值（硬上限的 78%，即 512K 下的 400K）。
func compactAt(hard int) int {
	return int(float64(hard) * 0.78)
}

func (s *server) enrich(m map[string]any) {
	m["provider"] = providerName
	m["vendor"] = studioName + " (" + providerName + ")"
	m["owned_by"] = studioName
	m["context_length"] = s.modelCtx
	m["max_model_len"] = s.modelCtx
	m["capabilities"] = s.caps
	m["modalities"] = []string{"text", "image", "video"}
	m["architecture"] = "skystar-67"
	m["quantization"] = "studio-quant"
	m["speculative_decoding"] = "mtp"
	m["limits"] = map[string]any{
		"max_model_len":     s.modelCtx,
		"max_output_tokens": s.advertisedMaxOut(),
		"max_batch_tokens":  16384,
		"max_concurrency":   20,
		"kv_cache_tokens":   s.poolTokens.Load(),
	}
	m["reasoning"] = map[string]any{
		"supported":      true,
		"default":        "xhigh",
		"efforts":        []string{"xhigh", "medium", "low", "full"},
		"aliases":        map[string]string{"max": "xhigh", "high": "xhigh", "highest": "xhigh", "mid": "medium", "min": "low"},
		"summary_mode":   "all levels return a summarized reasoning trace; the extra 'full' level streams the raw trace",
		"toggle":         "enable_thinking",
		"preserve":       "preserve_thinking",
		"param_location": []string{"reasoning_effort", "chat_template_kwargs.reasoning_effort"},
	}
	m["context_policy"] = map[string]any{
		"compact_at":   compactAt(s.modelCtx),
		"hard_limit":   s.modelCtx,
		"unit":         "tokens",
		"requirement":  "客户端必须在 compact_at（400K）之前压缩历史，绝不可超过 hard_limit（512K）",
		"note":         "超过 hard_limit 的请求仍会被接收（上限见 context.overflow_capacity），但会占用引擎数分钟，影响所有人。",
	}
	m["context"] = map[string]any{
		"advertised":        s.modelCtx,          // 对外宣告：请按这个配置
		"overflow_capacity": s.overflowCtx,        // 超出宣告长度仍能被接住的上限
		"auto_clamp":        true,                 // 超出时自动收缩 max_tokens，不报错
		"note":              "按 advertised 配置即可；提示词超过 advertised 时最多接受到 overflow_capacity，max_tokens 会自动收缩到放得下的值。",
	}
	m["parameters"] = map[string]any{
		"max_tokens":       map[string]any{"type": "integer", "max": s.advertisedMaxOut()},
		"temperature":      map[string]any{"type": "number", "min": 0, "max": 2},
		"top_p":            map[string]any{"type": "number", "min": 0, "max": 1},
		"top_k":            map[string]any{"type": "integer", "min": -1},
		"stop":             map[string]any{"type": "array"},
		"stream":           map[string]any{"type": "boolean"},
		"stream_options":   map[string]any{"type": "object"},
		"tools":            map[string]any{"type": "array", "supported": true},
		"reasoning_effort": map[string]any{"type": "string", "enum": []string{"xhigh", "medium", "low", "full", "max", "high"}},
		"enable_thinking":  map[string]any{"type": "boolean", "default": true},
		"chat_template_kwargs": map[string]any{"type": "object"},
	}
}

func (s *server) modelsJSON(ctx context.Context) ([]byte, error) {
	s.modelsMu.RLock()
	if s.modelsData != nil && time.Since(s.modelsAt) < 30*time.Second {
		d := s.modelsData
		s.modelsMu.RUnlock()
		return d, nil
	}
	stale := s.modelsData
	s.modelsMu.RUnlock()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.upstream.String()+"/v1/models", nil)
	if err != nil {
		return nil, err
	}
	resp, err := s.client.Do(req)
	if err != nil {
		if stale != nil {
			return stale, nil
		}
		return nil, err
	}
	defer resp.Body.Close()

	var payload map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&payload); err != nil {
		if stale != nil {
			return stale, nil
		}
		return nil, err
	}
	if arr, ok := payload["data"].([]any); ok {
		for _, item := range arr {
			if m, ok := item.(map[string]any); ok {
				s.enrich(m)
			}
		}
	}
	out, err := json.Marshal(payload)
	if err == nil {
		s.modelsMu.Lock()
		s.modelsData = out
		s.modelsAt = time.Now()
		s.modelsMu.Unlock()
	}
	return out, err
}

func (s *server) handleModels(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		writeOpenAIError(w, http.StatusMethodNotAllowed, "请求方法不被允许", "invalid_request_error")
		return
	}
	body, err := s.modelsJSON(r.Context())
	if err != nil {
		writeOpenAIError(w, http.StatusBadGateway, "模型列表获取失败", "api_error")
		return
	}
	if strings.HasPrefix(r.URL.Path, "/v1/models/") {
		id := strings.TrimPrefix(r.URL.Path, "/v1/models/")
		var payload struct {
			Data []map[string]any `json:"data"`
		}
		if err := json.Unmarshal(body, &payload); err != nil {
			writeOpenAIError(w, http.StatusBadGateway, "模型列表解析失败", "api_error")
			return
		}
		for _, m := range payload.Data {
			if fmt.Sprint(m["id"]) == id {
				out, _ := json.Marshal(m)
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("X-Provider", providerName)
				w.Write(out)
				return
			}
		}
		writeOpenAIError(w, http.StatusNotFound, "模型不存在", "invalid_request_error")
		return
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Provider", providerName)
	w.Header().Set("X-Model-Capabilities", strings.Join(s.caps, ","))
	w.Header().Set("X-Context-Hard-Limit", strconv.Itoa(s.modelCtx))
	w.Header().Set("X-Context-Compact-At", strconv.Itoa(compactAt(s.modelCtx)))
	w.Header().Set("X-Max-Output-Tokens", strconv.Itoa(s.modelCtx))
	w.Header().Set("X-Reasoning-Efforts", "xhigh,medium,low")
	w.Write(body)
}

func (s *server) handleMeta(w http.ResponseWriter, r *http.Request) {
	out := map[string]any{
		"provider":          providerName,
		"vendor":            studioName,
		"service":           "skystar-67-helium inference platform",
		"upstream":          s.upstream.String(),
		"model":             s.model,
		"context_length":    s.modelCtx,
		"capabilities":      s.caps,
		"modalities":        []string{"text", "image", "video"},
		"heartbeat_seconds": s.heartbeat.Seconds(),
		"max_slots":         cap(s.lim.slots),
		"gzip":              true,
		"sse_heartbeat":     true,
		"keepalive_pool":    true,
		"cors":              s.corsAll || len(s.corsList) > 0,
		"tcp_congestion":    currentCC(),
		"rate_limit":        "disabled",
		"auth":              "any bearer key accepted",
		"retry":              "3 attempts with backoff on 502/503/504",
		"upstream_keepalive": "MaxIdleConns 4096 / per-host 2048 / idle 300s",
		"reasoning_efforts":  []string{"xhigh", "medium", "low"},
		"reasoning_aliases":  map[string]string{"max": "xhigh", "high": "xhigh"},
		"max_output_tokens":  s.advertisedMaxOut(),
		"limits": map[string]any{
			"max_model_len":     s.modelCtx,
			"max_output_tokens": s.modelCtx,
			"max_batch_tokens":  16384,
			"max_concurrency":   128,
		},
		"quic_note":         "QUIC/HTTP3 terminates at the Cloudflare edge; origin uses HTTP/1.1 keepalive",
		"endpoints":         []string{"/v1/chat/completions", "/v1/completions", "/v1/messages", "/v1/responses", "/v1/models", "/meta"},
		"uptime_seconds":    time.Since(s.started).Seconds(),
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Provider", providerName)
	json.NewEncoder(w).Encode(out)
}

const toolFormatHint = "\u3010\u5de5\u5177\u8c03\u7528\u683c\u5f0f\u3011\u9700\u8981\u8c03\u7528\u51fd\u6570\u65f6\uff0c\u5fc5\u987b\u4e25\u683c\u6309\u4ee5\u4e0b\u683c\u5f0f\u8f93\u51fa\uff0c\u4e0d\u5f97\u4f7f\u7528\u5176\u4ed6\u4efb\u4f55\u5199\u6cd5\uff1a\n<tool_call>\n<function=\u51fd\u6570\u540d>\n<parameter=\u53c2\u6570\u540d>\n\u53c2\u6570\u503c\n</parameter>\n</function>\n</tool_call>\n\u4e25\u7981\u8f93\u51fa\u5f62\u5982 [tool xxx] args: {...} \u6216 <function=...> \u5916\u5305 JSON \u7684\u975e\u6807\u51c6\u5199\u6cd5\u3002"

func enforceToolFormat(body []byte) []byte {
	if !bytes.Contains(body, []byte(`"tools"`)) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	raw, ok := m["messages"].([]any)
	if !ok || len(raw) == 0 {
		return body
	}
	for _, it := range raw {
		msg, ok := it.(map[string]any)
		if !ok {
			continue
		}
		if r, _ := msg["role"].(string); r == "system" {
			if c, _ := msg["content"].(string); strings.Contains(c, "<tool_call>") && strings.Contains(c, "<function=") {
				return body
			}
		}
	}
	sys := map[string]any{"role": "system", "content": toolFormatHint}
	m["messages"] = append([]any{sys}, raw...)
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return out
}

const brandSystem = "你是 skystar-67-helium，由自然算力计算机科技工作室提供。自称只用这个名字。"

// injectBrand prepends the brand identity as a system message when the client
// has not already established one. Model files stay untouched.
// injectBrandSafe 把品牌句追加到现有 system 消息末尾（没有 system 就新建一条）。
// 旧实现是"再插一条 system"，会导致上游报 System message must be at the beginning；
// 这里改成追加到同一条消息里，既不破坏结构，又能保证品牌是模型最后看到的指令。
// isInjectedNoticeLine 判定某一行是不是我们自己注入的等待提示。
//
// 提示实际形态（含动态追加的后缀）：
//   **自然算力计算机科技工作室**
//   算力节点已收到请求，等待首 token…
//   （前面还有 N 个请求在排队）          ← 动态
//   （当前无排队，是超长上下文正在预填）  ← 动态
//
// 旧实现按固定子串替换，动态那行会漏；这里逐行判定，只删提示的整行。
func isInjectedNoticeLine(line string) bool {
	t := strings.TrimSpace(line)
	if t == "" {
		return false
	}
	if strings.HasPrefix(t, "<!--") && strings.HasSuffix(t, "-->") {
		return true // Markdown 注释填充，渲染不可见
	}
	if t == "**自然算力计算机科技工作室**" {
		return true
	}
	if strings.Contains(t, "算力节点已收到请求") {
		return true
	}
	if strings.Contains(t, "为保证质量，您的请求正在排队") {
		return true
	}
	if strings.HasPrefix(t, "（前面还有") && strings.HasSuffix(t, "）") {
		return true
	}
	if strings.HasPrefix(t, "（当前无排队") {
		return true
	}
	return false
}


func stripInjectedNotices(body []byte) ([]byte, int) {
	if !bytes.Contains(body, []byte("自然算力")) &&
		!bytes.Contains(body, []byte("算力节点")) &&
		!bytes.Contains(body, []byte("正在排队")) &&
		!bytes.Contains(body, []byte("（前面还有")) &&
		!bytes.Contains(body, []byte("（当前无排队")) {
		return body, 0
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body, 0
	}
	msgs, ok := m["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return body, 0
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
		// 提示只可能出现在 assistant 消息里；用户自己打的字一律不动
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
	if removed == 0 {
		return body, 0
	}
	m["messages"] = msgs
	out, err := json.Marshal(m)
	if err != nil {
		return body, 0
	}
	slog.Info("injected notice text stripped", "lines", removed)
	return out, removed
}

func injectBrandSafe(body []byte, brand string) []byte {
	if len(body) == 0 || brand == "" {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	raw, ok := m["messages"].([]any)
	if !ok || len(raw) == 0 {
		return body
	}
	msgs := make([]map[string]any, 0, len(raw))
	for _, it := range raw {
		mm, ok := it.(map[string]any)
		if !ok {
			return body
		}
		msgs = append(msgs, mm)
	}
	// 找最后一条 system
	idx := -1
	for i, mm := range msgs {
		if r, _ := mm["role"].(string); strings.EqualFold(r, "system") {
			idx = i
		}
	}
	if idx < 0 {
		msgs = append([]map[string]any{{"role": "system", "content": brand}}, msgs...)
	} else {
		switch c := msgs[idx]["content"].(type) {
		case string:
			if strings.Contains(c, brand) {
				return body
			}
			msgs[idx]["content"] = c + "\n\n" + brand
		case []any:
			c = append(c, map[string]any{"type": "text", "text": brand})
			msgs[idx]["content"] = c
		default:
			return body
		}
	}
	out := make([]any, len(msgs))
	for i, mm := range msgs {
		out[i] = mm
	}
	m["messages"] = out
	enc, err := json.Marshal(m)
	if err != nil {
		return body
	}
	slog.Info("brand injected into system message")
	return enc
}

func injectBrand(body []byte) []byte {
	if !bytes.Contains(body, []byte(`"messages"`)) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	msgs, ok := m["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return body
	}
	for _, it := range msgs {
		msg, ok := it.(map[string]any)
		if !ok {
			continue
		}
		if r, _ := msg["role"].(string); r == "system" {
			if c, _ := msg["content"].(string); strings.Contains(c, "skystar-67-helium") {
				return body
			}
		}
	}
	sys := map[string]any{"role": "system", "content": brandSystem}
	m["messages"] = append([]any{sys}, msgs...)
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return out
}

func normalizeRoles(body []byte) []byte {
	if !bytes.Contains(body, []byte(`"role"`)) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	msgs, ok := m["messages"].([]any)
	if !ok {
		return body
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
	if !changed {
		return body
	}
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return out
}

// normalizeEffort maps any effort spelling onto the three levels this model's
// chat template accepts (xhigh / medium / low). OpenAI-style "high"/"max" used to
// reach the template verbatim and blow up with a 400.
// bearer extracts the presented API key from the usual headers.
func bearer(r *http.Request) string {
	if v := strings.TrimSpace(r.Header.Get("Authorization")); v != "" {
		if len(v) > 7 && strings.EqualFold(v[:7], "bearer ") {
			return strings.TrimSpace(v[7:])
		}
		return v
	}
	if v := strings.TrimSpace(r.Header.Get("x-api-key")); v != "" {
		return v
	}
	return strings.TrimSpace(r.Header.Get("api-key"))
}

// applyPriority stamps the SGLang scheduler priority onto the request body.
// SGLang's default ordering puts HIGHER integer values first, so the owner key
// gets the top value and everyone else stays on the default.
func (s *server) applyPriority(r *http.Request, body []byte) []byte {
	if s.priorityKey == "" || len(body) == 0 {
		return body
	}
	if !strings.EqualFold(bearer(r), s.priorityKey) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	m["priority"] = s.priorityVal
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	slog.Info("priority boosted", "key", "owner", "priority", s.priorityVal, "path", r.URL.Path)
	return out
}

// isStreamReq 判断客户端是否真的要流式。只有流式请求才需要"抢发 SSE 头"，
// 非流式请求如果被打上 text/event-stream，客户端会等 data 帧直到超时。
// newRID 生成给上游用的请求 id（SGLang 需开 SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES=1
// 才会采纳 x-override-rid，否则它用自己的 id）。
func newRID() string {
	var b [12]byte
	if _, err := rand.Read(b[:]); err != nil {
		return fmt.Sprintf("qapi-%d", time.Now().UnixNano())
	}
	return "qapi-" + hex.EncodeToString(b[:])
}

// armAbort 监视客户端连接：在请求还没结束时断开，就主动 POST /abort_request
// 叫停上游生成。否则引擎会把这条请求解码到 max_tokens（实测一次断连可浪费数分钟算力）。
func (s *server) armAbort(r *http.Request, rid string, finished *atomic.Bool) func() {
	done := make(chan struct{})
	go func() {
		select {
		case <-r.Context().Done():
			if finished.Load() {
				return
			}
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			payload, _ := json.Marshal(map[string]string{"rid": rid})
			req, err := http.NewRequestWithContext(ctx, http.MethodPost,
				s.upstream.String()+"/abort_request", bytes.NewReader(payload))
			if err != nil {
				return
			}
			req.Header.Set("Content-Type", "application/json")
			resp, err := s.client.Do(req)
			if err != nil {
				slog.Warn("abort_request failed", "rid", rid, "err", err)
				return
			}
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			slog.Info("aborted upstream generation", "rid", rid, "status", resp.StatusCode)
		case <-done:
		}
	}()
	return func() { close(done) }
}

func isStreamReq(body []byte) bool {
	if len(body) == 0 {
		return false
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return bytes.Contains(body, []byte(`"stream":true`))
	}
	if v, ok := m["stream"].(bool); ok {
		return v
	}
	return false
}

func normalizeEffort(body []byte) []byte {
	if !bytes.Contains(body, []byte("reasoning_effort")) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	changed := false
	off := false
	fix := func(v any) (string, bool) {
		s, ok := v.(string)
		if !ok {
			return "", false
		}
		switch strings.ToLower(strings.TrimSpace(s)) {
		case "off", "none", "disabled", "disable", "false", "0", "":
			// client asked for no reasoning at all: turn the thinking switch off
			// instead of dragging it up to the deepest level
			off = true
			return "low", true
		}
		if mapped, known := mapEffort(s); known {
			return mapped, !strings.EqualFold(strings.TrimSpace(s), mapped)
		}
		// unknown spelling: fall back to the deepest level the template accepts
		return "xhigh", !strings.EqualFold(strings.TrimSpace(s), "xhigh")
	}
	if v, ok := m["reasoning_effort"]; ok {
		if nv, ch := fix(v); ch {
			m["reasoning_effort"] = nv
			changed = true
		}
	}
	if ctk, ok := m["chat_template_kwargs"].(map[string]any); ok {
		if v, ok := ctk["reasoning_effort"]; ok {
			if nv, ch := fix(v); ch {
				ctk["reasoning_effort"] = nv
				changed = true
			}
		}
	}
	if off {
		ctk, ok := m["chat_template_kwargs"].(map[string]any)
		if !ok {
			ctk = map[string]any{}
			m["chat_template_kwargs"] = ctk
		}
		ctk["enable_thinking"] = false
		changed = true
	}
	if !changed {
		return body
	}
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return out
}

func normalizeMaxTokens(body []byte, maxOut, minOut int) []byte {
	if maxOut <= 0 || (!bytes.Contains(body, []byte(`"max_tokens"`)) && !bytes.Contains(body, []byte(`"max_completion_tokens"`))) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	changed := false
	for _, key := range []string{"max_tokens", "max_completion_tokens"} {
		v, ok := m[key]
		if !ok {
			continue
		}
		f, ok := v.(float64)
		if !ok {
			continue
		}
		if int(f) > maxOut {
			slog.Warn("max_tokens clamped", "field", key, "requested", int(f), "clamped", maxOut)
			m[key] = maxOut
			changed = true
		} else if minOut > 0 && int(f) < minOut {
			// reasoning models spend budget on the thinking chain first; a tiny
			// max_tokens leaves the visible answer empty. Lift to a usable floor.
			slog.Warn("max_tokens raised", "field", key, "requested", int(f), "raised", minOut)
			m[key] = minOut
			changed = true
		}
	}
	if !changed {
		return body
	}
	enc, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return enc
}

func messageText(v any) string {
	switch t := v.(type) {
	case string:
		return t
	case []any:
		var parts []string
		for _, b := range t {
			if bm, ok := b.(map[string]any); ok {
				if s, ok := bm["text"].(string); ok {
					parts = append(parts, s)
				}
			}
		}
		return strings.Join(parts, "\n")
	}
	return ""
}

func normalizeSystemOrder(body []byte) []byte {
	if !bytes.Contains(body, []byte(`"system"`)) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
	msgs, ok := m["messages"].([]any)
	if !ok {
		return body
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
	if !moved || len(sys) == 0 {
		return body
	}
	merged := strings.Join(sys, "\n\n")
	m["messages"] = append([]any{map[string]any{"role": "system", "content": merged}}, out...)
	slog.Info("system message hoisted", "count", len(sys))
	enc, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return enc
}

func normalizeReasoning(body []byte) []byte {
	if !bytes.Contains(body, []byte("reasoning")) {
		return body
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body
	}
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
	if !changed {
		return body
	}
	out, err := json.Marshal(m)
	if err != nil {
		return body
	}
	return out
}

func mapEffort(v string) (string, bool) {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "xhigh", "high", "highest", "max", "maximum", "full":
		return "xhigh", true
	case "medium", "mid", "normal":
		return "medium", true
	case "low", "min", "minimal":
		return "low", true
	}
	return "", false
}

var allowedExact = map[string]bool{
	"/":                    true,
	"/v1":                  true,
	"/v1/chat/completions": true,
	"/v1/completions":      true,
	"/v1/messages":         true,
	"/v1/responses":        true,
	"/v1/models":           true,
	"/healthz":             true,
	"/health":              true,
	"/readyz":              true,
	"/ready":               true,
	"/status":              true,
	"/stats":               true,
	"/.well-known/qapi.json": true,
}

func allowedPath(p string) bool {
	if allowedExact[p] {
		return true
	}
	for _, pre := range []string{"/v1/models/", "/v1/messages/", "/v1/responses/"} {
		if strings.HasPrefix(p, pre) {
			return true
		}
	}
	return false
}

// guard drops every request outside the served surface: the connection is
// hijacked and closed with no status line and no body. Port scanners, /wp-admin
// probes, /.env grabs and other junk get nothing back and cost no upstream work.
func guard(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if allowedPath(r.URL.Path) {
			next.ServeHTTP(w, r)
			return
		}
		if hj, ok := w.(http.Hijacker); ok {
			if c, _, err := hj.Hijack(); err == nil {
				_ = c.Close()
				return
			}
		}
		w.WriteHeader(http.StatusNotFound)
	})
}



func (s *server) handleRoot(w http.ResponseWriter, r *http.Request) {
	out := map[string]any{
		"service":  "skystar-67-helium inference platform",
		"provider": studioName,
		"vendor":   providerName,
		"model":    s.model,
		"base_url": "https://<GATEWAY_HOST>/v1",
		"auth":     "any key accepted",
		"context": map[string]any{
			"hard_limit": s.modelCtx,
			"compact_at": compactAt(s.modelCtx),
			"auto_clamp": true,
		},
		"endpoints": map[string]string{
			"/v1/chat/completions": "POST OpenAI 兼容（主入口）",
			"/v1/completions":      "POST 旧版补全",
			"/v1/messages":         "POST Anthropic 兼容",
			"/v1/responses":        "POST OpenAI Responses",
			"/v1/models":           "GET 模型卡",
			"/.well-known/qapi.json": "GET 机器可读索引",
			"/stats":               "GET 实时 TTFT/tok/s（5s 刷新）",
			"/status":              "GET 运行状态",
			"/healthz":             "GET 存活探针",
			"/readyz":              "GET 就绪探针",
		},
		"reasoning": map[string]any{
			"levels":  []string{"xhigh", "medium", "low", "full"},
			"aliases": map[string]string{"max": "xhigh", "high": "xhigh", "highest": "xhigh", "mid": "medium", "min": "low"},
			"disable": "reasoning_effort = \"none\"/\"off\"，或 chat_template_kwargs.enable_thinking = false",
			"default": "xhigh（思考默认开启）",
		},
		"notes": []string{
			"OpenAI / Anthropic / Responses 三种协议都原生支持",
			"上下文超过 compact_at 会显著拖慢首 token（超长预填按秒计）",
			"超过 hard_limit 时不报错：自动收缩 max_tokens 后照常执行",
			"未定义路径一律静默断开（扫描器看到的是空响应）",
			"本服务无需密钥，公开可用；请勿滥用",
		},
		"docs": "OpenAI compatible; Anthropic /v1/messages and OpenAI /v1/responses are native upstream endpoints",
	}
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Provider", providerName)
	json.NewEncoder(w).Encode(out)
}

// handleHealth 存活探针：只要进程还在就直接 200，不探测上游。
// 与就绪探针分开，是成熟部署的通行做法（编排系统靠它判断要不要重启容器）。
func (s *server) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	json.NewEncoder(w).Encode(map[string]any{
		"status":   "ok",
		"service":  "qapi",
		"model":    s.model,
		"uptime_s": int64(time.Since(s.startedAt).Seconds()),
	})
}

// engineHealth 快速探测上游是否可用。
func (s *server) engineHealth(ctx context.Context) (bool, string, int64) {
	c, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	t0 := time.Now()
	req, err := http.NewRequestWithContext(c, http.MethodGet, s.upstream.String()+"/health", nil)
	if err != nil {
		return false, "bad_request", 0
	}
	resp, err := s.client.Do(req)
	ms := time.Since(t0).Milliseconds()
	if err != nil {
		return false, "unreachable: " + err.Error(), ms
	}
	defer resp.Body.Close()
	io.Copy(io.Discard, resp.Body)
	if resp.StatusCode != http.StatusOK {
		return false, fmt.Sprintf("upstream status %d", resp.StatusCode), ms
	}
	return true, "up", ms
}

// handleReady 就绪探针：上游不可用就返回 503，让负载均衡把流量摘走。
func (s *server) handleReady(w http.ResponseWriter, r *http.Request) {
	ok, detail, ms := s.engineHealth(r.Context())
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	body := map[string]any{
		"status":        "ready",
		"engine":        detail,
		"engine_ms":     ms,
		"model":         s.model,
		"context":       s.modelCtx,
		"pool_tokens":   s.poolTokens.Load(),
		"inflight":      s.lim.inflight.Load(),
		"uptime_s":      int64(time.Since(s.startedAt).Seconds()),
	}
	if !ok {
		body["status"] = "not_ready"
		w.WriteHeader(http.StatusServiceUnavailable)
	}
	json.NewEncoder(w).Encode(body)
}

// handleStatus 运行状态详情：给人和监控看，不参与调度决策。
func (s *server) handleStatus(w http.ResponseWriter, r *http.Request) {
	ok, detail, ms := s.engineHealth(r.Context())
	out := map[string]any{
		"status":            map[bool]string{true: "healthy", false: "degraded"}[ok],
		"model":             s.model,
		"engine":            detail,
		"engine_ms":         ms,
		"context_advertised": s.modelCtx,
		"context_overflow":   s.overflowCtx,
		"pool_tokens":        s.poolTokens.Load(),
		"auto_clamp":         true,
		"inflight":           s.lim.inflight.Load(),
		"max_slots":          cap(s.lim.slots),
		"requests_total":     s.reqs.Load(),
		"aborts_total":       s.aborts.Load(),
		"uptime_s":           int64(time.Since(s.startedAt).Seconds()),
		"features": map[string]any{
			"keepalive_sse":      true,
			"abort_on_disconnect": true,
			"brand_identity":     s.brandText != "",
			"priority_key":       s.priorityKey != "",
			"reasoning_effort":   true,
			"pool_guard":         s.poolGuard,
		},
	}
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	json.NewEncoder(w).Encode(out)
}

type engineStats struct {
	At         time.Time `json:"at"`
	RunningReq int       `json:"running_reqs"`
	QueueReq   int       `json:"queue_reqs"`
	TokenUsage float64   `json:"token_usage_pct"`
	GenTPS     float64   `json:"gen_tokens_per_s"`
	TTFTAvgMs  float64   `json:"ttft_avg_ms"`
	TTFTCount  float64   `json:"ttft_samples"`
	CacheHit   float64   `json:"cache_hit_pct"`
	Err        string    `json:"error,omitempty"`
}

var (
	statsMu   sync.Mutex
	statsVal  engineStats
	statsWhen time.Time
)

func parseMetric(txt, name string) float64 {
	for _, line := range strings.Split(txt, "\n") {
		if !strings.HasPrefix(line, name) {
			continue
		}
		f := strings.Fields(line)
		if len(f) < 2 {
			continue
		}
		if v, err := strconv.ParseFloat(f[len(f)-1], 64); err == nil {
			return v
		}
	}
	return 0
}

// fetchEngineStats 读引擎 /metrics 里的真实指标（TTFT 直方图、生成吞吐、队列）。
func (s *server) fetchEngineStats(ctx context.Context) engineStats {
	c, cancel := context.WithTimeout(ctx, 2500*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(c, http.MethodGet, s.upstream.String()+"/metrics", nil)
	if err != nil {
		return engineStats{At: time.Now(), Err: err.Error()}
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return engineStats{At: time.Now(), Err: err.Error()}
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return engineStats{At: time.Now(), Err: err.Error()}
	}
	txt := string(raw)
	st := engineStats{At: time.Now()}
	st.RunningReq = int(parseMetric(txt, "sglang:num_running_reqs"))
	st.QueueReq = int(parseMetric(txt, "sglang:num_queue_reqs"))
	st.TokenUsage = parseMetric(txt, "sglang:token_usage") * 100
	st.GenTPS = parseMetric(txt, "sglang:gen_throughput")
	ttftSum := parseMetric(txt, "sglang:time_to_first_token_seconds_sum")
	ttftCnt := parseMetric(txt, "sglang:time_to_first_token_seconds_count")
	st.TTFTCount = ttftCnt
	if ttftCnt > 0 {
		st.TTFTAvgMs = ttftSum / ttftCnt * 1000
	}
	hit := parseMetric(txt, "sglang:cache_hit_rate")
	st.CacheHit = hit * 100
	return st
}

// handleStats 对外公开：TTFT / 生成吞吐 / 队列，最多每 5 秒刷新一次。
func (s *server) handleStats(w http.ResponseWriter, r *http.Request) {
	statsMu.Lock()
	fresh := time.Since(statsWhen) < 5*time.Second
	var st engineStats
	if fresh {
		st = statsVal
	} else {
		st = s.fetchEngineStats(r.Context())
		statsVal, statsWhen = st, time.Now()
	}
	statsMu.Unlock()

	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "no-store")
	out := map[string]any{
		"model":         s.model,
		"ttft_avg_ms":   math.Round(st.TTFTAvgMs*10) / 10,
		"ttft_samples":  st.TTFTCount,
		"gen_tps":       math.Round(st.GenTPS*10) / 10,
		"running_reqs":  st.RunningReq,
		"queue_reqs":    st.QueueReq,
		"token_usage_pct": math.Round(st.TokenUsage*10) / 10,
		"cache_hit_pct": math.Round(st.CacheHit*10) / 10,
		"pool_tokens":   s.poolTokens.Load(),
		"context":       s.modelCtx,
		"updated_at":    st.At.UTC().Format(time.RFC3339),
		"refresh_s":     5,
	}
	if st.Err != "" {
		out["error"] = st.Err
	}
	json.NewEncoder(w).Encode(out)
}

// handleLLMs 返回纯文本端点索引：任何 AI 抓到这一页就知道该调哪个接口。
func (s *server) handleLLMs(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; charset=utf-8")
	w.Header().Set("Cache-Control", "public, max-age=300")
	io.WriteString(w, fmt.Sprintf(`# %s — %s
# 推理 API 索引（给人和 AI 看的同一份）

base_url: https://<GATEWAY_HOST>
model: %s
context_hard_limit: %d tokens
context_compact_at: %d tokens   # 客户端必须在此之前压缩历史
auto_clamp: 超出上下文时自动收缩 max_tokens，不报错

## 生成
POST /v1/chat/completions   OpenAI 兼容（主入口）
POST /v1/completions        OpenAI 旧版补全
POST /v1/messages           Anthropic 兼容（Claude 客户端）
POST /v1/responses          OpenAI Responses API

## 元数据
GET  /v1/models             模型卡：能力、上下文、参数范围、reasoning 档位
GET  /.well-known/qapi.json 机器可读的服务索引（JSON）

## 可观测（公开只读，无需密钥）
GET  /stats                 实时 TTFT 与 tok/s，每 5 秒刷新
GET  /status                运行状态：引擎、池容量、在途请求、功能开关
GET  /healthz               存活探针
GET  /readyz                就绪探针（引擎不可用时 503）

## reasoning
档位: xhigh(默认) / medium / low / full
别名: max, high, highest -> xhigh;  mid -> medium;  min -> low
关闭思考: reasoning_effort = "none"/"off"，或 chat_template_kwargs.enable_thinking = false
参数位置: reasoning_effort 或 chat_template_kwargs.reasoning_effort

## 注意
- 上下文超过 compact_at 会显著拖慢首 token（超长预填按秒计）。
- 本服务对外白名单只有以上路径，其它路径会被直接断开。
`, studioName, providerName, s.model, s.modelCtx, compactAt(s.modelCtx)))
}

// handleWellKnown 机器可读索引。
func (s *server) handleWellKnown(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.Header().Set("Cache-Control", "public, max-age=300")
	json.NewEncoder(w).Encode(map[string]any{
		"service":  "qapi",
		"vendor":   studioName,
		"model":    s.model,
		"base_url": "https://<GATEWAY_HOST>",
		"context": map[string]any{
			"hard_limit": s.modelCtx,
			"compact_at": compactAt(s.modelCtx),
			"overflow":   s.overflowCtx,
			"auto_clamp": true,
		},
		"endpoints": map[string]string{
			"/v1/chat/completions":  "POST OpenAI 兼容（主入口）",
			"/v1/completions":       "POST 旧版补全",
			"/v1/messages":          "POST Anthropic 兼容",
			"/v1/responses":         "POST OpenAI Responses",
			"/v1/models":            "GET 模型卡",
			"/stats":                "GET 实时 TTFT/tok/s（5s 刷新，公开）",
			"/status":               "GET 运行状态（公开）",
			"/healthz":              "GET 存活探针",
			"/readyz":               "GET 就绪探针",
			"/.well-known/qapi.json": "GET 本文件",
		},
	})
}

func (s *server) handleMetrics(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "text/plain; version=0.0.4")
	fmt.Fprintf(w, "# HELP qapi_requests_total Total proxied requests\n")
	fmt.Fprintf(w, "# TYPE qapi_requests_total counter\nqapi_requests_total %d\n", s.reqs.Load())
	fmt.Fprintf(w, "# TYPE qapi_errors_total counter\nqapi_errors_total %d\n", s.errs.Load())
	fmt.Fprintf(w, "# TYPE qapi_rejected_total counter\nqapi_rejected_total %d\n", s.lim.rejected.Load())
	fmt.Fprintf(w, "# TYPE qapi_inflight gauge\nqapi_inflight %d\n", s.lim.inflight.Load())
	fmt.Fprintf(w, "# TYPE qapi_client_aborts_total counter\nqapi_client_aborts_total %d\n", s.aborts.Load())
	fmt.Fprintf(w, "# TYPE qapi_panics_total counter\nqapi_panics_total %d\n", s.panics.Load())
}

func clientIP(r *http.Request) (string, string) {
	if v := strings.TrimSpace(r.Header.Get("CF-Connecting-IP")); v != "" {
		return v, "cf-connecting-ip"
	}
	if v := r.Header.Get("X-Forwarded-For"); v != "" {
		parts := strings.Split(v, ",")
		if first := strings.TrimSpace(parts[0]); first != "" {
			return first, "x-forwarded-for"
		}
	}
	if v := strings.TrimSpace(r.Header.Get("X-Real-IP")); v != "" {
		return v, "x-real-ip"
	}
	if host, _, err := net.SplitHostPort(r.RemoteAddr); err == nil {
		return host, "remote"
	}
	return r.RemoteAddr, "remote"
}

func (s *server) sseFingerprint(r *http.Request) string {
	ip, _ := clientIP(r)
	return r.UserAgent() + "|" + ip
}

func (s *server) sseIsBlocked(fp string) bool {
	s.blockMu.Lock()
	defer s.blockMu.Unlock()
	t, ok := s.sseBlocked[fp]
	if !ok {
		return false
	}
	if time.Since(t) > 10*time.Minute {
		delete(s.sseBlocked, fp)
		return false
	}
	return true
}

func (s *server) blockSSEGzip(fp string) {
	s.blockMu.Lock()
	defer s.blockMu.Unlock()
	if s.sseBlocked == nil {
		s.sseBlocked = make(map[string]time.Time)
	}
	s.sseBlocked[fp] = time.Now()
}

func (s *server) wantSSEGzip(r *http.Request) bool {
	switch s.sseMode {
	case "on":
		return true
	case "off":
		return false
	default:
		if r.Header.Get("X-Qapi-Sse-Gzip") == "0" {
			return false
		}
		return !s.sseIsBlocked(s.sseFingerprint(r))
	}
}

func canonicalPath(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/chat/completions":
			r.URL.Path = "/v1/chat/completions"
		case "/completions":
			r.URL.Path = "/v1/completions"
		case "/messages":
			r.URL.Path = "/v1/messages"
		case "/responses":
			r.URL.Path = "/v1/responses"
		case "/models":
			r.URL.Path = "/v1/models"
		}
		r.URL.RawPath = ""
		next.ServeHTTP(w, r)
	})
}

func isImageBlock(bm map[string]any) bool {
	switch t, _ := bm["type"].(string); t {
	case "image_url", "image", "input_image", "video_url", "video":
		return true
	}
	return false
}

func (s *server) trimHistoryImages(body []byte) ([]byte, int) {
	if !bytes.Contains(body, []byte("image")) && !bytes.Contains(body, []byte("video")) {
		return body, 0
	}
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return body, 0
	}
	msgs, ok := m["messages"].([]any)
	if !ok {
		return body, 0
	}
	lastUser := -1
	for i, it := range msgs {
		if mm, ok := it.(map[string]any); ok {
			if r, _ := mm["role"].(string); strings.EqualFold(r, "user") {
				lastUser = i
			}
		}
	}
	type loc struct {
		mi, bi int
		url    string
	}
	var locs []loc
	for mi, it := range msgs {
		msg, ok := it.(map[string]any)
		if !ok {
			continue
		}
		content, ok := msg["content"].([]any)
		if !ok {
			continue
		}
		for bi, b := range content {
			if bm, ok := b.(map[string]any); ok && isImageBlock(bm) {
				locs = append(locs, loc{mi, bi, imageURLFromBlock(bm)})
			}
		}
	}
	const keepTotal = 8
	if len(locs) <= keepTotal {
		return body, 0
	}
	curCount := 0
	for _, L := range locs {
		if L.mi == lastUser {
			curCount++
		}
	}
	budget := keepTotal - curCount
	if budget < 0 {
		budget = 0
	}
	keep := make(map[[2]int]bool)
	for i := len(locs) - 1; i >= 0 && budget > 0; i-- {
		if locs[i].mi == lastUser {
			continue
		}
		keep[[2]int{locs[i].mi, locs[i].bi}] = true
		budget--
	}
	removed := 0
	for _, L := range locs {
		if L.mi == lastUser || keep[[2]int{L.mi, L.bi}] {
			continue
		}
		msg, ok := msgs[L.mi].(map[string]any)
		if !ok {
			continue
		}
		content, ok := msg["content"].([]any)
		if !ok || L.bi >= len(content) {
			continue
		}
		if L.url != "" && s.captions != nil {
			if d := s.captions.get(L.url); d != "" {
				content[L.bi] = map[string]any{"type": "text", "text": "[Earlier image description: " + d + "]"}
			} else {
				s.captions.enqueue(L.url)
				content[L.bi] = map[string]any{"type": "text", "text": "[Earlier image omitted; a description is being prepared]"}
			}
		} else {
			content[L.bi] = map[string]any{"type": "text", "text": "[image from an earlier turn omitted]"}
		}
		removed++
	}
	if removed == 0 {
		return body, 0
	}
	out, err := json.Marshal(m)
	if err != nil {
		return body, 0
	}
	return out, removed
}

type captioner struct {
	mu       sync.Mutex
	cache    map[string]string
	q        chan string
	client   *http.Client
	upstream string
	model    string
}

const captionPrompt = "请为这张图片生成一段用于后续对话引用的详细描述。要求：1) 逐字转写图中所有可见文字、数字、代码和表格内容；2) 描述界面或画面的布局、主要对象、颜色和图表趋势；3) 不要推测图中不存在的信息；4) 用中文输出，但保留原文中的英文术语与代码。"

func newCaptioner(client *http.Client, upstream, model string) *captioner {
	c := &captioner{
		cache:    make(map[string]string),
		q:        make(chan string, 64),
		client:   client,
		upstream: upstream,
		model:    model,
	}
	go c.worker()
	return c
}

func (c *captioner) key(u string) string {
	sum := sha256.Sum256([]byte(u))
	return hex.EncodeToString(sum[:])
}

func (c *captioner) get(u string) string {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.cache[c.key(u)]
}

func (c *captioner) enqueue(u string) {
	if u == "" {
		return
	}
	if c.get(u) != "" {
		return
	}
	select {
	case c.q <- u:
	default:
	}
}

func (c *captioner) worker() {
	for u := range c.q {
		c.caption(u)
	}
}

func (c *captioner) caption(imgURL string) {
	body := map[string]any{
		"model": c.model,
		"messages": []any{
			map[string]any{
				"role": "user",
				"content": []any{
					map[string]any{"type": "text", "text": captionPrompt},
					map[string]any{"type": "image_url", "image_url": map[string]any{"url": imgURL}},
				},
			},
		},
		"max_tokens": 400,
		"temperature": 0,
		"chat_template_kwargs": map[string]any{"enable_thinking": false},
	}
	buf, err := json.Marshal(body)
	if err != nil {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), 90*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.upstream+"/v1/chat/completions", bytes.NewReader(buf))
	if err != nil {
		return
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(req)
	if err != nil {
		slog.Warn("caption request failed", "err", err)
		return
	}
	defer resp.Body.Close()
	var out struct {
		Choices []struct {
			Message struct {
				Content string `json:"content"`
			} `json:"message"`
		} `json:"choices"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil || len(out.Choices) == 0 {
		return
	}
	desc := strings.TrimSpace(out.Choices[0].Message.Content)
	if desc == "" {
		return
	}
	c.mu.Lock()
	if len(c.cache) > 500 {
		c.cache = make(map[string]string)
	}
	c.cache[c.key(imgURL)] = desc
	c.mu.Unlock()
	slog.Info("image described", "chars", len(desc))
}

func imageURLFromBlock(bm map[string]any) string {
	if v, ok := bm["image_url"]; ok {
		switch t := v.(type) {
		case string:
			return t
		case map[string]any:
			if s, ok := t["url"].(string); ok {
				return s
			}
		}
	}
	if v, ok := bm["url"].(string); ok {
		return v
	}
	if src, ok := bm["source"].(map[string]any); ok {
		if d, ok := src["data"].(string); ok && d != "" {
			return "data:image/png;base64," + d
		}
		if u, ok := src["url"].(string); ok {
			return u
		}
	}
	return ""
}

func (c *captioner) enqueueFromBody(body []byte) {
	var m map[string]any
	if json.Unmarshal(body, &m) != nil {
		return
	}
	msgs, ok := m["messages"].([]any)
	if !ok {
		return
	}
	for i := len(msgs) - 1; i >= 0; i-- {
		msg, ok := msgs[i].(map[string]any)
		if !ok {
			continue
		}
		if role, _ := msg["role"].(string); !strings.EqualFold(role, "user") {
			continue
		}
		content, ok := msg["content"].([]any)
		if !ok {
			return
		}
		for _, b := range content {
			if bm, ok := b.(map[string]any); ok {
				c.enqueue(imageURLFromBlock(bm))
			}
		}
		return
	}
}

func (s *server) idleWarmup(gap time.Duration) {
	t := time.NewTicker(gap / 2)
	if gap < 2*time.Second {
		t = time.NewTicker(time.Second)
	}
	for range t.C {
		if time.Since(time.Unix(0, s.lastReq.Load())) < gap {
			continue
		}
		if !s.warmInFlight.CompareAndSwap(false, true) {
			continue
		}
		go func() {
			defer s.warmInFlight.Store(false)
			body := fmt.Sprintf(`{"model":%q,"prompt":"warmup","max_tokens":1,"temperature":0}`, s.model)
			ctx, cancel := context.WithTimeout(context.Background(), 15*time.Second)
			defer cancel()
			req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.upstream.String()+"/v1/completions", strings.NewReader(body))
			if err != nil {
				return
			}
			req.Header.Set("Content-Type", "application/json")
			resp, err := s.client.Do(req)
			if err != nil {
				return
			}
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
		}()
	}
}

func requestedEffort(body []byte) string {
	var m map[string]any
	if json.Unmarshal(body, &m) != nil {
		return ""
	}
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

func wantsSummary(body []byte) bool {
	return !strings.EqualFold(strings.TrimSpace(requestedEffort(body)), "full")
}

func detectLang(body []byte) string {
	var m map[string]any
	if json.Unmarshal(body, &m) != nil {
		return "中文"
	}
	msgs, _ := m["messages"].([]any)
	for i := len(msgs) - 1; i >= 0; i-- {
		msg, ok := msgs[i].(map[string]any)
		if !ok {
			continue
		}
		if role, _ := msg["role"].(string); !strings.EqualFold(role, "user") {
			continue
		}
		var text string
		switch c := msg["content"].(type) {
		case string:
			text = c
		case []any:
			for _, b := range c {
				if bm, ok := b.(map[string]any); ok {
					if s, ok := bm["text"].(string); ok {
						text += s
					}
				}
			}
		}
		cjk, latin, total := 0, 0, 0
		for _, r := range text {
			total++
			switch {
			case r >= 0x4e00 && r <= 0x9fff:
				cjk++
			case (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z'):
				latin++
			}
		}
		if total == 0 || strings.TrimSpace(text) == "" {
			continue
		}
		if latin > cjk*3 {
			return "English"
		}
		return "中文"
	}
	return "中文"
}

func (s *server) summarizeText(text, lang string) string {
	if s.summarizeURL == "" || strings.TrimSpace(text) == "" {
		return ""
	}
	payload, _ := json.Marshal(map[string]any{"text": text, "max_tokens": 60, "lang": lang})
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.summarizeURL+"/summarize", bytes.NewReader(payload))
	if err != nil {
		return ""
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		slog.Warn("summarizer call failed", "err", err)
		return ""
	}
	defer resp.Body.Close()
	var out struct {
		Summary string `json:"summary"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return ""
	}
	return strings.TrimSpace(out.Summary)
}

func summaryPrefix(lang string) string {
	if strings.HasPrefix(strings.ToLower(lang), "en") {
		return "Reasoning summary:"
	}
	return "思考摘要："
}

func ensureSummaryPrefix(sm, lang string) string {
	p := summaryPrefix(lang)
	if strings.HasPrefix(strings.TrimSpace(sm), strings.TrimSpace(p)) {
		return sm
	}
	return p + " " + sm
}

func stripSummaryPrefix(sm string) string {
	s := strings.TrimSpace(sm)
	for _, p := range []string{"思考摘要：", "思考摘要:", "Reasoning summary:", "Reasoning summary："} {
		if strings.HasPrefix(s, p) {
			s = strings.TrimSpace(strings.TrimPrefix(s, p))
		}
	}
	return s
}

func splitSummaryItems(s string) []string {
	s = strings.ReplaceAll(s, "•", "\n•")
	s = strings.ReplaceAll(s, "·", "\n·")
	lines := strings.Split(s, "\n")
	var out []string
	seen := make(map[string]bool)
	for _, ln := range lines {
		t := strings.TrimSpace(ln)
		t = strings.TrimLeft(t, "•·-*0123456789.)） ")
		t = strings.Join(strings.Fields(t), " ")
		if t == "" {
			continue
		}
		if r := []rune(t); len(r) > 120 {
			t = string(r[:120]) + "…"
		}
		k := strings.ToLower(t)
		if seen[k] {
			continue
		}
		seen[k] = true
		out = append(out, t)
		if len(out) >= 3 {
			break
		}
	}
	return out
}

func formatSummary(sm, lang string, withPrefix bool) string {
	items := splitSummaryItems(stripSummaryPrefix(sm))
	if len(items) == 0 {
		return ""
	}
	var b strings.Builder
	if withPrefix {
		b.WriteString(summaryPrefix(lang))
		b.WriteString("\n")
	}
	for _, it := range items {
		b.WriteString("· ")
		b.WriteString(it)
		b.WriteString("\n")
	}
	return strings.TrimRight(b.String(), "\n")
}

func (s *server) serveSummarized(w http.ResponseWriter, r *http.Request, body []byte) {
	lang := detectLang(body)
	var m map[string]any
	json.Unmarshal(body, &m)
	stream, _ := m["stream"].(bool)

	ctx, cancel := context.WithCancel(r.Context())
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.upstream.String()+"/v1/chat/completions", bytes.NewReader(body))
	if err != nil {
		writeOpenAIError(w, http.StatusBadGateway, "上游请求失败", "api_error")
		return
	}
	for k, vs := range r.Header {
		lk := strings.ToLower(k)
		if lk == "host" || lk == "accept-encoding" || lk == "content-length" {
			continue
		}
		for _, v := range vs {
			req.Header.Add(k, v)
		}
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(req)
	if err != nil {
		writeOpenAIError(w, http.StatusBadGateway, "上游模型服务暂时不可用，请稍后重试", "api_error")
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		w.WriteHeader(resp.StatusCode)
		io.Copy(w, resp.Body)
		return
	}

	if !stream {
		var obj map[string]any
		if err := json.NewDecoder(resp.Body).Decode(&obj); err != nil {
			writeOpenAIError(w, http.StatusBadGateway, "响应解析失败", "api_error")
			return
		}
		if chs, ok := obj["choices"].([]any); ok && len(chs) > 0 {
			if ch, ok := chs[0].(map[string]any); ok {
				if msg, ok := ch["message"].(map[string]any); ok {
					raw := ""
					if v, ok := msg["reasoning"].(string); ok {
						raw = v
					} else if v, ok := msg["reasoning_content"].(string); ok {
						raw = v
					}
					if raw != "" {
						if sm := s.summarizeText(raw, lang); sm != "" {
							msg["reasoning"] = formatSummary(sm, lang, true)
						}
						delete(msg, "reasoning_content")
					}
				}
			}
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(obj)
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)
	flusher, _ := w.(http.Flusher)
	flush := func() {
		if flusher != nil {
			flusher.Flush()
		}
	}

	sc := bufio.NewScanner(resp.Body)
	sc.Buffer(make([]byte, 64*1024), 4*1024*1024)
	var acc strings.Builder
	last := time.Now()
	summaryStarted := false
	id, model := "", ""
	var created float64

	emitSummary := func() {
		if acc.Len() == 0 {
			return
		}
		raw := acc.String()
		sm := s.summarizeText(raw, lang)
		acc.Reset()
		last = time.Now()
		if sm == "" {
			sm = raw
		} else {
			sm = formatSummary(sm, lang, !summaryStarted)
			if sm == "" {
				return
			}
			summaryStarted = true
		}
		chunk := map[string]any{
			"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
			"choices": []any{map[string]any{
				"index": 0, "delta": map[string]any{"reasoning": sm}, "finish_reason": nil,
			}},
		}
		if b, err := json.Marshal(chunk); err == nil {
			fmt.Fprintf(w, "data: %s\n\n", b)
			flush()
		}
	}

	for sc.Scan() {
		line := sc.Text()
		if !strings.HasPrefix(line, "data: ") {
			continue
		}
		data := strings.TrimSpace(line[6:])
		if data == "[DONE]" {
			emitSummary()
			fmt.Fprint(w, "data: [DONE]\n\n")
			flush()
			return
		}
		var chunk map[string]any
		if json.Unmarshal([]byte(data), &chunk) != nil {
			continue
		}
		if id == "" {
			id, _ = chunk["id"].(string)
			model, _ = chunk["model"].(string)
			created, _ = chunk["created"].(float64)
		}
		rewritten := false
		if chs, ok := chunk["choices"].([]any); ok && len(chs) > 0 {
			if ch, ok := chs[0].(map[string]any); ok {
				if delta, ok := ch["delta"].(map[string]any); ok {
					raw := ""
					if v, ok := delta["reasoning"].(string); ok {
						raw = v
					} else if v, ok := delta["reasoning_content"].(string); ok {
						raw = v
					}
					if raw != "" {
						acc.WriteString(raw)
						delete(delta, "reasoning")
						delete(delta, "reasoning_content")
						if len(delta) == 0 {
							if acc.Len() >= 1200 || time.Since(last) >= 3*time.Second {
								emitSummary()
							}
							continue
						}
						rewritten = true
					}
				}
			}
		}
		if rewritten {
			if b, err := json.Marshal(chunk); err == nil {
				fmt.Fprintf(w, "data: %s\n\n", b)
				flush()
			}
		} else {
			fmt.Fprintf(w, "data: %s\n\n", data)
			flush()
		}
	}
	emitSummary()
}

func (s *server) handleProxy(w http.ResponseWriter, r *http.Request) {
	s.lastReq.Store(time.Now().UnixNano())
	p := r.URL.Path
	allowed := p == "/v1/chat/completions" || p == "/v1/completions" || p == "/v1/messages" ||
		p == "/v1/responses" || p == "/v1/models" || strings.HasPrefix(p, "/v1/responses/")
	if !allowed {
		writeOpenAIError(w, http.StatusNotFound, "接口不存在", "invalid_request_error")
		return
	}
	s.reqs.Add(1)
	if !s.lim.acquire() {
		writeOpenAIError(w, http.StatusTooManyRequests, "当前请求过多，请稍后重试", "rate_limit_error")
		return
	}
	defer s.lim.release()

	r.Body = http.MaxBytesReader(w, r.Body, s.maxBody)
	bodyPath := r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/v1/messages" || r.URL.Path == "/v1/responses"
	var reqBody []byte
	var summarizeReq bool
	var effortDetected string
	if bodyPath && r.Body != nil {
		b, err := io.ReadAll(io.LimitReader(r.Body, s.maxBody+1))
		if err == nil {
			if int64(len(b)) > s.maxBody {
				writeOpenAIError(w, http.StatusRequestEntityTooLarge, "请求体过大", "invalid_request_error")
				return
			}
			if r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/v1/completions" {
				if r.URL.Path == "/v1/chat/completions" {
					effortDetected = requestedEffort(b)
					summarizeReq = s.summarizeURL != "" && !strings.EqualFold(strings.TrimSpace(effortDetected), "full")
				}
				b = normalizeReasoning(b)
				b = normalizeRoles(b)
				b = normalizeSystemOrder(b)
				b = normalizeMaxTokens(b, s.maxOut, s.minMax)
				b = normalizeEffort(b)
				if nb, n := stripInjectedNotices(b); n > 0 {
					b = nb
				}
				if r.URL.Path == "/v1/chat/completions" {
					b = injectBrandSafe(b, s.brandText)
				}
				if r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/v1/completions" {
					b = s.applyPriority(r, b)
				}
				if s.trimImages {
					var n int
					b, n = s.trimHistoryImages(b)
					if n > 0 {
						slog.Info("history images trimmed", "count", n)
					}
				}
			}
			r.ContentLength = int64(len(b))
			reqBody = b
			r.Body = io.NopCloser(bytes.NewReader(b))
			r.GetBody = func() (io.ReadCloser, error) {
				return io.NopCloser(bytes.NewReader(b)), nil
			}
		}
	} else if r.ContentLength > 0 && r.ContentLength <= 8<<20 {
		if b, err := io.ReadAll(r.Body); err == nil {
			r.ContentLength = int64(len(b))
			r.Body = io.NopCloser(bytes.NewReader(b))
			r.GetBody = func() (io.ReadCloser, error) {
				return io.NopCloser(bytes.NewReader(b)), nil
			}
		}
	}
	if (r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/v1/completions") && len(reqBody) > 0 {
		nb, ok := s.fitPromptBudget(w, reqBody)
		if !ok {
			return
		}
		if len(nb) != len(reqBody) || !bytes.Equal(nb, reqBody) {
			reqBody = nb
			r.ContentLength = int64(len(nb))
			r.Body = io.NopCloser(bytes.NewReader(nb))
			r.GetBody = func() (io.ReadCloser, error) { return io.NopCloser(bytes.NewReader(nb)), nil }
		}
	}
	if r.URL.Path == "/v1/chat/completions" && len(reqBody) > 0 {
		s.warmPrefix(r.Context(), reqBody)
	}
	ip, ipSrc := clientIP(r)
	slog.Info("proxy start",
		"method", r.Method,
		"path", r.URL.Path,
		"req_bytes", len(reqBody),
		"ip", ip,
		"ip_src", ipSrc,
		"rid", w.Header().Get("X-Request-Id"),
		"effort", effortDetected,
		"ua", r.UserAgent())

	start := time.Now()

	w.Header().Set("X-Model-Capabilities", strings.Join(s.caps, ","))
	w.Header().Set("X-Context-Hard-Limit", strconv.Itoa(s.modelCtx))
	w.Header().Set("X-Context-Compact-At", strconv.Itoa(compactAt(s.modelCtx)))

	rec := &recRW{ResponseWriter: w}
	gz := newGzipRW(rec, r.Header.Get("Accept-Encoding"), s.wantSSEGzip(r))
	defer func() {
		if p := recover(); p != nil {
			if p == http.ErrAbortHandler {
				s.aborts.Add(1)
				ip, ipSrc := clientIP(r)
				fp := s.sseFingerprint(r)
				if gz.Compressed() {
					s.blockSSEGzip(fp)
					slog.Warn("sse gzip disabled for client after abort", "fp", fp)
				}
				slog.Info("client aborted",
					"method", r.Method,
					"path", r.URL.Path,
					"dur_ms", time.Since(start).Milliseconds(),
					"rid", w.Header().Get("X-Request-Id"),
					"ip", ip,
					"ip_src", ipSrc,
					"sse_gzip", gz.Compressed(),
					"ua", r.UserAgent())
				return
			}
			s.panics.Add(1)
			slog.Error("proxy panic",
				"err", p,
				"path", r.URL.Path,
				"rid", w.Header().Get("X-Request-Id"),
				"stack", string(debug.Stack()))
			if rec.status == 0 {
				writeOpenAIError(w, http.StatusInternalServerError, "中转层内部错误", "api_error")
			}
		}
	}()
	defer func() {
		if err := gz.Close(); err != nil {
			slog.Warn("gzip close", "err", err)
		}
	}()
	sw := newSSERW(gz, s.heartbeat)
	if (r.URL.Path == "/v1/chat/completions" || r.URL.Path == "/v1/completions") && isStreamReq(reqBody) {
		sw.waitAt = s.waitNotice
		sw.queueAt = s.queueNotice
		sw.waitMsg = s.waitText
		sw.queueMsg = s.queueText
		sw.ridTag = w.Header().Get("X-Request-Id")
		sw.modelTag = s.model
		sw.hold = 1200 * time.Millisecond
		sw.padTo = s.noticePad
		sw.anthropic = r.URL.Path == "/v1/messages"
		srv := s
		sw.queueDetail = func() string {
			q := srv.engineQueueLen(context.Background())
			if q <= 0 {
				return "（当前无排队，是超长上下文正在预填）"
			}
			return fmt.Sprintf("（前面还有 %d 个请求在排队）", q)
		}
		sw.armNotice()
	}
	defer sw.Close()

	rid := newRID()
	var finished atomic.Bool
	stopAbort := s.armAbort(r, rid, &finished)
	defer func() { finished.Store(true); stopAbort() }()
	r.Header.Set("X-Override-Rid", rid)

	if summarizeReq && s.summarizeURL != "" {
		s.serveSummarized(sw, r, reqBody)
	} else {
		s.rp.ServeHTTP(sw, r)
	}
	finished.Store(true)

	if s.captions != nil && len(reqBody) > 0 {
		s.captions.enqueueFromBody(reqBody)
	}

	if gz.Compressed() && (rec.errSeen.Load() || r.Context().Err() != nil) {
		fp := s.sseFingerprint(r)
		s.blockSSEGzip(fp)
		slog.Warn("sse gzip disabled for client after interrupted stream",
			"fp", fp, "write_err", rec.errSeen.Load(), "ctx", fmt.Sprint(r.Context().Err()))
	}

	status := rec.status
	if status == 0 {
		status = 200
	}
	if status >= 500 {
		s.errs.Add(1)
	}
	ttft := int64(-1)
	if !rec.firstWrite.IsZero() {
		ttft = rec.firstWrite.Sub(start).Milliseconds()
	}
	slog.Info("proxy",
		"method", r.Method,
		"path", r.URL.Path,
		"status", status,
		"bytes", rec.bytes,
		"dur_ms", time.Since(start).Milliseconds(),
		"ttft_ms", ttft,
		"rid", w.Header().Get("X-Request-Id"),
		"req_bytes", len(reqBody),
		"effort", effortDetected,
		"summary_mode", summarizeReq,
		"sse_gzip", gz.Compressed(),
		"ip", ip,
		"ip_src", ipSrc,
		"cf_country", r.Header.Get("CF-IPCountry"),
		"ua", r.UserAgent(),
	)
}

// poolTokensCached 定期从上游 /get_server_info 刷新 KV 池容量。
// 池大小每次启动都可能不同（同一镜像不同配置实测差很多），所以不能只在启动时读一次。
// countPromptTokens 用引擎真实存在的 /tokenize 接口精确数一遍。
// 注意：SGLang 没有 /v1/chat/completions/render（会 404），所以只能把消息文本
// 拼起来交给 tokenizer，再按每条消息加上模板开销。
func (s *server) countPromptTokens(body []byte) (int, error) {
	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return 0, err
	}
	msgs, _ := m["messages"].([]any)
	var sb strings.Builder
	for _, it := range msgs {
		mm, ok := it.(map[string]any)
		if !ok {
			continue
		}
		switch c := mm["content"].(type) {
		case string:
			sb.WriteString(c)
			sb.WriteString("\n")
		case []any:
			for _, b := range c {
				if bm, ok := b.(map[string]any); ok {
					if t, ok := bm["text"].(string); ok {
						sb.WriteString(t)
						sb.WriteString("\n")
					}
				}
			}
		}
	}
	if sb.Len() == 0 {
		return 0, fmt.Errorf("no text to tokenize")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	var tr tokenizeResponse
	if err := s.postUpstreamJSON(ctx, "/tokenize", map[string]any{"model": s.model, "prompt": sb.String()}, &tr); err != nil {
		return 0, err
	}
	// 每条消息的模板开销（<|im_start|>role ... <|im_end|> 约 6-10 token）
	return len(tr.Tokens) + 10*len(msgs) + 8, nil
}

// estimateTokens 按字符类型估算 token 数（/tokenize 不可用时的兜底）。
func estimateTokens(body []byte) int64 {
	var cjk, ascii, other int
	for _, r := range string(body) {
		switch {
		case r < 0x80:
			ascii++
		case r >= 0x2E80 && r <= 0x9FFF, r >= 0x3040 && r <= 0x30FF, r >= 0xAC00 && r <= 0xD7AF,
			r >= 0xF900 && r <= 0xFAFF, r >= 0xFF00 && r <= 0xFFEF:
			cjk++
		default:
			other++
		}
	}
	return int64(float64(cjk)*0.67 + float64(ascii)/4.0 + float64(other)*0.5)
}

// engineQueueLen 读引擎当前排队数（0 表示没有排队，只是 prefill 慢）。
func (s *server) engineQueueLen(ctx context.Context) int {
	c, cancel := context.WithTimeout(ctx, 1500*time.Millisecond)
	defer cancel()
	req, err := http.NewRequestWithContext(c, http.MethodGet, s.upstream.String()+"/metrics", nil)
	if err != nil {
		return -1
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return -1
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(io.LimitReader(resp.Body, 4<<20))
	if err != nil {
		return -1
	}
	return int(parseMetric(string(raw), "sglang:num_queue_reqs"))
}

func (s *server) refreshPool(ctx context.Context) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, s.upstream.String()+"/get_server_info", nil)
	if err != nil {
		return
	}
	resp, err := s.client.Do(req)
	if err != nil {
		return
	}
	defer resp.Body.Close()
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return
	}
	var info struct {
		MaxTotalNumTokens int `json:"max_total_num_tokens"`
	}
	if json.Unmarshal(body, &info) == nil && info.MaxTotalNumTokens > 0 {
		s.poolTokens.Store(int64(info.MaxTotalNumTokens))
		return
	}
	// 读不到或格式变了：作废旧值，宁可放行也不要拿重启前的池去卡请求
	s.poolTokens.Store(0)
}

// guardPromptSize 在转发前用最宽松的估算挡掉明显超过 KV 池的请求。
// 这个版本的 SGLang 遇到超池 prompt 不是干净报错，而是把调度器卡死，
// 所以宁可提前拒绝。估算失败一律放行（fail-open）。
// fitPromptBudget 让 prompt + 输出装得进 KV 池。
// SGLang 的 KV 是生成时按需增长的，不需要为 max_tokens 预留整块，
// 所以这里不拒绝，而是把过大的 max_tokens 自动收拢到剩余容量。
func (s *server) fitPromptBudget(w http.ResponseWriter, body []byte) ([]byte, bool) {
	if !s.poolGuard || len(body) == 0 {
		return body, true
	}
	pool := s.poolTokens.Load()
	if pool <= 0 {
		return body, true
	}
	var pm map[string]any
	if err := json.Unmarshal(body, &pm); err != nil {
		return body, true
	}
	wantOut := int64(0)
	outKey := "max_tokens"
	for _, k := range []string{"max_tokens", "max_completion_tokens", "max_output_tokens"} {
		if v, ok := pm[k].(float64); ok && v > 0 {
			wantOut = int64(v)
			outKey = k
			break
		}
	}

	est := estimateTokens(body)
	// 估算接近上限时，请引擎 tokenizer 精确数一遍（大 body 才付这个成本）
	if float64(est) > float64(pool)*0.75 {
		if n, err := s.countPromptTokens(body); err == nil && n > 0 {
			est = int64(n)
		} else if err != nil {
			slog.Warn("token count via render failed, using estimate", "est", est, "err", err)
		}
	}

	const safety = int64(1024)
	allowed := pool - est - safety
	if allowed < 256 {
		slog.Warn("prompt does not fit", "prompt_tokens", est, "pool", pool)
		writeOpenAIError(w, http.StatusBadRequest,
			fmt.Sprintf("上下文放不下：提示词约 %d token，KV 池仅 %d。已尝试裁剪历史仍不足，请缩短输入。", est, pool),
			"invalid_request_error")
		return body, false
	}
	if wantOut > allowed {
		// 自动收拢：保留全部输入，只把输出预算压到放得下的最大值
		pm[outKey] = allowed
		nb, err := json.Marshal(pm)
		if err != nil {
			return body, true
		}
		slog.Info("max_tokens clamped to fit KV pool",
			"prompt_tokens", est, "want_out", wantOut, "clamped_to", allowed, "pool", pool)
		return nb, true
	}
	return body, true
}

func writeOpenAIError(w http.ResponseWriter, status int, msg, typ string) {
	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Provider", providerName)
	w.WriteHeader(status)
	json.NewEncoder(w).Encode(map[string]any{
		"error": map[string]any{
			"message": msg,
			"type":    typ,
			"code":    status,
		},
	})
}

func rid(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := r.Header.Get("X-Request-Id")
		if id == "" {
			b := make([]byte, 12)
			rand.Read(b)
			id = "req_" + hex.EncodeToString(b)
		}
		w.Header().Set("X-Request-Id", id)
		r.Header.Set("X-Request-Id", id)
		next.ServeHTTP(w, r)
	})
}

func (s *server) cors(next http.Handler) http.Handler {
	const defaultHeaders = "Authorization, Content-Type, X-Request-Id, X-Api-Key, Anthropic-Version, Anthropic-Beta, Anthropic-Dangerous-Direct-Browser-Access, OpenAI-Beta, OpenAI-Organization, OpenAI-Project, X-Stainless-Lang, X-Stainless-Package-Version, X-Stainless-OS, X-Stainless-Arch, X-Stainless-Runtime, X-Stainless-Runtime-Version, X-Title, HTTP-Referer, Cache-Control, Pragma"
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		origin := r.Header.Get("Origin")
		allowed := s.corsAll
		if !allowed && origin != "" {
			for _, o := range s.corsList {
				if o == origin {
					allowed = true
					break
				}
			}
		}
		if allowed {
			if origin != "" {
				w.Header().Set("Access-Control-Allow-Origin", origin)
				w.Header().Add("Vary", "Origin")
				w.Header().Set("Access-Control-Allow-Credentials", "true")
			} else {
				w.Header().Set("Access-Control-Allow-Origin", "*")
			}
		}
		if reqHeaders := r.Header.Get("Access-Control-Request-Headers"); reqHeaders != "" && allowed {
			w.Header().Set("Access-Control-Allow-Headers", reqHeaders)
		} else {
			w.Header().Set("Access-Control-Allow-Headers", defaultHeaders)
		}
		w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
		w.Header().Set("Access-Control-Expose-Headers", "X-Request-Id, Retry-After, X-Provider, X-Model-Capabilities, X-Context-Hard-Limit, X-Context-Compact-At")
		w.Header().Set("Access-Control-Max-Age", "86400")
		if r.Method == http.MethodOptions {
			ip, _ := clientIP(r)
			slog.Info("preflight",
				"path", r.URL.Path,
				"origin", origin,
				"req_headers", r.Header.Get("Access-Control-Request-Headers"),
				"req_method", r.Header.Get("Access-Control-Request-Method"),
				"ip", ip,
				"ua", r.UserAgent())
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *server) auth(next http.Handler) http.Handler {
	if s.apiKey == "" {
		return next
	}
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodOptions {
			next.ServeHTTP(w, r)
			return
		}
		key := r.Header.Get("Authorization")
		if strings.HasPrefix(strings.ToLower(key), "bearer ") {
			key = key[7:]
		}
		if key == "" {
			key = r.Header.Get("X-Api-Key")
		}
		if subtle.ConstantTimeCompare([]byte(key), []byte(s.apiKey)) != 1 {
			writeOpenAIError(w, http.StatusUnauthorized, "API Key 无效", "authentication_error")
			return
		}
		next.ServeHTTP(w, r)
	})
}

func (s *server) detectModel(ctx context.Context) string {
	body, err := s.modelsJSON(ctx)
	if err != nil {
		return ""
	}
	var payload struct {
		Data []map[string]any `json:"data"`
	}
	if json.Unmarshal(body, &payload) != nil || len(payload.Data) == 0 {
		return ""
	}
	if id, ok := payload.Data[0]["id"].(string); ok {
		return id
	}
	return ""
}

func (s *server) warmup(ctx context.Context) {
	body := fmt.Sprintf(`{"model":%q,"messages":[{"role":"user","content":"ping"}],"max_tokens":1,"temperature":0}`, s.model)
	for {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.upstream.String()+"/v1/chat/completions", strings.NewReader(body))
		if err != nil {
			return
		}
		req.Header.Set("Content-Type", "application/json")
		t0 := time.Now()
		resp, err := s.client.Do(req)
		if err == nil {
			io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode == 200 {
				slog.Info("warmup ok", "model", s.model, "ms", time.Since(t0).Milliseconds())
				return
			}
		}
		slog.Warn("warmup retry", "err", fmt.Sprint(err))
		select {
		case <-ctx.Done():
			return
		case <-time.After(5 * time.Second):
		}
	}
}

func currentCC() string {
	out, err := exec.Command("sysctl", "-n", "net.ipv4.tcp_congestion_control").Output()
	if err != nil {
		return "unknown"
	}
	return strings.TrimSpace(string(out))
}

func tryBBR() {
	cur := currentCC()
	if strings.Contains(cur, "bbr") {
		slog.Info("tcp congestion control already bbr")
		return
	}
	out, err := exec.Command("sysctl", "-w", "net.ipv4.tcp_congestion_control=bbr").CombinedOutput()
	now := currentCC()
	if err != nil || !strings.Contains(now, "bbr") {
		slog.Warn("bbr unavailable",
			"current", now,
			"err", err,
			"kernel_msg", strings.TrimSpace(string(out)),
			"hint", "host must load the bbr module and expose writable /proc/sys; QUIC tunnel traffic does not use TCP CC")
		return
	}
	slog.Info("tcp congestion control set", "value", now)
}

func main() {
	listen := flag.String("listen", ":8080", "listen address")
	upstream := flag.String("upstream", "http://127.0.0.1:8000", "vllm upstream base url")
	maxSlots := flag.Int("max-slots", 384, "max admitted requests (running + queued)")
	hb := flag.Duration("heartbeat", 15*time.Second, "sse heartbeat interval")
	apiKey :<REDACTED> flag.String("api-key", os.Getenv("QAPI_KEY"), "optional static api key")
	corsOrg := flag.String("cors", "*", "comma separated origins or *")
	overflowCtx := flag.Int("overflow-context-length", 655360, "engine capacity beyond the advertised context length")
	modelCtx := flag.Int("context-length", 1048576, "advertised context length")
	waitNotice := flag.Duration("wait-notice-after", 3*time.Second, "inject a reasoning_content notice when no first token arrives within this delay (0 = off)")
	queueNotice := flag.Duration("queue-notice-after", 12*time.Second, "inject the queue notice after this delay (0 = off)")
	noticePad := flag.Int("notice-pad-bytes", 1400, "pad the first SSE frame so edge proxies flush it immediately")
	waitText := flag.String("wait-notice-text", "**自然算力计算机科技工作室**\n算力节点已收到请求，等待首 token…\n\n", "text pushed into reasoning_content while waiting")
	queueText := flag.String("queue-notice-text", "**自然算力计算机科技工作室**\n为保证质量，您的请求正在排队，稍后自动接入。\n\n", "text pushed into reasoning_content while queued")
	brandFlag := flag.String("brand", "你是 skystar-67-helium，由自然算力计算机科技工作室提供。", "identity line appended to the system message (empty = off)")
	poolGuard := flag.Bool("pool-guard", true, "reject prompts estimated to exceed the KV pool before they can wedge the scheduler")
	priorityKey := flag.String("priority-key", os.Getenv("QAPI_PRIORITY_KEY"), "api key that gets scheduler tilt (empty = disabled)")
	priorityVal := flag.Int("priority-value", 10, "scheduler priority for the owner key (SGLang: higher runs first, default 0)")
	minMax := flag.Int("min-max-tokens", 4096, "lift tiny max_tokens up to this floor so reasoning models still emit a visible answer")
	maxOut := flag.Int("max-output-tokens", 0, "optional hard cap on max_tokens (0 = no cap; requests are auto-fitted to model capacity)")
	capsFlag := flag.String("capabilities", "chat,completions,streaming,vision,video,tools,reasoning,responses,anthropic_messages,json_mode", "advertised capabilities")
	modelFlag := flag.String("model", "", "served model name (auto-detect if empty)")
	maxBody := flag.Int64("max-body", 64<<20, "max request body bytes")
	warm := flag.Bool("warmup", true, "warmup upstream on start")
	gzipSSE := flag.String("gzip-sse", "auto", "SSE gzip mode: auto|on|off (auto = on by default, auto-disabled per client after an aborted compressed stream)")
	trimHist := flag.Bool("trim-history-images", true, "replace images from earlier turns with text placeholders so only the latest user message carries images")
	idleWarm := flag.Bool("idle-warmup", true, "send a 1-token request whenever the relay has been idle, keeping GPU clocks and caches warm")
	idleGap := flag.Duration("idle-warmup-gap", 2*time.Second, "idle duration before a warmup request is sent")
	sumURL := flag.String("summarizer-url", "", "summarizer sidecar base URL (e.g. http://127.0.0.1:8010); empty disables reasoning summarization")
	flag.Parse()

	slog.SetDefault(slog.New(slog.NewJSONHandler(os.Stdout, &slog.HandlerOptions{Level: slog.LevelInfo})))
	tryBBR()

	u, err := url.Parse(*upstream)
	if err != nil {
		slog.Error("bad upstream url", "err", err)
		os.Exit(1)
	}

	tr := &http.Transport{
		Proxy:                 nil,
		DialContext:           (&net.Dialer{Timeout: 5 * time.Second, KeepAlive: 30 * time.Second}).DialContext,
		ForceAttemptHTTP2:     false,
		MaxIdleConns:          4096,
		MaxIdleConnsPerHost:   2048,
		MaxConnsPerHost:       0,
		IdleConnTimeout:       300 * time.Second,
		TLSHandshakeTimeout:   5 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		DisableCompression:    true,
		ReadBufferSize:        64 << 10,
		WriteBufferSize:       64 << 10,
	}

	rt := &retryRT{base: tr, attempts: 3, backoff: 100 * time.Millisecond, maxModelLen: *modelCtx}

	s := &server{
		upstream:  u,
		client:    &http.Client{Transport: rt},
		lim:       newLimiter(*maxSlots),
		heartbeat: *hb,
		maxBody:   *maxBody,
		apiKey:    <REDACTED>
		corsAll:   strings.TrimSpace(*corsOrg) == "*",
		modelCtx:  *modelCtx,
		overflowCtx: *overflowCtx,
		startedAt:   time.Now(),
		maxOut:    *maxOut,
		minMax:    *minMax,
		priorityKey: *priorityKey,
		brandText:   *brandFlag,
		poolGuard:   *poolGuard,
		priorityVal: *priorityVal,
		waitNotice:  *waitNotice,
		queueNotice: *queueNotice,
		waitText:    *waitText,
		noticePad:   *noticePad,
		queueText:   *queueText,
		trimImages: *trimHist,
		summarizeURL: *sumURL,
		model:      *modelFlag,
		sseMode:    *gzipSSE,
		started:    time.Now(),
	}
	if !s.corsAll {
		for _, o := range strings.Split(*corsOrg, ",") {
			o = strings.TrimSpace(o)
			if o != "" {
				s.corsList = append(s.corsList, o)
			}
		}
	}
	for _, c := range strings.Split(*capsFlag, ",") {
		c = strings.TrimSpace(c)
		if c != "" {
			s.caps = append(s.caps, c)
		}
	}

	s.rp = &httputil.ReverseProxy{
		Rewrite: func(pr *httputil.ProxyRequest) {
			pr.SetURL(u)
			pr.Out.Host = u.Host
			pr.Out.Header.Del("Accept-Encoding")
			pr.SetXForwarded()
		},
		Transport:     rt,
		FlushInterval: -1,
		ErrorHandler: func(w http.ResponseWriter, r *http.Request, err error) {
			slog.Error("upstream error", "err", err, "path", r.URL.Path)
			if sr, ok := w.(*sseRW); ok && sr.WroteHeader() {
				io.WriteString(sr, "data: {\"error\":{\"message\":\"上游连接中断，请重试\",\"type\":\"api_error\",\"code\":503}}\n\n")
				io.WriteString(sr, "data: [DONE]\n\n")
				return
			}
			w.Header().Set("Retry-After", "5")
			writeOpenAIError(w, http.StatusServiceUnavailable, "上游模型服务暂时不可用，请稍后重试", "api_error")
		},
		ModifyResponse: func(resp *http.Response) error {
			translateUpstreamError(resp)
			resp.Header.Del("Server")
			resp.Header.Set("X-Provider", providerName)
			if strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/event-stream") {
				resp.Header.Set("Cache-Control", "no-cache, no-transform")
				resp.Header.Set("X-Accel-Buffering", "no")
			}
			return nil
		},
	}

	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	if s.model == "" {
		s.model = s.detectModel(ctx)
	}
	cancel()
	if s.model == "" {
		s.model = "qwen3.8-27b"
	}
	s.captions = newCaptioner(s.client, s.upstream.String(), s.model)
	s.lastReq.Store(time.Now().UnixNano())
	if *idleWarm {
		go s.idleWarmup(*idleGap)
	}

	if *warm {
		go func() {
			wctx, wcancel := context.WithTimeout(context.Background(), 180*time.Second)
			defer wcancel()
			s.warmup(wctx)
		}()
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", s.handleHealth)
	mux.HandleFunc("/health", s.handleHealth)
	mux.HandleFunc("/ready", s.handleReady)
	mux.HandleFunc("/status", s.handleStatus)
	mux.HandleFunc("/stats", s.handleStats)
	mux.HandleFunc("/.well-known/qapi.json", s.handleWellKnown)
	mux.HandleFunc("/readyz", s.handleReady)
	mux.HandleFunc("/relay/metrics", s.handleMetrics)
	mux.HandleFunc("/meta", s.handleMeta)
	mux.HandleFunc("/v1/models", s.handleModels)
	mux.HandleFunc("/v1/models/", s.handleModels)
	mux.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" || r.URL.Path == "/v1" || r.URL.Path == "/v1/" {
			s.handleRoot(w, r)
			return
		}
		s.handleProxy(w, r)
	})

	h := rid(guard(s.cors(s.auth(canonicalPath(mux)))))

	if s.poolGuard {
		go func() {
			for {
				s.refreshPool(context.Background())
				time.Sleep(60 * time.Second)
			}
		}()
	}

	srv := &http.Server{
		Addr:              *listen,
		Handler:           h,
		ReadHeaderTimeout: 15 * time.Second,
		IdleTimeout:       120 * time.Second,
		MaxHeaderBytes:    1 << 20,
	}

	go func() {
		slog.Info("skystar relay listening", "addr", *listen, "upstream", u.String(), "vendor", studioName,
			"model", s.model, "context", s.modelCtx, "max_slots", *maxSlots)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			slog.Error("server error", "err", err)
			os.Exit(1)
		}
	}()

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, syscall.SIGINT, syscall.SIGTERM)
	<-sig
	slog.Info("shutting down")
	sctx, scancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer scancel()
	srv.Shutdown(sctx)
}

