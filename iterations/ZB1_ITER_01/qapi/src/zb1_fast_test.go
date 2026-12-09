package main

// ZB1 等价测试：新的单次解析流水线（prepareBody / fitPromptBudgetFast / estimateTokensBytes）
// 必须与旧版逐函数链在语义上完全一致；唯一允许的差异是 effort=none/off 的 400 修复（单独断言）。

import (
	"bytes"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
	"time"
)

func zb1OldChain(s *server, r *http.Request, path string, b []byte) []byte {
	b = normalizeReasoning(b)
	b = normalizeRoles(b)
	b = normalizeSystemOrder(b)
	b = applyDefaultEffort(b, s.defaultEffort)
	b = normalizeMaxTokens(b, s.maxOut, s.minMax)
	b = normalizeEffort(b)
	if nb, n := stripInjectedNotices(b); n > 0 {
		b = nb
	}
	if path == "/v1/chat/completions" {
		b = injectBrandSafe(b, s.brandText)
	}
	b = s.applyPriority(r, b)
	return b
}

func zb1Decode(t *testing.T, b []byte) any {
	t.Helper()
	var v any
	if err := json.Unmarshal(b, &v); err != nil {
		t.Fatalf("invalid json %q: %v", b, err)
	}
	return v
}

func zb1Req(path, key string) *http.Request {
	r := httptest.NewRequest(http.MethodPost, path, nil)
	if key != "" {
		r.Header.Set("Authorization", "Bearer "+key)
	}
	return r
}

var zb1Cases = []string{
	`{"model":"m","messages":[{"role":"user","content":"hi"}],"stream":true}`,
	`{"model":"m","messages":[{"role":"developer","content":"规则A"},{"role":"user","content":"q"},{"role":"system","content":"规则B"}]}`,
	`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"max"}`,
	`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"high","reasoning":{"effort":"max"},"chat_template_kwargs":{"reasoning_effort":"high"}}`,
	`{"model":"m","messages":[{"role":"user","content":"x"}],"max_tokens":100,"max_completion_tokens":450000}`,
	`{"model":"m","messages":[{"role":"user","content":"x"}],"max_tokens":100,"chat_template_kwargs":{"enable_thinking":false}}`,
	`{"model":"m","messages":[{"role":"user","content":"a"},{"role":"assistant","content":"ok","reasoning_content":"**自然算力计算机科技工作室**\n算力节点已收到请求，等待首 token…\n\n真实推理"},{"role":"user","content":"b"}]}`,
	`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"turbo"}`,
	`{"model":"m","messages":[{"role":"human","content":"x"},{"role":"ai","content":"y"},{"role":"function","content":"z","name":"f"}],"tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]}`,
	`{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"看图"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],"temperature":0.7,"top_p":0.95,"seed":12345}`,
	`{"model":"m","messages":[{"role":"user","content":"<html>&amp; \"quote\" 中文 😀"}],"stream":false,"stop":["</s>"]}`,
	`{"model":"m","prompt":"Once upon a time","max_tokens":16}`,
	`{"model":"m","messages":[{"role":"system","content":"only one system"},{"role":"user","content":"q"}],"chat_template_kwargs":{"reasoning_effort":"medium"}}`,
}

func zb1Servers() []*server {
	return []*server{
		{defaultEffort: "high", minMax: 4096},
		{defaultEffort: "xhigh", maxOut: 32768, minMax: 4096},
		{defaultEffort: "auto"},
		{defaultEffort: "off", maxOut: 8192, minMax: 4096},
		{defaultEffort: "high", minMax: 4096, priorityKey: "owner-key", priorityVal: 10},
	}
}

func TestZB1PrepareEquivalentToOldChain(t *testing.T) {
	for si, s := range zb1Servers() {
		for ci, c := range zb1Cases {
			for _, path := range []string{"/v1/chat/completions", "/v1/completions"} {
				for _, key := range []string{"", "owner-key"} {
					oldOut := zb1OldChain(s, zb1Req(path, key), path, []byte(c))
					newOut, p := s.prepareBody(zb1Req(path, key), path, []byte(c))
					if !reflect.DeepEqual(zb1Decode(t, oldOut), zb1Decode(t, newOut)) {
						t.Errorf("server %d case %d path %s key %q:\n old=%s\n new=%s", si, ci, path, key, oldOut, newOut)
					}
					if p.stream != isStreamReq(oldOut) {
						t.Errorf("server %d case %d: stream %v != %v", si, ci, p.stream, isStreamReq(oldOut))
					}
					if path == "/v1/chat/completions" && p.effort != requestedEffort([]byte(c)) {
						t.Errorf("server %d case %d: effort %q != %q", si, ci, p.effort, requestedEffort([]byte(c)))
					}
					if bytes.Equal(oldOut, []byte(c)) && !bytes.Equal(newOut, []byte(c)) {
						t.Errorf("server %d case %d: old forwarded body untouched but new re-encoded it", si, ci)
					}
				}
			}
		}
	}
}

func TestZB1EffortNoneNoConflict(t *testing.T) {
	bodies := []string{
		`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"none"}`,
		`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":"off","chat_template_kwargs":{"reasoning_effort":"high"}}`,
		`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning":{"effort":"none"}}`,
		`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning_effort":""}`,
	}
	for _, s := range zb1Servers() {
		for i, b := range bodies {
			out, _ := s.prepareBody(zb1Req("/v1/chat/completions", ""), "/v1/chat/completions", []byte(b))
			var m map[string]any
			if err := json.Unmarshal(out, &m); err != nil {
				t.Fatal(err)
			}
			if _, ok := m["reasoning_effort"]; ok {
				t.Errorf("case %d: top-level reasoning_effort survived: %s", i, out)
			}
			if rs, ok := m["reasoning"].(map[string]any); ok {
				if _, ok := rs["effort"]; ok {
					t.Errorf("case %d: reasoning.effort survived: %s", i, out)
				}
			}
			ctk, _ := m["chat_template_kwargs"].(map[string]any)
			if ctk == nil || ctk["enable_thinking"] != false {
				t.Errorf("case %d: enable_thinking not false: %s", i, out)
			}
			if _, ok := ctk["reasoning_effort"]; ok {
				t.Errorf("case %d: chat_template_kwargs.reasoning_effort survived (SGLang 400): %s", i, out)
			}
		}
	}
}

func TestZB1NestedEffortNormalizedWithoutTopLevel(t *testing.T) {
	s := &server{defaultEffort: "auto"}
	out, _ := s.prepareBody(zb1Req("/v1/chat/completions", ""), "/v1/chat/completions",
		[]byte(`{"model":"m","messages":[{"role":"user","content":"x"}],"reasoning":{"effort":"max"}}`))
	var m map[string]any
	_ = json.Unmarshal(out, &m)
	if rs, _ := m["reasoning"].(map[string]any); rs == nil || rs["effort"] != "xhigh" {
		t.Errorf("nested effort not normalized: %s", out)
	}
}

func TestZB1BadJSONPassthrough(t *testing.T) {
	s := &server{defaultEffort: "high"}
	for _, b := range []string{`{"stream":true,`, `null`, `[1,2]`, ``} {
		out, p := s.prepareBody(zb1Req("/v1/chat/completions", ""), "/v1/chat/completions", []byte(b))
		if !bytes.Equal(out, []byte(b)) {
			t.Errorf("bad json %q was modified", b)
		}
		if p.m != nil {
			t.Errorf("bad json %q produced a map", b)
		}
	}
}

func TestZB1EstimateTokensBytes(t *testing.T) {
	for _, s := range []string{"", "hello world", "中文测试文本，混合 English 和 数字123", "カタカナ한국어😀", "\xff\xfe\xfdabc", string(bytes.Repeat([]byte("abc中"), 10000))} {
		if a, b := estimateTokens([]byte(s)), estimateTokensBytes([]byte(s)); a != b {
			t.Errorf("estimate mismatch for %q: %d vs %d", s[:min(len(s), 20)], a, b)
		}
	}
}

func TestZB1FitPromptBudgetEquivalent(t *testing.T) {
	bodies := []string{
		`{"model":"m","messages":[{"role":"user","content":"hello"}],"max_tokens":9000}`,
		`{"model":"m","messages":[{"role":"user","content":"hello"}],"max_completion_tokens":200}`,
		`{"model":"m","messages":[{"role":"user","content":"hello"}]}`,
	}
	for _, pool := range []int64{0, 10000, 3000} {
		s := &server{poolGuard: true}
		s.poolTokens.Store(pool)
		for i, b := range bodies {
			w1, w2 := httptest.NewRecorder(), httptest.NewRecorder()
			o1, ok1 := s.fitPromptBudget(w1, []byte(b))
			_, p := s.prepareBody(zb1Req("/v1/completions", ""), "/v1/completions", []byte(b))
			o2, ok2 := s.fitPromptBudgetFast(w2, []byte(b), p)
			if ok1 != ok2 || !reflect.DeepEqual(zb1Decode(t, o1), zb1Decode(t, o2)) || w1.Code != w2.Code {
				t.Errorf("pool %d case %d: old=(%s,%v,%d) new=(%s,%v,%d)", pool, i, o1, ok1, w1.Code, o2, ok2, w2.Code)
			}
		}
	}
}

func TestZB1BufPool(t *testing.T) {
	var p zb1BufPool
	b := p.Get()
	if len(b) != zb1BufSize {
		t.Fatalf("len %d", len(b))
	}
	p.Put(b)
	p.Put(make([]byte, 10))
	if len(p.Get()) != zb1BufSize {
		t.Fatal("pool returned short buffer")
	}
}

func TestZB1AcquireWaitWakesImmediately(t *testing.T) {
	l := newLimiter(1)
	if !l.acquire() {
		t.Fatal("first acquire failed")
	}
	done := make(chan bool, 1)
	go func() {
		_, ok := l.acquireWait(httptest.NewRequest("GET", "/", nil).Context(), 10*time.Second, nil)
		done <- ok
	}()
	l.release()
	select {
	case ok := <-done:
		if !ok {
			t.Fatal("acquireWait failed")
		}
	case <-time.After(500 * time.Millisecond):
		t.Fatal("acquireWait did not wake within 500ms after release (old version polled every 2s)")
	}
}
