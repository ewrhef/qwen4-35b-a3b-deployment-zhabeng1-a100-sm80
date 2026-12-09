package main

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

// Prefix-junction warming.
//
// Qwen3.5/3.8 hybrid models keep a recurrent (GDN) state per sequence. vLLM's
// mamba "align" cache only checkpoints that state at block boundaries and at
// the end of a prompt, so a brand new request whose shared system/tools prefix
// ends before its user content has to replay up to one block (~832 tokens) even
// when the attention KV prefix is fully cached. Under 64 simultaneous requests
// that replay is 64*832 tokens and dominates TTFT.
//
// Warming the junction fixes that: render the chat prompt, cut it exactly where
// the last user message content starts, and run one raw 1-token completion with
// that exact token prefix. The engine then caches the recurrent state at the
// junction; the real chat requests only prefill their own user content.
//
// One warm per distinct prefix is enough. Concurrent requests for the same
// prefix wait on a single in-flight warm (single-flight) instead of stampeding.

var (
	prefixWarmEnabled = os.Getenv("QAPI_PREFIX_WARM") != "0"
	warmMu            sync.Mutex
	warmDone          = make(map[[32]byte]time.Time)
	warmWait          = make(map[[32]byte]chan struct{})
	warmMaxEntries    = 256
	warmMaxPrefixTok  = 262144
)

type renderResponse struct {
	TokenIDs []int `json:"token_ids"`
}

type tokenizeResponse struct {
	Tokens []int `json:"tokens"`
}

// warmPrefix warms the recurrent-state junction of the last user message in a
// chat/completions body. It is best-effort: every failure path just returns and
// the request is forwarded normally.
func (s *server) warmPrefix(ctx context.Context, body []byte) {
	if !prefixWarmEnabled || renderUnsupported.Load() || len(body) == 0 {
		return
	}
	// Multimodal prompts cannot be warmed with a raw token prompt.
	if bytes.Contains(body, []byte(`"image_url"`)) || bytes.Contains(body, []byte(`"input_image"`)) ||
		bytes.Contains(body, []byte(`"video_url"`)) {
		return
	}

	var m map[string]any
	if err := json.Unmarshal(body, &m); err != nil {
		return
	}
	msgs, ok := m["messages"].([]any)
	if !ok || len(msgs) == 0 {
		return
	}
	userText, ok := lastUserText(msgs)
	if !ok || strings.TrimSpace(userText) == "" {
		return
	}

	model := s.model
	if v, ok := m["model"].(string); ok && strings.TrimSpace(v) != "" {
		model = v
	}
	if model == "" {
		return
	}

	renderBody := map[string]any{"model": model}
	for _, k := range []string{"messages", "tools", "tool_choice", "chat_template_kwargs", "add_generation_prompt", "continue_final_message"} {
		if v, ok := m[k]; ok {
			renderBody[k] = v
		}
	}

	rctx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()
	var rr renderResponse
	if err := s.postUpstreamJSON(rctx, "/v1/chat/completions/render", renderBody, &rr); err != nil {
		slog.Debug("prefix warm: render failed", "err", err)
		if strings.Contains(err.Error(), "status 404") && !renderUnsupported.Swap(true) {
			slog.Warn("prefix warm disabled: upstream has no /v1/chat/completions/render (SGLang); no more per-request render round trips")
		}
		return
	}
	full := rr.TokenIDs
	if len(full) < 16 {
		return
	}

	var tr tokenizeResponse
	if err := s.postUpstreamJSON(rctx, "/tokenize", map[string]any{"model": model, "prompt": userText}, &tr); err != nil {
		slog.Debug("prefix warm: tokenize failed", "err", err)
		return
	}
	if len(tr.Tokens) == 0 || len(tr.Tokens) > len(full) {
		return
	}
	idx := lastOccurrence(full, tr.Tokens)
	if idx < 16 || idx > warmMaxPrefixTok {
		return
	}

	prefix := full[:idx]
	h := hashTokens(prefix)

	warmMu.Lock()
	if _, done := warmDone[h]; done {
		warmMu.Unlock()
		return
	}
	if ch, inflight := warmWait[h]; inflight {
		warmMu.Unlock()
		select {
		case <-ch:
		case <-ctx.Done():
		}
		return
	}
	ch := make(chan struct{})
	warmWait[h] = ch
	warmMu.Unlock()

	success := false
	defer func() {
		warmMu.Lock()
		if success {
			if len(warmDone) >= warmMaxEntries {
				warmDone = make(map[[32]byte]time.Time)
			}
			warmDone[h] = time.Now()
		}
		delete(warmWait, h)
		close(ch)
		warmMu.Unlock()
	}()

	wctx, wcancel := context.WithTimeout(ctx, 300*time.Second)
	defer wcancel()
	start := time.Now()
	payload := map[string]any{
		"model":       model,
		"prompt":      prefix,
		"max_tokens":  1,
		"temperature": 0,
		"stream":      false,
		"priority":    0,
	}
	if err := s.postUpstreamJSON(wctx, "/v1/completions", payload, &json.RawMessage{}); err != nil {
		slog.Warn("prefix warm failed", "tokens", len(prefix), "err", err)
		return
	}
	success = true
	slog.Info("prefix warm ok", "tokens", len(prefix), "ms", time.Since(start).Milliseconds())
}

func lastUserText(msgs []any) (string, bool) {
	for i := len(msgs) - 1; i >= 0; i-- {
		msg, ok := msgs[i].(map[string]any)
		if !ok {
			continue
		}
		role, _ := msg["role"].(string)
		if !strings.EqualFold(role, "user") {
			continue
		}
		switch c := msg["content"].(type) {
		case string:
			return c, true
		case []any:
			var parts []string
			for _, p := range c {
				pm, ok := p.(map[string]any)
				if !ok {
					return "", false
				}
				if t, _ := pm["type"].(string); t != "" && t != "text" {
					return "", false
				}
				if t, ok := pm["text"].(string); ok {
					parts = append(parts, t)
				} else {
					return "", false
				}
			}
			return strings.Join(parts, "\n"), true
		default:
			return "", false
		}
	}
	return "", false
}

func lastOccurrence(hay, needle []int) int {
	if len(needle) == 0 || len(needle) > len(hay) {
		return -1
	}
	for i := len(hay) - len(needle); i >= 0; i-- {
		match := true
		for j := range needle {
			if hay[i+j] != needle[j] {
				match = false
				break
			}
		}
		if match {
			return i
		}
	}
	return -1
}

func hashTokens(tokens []int) [32]byte {
	buf := make([]byte, 4*len(tokens))
	for i, t := range tokens {
		binary.LittleEndian.PutUint32(buf[i*4:], uint32(t))
	}
	return sha256.Sum256(buf)
}

func (s *server) postUpstreamJSON(ctx context.Context, path string, payload any, out any) error {
	body, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, s.upstream.String()+path, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return fmt.Errorf("%s: status %d: %s", path, resp.StatusCode, strings.TrimSpace(string(b)))
	}
	dec := json.NewDecoder(io.LimitReader(resp.Body, 64<<20))
	return dec.Decode(out)
}

