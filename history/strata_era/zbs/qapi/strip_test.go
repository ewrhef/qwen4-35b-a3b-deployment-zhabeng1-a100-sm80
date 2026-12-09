package main

import (
	"encoding/json"
	"strings"
	"testing"
)

func bodyWith(msg map[string]any) []byte {
	b, _ := json.Marshal(map[string]any{"model": "m", "messages": []any{msg}})
	return b
}

func get(t *testing.T, b []byte, field string) string {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	msgs := m["messages"].([]any)
	return msgs[0].(map[string]any)[field].(string)
}

func TestStripWaitingNoticeKeepsReasoning(t *testing.T) {
	orig := "**自然算力计算机科技工作室**\n算力节点已收到请求，等待首 token…\n\n用户只是打招呼，简短回应即可。"
	out, n := stripInjectedNotices(bodyWith(map[string]any{
		"role": "assistant", "content": "hi", "reasoning_content": orig,
	}))
	if n == 0 {
		t.Fatal("未剥离")
	}
	got := get(t, out, "reasoning_content")
	if strings.Contains(got, "自然算力") || strings.Contains(got, "算力节点") {
		t.Fatalf("提示残留: %q", got)
	}
	if !strings.Contains(got, "用户只是打招呼") {
		t.Fatalf("误删了模型推理: %q", got)
	}
}

func TestStripQueueNoticeWithDynamicSuffix(t *testing.T) {
	orig := "**自然算力计算机科技工作室**\n为保证质量，您的请求正在排队，稍后自动接入。\n\n（前面还有 1 个请求在排队）\n\n真实推理内容。"
	out, n := stripInjectedNotices(bodyWith(map[string]any{
		"role": "assistant", "content": "x", "reasoning_content": orig,
	}))
	if n < 3 {
		t.Fatalf("应至少剥离 3 行，实际 %d", n)
	}
	got := get(t, out, "reasoning_content")
	if strings.Contains(got, "排队") || strings.Contains(got, "（前面还有") || strings.Contains(got, "自然算力") {
		t.Fatalf("提示残留: %q", got)
	}
	if !strings.Contains(got, "真实推理内容") {
		t.Fatalf("误删了真实内容: %q", got)
	}
}

func TestStripPrefillSuffixVariant(t *testing.T) {
	orig := "**自然算力计算机科技工作室**\n为保证质量，您的请求正在排队，稍后自动接入。\n\n（当前无排队，是超长上下文正在预填）"
	out, n := stripInjectedNotices(bodyWith(map[string]any{
		"role": "assistant", "content": "y", "reasoning_content": orig,
	}))
	if n == 0 {
		t.Fatal("未剥离")
	}
	if got := get(t, out, "reasoning_content"); strings.TrimSpace(got) != "" {
		t.Fatalf("应清空，实际: %q", got)
	}
}

func TestNoNoticeUntouched(t *testing.T) {
	orig := "这是模型的推理，没有提示。"
	out, n := stripInjectedNotices(bodyWith(map[string]any{
		"role": "assistant", "content": "z", "reasoning_content": orig,
	}))
	if n != 0 {
		t.Fatalf("不应改动，removed=%d", n)
	}
	if got := get(t, out, "reasoning_content"); got != orig {
		t.Fatalf("内容被改: %q", got)
	}
}

func TestUserContentNotTouched(t *testing.T) {
	orig := "用户自己贴的文本，提到算力节点已收到请求这句话，但不是提示行。"
	out, _ := stripInjectedNotices(bodyWith(map[string]any{
		"role": "user", "content": orig,
	}))
	if got := get(t, out, "content"); got != orig {
		t.Fatalf("用户内容被改: %q", got)
	}
}
