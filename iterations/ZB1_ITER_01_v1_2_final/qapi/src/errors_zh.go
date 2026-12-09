package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
)

func zhErrorMessage(status int) string {
	switch status {
	case 400:
		return "请求参数有误，请检查后重试"
	case 401:
		return "鉴权失败，请检查 API Key"
	case 403:
		return "没有访问权限"
	case 404:
		return "请求的接口或模型不存在"
	case 405:
		return "请求方法不被允许"
	case 408:
		return "请求超时"
	case 413:
		return "请求体过大"
	case 429:
		return "当前请求过多，请稍后重试"
	case 500:
		return "模型服务内部错误"
	case 502:
		return "上游模型服务异常"
	case 503:
		return "上游模型服务暂时不可用，请稍后重试"
	case 504:
		return "上游模型服务超时"
	default:
		if status >= 500 {
			return "模型服务异常，请稍后重试"
		}
		return "请求失败，请检查后重试"
	}
}

// translateUpstreamError rewrites upstream JSON error bodies to a Chinese
// message while preserving the original upstream text in detail.
func translateUpstreamError(resp *http.Response) {
	if resp == nil || resp.StatusCode < 400 || resp.Body == nil {
		return
	}
	ct := strings.ToLower(resp.Header.Get("Content-Type"))
	if !strings.Contains(ct, "application/json") {
		return
	}
	b, err := io.ReadAll(io.LimitReader(resp.Body, 2<<20))
	_ = resp.Body.Close()
	if err != nil {
		return
	}
	zh := zhErrorMessage(resp.StatusCode)
	var m map[string]any
	if json.Unmarshal(b, &m) != nil {
		b = []byte(fmt.Sprintf(`{"error":{"message":%q,"type":"api_error","code":%d}}`, zh, resp.StatusCode))
	} else {
		if e, ok := m["error"].(map[string]any); ok {
			if orig, ok := e["message"].(string); ok && strings.TrimSpace(orig) != "" {
				e["detail"] = orig
			}
			e["message"] = zh
		} else {
			if orig, ok := m["message"].(string); ok && strings.TrimSpace(orig) != "" {
				m["detail"] = orig
			}
			m["message"] = zh
			if _, ok := m["type"]; !ok {
				m["type"] = "api_error"
			}
			if _, ok := m["code"]; !ok {
				m["code"] = resp.StatusCode
			}
		}
		nb, err := json.Marshal(m)
		if err != nil {
			return
		}
		b = nb
	}
	resp.Body = io.NopCloser(bytes.NewReader(b))
	resp.ContentLength = int64(len(b))
	resp.Header.Set("Content-Length", strconv.Itoa(len(b)))
	resp.Header.Del("Content-Encoding")
}

