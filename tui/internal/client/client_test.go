package client

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestStreamChatReasoningAndContent(t *testing.T) {
	var capturedBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" || r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&capturedBody); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		events := []string{
			`data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}`,
			`data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"Let me "},"finish_reason":null}]}`,
			`data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"reasoning_content":"think."},"finish_reason":null}]}`,
			`data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello "},"finish_reason":null}]}`,
			`data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"world!"},"finish_reason":null}]}`,
			`data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}`,
			`data: [DONE]`,
		}
		for _, ev := range events {
			fmt.Fprintf(w, "%s\n\n", ev)
			if flusher != nil {
				flusher.Flush()
			}
		}
	}))
	defer srv.Close()

	c := New(srv.URL)
	think := true
	ch := c.StreamChat(context.Background(), []ChatMessage{{Role: "user", Content: "Hi"}}, ChatOptions{
		Model:          "qwen4-35b-a3b",
		EnableThinking: &think,
	})

	var reasoning strings.Builder
	var content strings.Builder
	var gotDone bool
	var finishReason string

	for chunk := range ch {
		switch chunk.Kind {
		case ReasoningDelta:
			reasoning.WriteString(chunk.Text)
		case ContentDelta:
			content.WriteString(chunk.Text)
		case Done:
			gotDone = true
			finishReason = chunk.FinishReason
		case Error:
			t.Fatalf("unexpected stream error: %v", chunk.Err)
		}
	}

	if !gotDone {
		t.Fatal("expected Done chunk")
	}
	if finishReason != "stop" {
		t.Fatalf("expected finish_reason=stop, got %q", finishReason)
	}
	if reasoning.String() != "Let me think." {
		t.Fatalf("reasoning mismatch: got %q", reasoning.String())
	}
	if content.String() != "Hello world!" {
		t.Fatalf("content mismatch: got %q", content.String())
	}
	if capturedBody["stream"] != true {
		t.Fatalf("expected stream=true in request payload, got %#v", capturedBody["stream"])
	}
	if capturedBody["enable_thinking"] != true {
		t.Fatalf("expected enable_thinking=true in request payload, got %#v", capturedBody["enable_thinking"])
	}
}

func TestStreamChatCancel(t *testing.T) {
	firstSent := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"chunk1\"},\"finish_reason\":null}]}\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		close(firstSent)
		<-r.Context().Done()
	}))
	defer srv.Close()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	c := New(srv.URL)
	ch := c.StreamChat(ctx, []ChatMessage{{Role: "user", Content: "Stream"}}, ChatOptions{})

	select {
	case chunk := <-ch:
		if chunk.Kind != ContentDelta || chunk.Text != "chunk1" {
			t.Fatalf("expected initial ContentDelta chunk1, got %#v", chunk)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for first chunk")
	}

	<-firstSent
	cancel()

	var sawCanceled bool
	deadline := time.After(3 * time.Second)
	for {
		select {
		case chunk, ok := <-ch:
			if !ok {
				if !sawCanceled {
					t.Fatal("channel closed without context cancellation error")
				}
				return
			}
			if chunk.Kind == Error && errors.Is(chunk.Err, context.Canceled) {
				sawCanceled = true
			}
		case <-deadline:
			t.Fatal("timed out waiting for stream abort")
		}
	}
}

func TestStreamChatErrorHandling(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusBadRequest)
		_, _ = w.Write([]byte(`{"error":{"message":"invalid prompt","type":"invalid_request_error"}}`))
	}))
	defer srv.Close()

	c := New(srv.URL)
	ch := c.StreamChat(context.Background(), []ChatMessage{{Role: "user", Content: "x"}}, ChatOptions{})

	var gotErr error
	for chunk := range ch {
		if chunk.Kind == Error {
			gotErr = chunk.Err
		}
	}
	if gotErr == nil || !strings.Contains(gotErr.Error(), "invalid prompt") {
		t.Fatalf("expected error containing 'invalid prompt', got %v", gotErr)
	}
}

func TestFetchStatsAndHealth(t *testing.T) {
	mux := http.NewServeMux()
	mux.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"status":"ok","model":"Qwen4-35B-A3B-Uncensored-AD-IQ2_XS"}`))
	})
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"Qwen4-35B-A3B-Uncensored-AD-IQ2_XS","object":"model","owned_by":"q4engine"}]}`))
	})
	mux.HandleFunc("/v1/stats", func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Query().Get("mode") {
		case "partial":
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "missing":
			http.NotFound(w, r)
		default:
			_, _ = w.Write([]byte(`{
				"model": "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf",
				"profile": "fast-2bit",
				"expert_io": "mmap",
				"ctx": 8192,
				"threads": 6,
				"gpu_temp_c": 64,
				"gpu_peak_temp_c": 68,
				"gpu_power_w": 28.5,
				"max_gpu_temp_c": 78,
				"vram_used_mib": 3950.2,
				"vram_total_mib": 4095.5,
				"ram_ws_mib": 6800.0,
				"last_decode_tok_s": 8.42,
				"last_prefill_tok_s": 21.1,
				"mtp_enabled": true,
				"mtp_acceptance_pct": 85.5,
				"tier_vram_pct": 28.1,
				"tier_ram_pct": 71.9,
				"tier_nvme_pct": 0.0
			}`))
		}
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	c := New(srv.URL)
	h, err := c.Health(context.Background())
	if err != nil {
		t.Fatalf("Health failed: %v", err)
	}
	if h.Status != "ok" || h.Model != "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS" {
		t.Fatalf("unexpected health response: %#v", h)
	}

	models, err := c.FetchModels(context.Background())
	if err != nil {
		t.Fatalf("FetchModels failed: %v", err)
	}
	if len(models) != 1 || models[0] != "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS" {
		t.Fatalf("unexpected models response: %#v", models)
	}

	stats, err := c.FetchStats(context.Background())
	if err != nil {
		t.Fatalf("FetchStats failed: %v", err)
	}
	if stats.Profile != "fast-2bit" || stats.GPUTempC != 64 || stats.GPUPeakTempC != 68 {
		t.Fatalf("unexpected stats decoded: %#v", stats)
	}
	if stats.LastDecodeTokS < 8.4 || stats.MTPAcceptancePct < 85.0 || stats.TierVRAMPct < 28.0 {
		t.Fatalf("unexpected telemetry metrics: %#v", stats)
	}
	if !stats.HasTelemetry() {
		t.Fatal("expected HasTelemetry() == true")
	}

	// Partial payload (missing telemetry fields) must succeed without error.
	cPartial := New(srv.URL)
	req, _ := http.NewRequestWithContext(context.Background(), http.MethodGet, srv.URL+"/v1/stats?mode=partial", nil)
	resp, err := cPartial.controlHTTP.Do(req)
	if err != nil {
		t.Fatalf("partial stats request failed: %v", err)
	}
	defer resp.Body.Close()
	var partial ServerStats
	if err := json.NewDecoder(resp.Body).Decode(&partial); err != nil {
		t.Fatalf("partial stats decode failed: %v", err)
	}
	if partial.Status != "ok" || partial.HasTelemetry() {
		t.Fatalf("expected partial status=ok without telemetry, got %#v", partial)
	}

	// 404 returns ErrStatsUnsupported.
	mux404 := http.NewServeMux()
	srv404 := httptest.NewServer(mux404)
	defer srv404.Close()
	_, err = New(srv404.URL).FetchStats(context.Background())
	if !errors.Is(err, ErrStatsUnsupported) {
		t.Fatalf("expected ErrStatsUnsupported on 404, got %v", err)
	}
}

func TestAPIKeyBearerAuthSentOnRequests(t *testing.T) {
	var modelsAuth, chatAuth string
	mux := http.NewServeMux()
	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		modelsAuth = r.Header.Get("Authorization")
		_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"AtomicChat/Qwen4-35B-A3B-Uncensored"}]}`))
	})
	mux.HandleFunc("/v1/chat/completions", func(w http.ResponseWriter, r *http.Request) {
		chatAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
	})
	srv := httptest.NewServer(mux)
	defer srv.Close()

	c := NewWithAPIKey(srv.URL, "secret-token")
	ids, err := c.FetchModels(context.Background())
	if err != nil {
		t.Fatalf("FetchModels failed: %v", err)
	}
	if len(ids) != 1 || ids[0] != "AtomicChat/Qwen4-35B-A3B-Uncensored" {
		t.Fatalf("unexpected model IDs: %#v", ids)
	}
	if modelsAuth != "Bearer secret-token" {
		t.Fatalf("expected Bearer auth header on /v1/models, got %q", modelsAuth)
	}

	for chunk := range c.StreamChat(context.Background(), []ChatMessage{{Role: "user", Content: "hi"}}, ChatOptions{Model: ids[0]}) {
		if chunk.Kind == Error {
			t.Fatalf("unexpected stream error: %v", chunk.Err)
		}
	}
	if chatAuth != "Bearer secret-token" {
		t.Fatalf("expected Bearer auth header on /v1/chat/completions, got %q", chatAuth)
	}
}
