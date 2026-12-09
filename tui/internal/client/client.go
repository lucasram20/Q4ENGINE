package client

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"
)

// ErrStatsUnsupported is returned when the connected server returns 404 for /v1/stats.
var ErrStatsUnsupported = errors.New("server does not support /v1/stats")

// ChunkKind identifies the kind of streaming delta emitted by StreamChat.
type ChunkKind int

const (
	ReasoningDelta ChunkKind = iota
	ContentDelta
	Done
	Error
)

// StreamChunk represents one incremental update from /v1/chat/completions SSE streaming.
type StreamChunk struct {
	Kind         ChunkKind
	Text         string
	FinishReason string
	Err          error
}

// ChatMessage matches the OpenAI chat message object.
type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// ChatOptions configures a chat completion request.
type ChatOptions struct {
	Model          string
	Temperature    *float64
	TopP           *float64
	TopK           *int
	MaxTokens      *int
	EnableThinking *bool
	Seed           *uint64
}

// HealthResponse represents GET /health output.
type HealthResponse struct {
	Status string `json:"status"`
	Model  string `json:"model"`
}

// ModelInfo describes one entry in GET /v1/models.
type ModelInfo struct {
	ID      string `json:"id"`
	OwnedBy string `json:"owned_by,omitempty"`
}

type modelsListResponse struct {
	Object string      `json:"object"`
	Data   []ModelInfo `json:"data"`
}

// ServerStats represents GET /v1/stats output.
// Missing fields from older server builds cleanly decode as zero values.
type ServerStats struct {
	Status           string  `json:"status,omitempty"`
	Model            string  `json:"model"`
	Profile          string  `json:"profile"`
	ExpertIO         string  `json:"expert_io"`
	Ctx              int     `json:"ctx"`
	Threads          int     `json:"threads"`
	GPUTempC         int     `json:"gpu_temp_c"`
	GPUPeakTempC     int     `json:"gpu_peak_temp_c"`
	GPUPowerW        float64 `json:"gpu_power_w"`
	MaxGPUTempC      int     `json:"max_gpu_temp_c"`
	VRAMUsedMiB      float64 `json:"vram_used_mib"`
	VRAMTotalMiB     float64 `json:"vram_total_mib"`
	RAMWSMiB         float64 `json:"ram_ws_mib"`
	LastDecodeTokS   float64 `json:"last_decode_tok_s"`
	LastPrefillTokS  float64 `json:"last_prefill_tok_s"`
	MTPEnabled       bool    `json:"mtp_enabled"`
	MTPAcceptancePct float64 `json:"mtp_acceptance_pct"`
	TierVRAMPct      float64 `json:"tier_vram_pct"`
	TierRAMPct       float64 `json:"tier_ram_pct"`
	TierNVMePct      float64 `json:"tier_nvme_pct"`
}

// HasTelemetry reports whether any hardware/inference telemetry fields were populated.
func (s ServerStats) HasTelemetry() bool {
	return s.Model != "" ||
		s.Profile != "" ||
		s.GPUTempC > 0 ||
		s.VRAMTotalMiB > 0 ||
		s.RAMWSMiB > 0 ||
		s.LastDecodeTokS > 0 ||
		s.LastPrefillTokS > 0 ||
		s.TierVRAMPct > 0 ||
		s.TierRAMPct > 0 ||
		s.TierNVMePct > 0
}

// Client talks to q4engine --server or any OpenAI-compatible endpoint (such as Basalt on Colab) over HTTP/SSE.
type Client struct {
	baseURL     string
	apiKey      string
	streamHTTP  *http.Client
	controlHTTP *http.Client
}

// New constructs a Client targeting baseURL (e.g., "http://127.0.0.1:8080").
func New(baseURL string) *Client {
	return NewWithAPIKey(baseURL, "")
}

// NewWithAPIKey constructs a Client targeting baseURL and sending an optional Bearer API key.
func NewWithAPIKey(baseURL, apiKey string) *Client {
	trimmed := strings.TrimRight(strings.TrimSpace(baseURL), "/")
	if trimmed != "" && !strings.HasPrefix(trimmed, "http://") && !strings.HasPrefix(trimmed, "https://") {
		trimmed = "http://" + trimmed
	}

	dialer := &net.Dialer{Timeout: 5 * time.Second}
	streamTransport := &http.Transport{
		DialContext:           dialer.DialContext,
		ResponseHeaderTimeout: 30 * time.Second,
		DisableKeepAlives:     false,
	}
	controlTransport := &http.Transport{
		DialContext:           dialer.DialContext,
		ResponseHeaderTimeout: 5 * time.Second,
	}

	return &Client{
		baseURL: trimmed,
		apiKey:  strings.TrimSpace(apiKey),
		streamHTTP: &http.Client{
			Transport: streamTransport,
		},
		controlHTTP: &http.Client{
			Timeout:   4 * time.Second,
			Transport: controlTransport,
		},
	}
}

func (c *Client) applyAuth(req *http.Request) {
	if c.apiKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.apiKey)
	}
}

// BaseURL returns the normalized server base URL.
func (c *Client) BaseURL() string {
	return c.baseURL
}

// Health calls GET /health and validates an OK response.
func (c *Client) Health(ctx context.Context) (HealthResponse, error) {
	var out HealthResponse
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/health", nil)
	if err != nil {
		return out, fmt.Errorf("create health request: %w", err)
	}
	c.applyAuth(req)
	resp, err := c.controlHTTP.Do(req)
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 64*1024))
	if err != nil {
		return out, fmt.Errorf("read health response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return out, fmt.Errorf("health returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	if len(bytes.TrimSpace(body)) > 0 {
		if err := json.Unmarshal(body, &out); err != nil {
			return out, fmt.Errorf("decode health JSON: %w", err)
		}
	}
	return out, nil
}

// FetchModels calls GET /v1/models and returns the advertised model IDs.
func (c *Client) FetchModels(ctx context.Context) ([]string, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/v1/models", nil)
	if err != nil {
		return nil, fmt.Errorf("create models request: %w", err)
	}
	c.applyAuth(req)
	resp, err := c.controlHTTP.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if err != nil {
		return nil, fmt.Errorf("read models response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("models returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	var list modelsListResponse
	if len(bytes.TrimSpace(body)) == 0 {
		return nil, nil
	}
	if err := json.Unmarshal(body, &list); err != nil {
		return nil, fmt.Errorf("decode models JSON: %w", err)
	}
	ids := make([]string, 0, len(list.Data))
	for _, m := range list.Data {
		if id := strings.TrimSpace(m.ID); id != "" {
			ids = append(ids, id)
		}
	}
	return ids, nil
}

// FetchStats calls GET /v1/stats and decodes live telemetry.
func (c *Client) FetchStats(ctx context.Context) (ServerStats, error) {
	var out ServerStats
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.baseURL+"/v1/stats", nil)
	if err != nil {
		return out, fmt.Errorf("create stats request: %w", err)
	}
	c.applyAuth(req)
	resp, err := c.controlHTTP.Do(req)
	if err != nil {
		return out, err
	}
	defer resp.Body.Close()

	if resp.StatusCode == http.StatusNotFound {
		return out, ErrStatsUnsupported
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 256*1024))
	if err != nil {
		return out, fmt.Errorf("read stats response: %w", err)
	}
	if resp.StatusCode != http.StatusOK {
		return out, fmt.Errorf("stats returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}
	if len(bytes.TrimSpace(body)) == 0 {
		return out, nil
	}
	if err := json.Unmarshal(body, &out); err != nil {
		return out, fmt.Errorf("decode stats JSON: %w", err)
	}
	return out, nil
}

type chatCompletionPayload struct {
	Model          string        `json:"model,omitempty"`
	Messages       []ChatMessage `json:"messages"`
	Stream         bool          `json:"stream"`
	Temperature    *float64      `json:"temperature,omitempty"`
	TopP           *float64      `json:"top_p,omitempty"`
	TopK           *int          `json:"top_k,omitempty"`
	MaxTokens      *int          `json:"max_tokens,omitempty"`
	EnableThinking *bool         `json:"enable_thinking,omitempty"`
	Seed           *uint64       `json:"seed,omitempty"`
}

type sseEnvelope struct {
	Error *struct {
		Message string `json:"message"`
		Type    string `json:"type"`
	} `json:"error"`
	Choices []struct {
		Delta struct {
			Role             string `json:"role"`
			ReasoningContent string `json:"reasoning_content"`
			Content          string `json:"content"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	} `json:"choices"`
}

// StreamChat posts POST /v1/chat/completions with stream=true and emits typed chunks
// until completion, server error, or context cancellation.
func (c *Client) StreamChat(ctx context.Context, messages []ChatMessage, opts ChatOptions) <-chan StreamChunk {
	ch := make(chan StreamChunk, 32)

	go func() {
		defer close(ch)

		emitErr := func(err error) {
			if err == nil {
				return
			}
			select {
			case ch <- StreamChunk{Kind: Error, Err: err}:
			default:
			}
		}

		send := func(chunk StreamChunk) bool {
			if ctx.Err() != nil && chunk.Kind != Error {
				return false
			}
			select {
			case ch <- chunk:
				return true
			case <-ctx.Done():
				return false
			}
		}

		payload := chatCompletionPayload{
			Model:          opts.Model,
			Messages:       messages,
			Stream:         true,
			Temperature:    opts.Temperature,
			TopP:           opts.TopP,
			TopK:           opts.TopK,
			MaxTokens:      opts.MaxTokens,
			EnableThinking: opts.EnableThinking,
			Seed:           opts.Seed,
		}
		rawBody, err := json.Marshal(payload)
		if err != nil {
			emitErr(fmt.Errorf("encode chat request: %w", err))
			return
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.baseURL+"/v1/chat/completions", bytes.NewReader(rawBody))
		if err != nil {
			emitErr(fmt.Errorf("create chat request: %w", err))
			return
		}
		req.Header.Set("Content-Type", "application/json")
		req.Header.Set("Accept", "text/event-stream")
		c.applyAuth(req)

		resp, err := c.streamHTTP.Do(req)
		if err != nil {
			if ctx.Err() != nil {
				emitErr(ctx.Err())
			} else {
				emitErr(err)
			}
			return
		}
		defer resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 16*1024))
			msg := strings.TrimSpace(string(errBody))
			var apiErr sseEnvelope
			if json.Unmarshal(errBody, &apiErr) == nil && apiErr.Error != nil && apiErr.Error.Message != "" {
				msg = apiErr.Error.Message
			}
			if msg == "" {
				msg = resp.Status
			}
			emitErr(fmt.Errorf("HTTP %d: %s", resp.StatusCode, msg))
			return
		}

		reader := bufio.NewReaderSize(resp.Body, 64*1024)
		var lastFinishReason string
		doneSent := false

		for {
			line, readErr := reader.ReadString('\n')
			if len(line) > 0 {
				trimmed := strings.TrimRight(line, "\r\n")
				if strings.HasPrefix(trimmed, "data:") {
					data := strings.TrimSpace(strings.TrimPrefix(trimmed, "data:"))
					if data == "[DONE]" {
						send(StreamChunk{Kind: Done, FinishReason: lastFinishReason})
						doneSent = true
						return
					}
					if data != "" {
						var env sseEnvelope
						if err := json.Unmarshal([]byte(data), &env); err != nil {
							emitErr(fmt.Errorf("decode SSE chunk: %w", err))
							return
						}
						if env.Error != nil {
							msg := env.Error.Message
							if msg == "" {
								msg = "unknown server error"
							}
							emitErr(errors.New(msg))
							return
						}
						if len(env.Choices) > 0 {
							choice := env.Choices[0]
							if choice.Delta.ReasoningContent != "" {
								if !send(StreamChunk{Kind: ReasoningDelta, Text: choice.Delta.ReasoningContent}) {
									emitErr(ctx.Err())
									return
								}
							}
							if choice.Delta.Content != "" {
								if !send(StreamChunk{Kind: ContentDelta, Text: choice.Delta.Content}) {
									emitErr(ctx.Err())
									return
								}
							}
							if choice.FinishReason != nil && *choice.FinishReason != "" {
								lastFinishReason = *choice.FinishReason
							}
						}
					}
				}
			}

			if readErr != nil {
				if ctx.Err() != nil {
					emitErr(ctx.Err())
					return
				}
				if errors.Is(readErr, io.EOF) {
					if !doneSent {
						send(StreamChunk{Kind: Done, FinishReason: lastFinishReason})
					}
					return
				}
				emitErr(fmt.Errorf("read SSE stream: %w", readErr))
				return
			}
		}
	}()

	return ch
}
