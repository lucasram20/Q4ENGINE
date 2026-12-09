package ui

import (
	"context"
	"strings"
	"testing"
	"time"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/lucasram20/Q4ENGINE/tui/internal/backend"
	"github.com/lucasram20/Q4ENGINE/tui/internal/client"
)

type fakeBackend struct {
	models     []string
	stats      client.ServerStats
	statsErr   error
	chunks     []client.StreamChunk
	streamHold chan struct{}
	lastMsgs   []client.ChatMessage
	lastOpts   client.ChatOptions
	canceled   chan struct{}
}

func (f *fakeBackend) Health(ctx context.Context) (client.HealthResponse, error) {
	model := "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS"
	if len(f.models) > 0 {
		model = f.models[0]
	}
	return client.HealthResponse{Status: "ok", Model: model}, nil
}

func (f *fakeBackend) FetchModels(ctx context.Context) ([]string, error) {
	if len(f.models) > 0 {
		return append([]string(nil), f.models...), nil
	}
	if f.stats.Model != "" {
		return []string{cleanModelName(f.stats.Model)}, nil
	}
	return []string{"Qwen4-35B-A3B-Uncensored-AD-IQ2_XS"}, nil
}

func (f *fakeBackend) FetchStats(ctx context.Context) (client.ServerStats, error) {
	return f.stats, f.statsErr
}

func (f *fakeBackend) StreamChat(ctx context.Context, messages []client.ChatMessage, opts client.ChatOptions) <-chan client.StreamChunk {
	f.lastMsgs = append([]client.ChatMessage(nil), messages...)
	f.lastOpts = opts

	ch := make(chan client.StreamChunk, 16)
	go func() {
		defer close(ch)
		for _, c := range f.chunks {
			select {
			case ch <- c:
			case <-ctx.Done():
				if f.canceled != nil {
					close(f.canceled)
				}
				ch <- client.StreamChunk{Kind: client.Error, Err: ctx.Err()}
				return
			}
		}
		if f.streamHold != nil {
			select {
			case <-f.streamHold:
			case <-ctx.Done():
				if f.canceled != nil {
					select {
					case <-f.canceled:
					default:
						close(f.canceled)
					}
				}
				ch <- client.StreamChunk{Kind: client.Error, Err: ctx.Err()}
				return
			}
		}
	}()
	return ch
}

type fakeProc struct {
	startCalls int
	stopCalls  int
	lastCfg    backend.LaunchConfig
	startErr   error
	readyErr   error
	logsCh     chan backend.LogLine
}

func (p *fakeProc) Start(cfg backend.LaunchConfig) (string, int, error) {
	p.startCalls++
	p.lastCfg = cfg
	if p.startErr != nil {
		return "", 0, p.startErr
	}
	p.logsCh = make(chan backend.LogLine, 4)
	p.logsCh <- backend.LogLine{Stream: "stdout", Text: "Loading model..."}
	close(p.logsCh)
	return "http://127.0.0.1:19999", 19999, nil
}

func (p *fakeProc) WaitReady(ctx context.Context) error {
	return p.readyErr
}

func (p *fakeProc) Logs() <-chan backend.LogLine {
	return p.logsCh
}

func (p *fakeProc) RecentLogs() []string {
	return nil
}

func (p *fakeProc) Stop() error {
	p.stopCalls++
	return nil
}

func runCmdChain(m *Model, cmd tea.Cmd) tea.Cmd {
	if cmd == nil {
		return nil
	}
	msg := cmd()
	if msg == nil {
		return nil
	}
	if batch, ok := msg.(tea.BatchMsg); ok {
		for _, sub := range batch {
			runCmdChain(m, sub)
		}
		return nil
	}
	_, next := m.Update(msg)
	return next
}

func sampleDiscovery() backend.ModelDiscovery {
	return backend.ModelDiscovery{
		ModelsDir: "models",
		Entries: []backend.ModelEntry{
			{
				Spec:      backend.BuiltInProfiles()[0],
				Path:      "models/" + backend.Fast2BitFilename,
				Installed: true,
				SizeBytes: 24_229_947_680,
			},
			{
				Spec:      backend.BuiltInProfiles()[1],
				Path:      "models/" + backend.Quality3BitFilename,
				Installed: false,
			},
		},
	}
}

func TestLauncherNavigationAndLaunch(t *testing.T) {
	proc := &fakeProc{}
	fb := &fakeBackend{
		stats: client.ServerStats{
			Model:          backend.Fast2BitFilename,
			Profile:        "quality-3bit",
			GPUTempC:       64,
			VRAMUsedMiB:    3950,
			VRAMTotalMiB:   4096,
			LastDecodeTokS: 8.4,
		},
	}

	m := NewModel(Options{
		StartMode:      StartLauncher,
		EnableThinking: true,
		MaxGPUTemp:     78,
		Discovery:      sampleDiscovery(),
		EngineDetected: true,
		ProcCtrl:       proc,
		NewClientFn: func(string) ChatBackend {
			return fb
		},
		DisableTick: true,
	})

	if m.ViewState() != ViewLauncher {
		t.Fatalf("expected ViewLauncher, got %v", m.ViewState())
	}
	view := m.View()
	if !strings.Contains(view, "[installed]") || !strings.Contains(view, "[not downloaded]") {
		t.Fatalf("launcher view missing model badges:\n%s", view)
	}

	// Move down to quality-3bit, toggle thinking off, adjust GPU temp.
	m.Update(tea.KeyMsg{Type: tea.KeyDown})
	m.Update(tea.KeyMsg{Type: tea.KeyRunes, Runes: []rune("t")})
	m.Update(tea.KeyMsg{Type: tea.KeyRight})

	if m.EnableThinking() {
		t.Fatal("expected EnableThinking toggled to false")
	}

	// Launch selected profile (quality-3bit).
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.ViewState() != ViewLoading {
		t.Fatalf("expected ViewLoading after Enter, got %v", m.ViewState())
	}

	// Process batch (spinner.Tick + beginStartBackend) -> backendStartedMsg -> WaitReady -> backendReadyMsg
	if batch, ok := cmd().(tea.BatchMsg); ok {
		for _, sub := range batch {
			if sub == nil {
				continue
			}
			msg := sub()
			if started, ok := msg.(backendStartedMsg); ok {
				_, startedNext := m.Update(started)
				if b2, ok := startedNext().(tea.BatchMsg); ok {
					for _, s2 := range b2 {
						if s2 == nil {
							continue
						}
						m2 := s2()
						if ready, ok := m2.(backendReadyMsg); ok {
							_, readyNext := m.Update(ready)
							runCmdChain(m, readyNext)
						}
					}
				}
			}
		}
	}

	if proc.startCalls != 1 || proc.lastCfg.Profile != backend.ProfileQuality3Bit {
		t.Fatalf("expected LaunchConfig profile=quality-3bit, got %#v (calls=%d)", proc.lastCfg, proc.startCalls)
	}
	if m.ViewState() != ViewChat {
		t.Fatalf("expected ViewChat after backendReadyMsg, got %v", m.ViewState())
	}
	chatView := m.View()
	if !strings.Contains(chatView, "GPU 64°C") || !strings.Contains(chatView, "8.4 tok/s") {
		t.Fatalf("expected header telemetry in chat view:\n%s", chatView)
	}
}

func TestChatSendStreamThinkingToggleAndSlashCommands(t *testing.T) {
	proc := &fakeProc{}
	fb := &fakeBackend{
		stats: client.ServerStats{
			Model:            backend.Fast2BitFilename,
			Profile:          "fast-2bit",
			ExpertIO:         "mmap",
			Ctx:              8192,
			Threads:          6,
			GPUTempC:         66,
			GPUPeakTempC:     71,
			GPUPowerW:        29.4,
			MaxGPUTempC:      78,
			VRAMUsedMiB:      3900,
			VRAMTotalMiB:     4096,
			RAMWSMiB:         7100,
			LastDecodeTokS:   8.59,
			LastPrefillTokS:  21.01,
			MTPEnabled:       true,
			MTPAcceptancePct: 85.5,
			TierVRAMPct:      28.1,
			TierRAMPct:       71.9,
		},
		chunks: []client.StreamChunk{
			{Kind: client.ReasoningDelta, Text: "Step 1: check capital."},
			{Kind: client.ContentDelta, Text: "The capital is **Paris**.\n\n```go\nfmt.Println(\"ok\")\n```"},
			{Kind: client.Done, FinishReason: "stop"},
		},
	}

	m := NewModel(Options{
		StartMode:      StartAttachURL,
		AttachURL:      "http://127.0.0.1:8080",
		EnableThinking: true,
		ProcCtrl:       proc,
		AttachClient:   fb,
		DisableTick:    true,
	})
	runCmdChain(m, m.Init())

	// Resize to 80x24 then 180x50.
	m.Update(tea.WindowSizeMsg{Width: 80, Height: 24})
	if m.viewport.Height <= 0 || m.viewport.Width != 80 {
		t.Fatalf("unexpected 80x24 viewport dimensions: %dx%d", m.viewport.Width, m.viewport.Height)
	}

	// Type prompt with Alt+Enter newline.
	m.composer.SetValue("Hello")
	m.Update(tea.KeyMsg{Type: tea.KeyEnter, Alt: true})
	m.composer.SetValue(m.composer.Value() + "Paris?")
	if !strings.Contains(m.composer.Value(), "\n") {
		t.Fatalf("expected Alt+Enter to insert newline, got %q", m.composer.Value())
	}

	// Send via Enter.
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.EntriesCount() != 2 {
		t.Fatalf("expected 2 entries (user + assistant), got %d", m.EntriesCount())
	}

	// Pump all stream chunks.
	if batch, ok := cmd().(tea.BatchMsg); ok {
		for _, sub := range batch {
			if sub == nil {
				continue
			}
			msg := sub()
			for msg != nil {
				if _, isChunk := msg.(streamChunkMsg); !isChunk {
					break
				}
				_, next := m.Update(msg)
				if next == nil {
					break
				}
				msg = next()
			}
		}
	}

	viewExpanded := m.View()
	if !strings.Contains(viewExpanded, "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS") {
		t.Fatalf("expected real downloaded model name in assistant header:\n%s", viewExpanded)
	}
	if !strings.Contains(viewExpanded, "Step 1: check capital.") {
		t.Fatalf("expected expanded reasoning in view:\n%s", viewExpanded)
	}
	if !strings.Contains(viewExpanded, "Paris") {
		t.Fatalf("expected assistant markdown reply in view:\n%s", viewExpanded)
	}

	// Toggle thinking collapsed via Ctrl+T.
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlT})
	if m.ShowThinking() {
		t.Fatal("expected ShowThinking() == false after Ctrl+T")
	}
	viewCollapsed := m.View()
	if !strings.Contains(viewCollapsed, "💭 Thought (22 chars) — Ctrl+T to expand") {
		t.Fatalf("expected collapsed thinking summary, got:\n%s", viewCollapsed)
	}
	if strings.Contains(viewCollapsed, "Step 1: check capital.") {
		t.Fatalf("expected reasoning text hidden when collapsed:\n%s", viewCollapsed)
	}

	// Resize to 180x50 and confirm markdown re-renders cleanly.
	m.Update(tea.WindowSizeMsg{Width: 180, Height: 50})
	if !strings.Contains(m.View(), "Paris") {
		t.Fatal("expected content preserved across 180x50 resize")
	}

	// /stats inserts a telemetry card.
	m.composer.SetValue("/stats")
	_, statsCmd := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	runCmdChain(m, statsCmd)
	if !strings.Contains(m.View(), "Telemetry Snapshot") || !strings.Contains(m.View(), "85.5% accept") {
		t.Fatalf("expected telemetry card after /stats:\n%s", m.View())
	}

	// /think toggles EnableThinking.
	m.composer.SetValue("/think")
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.EnableThinking() {
		t.Fatal("expected /think to toggle EnableThinking to false")
	}

	// /clear clears conversation.
	m.composer.SetValue("/clear")
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.EntriesCount() != 0 {
		t.Fatalf("expected 0 entries after /clear, got %d", m.EntriesCount())
	}

	// Ctrl+P stops managed proc and returns to launcher.
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlP})
	if m.ViewState() != ViewLauncher || proc.stopCalls == 0 {
		t.Fatalf("expected Ctrl+P to stop proc and open ViewLauncher (view=%v, stops=%d)", m.ViewState(), proc.stopCalls)
	}

	// Ctrl+C returns tea.Quit and calls Stop.
	prevStops := proc.stopCalls
	_, quitCmd := m.Update(tea.KeyMsg{Type: tea.KeyCtrlC})
	if proc.stopCalls <= prevStops {
		t.Fatal("expected Ctrl+C to call Stop()")
	}
	if quitCmd == nil {
		t.Fatal("expected non-nil quit Cmd on Ctrl+C")
	}
	if _, isQuit := quitCmd().(tea.QuitMsg); !isQuit {
		t.Fatal("expected tea.QuitMsg from Ctrl+C")
	}
}

func TestEscCancelsActiveStream(t *testing.T) {
	canceled := make(chan struct{})
	hold := make(chan struct{})
	defer close(hold)

	fb := &fakeBackend{
		chunks: []client.StreamChunk{
			{Kind: client.ReasoningDelta, Text: "Thinking..."},
		},
		streamHold: hold,
		canceled:   canceled,
	}

	m := NewModel(Options{
		StartMode:      StartAttachURL,
		AttachURL:      "http://127.0.0.1:8080",
		EnableThinking: true,
		AttachClient:   fb,
		DisableTick:    true,
	})

	m.composer.SetValue("long question")
	_, cmd := m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if !m.streaming {
		t.Fatal("expected streaming == true after submit")
	}
	_ = cmd

	// Press Esc to cancel active stream.
	m.Update(tea.KeyMsg{Type: tea.KeyEsc})
	if m.streaming {
		t.Fatal("expected streaming == false immediately after Esc")
	}

	select {
	case <-canceled:
	case <-time.After(2 * time.Second):
		t.Fatal("expected Esc to cancel underlying StreamChat context")
	}
}

func TestLayoutAt80x24CtrlJCtrlLAndHelp(t *testing.T) {
	fb := &fakeBackend{
		stats: client.ServerStats{
			Profile:        "quality-3bit",
			GPUTempC:       79,
			VRAMUsedMiB:    3990,
			VRAMTotalMiB:   4096,
			LastDecodeTokS: 5.58,
		},
	}

	m := NewModel(Options{
		StartMode:      StartAttachURL,
		AttachURL:      "http://127.0.0.1:8080",
		EnableThinking: true,
		AttachClient:   fb,
		DisableTick:    true,
	})

	m.Update(tea.WindowSizeMsg{Width: 80, Height: 24})
	view80 := m.View()
	lineCount := strings.Count(view80, "\n") + 1
	if lineCount > 24 {
		t.Fatalf("expected 80x24 view to fit within 24 lines, got %d lines:\n%s", lineCount, view80)
	}

	// Ctrl+J inserts newline cleanly.
	m.composer.SetValue("line1")
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlJ})
	m.composer.SetValue(m.composer.Value() + "line2")
	if !strings.Contains(m.composer.Value(), "\n") {
		t.Fatalf("expected Ctrl+J to insert newline, got %q", m.composer.Value())
	}

	// /help appends a system card.
	m.composer.SetValue("/help")
	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.EntriesCount() != 1 || !strings.Contains(m.View(), "Commands & Shortcuts") {
		t.Fatalf("expected /help card in chat view:\n%s", m.View())
	}

	// Ctrl+L clears conversation.
	m.Update(tea.KeyMsg{Type: tea.KeyCtrlL})
	if m.EntriesCount() != 0 {
		t.Fatalf("expected 0 entries after Ctrl+L, got %d", m.EntriesCount())
	}
}

func TestLoadingErrorReturnsToLauncher(t *testing.T) {
	proc := &fakeProc{readyErr: context.DeadlineExceeded}
	m := NewModel(Options{
		StartMode:      StartProfile,
		Profile:        backend.ProfileFast2Bit,
		EnableThinking: true,
		Discovery:      sampleDiscovery(),
		ProcCtrl:       proc,
		DisableTick:    true,
	})

	if m.ViewState() != ViewLoading {
		t.Fatalf("expected ViewLoading on StartProfile, got %v", m.ViewState())
	}
	m.Update(backendFailedMsg{seq: m.loadSeq, err: context.DeadlineExceeded})
	if !strings.Contains(m.View(), "Failed to start q4engine") {
		t.Fatalf("expected error display in loading view:\n%s", m.View())
	}

	m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if m.ViewState() != ViewLauncher {
		t.Fatalf("expected Enter on failed loading view to return to ViewLauncher, got %v", m.ViewState())
	}
}

func TestModelNameResolutionLocalAndRemote(t *testing.T) {
	if got := cleanModelName(`models\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf`); got != "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS" {
		t.Fatalf("unexpected local cleanModelName: %q", got)
	}
	if got := cleanModelName("AtomicChat/Qwen4-35B-A3B-Uncensored"); got != "AtomicChat/Qwen4-35B-A3B-Uncensored" {
		t.Fatalf("expected remote repo-style model ID preserved, got %q", got)
	}

	fb := &fakeBackend{
		models:   []string{"AtomicChat/Qwen4-35B-A3B-Uncensored"},
		statsErr: client.ErrStatsUnsupported,
		chunks:   []client.StreamChunk{{Kind: client.ContentDelta, Text: "Ready."}, {Kind: client.Done, FinishReason: "stop"}},
	}
	m := NewModel(Options{
		StartMode:      StartAttachURL,
		AttachURL:      "http://127.0.0.1:8080",
		EnableThinking: false,
		AttachClient:   fb,
		DisableTick:    true,
	})
	runCmdChain(m, m.Init())
	if !strings.Contains(m.View(), "AtomicChat/Qwen4-35B-A3B-Uncensored") {
		t.Fatalf("expected remote model ID in welcome view:\n%s", m.View())
	}
	m.composer.SetValue("ping")
	_, _ = m.Update(tea.KeyMsg{Type: tea.KeyEnter})
	if fb.lastOpts.Model != "AtomicChat/Qwen4-35B-A3B-Uncensored" {
		t.Fatalf("expected StreamChat opts.Model to match served model ID, got %q", fb.lastOpts.Model)
	}
}
