package ui

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"
	"unicode/utf8"

	"github.com/charmbracelet/bubbles/help"
	"github.com/charmbracelet/bubbles/key"
	"github.com/charmbracelet/bubbles/spinner"
	"github.com/charmbracelet/bubbles/textarea"
	"github.com/charmbracelet/bubbles/textinput"
	"github.com/charmbracelet/bubbles/viewport"
	tea "github.com/charmbracelet/bubbletea"
	"github.com/charmbracelet/glamour"
	"github.com/charmbracelet/lipgloss"

	"github.com/lucasram20/Q4ENGINE/tui/internal/backend"
	"github.com/lucasram20/Q4ENGINE/tui/internal/client"
)

// ChatBackend abstracts HTTP/SSE operations against q4engine --server.
type ChatBackend interface {
	StreamChat(ctx context.Context, messages []client.ChatMessage, opts client.ChatOptions) <-chan client.StreamChunk
	FetchStats(ctx context.Context) (client.ServerStats, error)
	FetchModels(ctx context.Context) ([]string, error)
	Health(ctx context.Context) (client.HealthResponse, error)
}

// ProcessController abstracts spawning and stopping a local q4engine --server child.
type ProcessController interface {
	Start(cfg backend.LaunchConfig) (baseURL string, actualPort int, err error)
	WaitReady(ctx context.Context) error
	Logs() <-chan backend.LogLine
	RecentLogs() []string
	Stop() error
}

// ViewMode identifies which top-level TUI screen is active.
type ViewMode int

const (
	ViewLauncher ViewMode = iota
	ViewLoading
	ViewChat
)

// StartMode determines how the TUI starts up.
type StartMode int

const (
	StartLauncher StartMode = iota
	StartProfile
	StartAttachURL
)

// Options configures a new Bubble Tea Model.
type Options struct {
	Version        string
	StartMode      StartMode
	Profile        string
	ModelPath      string
	AttachURL      string
	APIKey         string
	EnginePath     string
	Host           string
	Port           int
	MaxGPUTemp     int
	EnableThinking bool
	Ctx            int
	Threads        int
	ExtraArgs      []string

	Discovery      backend.ModelDiscovery
	EngineDetected bool
	EngineDetectedPath string

	ProcCtrl    ProcessController
	AttachClient ChatBackend
	NewClientFn func(baseURL string) ChatBackend
	DisableTick bool
}

type entryKind int

const (
	entryUser entryKind = iota
	entryAssistant
	entrySystem
	entryError
	entryStats
)

type chatEntry struct {
	Kind        entryKind
	Title       string
	Content     string
	Reasoning   string
	Streaming   bool
	InThinking  bool
	Stats       *client.ServerStats
	cachedWidth int
	cachedMD    string
}

type chatKeyMap struct {
	Send       key.Binding
	Newline    key.Binding
	Cancel     key.Binding
	Thinking   key.Binding
	Profile    key.Binding
	Clear      key.Binding
	ScrollUp   key.Binding
	ScrollDown key.Binding
	Quit       key.Binding
}

func defaultChatKeyMap() chatKeyMap {
	return chatKeyMap{
		Send: key.NewBinding(
			key.WithKeys("enter"),
			key.WithHelp("enter", "send"),
		),
		Newline: key.NewBinding(
			key.WithKeys("alt+enter", "ctrl+j"),
			key.WithHelp("alt+enter/ctrl+j", "newline"),
		),
		Cancel: key.NewBinding(
			key.WithKeys("esc"),
			key.WithHelp("esc", "cancel"),
		),
		Thinking: key.NewBinding(
			key.WithKeys("ctrl+t"),
			key.WithHelp("ctrl+t", "think"),
		),
		Profile: key.NewBinding(
			key.WithKeys("ctrl+p"),
			key.WithHelp("ctrl+p", "profile"),
		),
		Clear: key.NewBinding(
			key.WithKeys("ctrl+l"),
			key.WithHelp("ctrl+l", "clear"),
		),
		ScrollUp: key.NewBinding(
			key.WithKeys("pgup"),
			key.WithHelp("pgup/pgdn", "scroll"),
		),
		ScrollDown: key.NewBinding(
			key.WithKeys("pgdown"),
			key.WithHelp("pgdn", "scroll down"),
		),
		Quit: key.NewBinding(
			key.WithKeys("ctrl+c"),
			key.WithHelp("ctrl+c", "quit"),
		),
	}
}

func (k chatKeyMap) ShortHelp() []key.Binding {
	return []key.Binding{k.Send, k.Newline, k.Cancel, k.Thinking, k.Profile, k.Clear, k.Quit}
}

func (k chatKeyMap) FullHelp() [][]key.Binding {
	return [][]key.Binding{
		{k.Send, k.Newline, k.Cancel},
		{k.Thinking, k.Profile, k.Clear, k.Quit},
	}
}

// Async tea.Msg definitions.
type backendStartedMsg struct {
	seq     int
	baseURL string
	port    int
	logsCh  <-chan backend.LogLine
}

type backendReadyMsg struct {
	seq int
}

type backendFailedMsg struct {
	seq int
	err error
}

type backendLogMsg struct {
	seq  int
	line backend.LogLine
	ok   bool
}

type streamChunkMsg struct {
	seq   int
	chunk client.StreamChunk
	ok    bool
}

type statsUpdateMsg struct {
	stats client.ServerStats
	err   error
}

type statsCardMsg struct {
	stats client.ServerStats
	err   error
}

type statsTickMsg struct{}

type modelInfoMsg struct {
	modelID string
}

var tempPresets = []int{0, 70, 74, 78, 82}

// Model is the root Bubble Tea application model for q4.
type Model struct {
	opts   Options
	styles Styles

	view          ViewMode
	width         int
	height        int
	activeProfile string
	activeModel   string
	servedModel   string
	baseURL       string
	attached      bool

	// Launcher state
	launcherIdx int // 0=fast-2bit, 1=quality-3bit, 2=custom
	customInput textinput.Model
	launcherErr string

	// Runtime settings
	enableThinking bool
	showThinking   bool
	maxGPUTemp     int

	// Managed backend loading state
	procCtrl     ProcessController
	newClientFn  func(string) ChatBackend
	loadSeq      int
	loadCancel   context.CancelFunc
	loadLogs     []string
	loadLogsCh   <-chan backend.LogLine
	loadErr      string
	loadingTitle string

	// Chat state
	chatClient       ChatBackend
	entries          []chatEntry
	viewport         viewport.Model
	composer         textarea.Model
	spinner          spinner.Model
	help             help.Model
	keys             chatKeyMap
	streaming        bool
	streamSeq        int
	streamCancel     context.CancelFunc
	streamCh         <-chan client.StreamChunk
	lastStats        client.ServerStats
	hasStats         bool
	statsUnsupported bool

	// Cached markdown renderer keyed by wrap width.
	mdWidth    int
	mdRenderer *glamour.TermRenderer
}

// NewModel creates an initialized Bubble Tea Model.
func NewModel(opts Options) *Model {
	if opts.Version == "" {
		opts.Version = "v1.3"
	}
	if opts.Host == "" {
		opts.Host = "127.0.0.1"
	}
	if opts.NewClientFn == nil {
		apiKey := opts.APIKey
		opts.NewClientFn = func(baseURL string) ChatBackend {
			return client.NewWithAPIKey(baseURL, apiKey)
		}
	}
	if opts.ProcCtrl == nil && opts.StartMode != StartAttachURL {
		opts.ProcCtrl = backend.NewManager()
	}

	st := DefaultStyles()

	ti := textinput.New()
	ti.Placeholder = `models\custom-qwen4exp.gguf`
	ti.CharLimit = 512
	ti.Width = 52
	if opts.ModelPath != "" && opts.Profile == "" {
		ti.SetValue(opts.ModelPath)
	}

	ta := textarea.New()
	ta.Placeholder = "Ask Qwen4-35B-A3B-Uncensored anything... (Enter to send, /help for commands)"
	ta.ShowLineNumbers = false
	ta.Prompt = ""
	ta.CharLimit = 32768
	ta.SetHeight(3)
	ta.KeyMap.InsertNewline.SetEnabled(false)
	ta.Focus()

	sp := spinner.New()
	sp.Spinner = spinner.Dot
	sp.Style = lipgloss.NewStyle().Foreground(ColorIndigoSoft)

	vp := viewport.New(96, 18)
	vp.MouseWheelEnabled = true

	hlp := help.New()
	hlp.Styles.ShortKey = st.KeyHint
	hlp.Styles.ShortDesc = st.Muted
	hlp.Styles.ShortSeparator = lipgloss.NewStyle().Foreground(ColorDim)

	m := &Model{
		opts:           opts,
		styles:         st,
		width:          100,
		height:         30,
		customInput:    ti,
		enableThinking: opts.EnableThinking,
		showThinking:   true,
		maxGPUTemp:     opts.MaxGPUTemp,
		procCtrl:       opts.ProcCtrl,
		newClientFn:    opts.NewClientFn,
		viewport:       vp,
		composer:       ta,
		spinner:        sp,
		help:           hlp,
		keys:           defaultChatKeyMap(),
	}

	switch opts.StartMode {
	case StartAttachURL:
		m.view = ViewChat
		m.attached = true
		m.baseURL = opts.AttachURL
		m.activeProfile = "attached"
		if opts.AttachClient != nil {
			m.chatClient = opts.AttachClient
		} else {
			m.chatClient = m.newClientFn(opts.AttachURL)
		}
		m.refreshViewport(true)
	case StartProfile:
		norm := backend.NormalizeProfile(opts.Profile)
		if norm == "" && opts.ModelPath != "" {
			norm = backend.ProfileCustom
		}
		if norm == "" {
			norm = backend.ProfileFast2Bit
		}
		m.activeProfile = norm
		m.activeModel = opts.ModelPath
		m.view = ViewLoading
		m.loadingTitle = formatLoadingTitle(norm, opts.ModelPath)
		m.syncComposerPlaceholder()
	default:
		m.view = ViewLauncher
		// Default cursor on fast-2bit, or quality-3bit if only 3-bit is installed.
		e2, ok2 := opts.Discovery.EntryFor(backend.ProfileFast2Bit)
		e3, ok3 := opts.Discovery.EntryFor(backend.ProfileQuality3Bit)
		if ok2 && !e2.Installed && ok3 && e3.Installed {
			m.launcherIdx = 1
		}
	}

	m.recomputeLayout()
	return m
}

func formatLoadingTitle(profile, modelPath string) string {
	if modelPath != "" && (profile == "" || profile == backend.ProfileCustom) {
		return fmt.Sprintf("Starting custom model (%s)", modelPath)
	}
	if profile == "" {
		return "Starting q4engine server"
	}
	return fmt.Sprintf("Starting %s server", profile)
}

// ViewState returns the active ViewMode (useful for tests).
func (m *Model) ViewState() ViewMode {
	return m.view
}

// ShowThinking returns whether <think> reasoning blocks are currently expanded.
func (m *Model) ShowThinking() bool {
	return m.showThinking
}

// EnableThinking returns whether thinking mode is enabled for new prompts.
func (m *Model) EnableThinking() bool {
	return m.enableThinking
}

// EntriesCount returns the number of entries in the chat history.
func (m *Model) EntriesCount() int {
	return len(m.entries)
}

// Init kicks off initial commands for the configured start mode.
func (m *Model) Init() tea.Cmd {
	switch m.view {
	case ViewLoading:
		return tea.Batch(m.spinner.Tick, m.beginStartBackend())
	case ViewChat:
		cmds := []tea.Cmd{textarea.Blink, m.fetchModelInfoCmd(), m.fetchStatsCmd()}
		if !m.opts.DisableTick {
			cmds = append(cmds, scheduleStatsTick())
		}
		return tea.Batch(cmds...)
	default:
		return textinput.Blink
	}
}

func (m *Model) beginStartBackend() tea.Cmd {
	m.loadSeq++
	seq := m.loadSeq
	m.loadErr = ""
	m.loadLogs = nil
	if m.loadCancel != nil {
		m.loadCancel()
		m.loadCancel = nil
	}

	modelPath := strings.TrimSpace(m.activeModel)
	if modelPath == "" && (m.activeProfile == backend.ProfileFast2Bit || m.activeProfile == backend.ProfileQuality3Bit) {
		if entry, ok := m.opts.Discovery.EntryFor(m.activeProfile); ok && entry.Installed {
			modelPath = entry.Path
		}
	}

	maxTemp := m.maxGPUTemp
	cfg := backend.LaunchConfig{
		EnginePath:     m.opts.EnginePath,
		Profile:        m.activeProfile,
		ModelPath:      modelPath,
		Host:           m.opts.Host,
		Port:           m.opts.Port,
		MaxGPUTemp:     &maxTemp,
		EnableThinking: m.enableThinking,
		Ctx:            m.opts.Ctx,
		Threads:        m.opts.Threads,
		ExtraArgs:      m.opts.ExtraArgs,
	}

	proc := m.procCtrl
	return func() tea.Msg {
		if proc == nil {
			return backendFailedMsg{seq: seq, err: errors.New("process manager unavailable")}
		}
		baseURL, port, err := proc.Start(cfg)
		if err != nil {
			return backendFailedMsg{seq: seq, err: err}
		}
		return backendStartedMsg{
			seq:     seq,
			baseURL: baseURL,
			port:    port,
			logsCh:  proc.Logs(),
		}
	}
}

func waitReadyCmd(ctx context.Context, seq int, proc ProcessController) tea.Cmd {
	return func() tea.Msg {
		if err := proc.WaitReady(ctx); err != nil {
			return backendFailedMsg{seq: seq, err: err}
		}
		return backendReadyMsg{seq: seq}
	}
}

func listenBackendLogCmd(seq int, ch <-chan backend.LogLine) tea.Cmd {
	if ch == nil {
		return nil
	}
	return func() tea.Msg {
		line, ok := <-ch
		return backendLogMsg{seq: seq, line: line, ok: ok}
	}
}

func waitStreamChunkCmd(seq int, ch <-chan client.StreamChunk) tea.Cmd {
	if ch == nil {
		return nil
	}
	return func() tea.Msg {
		chunk, ok := <-ch
		return streamChunkMsg{seq: seq, chunk: chunk, ok: ok}
	}
}

func (m *Model) fetchModelInfoCmd() tea.Cmd {
	cli := m.chatClient
	if cli == nil {
		return nil
	}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		if models, err := cli.FetchModels(ctx); err == nil && len(models) > 0 {
			return modelInfoMsg{modelID: strings.TrimSpace(models[0])}
		}
		if health, err := cli.Health(ctx); err == nil && strings.TrimSpace(health.Model) != "" {
			return modelInfoMsg{modelID: strings.TrimSpace(health.Model)}
		}
		return modelInfoMsg{}
	}
}

func (m *Model) fetchStatsCmd() tea.Cmd {
	cli := m.chatClient
	if cli == nil {
		return nil
	}
	return func() tea.Msg {
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		stats, err := cli.FetchStats(ctx)
		return statsUpdateMsg{stats: stats, err: err}
	}
}

func (m *Model) fetchStatsCardCmd() tea.Cmd {
	cli := m.chatClient
	return func() tea.Msg {
		if cli == nil {
			return statsCardMsg{err: errors.New("not connected to a server")}
		}
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		stats, err := cli.FetchStats(ctx)
		return statsCardMsg{stats: stats, err: err}
	}
}

func scheduleStatsTick() tea.Cmd {
	return tea.Tick(2*time.Second, func(time.Time) tea.Msg {
		return statsTickMsg{}
	})
}

// Update handles Bubble Tea messages across Launcher, Loading, and Chat screens.
func (m *Model) Update(msg tea.Msg) (tea.Model, tea.Cmd) {
	switch msg := msg.(type) {
	case tea.WindowSizeMsg:
		m.width = msg.Width
		m.height = msg.Height
		if m.width < 40 {
			m.width = 40
		}
		if m.height < 16 {
			m.height = 16
		}
		m.recomputeLayout()
		if m.view == ViewChat {
			m.refreshViewport(false)
		}
		return m, nil

	case spinner.TickMsg:
		if m.view == ViewLoading || m.streaming {
			var cmd tea.Cmd
			m.spinner, cmd = m.spinner.Update(msg)
			if m.view == ViewChat && m.streaming {
				m.refreshViewport(false)
			}
			return m, cmd
		}
		return m, nil

	case backendStartedMsg:
		if msg.seq != m.loadSeq {
			return m, nil
		}
		m.baseURL = msg.baseURL
		m.loadLogsCh = msg.logsCh
		ctx, cancel := context.WithCancel(context.Background())
		m.loadCancel = cancel
		cmds := []tea.Cmd{waitReadyCmd(ctx, msg.seq, m.procCtrl)}
		if msg.logsCh != nil {
			cmds = append(cmds, listenBackendLogCmd(msg.seq, msg.logsCh))
		}
		return m, tea.Batch(cmds...)

	case backendLogMsg:
		if msg.seq != m.loadSeq || !msg.ok {
			return m, nil
		}
		if strings.TrimSpace(msg.line.Text) != "" {
			m.loadLogs = append(m.loadLogs, msg.line.Text)
			if len(m.loadLogs) > 24 {
				m.loadLogs = m.loadLogs[len(m.loadLogs)-24:]
			}
		}
		return m, listenBackendLogCmd(msg.seq, m.loadLogsCh)

	case backendReadyMsg:
		if msg.seq != m.loadSeq {
			return m, nil
		}
		m.loadErr = ""
		m.chatClient = m.newClientFn(m.baseURL)
		m.attached = false
		m.statsUnsupported = false
		m.servedModel = ""
		m.view = ViewChat
		m.syncComposerPlaceholder()
		m.composer.Focus()
		m.recomputeLayout()
		m.refreshViewport(true)
		cmds := []tea.Cmd{textarea.Blink, m.fetchModelInfoCmd(), m.fetchStatsCmd()}
		if !m.opts.DisableTick {
			cmds = append(cmds, scheduleStatsTick())
		}
		return m, tea.Batch(cmds...)

	case backendFailedMsg:
		if msg.seq != m.loadSeq {
			return m, nil
		}
		m.loadErr = msg.err.Error()
		return m, nil

	case statsTickMsg:
		if m.view != ViewChat || m.opts.DisableTick {
			return m, nil
		}
		cmds := []tea.Cmd{scheduleStatsTick()}
		if !m.statsUnsupported {
			cmds = append(cmds, m.fetchStatsCmd())
		}
		return m, tea.Batch(cmds...)

	case modelInfoMsg:
		if id := cleanModelName(msg.modelID); id != "" {
			m.servedModel = id
			m.syncComposerPlaceholder()
			if m.view == ViewChat {
				m.refreshViewport(false)
			}
		}
		return m, nil

	case statsUpdateMsg:
		if msg.err != nil {
			if errors.Is(msg.err, client.ErrStatsUnsupported) {
				m.statsUnsupported = true
			}
			return m, nil
		}
		m.lastStats = msg.stats
		m.hasStats = msg.stats.HasTelemetry()
		if id := cleanModelName(msg.stats.Model); id != "" && m.servedModel == "" {
			m.servedModel = id
			m.syncComposerPlaceholder()
			if m.view == ViewChat && len(m.entries) == 0 {
				m.refreshViewport(false)
			}
		}
		if m.attached && msg.stats.Profile != "" {
			m.activeProfile = msg.stats.Profile
		}
		return m, nil

	case statsCardMsg:
		if msg.err != nil {
			if errors.Is(msg.err, client.ErrStatsUnsupported) {
				m.entries = append(m.entries, chatEntry{
					Kind:    entrySystem,
					Title:   "Telemetry",
					Content: "Server does not expose GET /v1/stats (older server version).",
				})
			} else {
				m.entries = append(m.entries, chatEntry{
					Kind:    entryError,
					Title:   "Stats Error",
					Content: msg.err.Error(),
				})
			}
			m.refreshViewport(true)
			return m, nil
		}
		statsCopy := msg.stats
		m.lastStats = statsCopy
		m.hasStats = statsCopy.HasTelemetry()
		m.entries = append(m.entries, chatEntry{
			Kind:  entryStats,
			Title: "Live Telemetry",
			Stats: &statsCopy,
		})
		m.refreshViewport(true)
		return m, nil

	case streamChunkMsg:
		if msg.seq != m.streamSeq {
			return m, nil
		}
		if !msg.ok {
			m.finishStreaming(true)
			m.refreshViewport(true)
			return m, m.fetchStatsCmd()
		}
		switch msg.chunk.Kind {
		case client.ReasoningDelta:
			if len(m.entries) > 0 {
				last := &m.entries[len(m.entries)-1]
				last.Reasoning += msg.chunk.Text
				last.InThinking = true
				last.cachedWidth = 0
			}
			m.refreshViewport(true)
			return m, waitStreamChunkCmd(m.streamSeq, m.streamCh)
		case client.ContentDelta:
			if len(m.entries) > 0 {
				last := &m.entries[len(m.entries)-1]
				last.Content += msg.chunk.Text
				last.InThinking = false
				last.cachedWidth = 0
			}
			m.refreshViewport(true)
			return m, waitStreamChunkCmd(m.streamSeq, m.streamCh)
		case client.Done:
			m.finishStreaming(true)
			m.refreshViewport(true)
			return m, m.fetchStatsCmd()
		case client.Error:
			canceled := errors.Is(msg.chunk.Err, context.Canceled)
			m.finishStreaming(true)
			if !canceled && msg.chunk.Err != nil {
				m.entries = append(m.entries, chatEntry{
					Kind:    entryError,
					Title:   "Generation Error",
					Content: msg.chunk.Err.Error(),
				})
			}
			m.refreshViewport(true)
			return m, m.fetchStatsCmd()
		}
		return m, nil
	}

	switch m.view {
	case ViewLauncher:
		return m.updateLauncher(msg)
	case ViewLoading:
		return m.updateLoading(msg)
	default:
		return m.updateChat(msg)
	}
}

func (m *Model) updateLauncher(msg tea.Msg) (tea.Model, tea.Cmd) {
	kmsg, ok := msg.(tea.KeyMsg)
	if !ok {
		if m.launcherIdx == 2 {
			var cmd tea.Cmd
			m.customInput, cmd = m.customInput.Update(msg)
			return m, cmd
		}
		return m, nil
	}

	switch kmsg.Type {
	case tea.KeyCtrlC:
		m.cleanupAll()
		return m, tea.Quit
	case tea.KeyCtrlT:
		m.enableThinking = !m.enableThinking
		return m, nil
	case tea.KeyCtrlG:
		m.stepGPUTemp(1)
		return m, nil
	case tea.KeyUp:
		m.launcherErr = ""
		m.launcherIdx = (m.launcherIdx + 2) % 3
		m.syncLauncherFocus()
		return m, nil
	case tea.KeyDown:
		m.launcherErr = ""
		m.launcherIdx = (m.launcherIdx + 1) % 3
		m.syncLauncherFocus()
		return m, nil
	case tea.KeyTab:
		m.launcherErr = ""
		m.launcherIdx = (m.launcherIdx + 1) % 3
		m.syncLauncherFocus()
		return m, nil
	case tea.KeyEnter:
		return m.launchSelectedProfile()
	}

	if m.launcherIdx == 2 {
		if kmsg.Type == tea.KeyEsc {
			m.launcherIdx = 0
			m.syncLauncherFocus()
			return m, nil
		}
		var cmd tea.Cmd
		m.customInput, cmd = m.customInput.Update(msg)
		return m, cmd
	}

	switch kmsg.String() {
	case "q", "esc":
		m.cleanupAll()
		return m, tea.Quit
	case "k":
		m.launcherErr = ""
		m.launcherIdx = (m.launcherIdx + 2) % 3
		m.syncLauncherFocus()
	case "j":
		m.launcherErr = ""
		m.launcherIdx = (m.launcherIdx + 1) % 3
		m.syncLauncherFocus()
	case "1":
		m.launcherErr = ""
		m.launcherIdx = 0
		m.syncLauncherFocus()
	case "2":
		m.launcherErr = ""
		m.launcherIdx = 1
		m.syncLauncherFocus()
	case "3":
		m.launcherErr = ""
		m.launcherIdx = 2
		m.syncLauncherFocus()
	case "t":
		m.enableThinking = !m.enableThinking
	case "left", "-":
		m.stepGPUTemp(-1)
	case "right", "+", "=", "g":
		m.stepGPUTemp(1)
	}
	return m, nil
}

func (m *Model) syncLauncherFocus() {
	if m.launcherIdx == 2 {
		m.customInput.Focus()
	} else {
		m.customInput.Blur()
	}
}

func (m *Model) stepGPUTemp(delta int) {
	idx := 0
	found := false
	for i, v := range tempPresets {
		if v == m.maxGPUTemp {
			idx = i
			found = true
			break
		}
	}
	if !found {
		idx = 3 // 78C default
	}
	idx = (idx + delta + len(tempPresets)) % len(tempPresets)
	m.maxGPUTemp = tempPresets[idx]
}

func (m *Model) launchSelectedProfile() (tea.Model, tea.Cmd) {
	m.launcherErr = ""
	switch m.launcherIdx {
	case 0:
		m.activeProfile = backend.ProfileFast2Bit
		m.activeModel = ""
	case 1:
		m.activeProfile = backend.ProfileQuality3Bit
		m.activeModel = ""
	case 2:
		p := strings.TrimSpace(m.customInput.Value())
		if p == "" {
			m.launcherErr = "Enter a path to a custom .gguf file first."
			return m, nil
		}
		m.activeProfile = backend.ProfileCustom
		m.activeModel = p
	}

	m.stopManagedBackend()
	m.chatClient = nil
	m.attached = false
	m.servedModel = ""
	m.hasStats = false
	m.statsUnsupported = false
	m.view = ViewLoading
	m.loadingTitle = formatLoadingTitle(m.activeProfile, m.activeModel)
	m.syncComposerPlaceholder()
	return m, tea.Batch(m.spinner.Tick, m.beginStartBackend())
}

func (m *Model) updateLoading(msg tea.Msg) (tea.Model, tea.Cmd) {
	kmsg, ok := msg.(tea.KeyMsg)
	if !ok {
		return m, nil
	}
	switch kmsg.Type {
	case tea.KeyCtrlC:
		m.cleanupAll()
		return m, tea.Quit
	case tea.KeyEsc:
		m.stopManagedBackend()
		m.view = ViewLauncher
		m.syncLauncherFocus()
		return m, nil
	case tea.KeyEnter:
		if m.loadErr != "" {
			m.stopManagedBackend()
			m.view = ViewLauncher
			m.syncLauncherFocus()
			return m, nil
		}
	}
	switch kmsg.String() {
	case "q":
		if m.loadErr != "" {
			m.cleanupAll()
			return m, tea.Quit
		}
	case "r":
		if m.loadErr != "" {
			m.stopManagedBackend()
			m.view = ViewLauncher
			m.syncLauncherFocus()
			return m, nil
		}
	}
	return m, nil
}

func (m *Model) updateChat(msg tea.Msg) (tea.Model, tea.Cmd) {
	if mouseMsg, ok := msg.(tea.MouseMsg); ok {
		var cmd tea.Cmd
		m.viewport, cmd = m.viewport.Update(mouseMsg)
		return m, cmd
	}

	kmsg, ok := msg.(tea.KeyMsg)
	if !ok {
		var cmd tea.Cmd
		m.composer, cmd = m.composer.Update(msg)
		return m, cmd
	}

	switch kmsg.Type {
	case tea.KeyCtrlC:
		m.cleanupAll()
		return m, tea.Quit

	case tea.KeyEsc:
		if m.streaming {
			m.cancelActiveStream()
			m.refreshViewport(true)
		}
		return m, nil

	case tea.KeyCtrlT:
		m.showThinking = !m.showThinking
		m.refreshViewport(false)
		return m, nil

	case tea.KeyCtrlL:
		if m.streaming {
			m.cancelActiveStream()
		}
		m.entries = nil
		m.refreshViewport(true)
		return m, nil

	case tea.KeyCtrlP:
		m.cancelActiveStream()
		m.stopManagedBackend()
		m.chatClient = nil
		m.attached = false
		m.view = ViewLauncher
		m.syncLauncherFocus()
		return m, nil

	case tea.KeyCtrlJ:
		m.composer.InsertString("\n")
		return m, nil

	case tea.KeyEnter:
		if kmsg.Alt {
			m.composer.InsertString("\n")
			return m, nil
		}
		return m.submitComposer()

	case tea.KeyPgUp, tea.KeyPgDown, tea.KeyCtrlU, tea.KeyCtrlD:
		var cmd tea.Cmd
		m.viewport, cmd = m.viewport.Update(msg)
		return m, cmd
	}

	var cmd tea.Cmd
	m.composer, cmd = m.composer.Update(msg)
	return m, cmd
}

func (m *Model) submitComposer() (tea.Model, tea.Cmd) {
	raw := strings.TrimSpace(m.composer.Value())
	if raw == "" {
		return m, nil
	}

	if strings.HasPrefix(raw, "/") {
		m.composer.Reset()
		return m.handleSlashCommand(raw)
	}

	if m.streaming {
		return m, nil
	}
	if m.chatClient == nil {
		m.entries = append(m.entries, chatEntry{
			Kind:    entryError,
			Title:   "Disconnected",
			Content: "No backend server is connected. Press Ctrl+P to launch a profile.",
		})
		m.refreshViewport(true)
		return m, nil
	}

	m.composer.Reset()
	m.entries = append(m.entries,
		chatEntry{Kind: entryUser, Content: raw},
		chatEntry{Kind: entryAssistant, Streaming: true, InThinking: m.enableThinking},
	)

	history := m.buildOpenAIMessages()
	m.streamSeq++
	seq := m.streamSeq
	ctx, cancel := context.WithCancel(context.Background())
	m.streamCancel = cancel
	m.streaming = true

	think := m.enableThinking
	ch := m.chatClient.StreamChat(ctx, history, client.ChatOptions{
		Model:          m.servedModel,
		EnableThinking: &think,
	})
	m.streamCh = ch
	m.refreshViewport(true)

	return m, tea.Batch(m.spinner.Tick, waitStreamChunkCmd(seq, ch))
}

func (m *Model) handleSlashCommand(raw string) (tea.Model, tea.Cmd) {
	fields := strings.Fields(raw)
	if len(fields) == 0 {
		return m, nil
	}
	cmdName := strings.ToLower(fields[0])
	switch cmdName {
	case "/clear":
		if m.streaming {
			m.cancelActiveStream()
		}
		m.entries = nil
		m.refreshViewport(true)
		return m, nil

	case "/profile":
		m.cancelActiveStream()
		m.stopManagedBackend()
		m.chatClient = nil
		m.attached = false
		m.view = ViewLauncher
		m.syncLauncherFocus()
		return m, nil

	case "/think":
		m.enableThinking = !m.enableThinking
		state := "OFF"
		if m.enableThinking {
			state = "ON"
		}
		m.entries = append(m.entries, chatEntry{
			Kind:    entrySystem,
			Title:   "Thinking Mode",
			Content: fmt.Sprintf("Thinking is now %s for subsequent turns (Ctrl+T toggles reasoning display).", state),
		})
		m.refreshViewport(true)
		return m, nil

	case "/stats":
		return m, m.fetchStatsCardCmd()

	case "/help":
		m.entries = append(m.entries, chatEntry{
			Kind:  entrySystem,
			Title: "Commands & Shortcuts",
			Content: strings.Join([]string{
				"Slash commands: /clear, /profile, /think, /stats, /help, /quit",
				"Keys: Enter send | Alt+Enter or Ctrl+J newline | Esc cancel stream",
				"      Ctrl+T toggle <think> | Ctrl+P switch profile | Ctrl+L clear | Ctrl+C quit",
			}, "\n"),
		})
		m.refreshViewport(true)
		return m, nil

	case "/quit", "/exit":
		m.cleanupAll()
		return m, tea.Quit

	default:
		m.entries = append(m.entries, chatEntry{
			Kind:    entrySystem,
			Title:   "Unknown Command",
			Content: fmt.Sprintf("Unknown command %q. Type /help for available commands.", cmdName),
		})
		m.refreshViewport(true)
		return m, nil
	}
}

func (m *Model) buildOpenAIMessages() []client.ChatMessage {
	msgs := make([]client.ChatMessage, 0, len(m.entries))
	for _, entry := range m.entries {
		switch entry.Kind {
		case entryUser:
			if strings.TrimSpace(entry.Content) != "" {
				msgs = append(msgs, client.ChatMessage{Role: "user", Content: entry.Content})
			}
		case entryAssistant:
			if !entry.Streaming && strings.TrimSpace(entry.Content) != "" {
				msgs = append(msgs, client.ChatMessage{Role: "assistant", Content: entry.Content})
			}
		}
	}
	return msgs
}

func (m *Model) cancelActiveStream() {
	if !m.streaming {
		return
	}
	m.streamSeq++
	if m.streamCancel != nil {
		m.streamCancel()
		m.streamCancel = nil
	}
	m.streamCh = nil
	m.streaming = false
	if len(m.entries) > 0 {
		last := &m.entries[len(m.entries)-1]
		if last.Kind == entryAssistant && last.Streaming {
			last.Streaming = false
			last.InThinking = false
			if strings.TrimSpace(last.Content) == "" && strings.TrimSpace(last.Reasoning) == "" {
				last.Content = "_[cancelled]_"
			} else if strings.TrimSpace(last.Content) == "" {
				last.Content = "_[cancelled during thinking]_"
			}
			last.cachedWidth = 0
		}
	}
}

func (m *Model) finishStreaming(renderNow bool) {
	m.streaming = false
	if m.streamCancel != nil {
		m.streamCancel()
		m.streamCancel = nil
	}
	m.streamCh = nil
	if len(m.entries) > 0 {
		last := &m.entries[len(m.entries)-1]
		if last.Kind == entryAssistant {
			last.Streaming = false
			last.InThinking = false
			if renderNow {
				last.cachedWidth = 0
			}
		}
	}
}

func (m *Model) stopManagedBackend() {
	m.loadSeq++
	if m.loadCancel != nil {
		m.loadCancel()
		m.loadCancel = nil
	}
	m.loadLogsCh = nil
	if m.procCtrl != nil {
		_ = m.procCtrl.Stop()
	}
}

func (m *Model) cleanupAll() {
	m.cancelActiveStream()
	m.stopManagedBackend()
}

func (m *Model) recomputeLayout() {
	w := m.width
	if w < 40 {
		w = 40
	}
	h := m.height
	if h < 16 {
		h = 16
	}

	composerLines := 3
	if h <= 26 {
		composerLines = 2
	}
	headerH := 2
	composerH := composerLines + 2
	footerH := 1
	vpH := h - headerH - composerH - footerH
	if vpH < 4 {
		vpH = 4
	}

	m.viewport.Width = w
	m.viewport.Height = vpH

	compWidth := w - 4
	if compWidth < 20 {
		compWidth = 20
	}
	m.composer.SetWidth(compWidth)
	m.composer.SetHeight(composerLines)
	m.help.Width = w

	customW := w - 16
	if customW > 72 {
		customW = 72
	}
	if customW < 24 {
		customW = 24
	}
	m.customInput.Width = customW
}

func (m *Model) renderMarkdown(content string, wrapWidth int) string {
	if strings.TrimSpace(content) == "" {
		return ""
	}
	if wrapWidth < 24 {
		wrapWidth = 24
	}
	if m.mdRenderer == nil || m.mdWidth != wrapWidth {
		r, err := glamour.NewTermRenderer(
			glamour.WithStandardStyle("dark"),
			glamour.WithWordWrap(wrapWidth),
		)
		if err == nil {
			m.mdRenderer = r
			m.mdWidth = wrapWidth
		}
	}
	if m.mdRenderer != nil {
		if rendered, err := m.mdRenderer.Render(content); err == nil {
			return strings.Trim(rendered, "\r\n")
		}
	}
	return lipgloss.NewStyle().Width(wrapWidth).Render(content)
}

func (m *Model) refreshViewport(scrollToBottom bool) {
	wrapWidth := m.width - 4
	if wrapWidth < 30 {
		wrapWidth = 30
	}

	var sections []string
	if len(m.entries) == 0 {
		welcome := m.renderWelcomeCard(wrapWidth)
		sections = append(sections, welcome)
	} else {
		for i := range m.entries {
			sections = append(sections, m.renderChatEntry(&m.entries[i], wrapWidth))
		}
	}

	m.viewport.SetContent(strings.Join(sections, "\n\n"))
	if scrollToBottom {
		m.viewport.GotoBottom()
	}
}

func (m *Model) renderWelcomeCard(wrapWidth int) string {
	cardW := wrapWidth
	if cardW > 78 {
		cardW = 78
	}
	thinkState := "ON"
	if !m.enableThinking {
		thinkState = "OFF"
	}
	lines := []string{
		m.styles.SystemTitle.Render("Ready to chat with " + m.displayModelName()),
		m.styles.Muted.Render(fmt.Sprintf("Profile: %s  |  Thinking: %s  |  Server: %s", m.displayProfile(), thinkState, m.baseURL)),
		"",
		"Try asking anything, or use slash commands: /stats, /think, /profile, /clear, /help",
	}
	return m.styles.SystemCard.Width(cardW).Render(strings.Join(lines, "\n"))
}

func (m *Model) renderChatEntry(e *chatEntry, wrapWidth int) string {
	switch e.Kind {
	case entryUser:
		body := lipgloss.NewStyle().Width(wrapWidth - 2).Render(e.Content)
		return m.styles.UserLabel.Render("You") + "\n" + m.styles.UserBlock.Render(body)

	case entryAssistant:
		var parts []string
		header := m.styles.AssistantLabel.Render(m.displayModelName())
		if e.Streaming {
			if e.InThinking {
				header += "  " + m.spinner.View() + " " + m.styles.ThinkHeader.Render("thinking...")
			} else {
				header += "  " + m.spinner.View() + " " + m.styles.Muted.Render("streaming...")
			}
		}
		parts = append(parts, header)

		if e.Reasoning != "" {
			charCount := utf8.RuneCountInString(e.Reasoning)
			if m.showThinking {
				thinkHdr := m.styles.ThinkHeader.Render(fmt.Sprintf("💭 Thought (%d chars) — Ctrl+T to collapse", charCount))
				thinkText := lipgloss.NewStyle().Width(wrapWidth - 4).Render(e.Reasoning)
				parts = append(parts, thinkHdr+"\n"+m.styles.ThinkBody.Render(thinkText))
			} else {
				thinkHdr := m.styles.ThinkHeader.Render(fmt.Sprintf("💭 Thought (%d chars) — Ctrl+T to expand", charCount))
				parts = append(parts, thinkHdr)
			}
		}

		if e.Content != "" {
			var body string
			if e.Streaming {
				body = lipgloss.NewStyle().Width(wrapWidth - 2).Render(e.Content)
			} else {
				mdWidth := wrapWidth - 4
				if e.cachedWidth != mdWidth || e.cachedMD == "" {
					e.cachedMD = m.renderMarkdown(e.Content, mdWidth)
					e.cachedWidth = mdWidth
				}
				body = e.cachedMD
			}
			parts = append(parts, m.styles.AssistantBlock.Render(body))
		} else if e.Streaming && !e.InThinking {
			parts = append(parts, m.styles.AssistantBlock.Render(m.styles.Muted.Render("waiting for first token...")))
		}
		return strings.Join(parts, "\n")

	case entryStats:
		return m.renderStatsCard(e.Stats, wrapWidth)

	case entryError:
		cardW := wrapWidth
		if cardW > 88 {
			cardW = 88
		}
		title := e.Title
		if title == "" {
			title = "Error"
		}
		body := lipgloss.NewStyle().Width(cardW - 4).Render(title + "\n" + e.Content)
		return m.styles.ErrorCard.Width(cardW).Render(body)

	default:
		cardW := wrapWidth
		if cardW > 88 {
			cardW = 88
		}
		lines := e.Content
		if e.Title != "" {
			lines = m.styles.SystemTitle.Render(e.Title) + "\n" + e.Content
		}
		return m.styles.SystemCard.Width(cardW).Render(lines)
	}
}

func (m *Model) renderStatsCard(s *client.ServerStats, wrapWidth int) string {
	cardW := wrapWidth
	if cardW > 86 {
		cardW = 86
	}
	if s == nil {
		return m.styles.SystemCard.Width(cardW).Render("No telemetry available yet.")
	}

	modelLabel := cleanModelName(s.Model)
	if modelLabel == "" {
		modelLabel = m.displayModelName()
	}
	profLabel := s.Profile
	if profLabel == "" {
		profLabel = m.displayProfile()
	}

	tempStr := "unavailable"
	if s.GPUTempC > 0 {
		tempStr = fmt.Sprintf("%d°C (peak %d°C, limit %d°C, %.1fW)", s.GPUTempC, s.GPUPeakTempC, s.MaxGPUTempC, s.GPUPowerW)
	}
	vramStr := "--"
	if s.VRAMTotalMiB > 0 {
		vramStr = fmt.Sprintf("%.1f / %.1f MiB (%.2f / %.2f GiB)", s.VRAMUsedMiB, s.VRAMTotalMiB, s.VRAMUsedMiB/1024.0, s.VRAMTotalMiB/1024.0)
	}
	ramStr := "--"
	if s.RAMWSMiB > 0 {
		ramStr = fmt.Sprintf("%.1f MiB (%.2f GiB)", s.RAMWSMiB, s.RAMWSMiB/1024.0)
	}
	speedStr := "--"
	if s.LastDecodeTokS > 0 || s.LastPrefillTokS > 0 {
		speedStr = fmt.Sprintf("decode %.2f tok/s | prefill %.2f tok/s", s.LastDecodeTokS, s.LastPrefillTokS)
	}
	mtpStr := "OFF"
	if s.MTPEnabled {
		mtpStr = fmt.Sprintf("ON (%.1f%% accept)", s.MTPAcceptancePct)
	}
	tierStr := fmt.Sprintf("VRAM %.1f%% | RAM %.1f%% | NVMe %.1f%%", s.TierVRAMPct, s.TierRAMPct, s.TierNVMePct)

	rows := []string{
		m.styles.SystemTitle.Render("Telemetry Snapshot"),
		fmt.Sprintf("Model / Profile : %s (%s, io=%s, ctx=%d, threads=%d)", modelLabel, profLabel, nonEmptyOr(s.ExpertIO, "-"), s.Ctx, s.Threads),
		fmt.Sprintf("GPU Thermal     : %s", tempStr),
		fmt.Sprintf("VRAM / RAM WS   : %s  |  RAM %s", vramStr, ramStr),
		fmt.Sprintf("Throughput      : %s", speedStr),
		fmt.Sprintf("MTP & Tiers     : %s  |  %s", mtpStr, tierStr),
	}
	return m.styles.SystemCard.Width(cardW).Render(strings.Join(rows, "\n"))
}

func nonEmptyOr(v, fallback string) string {
	if strings.TrimSpace(v) == "" {
		return fallback
	}
	return v
}

func cleanModelName(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	lower := strings.ToLower(s)
	// Strip local filesystem directory segments when raw looks like a file path
	// (contains a backslash, drive colon, or ends with .gguf), while preserving
	// remote model IDs such as "AtomicChat/Qwen4-35B-A3B-Uncensored".
	if strings.HasSuffix(lower, ".gguf") || strings.Contains(s, `\`) || strings.HasPrefix(s, ".") || strings.HasPrefix(lower, "models/") {
		// Normalize backslashes so filepath.Base works identically on all OSes.
		norm := strings.ReplaceAll(s, `\`, "/")
		s = filepath.Base(norm)
		if strings.HasSuffix(strings.ToLower(s), ".gguf") {
			s = s[:len(s)-len(".gguf")]
		}
	}
	return strings.TrimSpace(s)
}

func (m *Model) displayModelName() string {
	if id := cleanModelName(m.servedModel); id != "" {
		return id
	}
	if id := cleanModelName(m.lastStats.Model); id != "" {
		return id
	}
	if id := cleanModelName(m.activeModel); id != "" {
		return id
	}
	switch backend.NormalizeProfile(m.activeProfile) {
	case backend.ProfileFast2Bit:
		return cleanModelName(backend.Fast2BitFilename)
	case backend.ProfileQuality3Bit:
		return cleanModelName(backend.Quality3BitFilename)
	}
	return "Qwen4-35B-A3B-Uncensored"
}

func (m *Model) syncComposerPlaceholder() {
	m.composer.Placeholder = fmt.Sprintf("Ask %s... (Enter to send, /help for commands)", m.displayModelName())
}

func (m *Model) displayProfile() string {
	prof := ""
	if m.hasStats && m.lastStats.Profile != "" {
		prof = m.lastStats.Profile
	} else if m.activeProfile != "" && m.activeProfile != "attached" {
		prof = m.activeProfile
	} else if m.servedModel != "" {
		prof = m.servedModel
	} else if m.attached {
		prof = "attached"
	} else {
		prof = m.displayModelName()
	}
	if len([]rune(prof)) > 16 {
		r := []rune(prof)
		return string(r[:13]) + "..."
	}
	return prof
}

// View renders the active screen.
func (m *Model) View() string {
	switch m.view {
	case ViewLauncher:
		return m.viewLauncher()
	case ViewLoading:
		return m.viewLoading()
	default:
		return m.viewChat()
	}
}

func (m *Model) renderHeaderBar() string {
	w := m.width
	if w < 40 {
		w = 40
	}

	brand := m.styles.Brand.Render("⚡ q4engine")
	pillText := m.displayProfile()
	if m.view == ViewChat && m.width >= 112 {
		modelName := m.displayModelName()
		if len([]rune(modelName)) > 36 {
			r := []rune(modelName)
			modelName = string(r[:33]) + "..."
		}
		pillText = modelName
	}
	pill := m.styles.ProfilePill.Render(pillText)

	gpuText := "GPU --°C"
	gpuStyle := GPUTempStyle(0)
	if m.hasStats && m.lastStats.GPUTempC > 0 {
		gpuText = fmt.Sprintf("GPU %d°C", m.lastStats.GPUTempC)
		gpuStyle = GPUTempStyle(m.lastStats.GPUTempC)
	}
	gpuSeg := gpuStyle.Render(gpuText)

	vramText := "VRAM --"
	if m.hasStats && m.lastStats.VRAMTotalMiB > 0 {
		vramText = fmt.Sprintf("VRAM %.1f/%.1fG", m.lastStats.VRAMUsedMiB/1024.0, m.lastStats.VRAMTotalMiB/1024.0)
	}
	vramSeg := m.styles.HeaderMetric.Render(vramText)

	tokSeg := ""
	if m.hasStats && m.lastStats.LastDecodeTokS > 0 {
		tokSeg = " · " + m.styles.HeaderMetric.Render(fmt.Sprintf("%.1f tok/s", m.lastStats.LastDecodeTokS))
	}

	thinkBadge := m.styles.ThinkOffBadge.Render("Think: OFF")
	if m.enableThinking {
		thinkBadge = m.styles.ThinkOnBadge.Render("Think: ON")
	}

	sep := m.styles.Muted.Render(" · ")
	line := brand + " " + pill + sep + gpuSeg + sep + vramSeg + tokSeg + sep + thinkBadge
	bar := m.styles.HeaderBar.Width(w).Render(line)
	div := m.styles.HeaderDivider.Render(strings.Repeat("─", w))
	return bar + "\n" + div
}

func (m *Model) viewLauncher() string {
	w := m.width
	if w < 60 {
		w = 60
	}
	cardW := w - 4
	if cardW > 88 {
		cardW = 88
	}

	var b strings.Builder
	b.WriteString(m.renderHeaderBar())
	b.WriteString("\n\n")

	title := m.styles.Brand.Render(fmt.Sprintf("q4 %s — Select Model Profile", m.opts.Version))
	subtitle := m.styles.Muted.Render("Qwen4-35B-A3B 3-Tier Hybrid Engine (CUDA + AVX-512 + Direct NVMe)")
	b.WriteString("  " + title + "\n")
	b.WriteString("  " + subtitle + "\n\n")

	profiles := backend.BuiltInProfiles()
	for idx, spec := range profiles {
		entry, _ := m.opts.Discovery.EntryFor(spec.ID)
		badge := m.styles.MissingBadge.Render("[not downloaded]")
		sizeInfo := spec.ApproxSizeLabel
		if entry.Installed {
			badge = m.styles.InstalledBadge.Render("[installed]")
			if entry.SizeBytes > 0 {
				sizeInfo = FormatBytesGB(entry.SizeBytes)
			}
		}

		prefix := "  "
		cardStyle := m.styles.LauncherCard
		if m.launcherIdx == idx {
			prefix = "▸ "
			cardStyle = m.styles.LauncherActive
		}

		line1 := fmt.Sprintf("%s%d. %-13s [%s]  %s", prefix, idx+1, spec.DisplayName, spec.Summary, badge)
		line2 := m.styles.Muted.Render(fmt.Sprintf("     %s  (%s, ctx=%d, draft_k=%d)", spec.ModelFilename, sizeInfo, spec.DefaultCtx, spec.DefaultDraftK))
		b.WriteString("  " + cardStyle.Width(cardW).Render(line1+"\n"+line2) + "\n")
	}

	// Custom GGUF row (idx == 2)
	prefix := "  "
	customStyle := m.styles.LauncherCard
	if m.launcherIdx == 2 {
		prefix = "▸ "
		customStyle = m.styles.LauncherActive
	}
	customLine1 := fmt.Sprintf("%s3. Custom GGUF   %s", prefix, m.styles.Muted.Render("[specify any qwen4exp .gguf path]"))
	customLine2 := "     Path: " + m.customInput.View()
	b.WriteString("  " + customStyle.Width(cardW).Render(customLine1+"\n"+customLine2) + "\n\n")

	thinkStr := m.styles.ThinkOffBadge.Render("OFF")
	if m.enableThinking {
		thinkStr = m.styles.ThinkOnBadge.Render("ON")
	}
	tempStr := "OFF (monitor only)"
	if m.maxGPUTemp > 0 {
		tempStr = fmt.Sprintf("%d°C", m.maxGPUTemp)
	}
	b.WriteString(fmt.Sprintf("  Settings: Thinking [t / Ctrl+T]: %s   |   Max GPU Temp [←/→ / Ctrl+G]: %s\n",
		thinkStr, GPUTempStyle(m.maxGPUTemp).Render(tempStr)))

	if !m.opts.EngineDetected && m.opts.EnginePath == "" {
		b.WriteString("  " + m.styles.MissingBadge.Render("Setup hint: q4engine.exe not found yet — run \"q4 setup\" from your repo root or pass --engine <path>.") + "\n")
	} else if !m.opts.Discovery.AnyInstalled() {
		dirHint := m.opts.Discovery.ModelsDir
		if dirHint == "" {
			dirHint = "$Q4ENGINE_HOME\\models"
		}
		b.WriteString("  " + m.styles.Muted.Render(fmt.Sprintf("Models dir: %s (run \"q4 setup\" or choose option 3 for a custom GGUF path)", dirHint)) + "\n")
	}

	if m.launcherErr != "" {
		b.WriteString("\n  " + m.styles.ErrorText.Render("⚠ "+m.launcherErr) + "\n")
	}

	b.WriteString("\n  " + m.styles.Muted.Render("↑/↓ navigate  ·  Enter launch  ·  t toggle thinking  ·  ←/→ GPU temp limit  ·  q quit"))
	return b.String()
}

func (m *Model) viewLoading() string {
	w := m.width
	if w < 60 {
		w = 60
	}
	cardW := w - 4
	if cardW > 96 {
		cardW = 96
	}

	var b strings.Builder
	b.WriteString(m.renderHeaderBar())
	b.WriteString("\n\n")

	if m.loadErr != "" {
		b.WriteString("  " + m.styles.ErrorCard.Width(cardW).Render(
			"Failed to start q4engine\n\n"+m.loadErr,
		) + "\n\n")
		b.WriteString("  " + m.styles.Muted.Render("Enter / r: return to profile launcher   ·   q / Ctrl+C: quit"))
		return b.String()
	}

	statusLine := fmt.Sprintf("  %s %s", m.spinner.View(), m.styles.Brand.Render(m.loadingTitle))
	if m.baseURL != "" {
		statusLine += "  " + m.styles.Muted.Render("("+m.baseURL+")")
	}
	b.WriteString(statusLine + "\n\n")

	maxLogLines := m.height - 10
	if maxLogLines < 4 {
		maxLogLines = 4
	}
	if maxLogLines > 14 {
		maxLogLines = 14
	}
	logs := m.loadLogs
	if len(logs) > maxLogLines {
		logs = logs[len(logs)-maxLogLines:]
	}
	logBody := "Waiting for q4engine startup output..."
	if len(logs) > 0 {
		wrapped := make([]string, 0, len(logs))
		for _, ln := range logs {
			wrapped = append(wrapped, lipgloss.NewStyle().Width(cardW-4).Render(ln))
		}
		logBody = strings.Join(wrapped, "\n")
	}
	b.WriteString("  " + m.styles.SystemCard.Width(cardW).Render(
		m.styles.SystemTitle.Render("Engine Startup Log")+"\n"+logBody,
	) + "\n\n")
	b.WriteString("  " + m.styles.Muted.Render("Esc: back to launcher   ·   Ctrl+C: cancel & quit"))
	return b.String()
}

func (m *Model) viewChat() string {
	header := m.renderHeaderBar()

	compBoxStyle := m.styles.ComposerBox
	if m.streaming {
		compBoxStyle = m.styles.ComposerBusyBox
	}
	compW := m.width - 2
	if compW < 24 {
		compW = 24
	}
	composerView := compBoxStyle.Width(compW).Render(m.composer.View())
	footer := m.styles.FooterHelp.Render(m.help.View(m.keys))

	return header + "\n" + m.viewport.View() + "\n" + composerView + "\n" + footer
}
