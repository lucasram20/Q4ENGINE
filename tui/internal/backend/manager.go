package backend

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

const (
	ProfileFast2Bit    = "fast-2bit"
	ProfileQuality3Bit = "quality-3bit"
	ProfileCustom      = "custom"

	Fast2BitFilename    = "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"
	Quality3BitFilename = "Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf"
)

// ProfileSpec describes one built-in engine profile.
type ProfileSpec struct {
	ID                string
	DisplayName       string
	Summary           string
	ModelFilename     string
	ApproxSizeLabel   string
	DefaultExpertIO   string
	DefaultCtx        int
	DefaultThreads    int
	DefaultDraftK     int
	DefaultMaxGPUTemp int
}

// BuiltInProfiles returns the canonical q4engine profiles in display order.
func BuiltInProfiles() []ProfileSpec {
	return []ProfileSpec{
		{
			ID:                ProfileFast2Bit,
			DisplayName:       "fast-2bit",
			Summary:           "fastest, cool, 24 GB",
			ModelFilename:     Fast2BitFilename,
			ApproxSizeLabel:   "24.2 GB",
			DefaultExpertIO:   "mmap",
			DefaultCtx:        8192,
			DefaultThreads:    6,
			DefaultDraftK:     1,
			DefaultMaxGPUTemp: 78,
		},
		{
			ID:                ProfileQuality3Bit,
			DisplayName:       "quality-3bit",
			Summary:           "smartest, 31 GB",
			ModelFilename:     Quality3BitFilename,
			ApproxSizeLabel:   "31.1 GB",
			DefaultExpertIO:   "direct",
			DefaultCtx:        16384,
			DefaultThreads:    6,
			DefaultDraftK:     2,
			DefaultMaxGPUTemp: 78,
		},
	}
}

// NormalizeProfile maps profile aliases (2bit, fast, 3bit, quality) to canonical names.
// Returns "" for unrecognized values.
func NormalizeProfile(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "fast-2bit", "2bit", "fast":
		return ProfileFast2Bit
	case "quality-3bit", "3bit", "quality":
		return ProfileQuality3Bit
	case "custom":
		return ProfileCustom
	default:
		return ""
	}
}

// DiscoveryEnv abstracts filesystem and environment lookups for testing.
type DiscoveryEnv struct {
	Q4EngineHome string
	ExeDir       string
	Cwd          string
	LookPath     func(file string) (string, error)
	Stat         func(path string) (os.FileInfo, error)
}

// DefaultDiscoveryEnv reads the live process environment.
func DefaultDiscoveryEnv() DiscoveryEnv {
	exeDir := ""
	if exe, err := os.Executable(); err == nil && exe != "" {
		exeDir = filepath.Dir(exe)
	}
	cwd, _ := os.Getwd()
	return DiscoveryEnv{
		Q4EngineHome: strings.TrimSpace(os.Getenv("Q4ENGINE_HOME")),
		ExeDir:       exeDir,
		Cwd:          cwd,
		LookPath:     exec.LookPath,
		Stat:         os.Stat,
	}
}

func (e DiscoveryEnv) withDefaults() DiscoveryEnv {
	if e.Stat == nil {
		e.Stat = os.Stat
	}
	if e.LookPath == nil {
		e.LookPath = exec.LookPath
	}
	return e
}

func isRegularFile(statFn func(string) (os.FileInfo, error), path string) (os.FileInfo, bool) {
	if strings.TrimSpace(path) == "" {
		return nil, false
	}
	info, err := statFn(path)
	if err != nil || info.IsDir() {
		return nil, false
	}
	return info, true
}

func isDir(statFn func(string) (os.FileInfo, error), path string) bool {
	if strings.TrimSpace(path) == "" {
		return false
	}
	info, err := statFn(path)
	return err == nil && info.IsDir()
}

// FindEngineBinary locates q4engine.exe using the default environment.
func FindEngineBinary(explicitPath string) (string, error) {
	return FindEngineBinaryWith(explicitPath, DefaultDiscoveryEnv())
}

// FindEngineBinaryWith locates q4engine.exe in strict priority order:
//  1. explicitPath (--engine <path>)
//  2. q4engine.exe beside q4.exe
//  3. exec.LookPath("q4engine")
//  4. $Q4ENGINE_HOME/bin/q4engine.exe
//  5. $Q4ENGINE_HOME/build/Release/q4engine.exe
//  6. ./build/Release/q4engine.exe
func FindEngineBinaryWith(explicitPath string, env DiscoveryEnv) (string, error) {
	env = env.withDefaults()

	if trimmed := strings.TrimSpace(explicitPath); trimmed != "" {
		if _, ok := isRegularFile(env.Stat, trimmed); !ok {
			return "", fmt.Errorf("specified --engine binary not found: %s", trimmed)
		}
		return filepath.Clean(trimmed), nil
	}

	var tried []string
	checkFile := func(p string) (string, bool) {
		if p == "" {
			return "", false
		}
		clean := filepath.Clean(p)
		tried = append(tried, clean)
		if _, ok := isRegularFile(env.Stat, clean); ok {
			return clean, true
		}
		return "", false
	}

	// 2. Beside q4.exe
	if env.ExeDir != "" {
		if found, ok := checkFile(filepath.Join(env.ExeDir, "q4engine.exe")); ok {
			return found, nil
		}
	}

	// 3. PATH lookup
	if lp, err := env.LookPath("q4engine"); err == nil && lp != "" {
		if _, ok := isRegularFile(env.Stat, lp); ok {
			return filepath.Clean(lp), nil
		}
	}

	// 4 & 5. $Q4ENGINE_HOME/bin and $Q4ENGINE_HOME/build/Release
	if env.Q4EngineHome != "" {
		if found, ok := checkFile(filepath.Join(env.Q4EngineHome, "bin", "q4engine.exe")); ok {
			return found, nil
		}
		if found, ok := checkFile(filepath.Join(env.Q4EngineHome, "build", "Release", "q4engine.exe")); ok {
			return found, nil
		}
	}

	// 6. ./build/Release/q4engine.exe
	if env.Cwd != "" {
		if found, ok := checkFile(filepath.Join(env.Cwd, "build", "Release", "q4engine.exe")); ok {
			return found, nil
		}
	}

	return "", fmt.Errorf("q4engine.exe not found (searched: %s); run \"q4 setup\" from repo root or pass --engine <path>", strings.Join(tried, ", "))
}

// ModelEntry captures discovery status for a profile model GGUF.
type ModelEntry struct {
	Spec      ProfileSpec
	Path      string
	Installed bool
	SizeBytes int64
}

// ModelDiscovery summarizes discovered models directory and built-in GGUF availability.
type ModelDiscovery struct {
	ModelsDir string
	Entries   []ModelEntry
}

// EntryFor returns the ModelEntry for profile (e.g. "fast-2bit"), if present.
func (d ModelDiscovery) EntryFor(profile string) (ModelEntry, bool) {
	norm := NormalizeProfile(profile)
	for _, entry := range d.Entries {
		if entry.Spec.ID == norm {
			return entry, true
		}
	}
	return ModelEntry{}, false
}

// AnyInstalled reports whether at least one built-in GGUF file was found on disk.
func (d ModelDiscovery) AnyInstalled() bool {
	for _, entry := range d.Entries {
		if entry.Installed {
			return true
		}
	}
	return false
}

// DiscoverModels locates models/ and probes AD-IQ2_XS and AD-IQ3_S using the default environment.
func DiscoverModels() ModelDiscovery {
	return DiscoverModelsWith(DefaultDiscoveryEnv())
}

// DiscoverModelsWith locates models/ in priority order ($Q4ENGINE_HOME/models,
// <exe_dir>/../models, ./models) and checks built-in GGUF files.
func DiscoverModelsWith(env DiscoveryEnv) ModelDiscovery {
	env = env.withDefaults()

	var candidates []string
	addCandidate := func(dir string) {
		if strings.TrimSpace(dir) == "" {
			return
		}
		clean := filepath.Clean(dir)
		for _, existing := range candidates {
			if strings.EqualFold(existing, clean) {
				return
			}
		}
		candidates = append(candidates, clean)
	}

	if env.Q4EngineHome != "" {
		addCandidate(filepath.Join(env.Q4EngineHome, "models"))
	}
	if env.ExeDir != "" {
		addCandidate(filepath.Join(env.ExeDir, "..", "models"))
	}
	if env.Cwd != "" {
		addCandidate(filepath.Join(env.Cwd, "models"))
	}

	var existingDirs []string
	for _, dir := range candidates {
		if isDir(env.Stat, dir) {
			existingDirs = append(existingDirs, dir)
		}
	}

	modelsDir := ""
	if len(existingDirs) > 0 {
		modelsDir = existingDirs[0]
	} else if len(candidates) > 0 {
		modelsDir = candidates[0]
	}

	profiles := BuiltInProfiles()
	entries := make([]ModelEntry, 0, len(profiles))
	for _, spec := range profiles {
		entry := ModelEntry{
			Spec: spec,
		}
		if modelsDir != "" {
			entry.Path = filepath.Join(modelsDir, spec.ModelFilename)
		} else {
			entry.Path = filepath.Join("models", spec.ModelFilename)
		}
		for _, dir := range existingDirs {
			candidatePath := filepath.Join(dir, spec.ModelFilename)
			if info, ok := isRegularFile(env.Stat, candidatePath); ok {
				entry.Path = candidatePath
				entry.Installed = true
				entry.SizeBytes = info.Size()
				break
			}
		}
		entries = append(entries, entry)
	}

	return ModelDiscovery{
		ModelsDir: modelsDir,
		Entries:   entries,
	}
}

// FindInstallScript locates scripts/install.ps1 dynamically using the default environment.
func FindInstallScript() (scriptPath string, repoRoot string, err error) {
	return FindInstallScriptWith(DefaultDiscoveryEnv())
}

// FindInstallScriptWith searches cwd (and up to 2 parent dirs), exeDir (and up to 2
// parent dirs), and $Q4ENGINE_HOME for scripts/install.ps1.
func FindInstallScriptWith(env DiscoveryEnv) (string, string, error) {
	env = env.withDefaults()

	var roots []string
	addRootAndParents := func(start string) {
		cur := strings.TrimSpace(start)
		for i := 0; i < 3 && cur != ""; i++ {
			clean := filepath.Clean(cur)
			seen := false
			for _, r := range roots {
				if strings.EqualFold(r, clean) {
					seen = true
					break
				}
			}
			if !seen {
				roots = append(roots, clean)
			}
			parent := filepath.Dir(clean)
			if parent == clean {
				break
			}
			cur = parent
		}
	}

	addRootAndParents(env.Cwd)
	addRootAndParents(env.ExeDir)
	if env.Q4EngineHome != "" {
		addRootAndParents(env.Q4EngineHome)
	}

	for _, root := range roots {
		candidate := filepath.Join(root, "scripts", "install.ps1")
		if _, ok := isRegularFile(env.Stat, candidate); ok {
			return candidate, root, nil
		}
	}

	return "", "", errors.New("could not find scripts/install.ps1 from current directory, executable path, or Q4ENGINE_HOME; cd into your Q4ENGINE repository root and run \"q4 setup\"")
}

// FindPortableRoot locates an installation root containing models/ or bin/q4engine.exe
// when scripts/install.ps1 is not present (e.g. standalone binary distribution).
func FindPortableRoot() (repoRoot string, binDir string, err error) {
	return FindPortableRootWith(DefaultDiscoveryEnv())
}

// FindPortableRootWith locates a standalone installation root using env.
func FindPortableRootWith(env DiscoveryEnv) (string, string, error) {
	env = env.withDefaults()

	var roots []string
	addCandidate := func(p string) {
		if strings.TrimSpace(p) == "" {
			return
		}
		clean := filepath.Clean(p)
		for _, existing := range roots {
			if strings.EqualFold(existing, clean) {
				return
			}
		}
		roots = append(roots, clean)
	}

	if env.ExeDir != "" {
		addCandidate(filepath.Dir(env.ExeDir))
		addCandidate(env.ExeDir)
	}
	if env.Cwd != "" {
		addCandidate(env.Cwd)
		addCandidate(filepath.Dir(env.Cwd))
	}
	if env.Q4EngineHome != "" {
		addCandidate(env.Q4EngineHome)
	}

	for _, root := range roots {
		hasModels := isDir(env.Stat, filepath.Join(root, "models"))
		_, hasBinEngine := isRegularFile(env.Stat, filepath.Join(root, "bin", "q4engine.exe"))
		_, hasRootEngine := isRegularFile(env.Stat, filepath.Join(root, "q4engine.exe"))
		if hasModels || hasBinEngine || hasRootEngine {
			bin := root
			if isDir(env.Stat, filepath.Join(root, "bin")) || hasBinEngine {
				bin = filepath.Join(root, "bin")
			}
			return root, bin, nil
		}
	}

	return "", "", errors.New("could not locate Q4ENGINE root directory containing scripts/install.ps1, bin/q4engine.exe, or models/")
}

// LaunchConfig describes how q4engine.exe --server should be spawned.
type LaunchConfig struct {
	EnginePath     string
	Profile        string
	ModelPath      string
	Host           string
	Port           int
	MaxGPUTemp     *int
	EnableThinking bool
	Ctx            int
	Threads        int
	ExtraArgs      []string
}

// BuildServerArgs constructs the CLI argument slice for q4engine.exe --server.
func BuildServerArgs(cfg LaunchConfig) []string {
	host := strings.TrimSpace(cfg.Host)
	if host == "" {
		host = "127.0.0.1"
	}

	args := []string{
		"--server",
		"--host", host,
		"--port", strconv.Itoa(cfg.Port),
	}

	if norm := NormalizeProfile(cfg.Profile); norm == ProfileFast2Bit || norm == ProfileQuality3Bit {
		args = append(args, "--profile", norm)
	}
	if mp := strings.TrimSpace(cfg.ModelPath); mp != "" {
		args = append(args, "-m", mp)
	}
	if cfg.MaxGPUTemp != nil {
		args = append(args, "--max-gpu-temp", strconv.Itoa(*cfg.MaxGPUTemp))
	}
	if !cfg.EnableThinking {
		args = append(args, "--no-thinking")
	}
	if cfg.Ctx > 0 {
		args = append(args, "--ctx", strconv.Itoa(cfg.Ctx))
	}
	if cfg.Threads > 0 {
		args = append(args, "--threads", strconv.Itoa(cfg.Threads))
	}
	if len(cfg.ExtraArgs) > 0 {
		args = append(args, cfg.ExtraArgs...)
	}
	return args
}

// BuildBenchArgs constructs CLI arguments for `q4 bench ...`.
// If rawArgs does not already contain --bench, a positional pair like "512,128"
// (or default "512,128") is translated to --bench <pair>.
func BuildBenchArgs(rawArgs []string) []string {
	hasBenchFlag := false
	for _, arg := range rawArgs {
		if arg == "--bench" {
			hasBenchFlag = true
			break
		}
	}
	if hasBenchFlag {
		out := make([]string, len(rawArgs))
		copy(out, rawArgs)
		return out
	}

	benchPair := "512,128"
	rest := rawArgs
	if len(rawArgs) > 0 && !strings.HasPrefix(rawArgs[0], "-") && strings.Contains(rawArgs[0], ",") {
		benchPair = rawArgs[0]
		rest = rawArgs[1:]
	}
	out := make([]string, 0, 2+len(rest))
	out = append(out, "--bench", benchPair)
	out = append(out, rest...)
	return out
}

// BuildServeArgs constructs CLI arguments for `q4 serve ...`, ensuring --server is present.
func BuildServeArgs(rawArgs []string) []string {
	for _, arg := range rawArgs {
		if arg == "--server" {
			out := make([]string, len(rawArgs))
			copy(out, rawArgs)
			return out
		}
	}
	out := make([]string, 0, 1+len(rawArgs))
	out = append(out, "--server")
	out = append(out, rawArgs...)
	return out
}

// FindAvailablePort reserves and immediately frees an ephemeral TCP port on host.
func FindAvailablePort(host string) (int, error) {
	if strings.TrimSpace(host) == "" {
		host = "127.0.0.1"
	}
	ln, err := net.Listen("tcp", net.JoinHostPort(host, "0"))
	if err != nil {
		return 0, fmt.Errorf("allocate ephemeral port on %s: %w", host, err)
	}
	defer ln.Close()
	addr, ok := ln.Addr().(*net.TCPAddr)
	if !ok {
		return 0, errors.New("unexpected listener address type")
	}
	return addr.Port, nil
}

// LogLine captures one stdout or stderr line from the managed child engine.
type LogLine struct {
	Stream string
	Text   string
}

// Manager spawns, monitors, and cleanly terminates a child q4engine.exe --server process.
type Manager struct {
	mu         sync.Mutex
	cmd        *exec.Cmd
	baseURL    string
	port       int
	doneCh     chan struct{}
	exitErr    error
	exited     bool
	logsCh     chan LogLine
	recentLogs []string
	httpClient *http.Client
}

// NewManager creates an idle process Manager.
func NewManager() *Manager {
	return &Manager{
		httpClient: &http.Client{Timeout: 500 * time.Millisecond},
	}
}

// Start spawns q4engine.exe --server in the background and begins pumping logs.
func (m *Manager) Start(cfg LaunchConfig) (baseURL string, actualPort int, err error) {
	m.mu.Lock()
	if m.cmd != nil && !m.exited {
		m.mu.Unlock()
		return "", 0, errors.New("backend process is already running")
	}
	m.mu.Unlock()

	enginePath, err := FindEngineBinary(cfg.EnginePath)
	if err != nil {
		return "", 0, err
	}

	host := strings.TrimSpace(cfg.Host)
	if host == "" {
		host = "127.0.0.1"
	}
	port := cfg.Port
	if port <= 0 {
		port, err = FindAvailablePort(host)
		if err != nil {
			return "", 0, err
		}
	}

	cfg.Host = host
	cfg.Port = port
	args := BuildServerArgs(cfg)

	cmd := exec.Command(enginePath, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{
		CreationFlags: syscall.CREATE_NEW_PROCESS_GROUP,
	}

	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return "", 0, fmt.Errorf("open stdout pipe: %w", err)
	}
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		return "", 0, fmt.Errorf("open stderr pipe: %w", err)
	}

	if err := cmd.Start(); err != nil {
		return "", 0, fmt.Errorf("start %s: %w", enginePath, err)
	}

	doneCh := make(chan struct{})
	logsCh := make(chan LogLine, 128)

	m.mu.Lock()
	m.cmd = cmd
	m.port = port
	m.baseURL = fmt.Sprintf("http://%s", net.JoinHostPort(host, strconv.Itoa(port)))
	m.doneCh = doneCh
	m.exitErr = nil
	m.exited = false
	m.logsCh = logsCh
	m.recentLogs = nil
	baseURL = m.baseURL
	m.mu.Unlock()

	var ioWG sync.WaitGroup
	ioWG.Add(2)
	pump := func(streamName string, r io.ReadCloser) {
		defer ioWG.Done()
		scanner := bufio.NewScanner(r)
		scanner.Buffer(make([]byte, 0, 8*1024), 256*1024)
		for scanner.Scan() {
			line := scanner.Text()
			m.recordLog(streamName, line, logsCh)
		}
	}
	go pump("stdout", stdoutPipe)
	go pump("stderr", stderrPipe)

	go func() {
		ioWG.Wait()
		waitErr := cmd.Wait()
		m.mu.Lock()
		m.exitErr = waitErr
		m.exited = true
		m.mu.Unlock()
		close(doneCh)
		close(logsCh)
	}()

	return baseURL, port, nil
}

func (m *Manager) recordLog(stream, text string, logsCh chan LogLine) {
	m.mu.Lock()
	const maxKeep = 80
	if len(m.recentLogs) >= maxKeep {
		copy(m.recentLogs, m.recentLogs[1:])
		m.recentLogs[maxKeep-1] = text
	} else {
		m.recentLogs = append(m.recentLogs, text)
	}
	m.mu.Unlock()

	select {
	case logsCh <- LogLine{Stream: stream, Text: text}:
	default:
	}
}

// Logs returns the stream of startup/runtime log lines for the active process.
func (m *Manager) Logs() <-chan LogLine {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.logsCh
}

// RecentLogs returns a snapshot of recent stdout/stderr lines.
func (m *Manager) RecentLogs() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]string, len(m.recentLogs))
	copy(out, m.recentLogs)
	return out
}

// BaseURL returns the current server URL if started.
func (m *Manager) BaseURL() string {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.baseURL
}

// WaitReady polls GET /health until HTTP 200 OK, child crash, or ctx cancellation.
func (m *Manager) WaitReady(ctx context.Context) error {
	m.mu.Lock()
	baseURL := m.baseURL
	doneCh := m.doneCh
	m.mu.Unlock()

	if baseURL == "" || doneCh == nil {
		return errors.New("backend process has not been started")
	}

	healthURL := baseURL + "/health"
	ticker := time.NewTicker(200 * time.Millisecond)
	defer ticker.Stop()

	checkOnce := func() bool {
		reqCtx, cancel := context.WithTimeout(ctx, 500*time.Millisecond)
		defer cancel()
		req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, healthURL, nil)
		if err != nil {
			return false
		}
		resp, err := m.httpClient.Do(req)
		if err != nil {
			return false
		}
		_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
		resp.Body.Close()
		return resp.StatusCode == http.StatusOK
	}

	if checkOnce() {
		return nil
	}

	for {
		select {
		case <-ctx.Done():
			_ = m.Stop()
			return ctx.Err()
		case <-doneCh:
			m.mu.Lock()
			exitErr := m.exitErr
			recent := make([]string, len(m.recentLogs))
			copy(recent, m.recentLogs)
			m.mu.Unlock()

			tail := strings.Join(tailLines(recent, 12), "\n")
			if tail != "" {
				return fmt.Errorf("q4engine exited before becoming ready (%v):\n%s", exitErr, tail)
			}
			return fmt.Errorf("q4engine exited before becoming ready (%v)", exitErr)
		case <-ticker.C:
			if checkOnce() {
				return nil
			}
		}
	}
}

func tailLines(lines []string, n int) []string {
	if len(lines) <= n {
		return lines
	}
	return lines[len(lines)-n:]
}

var (
	kernel32DLL                 = syscall.NewLazyDLL("kernel32.dll")
	procGenerateConsoleCtrlEvnt = kernel32DLL.NewProc("GenerateConsoleCtrlEvent")
)

const ctrlBreakEvent = 1

// Stop cleanly terminates the managed child process (if running) so no orphan remains.
func (m *Manager) Stop() error {
	m.mu.Lock()
	cmd := m.cmd
	doneCh := m.doneCh
	exited := m.exited
	m.mu.Unlock()

	if cmd == nil || cmd.Process == nil || exited {
		return nil
	}

	// Ask the child process group to shut down gracefully first (Windows CTRL_BREAK_EVENT).
	_, _, _ = procGenerateConsoleCtrlEvnt.Call(uintptr(ctrlBreakEvent), uintptr(cmd.Process.Pid))

	select {
	case <-doneCh:
		return nil
	case <-time.After(600 * time.Millisecond):
	}

	killErr := cmd.Process.Kill()
	select {
	case <-doneCh:
		return nil
	case <-time.After(3 * time.Second):
		if killErr != nil && !errors.Is(killErr, os.ErrProcessDone) {
			return killErr
		}
		return errors.New("timed out waiting for q4engine process to exit")
	}
}
