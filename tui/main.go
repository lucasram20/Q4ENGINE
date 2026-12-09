package main

import (
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"strconv"
	"strings"
	"syscall"

	tea "github.com/charmbracelet/bubbletea"

	"github.com/lucasram20/Q4ENGINE/tui/internal/backend"
	"github.com/lucasram20/Q4ENGINE/tui/internal/ui"
)

const version = "v1.3.0"

func main() {
	os.Exit(run(os.Args[1:]))
}

func run(args []string) int {
	if len(args) > 0 {
		switch args[0] {
		case "-v", "--version", "version":
			printVersion()
			return 0
		case "-h", "--help", "help":
			printHelp()
			return 0
		case "bench":
			return runBench(args[1:])
		case "serve":
			return runServe(args[1:])
		case "setup":
			return runSetup(args[1:])
		}
	}

	opts, handledExit, code := parseTUIFlags(args)
	if handledExit {
		return code
	}

	procMgr := backend.NewManager()
	defer func() {
		_ = procMgr.Stop()
	}()

	opts.Version = version
	opts.Discovery = backend.DiscoverModels()
	if enginePath, err := backend.FindEngineBinary(opts.EnginePath); err == nil {
		opts.EngineDetected = true
		opts.EngineDetectedPath = enginePath
	}
	opts.ProcCtrl = procMgr

	model := ui.NewModel(opts)
	prog := tea.NewProgram(
		model,
		tea.WithAltScreen(),
		tea.WithMouseCellMotion(),
	)

	if _, err := prog.Run(); err != nil {
		fmt.Fprintf(os.Stderr, "q4 TUI error: %v\n", err)
		return 1
	}
	return 0
}

func printVersion() {
	fmt.Printf("q4 %s (q4engine Charm TUI)\n", version)
}

func printHelp() {
	fmt.Print(`q4 — Charm Bracelet TUI & CLI wrapper for q4engine

Usage:
  q4                                      Launch Profile Picker TUI
  q4 --profile <name> [options]           Auto-start server and open Chat TUI
  q4 -m <model.gguf> [options]            Auto-start custom GGUF and open Chat TUI
  q4 --url <http://127.0.0.1:8080>        Attach Chat TUI to a running local/Colab server
  q4 --url <url> --api-key <key>          Attach to an authenticated server (e.g., Basalt on Colab)
  q4 bench [512,128] [engine flags...]    Run q4engine --bench directly
  q4 serve [--profile ...] [engine flags] Run q4engine --server directly
  q4 setup [--skip-build] [--rebuild]     Configure PATH, Q4ENGINE_HOME, and binaries
  q4 --version | --help                   Print version or help

TUI Launch Options:
  --profile <name>        fast-2bit (2bit, fast) | quality-3bit (3bit, quality)
  -m, --model <path>      Path to a custom qwen4exp GGUF file
  --url <base-url>        Attach to an already-running q4engine or Basalt server
  --api-key <token>       Bearer API key for remote servers (or set Q4_API_KEY env var)
  --engine <path>         Explicit path to q4engine.exe
  --host <ip>             Bind host for spawned server (default: 127.0.0.1)
  --port <int>            Bind port for spawned server (default: auto ephemeral)
  --max-gpu-temp <C>      NVML GPU pacing limit in C (default: 78, 0 = off)
  --ctx <int>             Override context length
  --threads <int>         Override CPU thread pool size
  --no-thinking           Disable <think> reasoning mode by default
  -v, --version           Print version and exit
  -h, --help              Show this help message and exit

Chat Keybindings & Slash Commands:
  Enter                   Send prompt
  Alt+Enter / Ctrl+J      Insert newline
  Esc                     Cancel active generation stream
  Ctrl+T                  Expand / collapse <think> reasoning blocks
  Ctrl+P                  Switch profile (stops managed child server)
  Ctrl+L                  Clear conversation
  Ctrl+C                  Quit cleanly
  /clear /profile /think /stats /help /quit
`)
}

func parseTUIFlags(args []string) (opts ui.Options, exit bool, code int) {
	opts = ui.Options{
		StartMode:      ui.StartLauncher,
		Host:           "127.0.0.1",
		MaxGPUTemp:     78,
		EnableThinking: true,
		APIKey:         strings.TrimSpace(os.Getenv("Q4_API_KEY")),
	}

	var hasProfile, hasModel, hasURL bool

	for i := 0; i < len(args); i++ {
		arg := args[i]
		needVal := func() (string, bool) {
			if i+1 >= len(args) {
				fmt.Fprintf(os.Stderr, "error: missing value after %s\n", arg)
				return "", false
			}
			i++
			return args[i], true
		}

		switch arg {
		case "-h", "--help":
			printHelp()
			return opts, true, 0
		case "-v", "--version":
			printVersion()
			return opts, true, 0
		case "--profile":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			norm := backend.NormalizeProfile(v)
			if norm == "" || norm == backend.ProfileCustom {
				fmt.Fprintf(os.Stderr, "error: invalid --profile %q (expected fast-2bit|2bit|fast or quality-3bit|3bit|quality)\n", v)
				return opts, true, 2
			}
			opts.Profile = norm
			hasProfile = true
		case "-m", "--model":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			opts.ModelPath = v
			hasModel = true
		case "--url":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			v = strings.TrimSpace(v)
			if v == "" {
				fmt.Fprintln(os.Stderr, "error: --url must not be empty")
				return opts, true, 2
			}
			if !strings.HasPrefix(v, "http://") && !strings.HasPrefix(v, "https://") {
				v = "http://" + v
			}
			opts.AttachURL = v
			hasURL = true
		case "--api-key":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			opts.APIKey = strings.TrimSpace(v)
		case "--engine":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			opts.EnginePath = v
		case "--host":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			opts.Host = v
		case "--port":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			p, err := strconv.Atoi(v)
			if err != nil || p < 0 || p > 65535 {
				fmt.Fprintf(os.Stderr, "error: invalid --port %q\n", v)
				return opts, true, 2
			}
			opts.Port = p
		case "--max-gpu-temp":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			t, err := strconv.Atoi(v)
			if err != nil || t < 0 {
				fmt.Fprintf(os.Stderr, "error: invalid --max-gpu-temp %q\n", v)
				return opts, true, 2
			}
			opts.MaxGPUTemp = t
		case "--ctx":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			c, err := strconv.Atoi(v)
			if err != nil || c <= 0 {
				fmt.Fprintf(os.Stderr, "error: invalid --ctx %q\n", v)
				return opts, true, 2
			}
			opts.Ctx = c
		case "--threads":
			v, ok := needVal()
			if !ok {
				return opts, true, 2
			}
			th, err := strconv.Atoi(v)
			if err != nil || th <= 0 {
				fmt.Fprintf(os.Stderr, "error: invalid --threads %q\n", v)
				return opts, true, 2
			}
			opts.Threads = th
		case "--no-thinking":
			opts.EnableThinking = false
		default:
			fmt.Fprintf(os.Stderr, "error: unknown flag %q (run q4 --help)\n", arg)
			return opts, true, 2
		}
	}

	if hasURL && (hasProfile || hasModel) {
		fmt.Fprintln(os.Stderr, "error: --url cannot be combined with --profile or --model")
		return opts, true, 2
	}

	switch {
	case hasURL:
		opts.StartMode = ui.StartAttachURL
	case hasProfile || hasModel:
		opts.StartMode = ui.StartProfile
	default:
		opts.StartMode = ui.StartLauncher
	}
	return opts, false, 0
}

func extractEngineFlag(args []string) (enginePath string, rest []string, ok bool) {
	rest = make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		if args[i] == "--engine" {
			if i+1 >= len(args) {
				fmt.Fprintln(os.Stderr, "error: missing path after --engine")
				return "", nil, false
			}
			enginePath = args[i+1]
			i++
			continue
		}
		rest = append(rest, args[i])
	}
	return enginePath, rest, true
}

func runBench(args []string) int {
	if len(args) == 1 && (args[0] == "-h" || args[0] == "--help") {
		fmt.Println("Usage: q4 bench [prompt,gen] [--profile fast-2bit|quality-3bit] [--engine <path>] [q4engine flags...]")
		fmt.Println("Example: q4 bench 512,128 --profile fast-2bit")
		return 0
	}
	explicitEngine, rest, ok := extractEngineFlag(args)
	if !ok {
		return 2
	}
	engineArgs := backend.BuildBenchArgs(rest)
	return runPassthrough(explicitEngine, engineArgs)
}

func runServe(args []string) int {
	if len(args) == 1 && (args[0] == "-h" || args[0] == "--help") {
		fmt.Println("Usage: q4 serve [--profile fast-2bit|quality-3bit] [--port 8080] [--engine <path>] [q4engine flags...]")
		return 0
	}
	explicitEngine, rest, ok := extractEngineFlag(args)
	if !ok {
		return 2
	}
	engineArgs := backend.BuildServeArgs(rest)
	return runPassthrough(explicitEngine, engineArgs)
}

func runPassthrough(explicitEngine string, engineArgs []string) int {
	enginePath, err := backend.FindEngineBinary(explicitEngine)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return 1
	}

	cmd := exec.Command(enginePath, engineArgs...)
	cmd.Stdin = os.Stdin
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	sigCh := make(chan os.Signal, 2)
	signal.Notify(sigCh, os.Interrupt, syscall.SIGTERM)
	defer signal.Stop(sigCh)

	if err := cmd.Start(); err != nil {
		fmt.Fprintf(os.Stderr, "error starting %s: %v\n", enginePath, err)
		return 1
	}

	waitCh := make(chan error, 1)
	go func() {
		waitCh <- cmd.Wait()
	}()

	select {
	case err := <-waitCh:
		return exitCodeFromErr(err)
	case <-sigCh:
		err := <-waitCh
		return exitCodeFromErr(err)
	}
}

func runSetup(args []string) int {
	var psFlags []string
	noPath := false
	for i := 0; i < len(args); i++ {
		arg := args[i]
		switch strings.ToLower(arg) {
		case "-h", "--help":
			fmt.Println("Usage: q4 setup [--skip-build] [--rebuild] [--no-path] [--cuda-arch <86>]")
			fmt.Println("Dynamically locates scripts/install.ps1 to install q4.exe + q4engine.exe into bin/ and set Q4ENGINE_HOME + User PATH.")
			return 0
		case "--skip-build", "-skipbuild":
			psFlags = append(psFlags, "-SkipBuild")
		case "--rebuild", "-rebuild":
			psFlags = append(psFlags, "-Rebuild")
		case "--no-path", "-nopath":
			psFlags = append(psFlags, "-NoPath")
			noPath = true
		case "--cuda-arch", "-cudaarch":
			if i+1 >= len(args) {
				fmt.Fprintln(os.Stderr, "error: missing value after --cuda-arch")
				return 2
			}
			i++
			psFlags = append(psFlags, "-CudaArch", args[i])
		default:
			fmt.Fprintf(os.Stderr, "error: unknown setup flag %q (run q4 setup --help)\n", arg)
			return 2
		}
	}

	psExe, err := exec.LookPath("powershell")
	if err != nil {
		psExe, err = exec.LookPath("pwsh")
		if err != nil {
			fmt.Fprintln(os.Stderr, "error: PowerShell (powershell.exe or pwsh) not found on PATH")
			return 1
		}
	}

	if scriptPath, repoRoot, err := backend.FindInstallScript(); err == nil {
		psArgs := append([]string{
			"-NoProfile",
			"-ExecutionPolicy", "Bypass",
			"-File", scriptPath,
		}, psFlags...)

		fmt.Printf("Running setup from %s...\n", repoRoot)
		cmd := exec.Command(psExe, psArgs...)
		cmd.Stdin = os.Stdin
		cmd.Stdout = os.Stdout
		cmd.Stderr = os.Stderr
		if err := cmd.Run(); err != nil {
			return exitCodeFromErr(err)
		}
		return 0
	}

	// Fallback for standalone binary bundles without scripts/install.ps1: sync Q4ENGINE_HOME + User PATH.
	rootDir, binDir, err := backend.FindPortableRoot()
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		return 1
	}

	psSync := `[Environment]::SetEnvironmentVariable('Q4ENGINE_HOME', $env:Q4_SETUP_ROOT, 'User')`
	if !noPath {
		psSync += `; $cur = [Environment]::GetEnvironmentVariable('Path', 'User'); ` +
			`$parts = @(); if ($cur) { $parts = $cur -split ';' | Where-Object { $_ -and ($_.Trim().TrimEnd('\') -ine $env:Q4_SETUP_BIN.Trim().TrimEnd('\')) } }; ` +
			`$parts += $env:Q4_SETUP_BIN; [Environment]::SetEnvironmentVariable('Path', ($parts -join ';'), 'User')`
	}

	cmd := exec.Command(psExe, "-NoProfile", "-Command", psSync)
	cmd.Env = append(os.Environ(), "Q4_SETUP_ROOT="+rootDir, "Q4_SETUP_BIN="+binDir)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	if err := cmd.Run(); err != nil {
		return exitCodeFromErr(err)
	}
	fmt.Printf("Configured Q4ENGINE_HOME=%s\n", rootDir)
	if !noPath {
		fmt.Printf("Ensured %s is in User PATH (open a new terminal to refresh).\n", binDir)
	}
	return 0
}

func exitCodeFromErr(err error) int {
	if err == nil {
		return 0
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) {
		return exitErr.ExitCode()
	}
	fmt.Fprintf(os.Stderr, "error: %v\n", err)
	return 1
}
