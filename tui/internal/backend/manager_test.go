package backend

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
)

func touchFile(t *testing.T, path string, size int) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	data := make([]byte, size)
	if err := os.WriteFile(path, data, 0o644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func TestFindEngineBinaryPriorityOrder(t *testing.T) {
	tmp := t.TempDir()
	explicitExe := filepath.Join(tmp, "custom", "q4engine.exe")
	besideExe := filepath.Join(tmp, "bin-exe", "q4engine.exe")
	pathExe := filepath.Join(tmp, "path-dir", "q4engine.exe")
	homeBinExe := filepath.Join(tmp, "home", "bin", "q4engine.exe")
	homeRelExe := filepath.Join(tmp, "home", "build", "Release", "q4engine.exe")
	cwdRelExe := filepath.Join(tmp, "cwd", "build", "Release", "q4engine.exe")

	for _, p := range []string{explicitExe, besideExe, pathExe, homeBinExe, homeRelExe, cwdRelExe} {
		touchFile(t, p, 4)
	}

	env := DiscoveryEnv{
		Q4EngineHome: filepath.Join(tmp, "home"),
		ExeDir:       filepath.Join(tmp, "bin-exe"),
		Cwd:          filepath.Join(tmp, "cwd"),
		LookPath: func(file string) (string, error) {
			if file == "q4engine" {
				return pathExe, nil
			}
			return "", errors.New("not found")
		},
		Stat: os.Stat,
	}

	// 1. Explicit --engine wins over everything.
	got, err := FindEngineBinaryWith(explicitExe, env)
	if err != nil || got != filepath.Clean(explicitExe) {
		t.Fatalf("step 1 explicit failed: got=%q err=%v", got, err)
	}
	if _, err := FindEngineBinaryWith(filepath.Join(tmp, "missing.exe"), env); err == nil {
		t.Fatal("expected error for missing explicit --engine path")
	}

	// 2. Beside q4.exe wins next.
	got, err = FindEngineBinaryWith("", env)
	if err != nil || got != filepath.Clean(besideExe) {
		t.Fatalf("step 2 beside exe failed: got=%q err=%v", got, err)
	}

	// 3. LookPath("q4engine") wins when not beside q4.exe.
	_ = os.Remove(besideExe)
	got, err = FindEngineBinaryWith("", env)
	if err != nil || got != filepath.Clean(pathExe) {
		t.Fatalf("step 3 LookPath failed: got=%q err=%v", got, err)
	}

	// 4. $Q4ENGINE_HOME/bin/q4engine.exe wins when LookPath misses.
	env.LookPath = func(string) (string, error) { return "", errors.New("not on path") }
	got, err = FindEngineBinaryWith("", env)
	if err != nil || got != filepath.Clean(homeBinExe) {
		t.Fatalf("step 4 Q4ENGINE_HOME/bin failed: got=%q err=%v", got, err)
	}

	// 5. $Q4ENGINE_HOME/build/Release/q4engine.exe wins next.
	_ = os.Remove(homeBinExe)
	got, err = FindEngineBinaryWith("", env)
	if err != nil || got != filepath.Clean(homeRelExe) {
		t.Fatalf("step 5 Q4ENGINE_HOME/build/Release failed: got=%q err=%v", got, err)
	}

	// 6. ./build/Release/q4engine.exe wins last.
	_ = os.Remove(homeRelExe)
	got, err = FindEngineBinaryWith("", env)
	if err != nil || got != filepath.Clean(cwdRelExe) {
		t.Fatalf("step 6 cwd build/Release failed: got=%q err=%v", got, err)
	}

	// 7. Error when none found.
	_ = os.Remove(cwdRelExe)
	if _, err := FindEngineBinaryWith("", env); err == nil {
		t.Fatal("expected error when no q4engine binary exists")
	}
}

func TestDiscoverModels(t *testing.T) {
	tmp := t.TempDir()
	homeDir := filepath.Join(tmp, "home")
	iq2 := filepath.Join(homeDir, "models", Fast2BitFilename)
	touchFile(t, iq2, 128)

	disc := DiscoverModelsWith(DiscoveryEnv{
		Q4EngineHome: homeDir,
		ExeDir:       filepath.Join(tmp, "other", "bin"),
		Cwd:          filepath.Join(tmp, "work"),
		Stat:         os.Stat,
	})

	if disc.ModelsDir != filepath.Join(homeDir, "models") {
		t.Fatalf("unexpected ModelsDir: %q", disc.ModelsDir)
	}
	e2, ok := disc.EntryFor(ProfileFast2Bit)
	if !ok || !e2.Installed || e2.Path != iq2 || e2.SizeBytes != 128 {
		t.Fatalf("expected fast-2bit installed with size 128, got %#v (ok=%v)", e2, ok)
	}
	e3, ok := disc.EntryFor(ProfileQuality3Bit)
	if !ok || e3.Installed {
		t.Fatalf("expected quality-3bit not installed, got %#v (ok=%v)", e3, ok)
	}

	// Verify fallback to <exe_dir>/../models when Q4ENGINE_HOME is unset.
	exeDir := filepath.Join(tmp, "portable", "bin")
	iq3 := filepath.Join(tmp, "portable", "models", Quality3BitFilename)
	touchFile(t, iq3, 256)

	discExe := DiscoverModelsWith(DiscoveryEnv{
		ExeDir: exeDir,
		Cwd:    filepath.Join(tmp, "empty-cwd"),
		Stat:   os.Stat,
	})
	e3Exe, ok := discExe.EntryFor(ProfileQuality3Bit)
	if !ok || !e3Exe.Installed || e3Exe.Path != iq3 {
		t.Fatalf("expected exe/../models discovery for quality-3bit, got %#v", e3Exe)
	}
	if !discExe.AnyInstalled() {
		t.Fatal("expected AnyInstalled() == true")
	}
}

func TestFindInstallScript(t *testing.T) {
	tmp := t.TempDir()
	repo := filepath.Join(tmp, "repo")
	script := filepath.Join(repo, "scripts", "install.ps1")
	touchFile(t, script, 16)

	// From repo/tui subdirectory
	gotScript, gotRoot, err := FindInstallScriptWith(DiscoveryEnv{
		Cwd:  filepath.Join(repo, "tui"),
		Stat: os.Stat,
	})
	if err != nil {
		t.Fatalf("FindInstallScriptWith failed: %v", err)
	}
	if gotScript != script || gotRoot != repo {
		t.Fatalf("mismatch: script=%q root=%q", gotScript, gotRoot)
	}

	// From Q4ENGINE_HOME
	gotScript, gotRoot, err = FindInstallScriptWith(DiscoveryEnv{
		Cwd:          filepath.Join(tmp, "unrelated"),
		Q4EngineHome: repo,
		Stat:         os.Stat,
	})
	if err != nil || gotScript != script || gotRoot != repo {
		t.Fatalf("Q4ENGINE_HOME fallback failed: script=%q root=%q err=%v", gotScript, gotRoot, err)
	}
}

func TestBuildArgsAndNormalizeProfile(t *testing.T) {
	if got := NormalizeProfile("2bit"); got != ProfileFast2Bit {
		t.Fatalf("2bit alias -> %q", got)
	}
	if got := NormalizeProfile("fast"); got != ProfileFast2Bit {
		t.Fatalf("fast alias -> %q", got)
	}
	if got := NormalizeProfile("3bit"); got != ProfileQuality3Bit {
		t.Fatalf("3bit alias -> %q", got)
	}
	if got := NormalizeProfile("quality"); got != ProfileQuality3Bit {
		t.Fatalf("quality alias -> %q", got)
	}
	if got := NormalizeProfile("bogus"); got != "" {
		t.Fatalf("bogus alias -> %q", got)
	}

	tempZero := 0
	argsFast := BuildServerArgs(LaunchConfig{
		Profile:        "2bit",
		Port:           19090,
		MaxGPUTemp:     &tempZero,
		EnableThinking: false,
	})
	wantFast := []string{
		"--server", "--host", "127.0.0.1", "--port", "19090",
		"--profile", "fast-2bit", "--max-gpu-temp", "0", "--no-thinking",
	}
	if !reflect.DeepEqual(argsFast, wantFast) {
		t.Fatalf("fast-2bit args mismatch:\n got: %v\nwant: %v", argsFast, wantFast)
	}

	temp78 := 78
	argsQual := BuildServerArgs(LaunchConfig{
		Profile:        "quality-3bit",
		ModelPath:      filepath.Join("models", Quality3BitFilename),
		Port:           8080,
		MaxGPUTemp:     &temp78,
		EnableThinking: true,
		Ctx:            16384,
		Threads:        6,
	})
	wantQual := []string{
		"--server", "--host", "127.0.0.1", "--port", "8080",
		"--profile", "quality-3bit",
		"-m", filepath.Join("models", Quality3BitFilename),
		"--max-gpu-temp", "78",
		"--ctx", "16384",
		"--threads", "6",
	}
	if !reflect.DeepEqual(argsQual, wantQual) {
		t.Fatalf("quality-3bit args mismatch:\n got: %v\nwant: %v", argsQual, wantQual)
	}

	if got := BuildBenchArgs([]string{"--profile", "fast-2bit"}); !reflect.DeepEqual(got, []string{"--bench", "512,128", "--profile", "fast-2bit"}) {
		t.Fatalf("BuildBenchArgs default pair mismatch: %v", got)
	}
	if got := BuildBenchArgs([]string{"1024,256", "--profile", "quality-3bit"}); !reflect.DeepEqual(got, []string{"--bench", "1024,256", "--profile", "quality-3bit"}) {
		t.Fatalf("BuildBenchArgs positional pair mismatch: %v", got)
	}
	if got := BuildServeArgs([]string{"--profile", "fast-2bit", "--port", "8080"}); !reflect.DeepEqual(got, []string{"--server", "--profile", "fast-2bit", "--port", "8080"}) {
		t.Fatalf("BuildServeArgs mismatch: %v", got)
	}

	port, err := FindAvailablePort("127.0.0.1")
	if err != nil || port <= 0 {
		t.Fatalf("FindAvailablePort failed: port=%d err=%v", port, err)
	}
	if strings.Contains(strings.Join(argsFast, " "), "Users") {
		t.Fatal("unexpected personal path in generated args")
	}
}

func TestFindPortableRoot(t *testing.T) {
	tmp := t.TempDir()
	root := filepath.Join(tmp, "bundle")
	touchFile(t, filepath.Join(root, "bin", "q4engine.exe"), 8)
	touchFile(t, filepath.Join(root, "bin", "q4.exe"), 8)

	gotRoot, gotBin, err := FindPortableRootWith(DiscoveryEnv{
		ExeDir: filepath.Join(root, "bin"),
		Cwd:    filepath.Join(tmp, "elsewhere"),
		Stat:   os.Stat,
	})
	if err != nil {
		t.Fatalf("FindPortableRootWith failed: %v", err)
	}
	if gotRoot != root || gotBin != filepath.Join(root, "bin") {
		t.Fatalf("unexpected portable root=%q bin=%q", gotRoot, gotBin)
	}
}

func TestManagerStartWaitReadyStop(t *testing.T) {
	tmp := t.TempDir()
	srcPath := filepath.Join(tmp, "fake_engine.go")
	exePath := filepath.Join(tmp, "fake_q4engine.exe")

	src := `package main

import (
	"fmt"
	"net/http"
	"os"
)

func main() {
	if os.Getenv("FAKE_FAIL") == "1" {
		fmt.Fprintln(os.Stderr, "simulated gguf load failure")
		os.Exit(2)
	}
	port := "0"
	for i := 0; i < len(os.Args)-1; i++ {
		if os.Args[i] == "--port" {
			port = os.Args[i+1]
		}
	}
	fmt.Println("booting fake engine on port", port)
	http.HandleFunc("/health", func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte("{\"status\":\"ok\"}"))
	})
	_ = http.ListenAndServe("127.0.0.1:"+port, nil)
}
`
	if err := os.WriteFile(srcPath, []byte(src), 0o644); err != nil {
		t.Fatalf("write fake engine: %v", err)
	}
	buildCmd := exec.Command("go", "build", "-o", exePath, srcPath)
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("build fake engine: %v\n%s", err, string(out))
	}

	// 1. Happy path: Start -> Logs -> WaitReady -> Stop.
	mgr := NewManager()
	baseURL, port, err := mgr.Start(LaunchConfig{
		EnginePath:     exePath,
		Profile:        ProfileFast2Bit,
		EnableThinking: true,
	})
	if err != nil {
		t.Fatalf("Manager.Start failed: %v", err)
	}
	if port <= 0 || !strings.HasPrefix(baseURL, "http://127.0.0.1:") {
		t.Fatalf("unexpected baseURL=%q port=%d", baseURL, port)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := mgr.WaitReady(ctx); err != nil {
		t.Fatalf("WaitReady failed: %v", err)
	}
	logs := strings.Join(mgr.RecentLogs(), "\n")
	if !strings.Contains(logs, "booting fake engine") {
		t.Fatalf("expected startup log line, got: %q", logs)
	}
	if err := mgr.Stop(); err != nil {
		t.Fatalf("Manager.Stop failed: %v", err)
	}
	// Stop must be idempotent.
	if err := mgr.Stop(); err != nil {
		t.Fatalf("second Manager.Stop failed: %v", err)
	}

	// 2. Crash before /health reports stderr diagnostics cleanly.
	t.Setenv("FAKE_FAIL", "1")
	failMgr := NewManager()
	if _, _, err := failMgr.Start(LaunchConfig{
		EnginePath:     exePath,
		Profile:        ProfileFast2Bit,
		EnableThinking: true,
	}); err != nil {
		t.Fatalf("failMgr.Start failed: %v", err)
	}
	err = failMgr.WaitReady(ctx)
	if err == nil || !strings.Contains(err.Error(), "simulated gguf load failure") {
		t.Fatalf("expected stderr crash diagnostic, got %v", err)
	}
	_ = failMgr.Stop()
}
