#pragma once

#include "core/status.h"
#include "memory/expert_cache.h"

#include <cstdint>
#include <string>

namespace q4 {

enum class RunMode {
    Help,
    OneShot,
    Interactive,
    Bench,
    Server
};

struct CliOptions {
    RunMode mode = RunMode::Help;

    std::string profile;
    std::string model_path = "models\\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf";
    int ctx = 16384;
    size_t ram_budget_mb = 0;
    size_t vram_reserve_mb = 256;
    int threads = 8;

    ExpertIoMode expert_io = ExpertIoMode::Mmap;
    bool force_lm_head_cpu = false;
    bool cpu_vnni = false;

    bool enable_mtp = true;
    int draft_k = 2;
    int max_gpu_temp_c = 78;

    float temp = 0.6f;
    bool temp_explicit = false;
    int top_k = 20;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float presence_penalty = 0.0f;
    uint64_t seed = 42;
    int max_tokens = 1024;
    bool enable_thinking = true;

    std::string prompt;
    int bench_prompt_len = 512;
    int bench_gen_len = 128;

    std::string host = "127.0.0.1";
    uint16_t port = 8080;
};

/// Resolves a relative model path against CWD, %Q4ENGINE_HOME%, and executable-relative roots.
std::wstring resolve_model_path(const std::wstring& requested_path);

/// Purely testable overload resolving relative paths against injected env_home and exe_dir roots.
std::wstring resolve_model_path_with_roots(const std::wstring& requested_path,
                                           const std::wstring& env_home,
                                           const std::wstring& exe_dir);

/// Derives the displayed/served model ID from the loaded GGUF filename stem (e.g.
/// "Qwen4-35B-A3B-Uncensored-AD-IQ2_XS"), falling back to GGUF general.name.
std::string derive_model_id(const std::wstring& model_path,
                            const std::string& gguf_general_name = {});

/// Prints command-line usage and options to stdout.
void print_cli_usage(const char* argv0);

/// Parses command-line flags into CliOptions; returns error status on invalid input.
Status parse_cli_args(int argc, char** argv, CliOptions& out);

/// Executes the selected RunMode (Help, OneShot, Interactive, Bench, Server).
int run_cli(const CliOptions& opts);

} // namespace q4
