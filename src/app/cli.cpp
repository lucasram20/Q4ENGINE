#include "app/cli.h"
#include "app/http_server.h"
#include "core/profiler.h"
#include "core/thermal.h"
#include "model/mtp_drafter.h"
#include "model/qwen4_graph.h"
#include "model/sampler.h"

#include <cuda_runtime.h>
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

namespace q4 {
namespace {

std::atomic<bool> g_stop_requested{false};
std::mutex g_stop_mu;
std::condition_variable g_stop_cv;

BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
    if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT || ctrl_type == CTRL_CLOSE_EVENT) {
        g_stop_requested.store(true, std::memory_order_release);
        g_stop_cv.notify_all();
        return TRUE;
    }
    return FALSE;
}

std::wstring narrow_to_wide(const std::string& s) {
    if (s.empty()) {
        return {};
    }
    int n = ::MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS,
                                  s.data(), static_cast<int>(s.size()), nullptr, 0);
    UINT cp = CP_UTF8;
    DWORD flags = MB_ERR_INVALID_CHARS;
    if (n <= 0) {
        cp = CP_ACP;
        flags = 0;
        n = ::MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), nullptr, 0);
    }
    if (n <= 0) {
        return std::wstring(s.begin(), s.end());
    }
    std::wstring out(static_cast<size_t>(n), L'\0');
    ::MultiByteToWideChar(cp, flags, s.data(), static_cast<int>(s.size()), out.data(), n);
    return out;
}

std::string wide_to_narrow(const std::wstring& w) {
    if (w.empty()) {
        return {};
    }
    const int n = ::WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                                        nullptr, 0, nullptr, nullptr);
    if (n <= 0) {
        std::string fallback;
        fallback.reserve(w.size());
        for (wchar_t ch : w) {
            fallback.push_back(static_cast<char>(ch & 0xFF));
        }
        return fallback;
    }
    std::string out(static_cast<size_t>(n), '\0');
    ::WideCharToMultiByte(CP_UTF8, 0, w.data(), static_cast<int>(w.size()),
                          out.data(), n, nullptr, nullptr);
    return out;
}

bool regular_file_exists_w(const std::wstring& path) {
    if (path.empty()) {
        return false;
    }
    const DWORD attrs = ::GetFileAttributesW(path.c_str());
    return (attrs != INVALID_FILE_ATTRIBUTES) && ((attrs & FILE_ATTRIBUTE_DIRECTORY) == 0);
}

std::wstring strip_trailing_seps(std::wstring dir) {
    while (dir.size() > 1 && (dir.back() == L'\\' || dir.back() == L'/')) {
        if (dir.size() == 3 && dir[1] == L':') {
            break;
        }
        dir.pop_back();
    }
    return dir;
}

std::wstring get_env_var_w(const wchar_t* name) {
    const DWORD len = ::GetEnvironmentVariableW(name, nullptr, 0);
    if (len == 0) {
        return {};
    }
    std::wstring val(len, L'\0');
    const DWORD written = ::GetEnvironmentVariableW(name, val.data(), len);
    if (written == 0 || written >= len) {
        return {};
    }
    val.resize(written);
    return val;
}

std::wstring get_executable_dir_w() {
    std::wstring buf(MAX_PATH, L'\0');
    while (true) {
        const DWORD n = ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
        if (n == 0) {
            return {};
        }
        if (n < buf.size() - 1) {
            buf.resize(n);
            break;
        }
        if (buf.size() >= 32768) {
            return {};
        }
        buf.resize(buf.size() * 2);
    }
    return std::filesystem::path(buf).parent_path().wstring();
}

bool parse_int_strict(const char* s, int& out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char* end_p = nullptr;
    errno = 0;
    const long long val = std::strtoll(s, &end_p, 10);
    if (errno != 0 || end_p == s || *end_p != '\0') {
        return false;
    }
    if (val < static_cast<long long>(std::numeric_limits<int>::min()) ||
        val > static_cast<long long>(std::numeric_limits<int>::max())) {
        return false;
    }
    out = static_cast<int>(val);
    return true;
}

bool parse_u64_strict(const char* s, uint64_t& out) {
    if (s == nullptr || *s == '\0' || s[0] == '-') {
        return false;
    }
    char* end_p = nullptr;
    errno = 0;
    const unsigned long long val = std::strtoull(s, &end_p, 10);
    if (errno != 0 || end_p == s || *end_p != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

bool parse_float_strict(const char* s, float& out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char* end_p = nullptr;
    errno = 0;
    const float val = std::strtof(s, &end_p);
    if (errno != 0 || end_p == s || *end_p != '\0' || !std::isfinite(val)) {
        return false;
    }
    out = val;
    return true;
}

bool parse_bench_pair(const char* s, int& prompt_len, int& gen_len) {
    if (s == nullptr) {
        return false;
    }
    const char* comma = std::strchr(s, ',');
    if (comma == nullptr || comma == s || comma[1] == '\0') {
        return false;
    }
    const std::string p_str(s, static_cast<size_t>(comma - s));
    const std::string g_str(comma + 1);
    return parse_int_strict(p_str.c_str(), prompt_len) &&
           parse_int_strict(g_str.c_str(), gen_len) &&
           prompt_len > 0 && gen_len > 0;
}

struct ProcessMemStats {
    double cur_ws_mib = 0.0;
    double peak_ws_mib = 0.0;
    double private_mib = 0.0;
};

ProcessMemStats query_process_memory() {
    ProcessMemStats res;
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    pmc.cb = sizeof(pmc);
    if (::GetProcessMemoryInfo(::GetCurrentProcess(),
                               reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&pmc),
                               sizeof(pmc)) != FALSE) {
        constexpr double kMiB = 1024.0 * 1024.0;
        res.cur_ws_mib = static_cast<double>(pmc.WorkingSetSize) / kMiB;
        res.peak_ws_mib = static_cast<double>(pmc.PeakWorkingSetSize) / kMiB;
        res.private_mib = static_cast<double>(pmc.PrivateUsage) / kMiB;
    }
    return res;
}

void sample_vram_usage(size_t& total_bytes, size_t& min_free_bytes) {
    size_t free_now = 0;
    size_t total_now = 0;
    if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess) {
        total_bytes = total_now;
        if (min_free_bytes == 0 || free_now < min_free_bytes) {
            min_free_bytes = free_now;
        }
    }
}

bool resolve_profile_name(const std::string& name, std::string& canonical_out) {
    if (name == "fast-2bit" || name == "2bit" || name == "fast") {
        canonical_out = "fast-2bit";
        return true;
    }
    if (name == "quality-3bit" || name == "3bit" || name == "quality") {
        canonical_out = "quality-3bit";
        return true;
    }
    return false;
}

void print_runtime_memory_telemetry(const MtpDrafter& drafter,
                                    const ThermalGuard& thermal,
                                    size_t total_vram,
                                    size_t min_free_vram) {
    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;

    size_t cur_free = 0;
    size_t cur_total = 0;
    if (cudaMemGetInfo(&cur_free, &cur_total) == cudaSuccess) {
        if (total_vram == 0) {
            total_vram = cur_total;
        }
        if (min_free_vram == 0 || cur_free < min_free_vram) {
            min_free_vram = cur_free;
        }
    }
    const size_t peak_used = (total_vram >= min_free_vram) ? (total_vram - min_free_vram) : 0;
    const ProcessMemStats pmem = query_process_memory();

    std::printf("=== Memory & Speculation Telemetry ===\n");
    std::printf("Peak VRAM:   %.2f MiB (%.3f GiB) / %.2f MiB total (min free %.2f MiB)\n",
                static_cast<double>(peak_used) / kMiB,
                static_cast<double>(peak_used) / kGiB,
                static_cast<double>(total_vram) / kMiB,
                static_cast<double>(min_free_vram) / kMiB);
    std::printf("Peak RAM WS: %.2f MiB (%.3f GiB), current WS: %.2f MiB, private: %.2f MiB\n",
                pmem.peak_ws_mib,
                pmem.peak_ws_mib / 1024.0,
                pmem.cur_ws_mib,
                pmem.private_mib);
    if (drafter.is_ready()) {
        const auto& ms = drafter.stats();
        const double avg_step =
            ms.verify_steps > 0
                ? (static_cast<double>(ms.accepted_tokens + ms.verify_steps) /
                   static_cast<double>(ms.verify_steps))
                : 0.0;
        std::printf("MTP blk.40:  steps=%llu, drafts=%llu, accepted=%llu, acceptance=%.1f%%, avg_tok/step=%.2f\n",
                    static_cast<unsigned long long>(ms.verify_steps),
                    static_cast<unsigned long long>(ms.draft_tokens),
                    static_cast<unsigned long long>(ms.accepted_tokens),
                    ms.acceptance_rate() * 100.0,
                    avg_step);
    } else {
        std::printf("MTP blk.40:  disabled/inactive\n");
    }

    const ThermalTelemetry& tt = thermal.telemetry();
    if (tt.available) {
        std::printf("GPU Temp: start=%d°C, peak=%d°C, end=%d°C (power=%.1fW, pauses=%llu, cool=%.1fms)\n",
                    tt.start_temp_c,
                    tt.peak_temp_c,
                    tt.last_temp_c,
                    static_cast<double>(tt.last_power_mw) / 1000.0,
                    static_cast<unsigned long long>(tt.pace_events),
                    tt.total_cool_ms);
    } else {
        std::printf("GPU Temp: unavailable (NVML not loaded)\n");
    }
}

struct LiveServerTelemetry {
    std::mutex thermal_mu;
    std::atomic<double> last_prefill_tok_s{0.0};
    std::atomic<double> last_decode_tok_s{0.0};
    std::atomic<uint64_t> mtp_draft_tokens{0};
    std::atomic<uint64_t> mtp_accepted_tokens{0};
};

void thermal_sample_safe(ThermalGuard* thermal, LiveServerTelemetry* live) {
    if (thermal == nullptr) {
        return;
    }
    if (live != nullptr) {
        std::lock_guard<std::mutex> lock(live->thermal_mu);
        thermal->sample();
    } else {
        thermal->sample();
    }
}

void thermal_pace_safe(ThermalGuard* thermal, LiveServerTelemetry* live) {
    if (thermal == nullptr) {
        return;
    }
    if (live != nullptr) {
        std::lock_guard<std::mutex> lock(live->thermal_mu);
        thermal->pace_if_hot();
    } else {
        thermal->pace_if_hot();
    }
}

Status generate_chat_turn(Qwen4Model& model,
                          MtpDrafter& drafter,
                          ThermalGuard* thermal,
                          const std::vector<ChatMessage>& messages,
                          const SamplingParams& params,
                          int max_tokens,
                          bool enable_thinking,
                          bool use_mtp,
                          int draft_k,
                          const TokenSink& on_piece,
                          GenerateStats& out_stats,
                          LiveServerTelemetry* live = nullptr) {
    out_stats = GenerateStats{};

    const std::string prompt = model.tokenizer().format_chat(messages, enable_thinking);
    std::vector<int32_t> prompt_ids = model.tokenizer().encode(prompt, true);
    if (prompt_ids.empty()) {
        return Status::error("Encoded prompt is empty");
    }

    const int max_ctx = model.kv_state().max_ctx();
    if (static_cast<int>(prompt_ids.size()) >= max_ctx) {
        return Status::error("Prompt length (" + std::to_string(prompt_ids.size()) +
                             ") exceeds max context (" + std::to_string(max_ctx) + ")");
    }
    out_stats.prompt_tokens = static_cast<int>(prompt_ids.size());

    Status st = model.reset();
    if (!st.is_ok()) {
        return st;
    }

    const int vocab_size = model.config().vocab_size;
    const size_t hc_dim = static_cast<size_t>(model.config().hc) * static_cast<size_t>(model.config().dim);
    std::vector<float> logits(static_cast<size_t>(vocab_size), 0.0f);
    std::vector<float> hidden(hc_dim, 0.0f);

    const auto t_prefill_start = std::chrono::steady_clock::now();
    st = model.forward(prompt_ids.data(), static_cast<int>(prompt_ids.size()), logits.data(), hidden.data());
    const auto t_prefill_end = std::chrono::steady_clock::now();
    if (!st.is_ok()) {
        return st;
    }
    if (live != nullptr) {
        const double prefill_ms =
            std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
        if (prefill_ms > 0.0) {
            live->last_prefill_tok_s.store(
                static_cast<double>(prompt_ids.size()) * 1000.0 / prefill_ms,
                std::memory_order_relaxed);
        }
    }
    thermal_sample_safe(thermal, live);

    const int effective_max = std::min(max_tokens, max_ctx - static_cast<int>(prompt_ids.size()));
    if (effective_max <= 0) {
        out_stats.finish_reason = "length";
        return Status::ok();
    }

    if (enable_thinking && on_piece) {
        if (!on_piece("<think>")) {
            return Status::ok();
        }
    }

    Sampler sampler(params.seed);
    const int32_t eos_id = model.tokenizer().eos_id();
    const int32_t im_end_id = model.tokenizer().im_end_id();
    auto is_stop_token = [&](int32_t t) {
        return (eos_id >= 0 && t == eos_id) || (im_end_id >= 0 && t == im_end_id);
    };

    int32_t cur_tok = sampler.sample(logits.data(), vocab_size, prompt_ids, params);
    if (is_stop_token(cur_tok)) {
        out_stats.finish_reason = "stop";
        return Status::ok();
    }

    int decode_loop_tokens = 0;
    auto t_decode_start = std::chrono::steady_clock::now();
    auto publish_decode_speed = [&]() {
        if (live == nullptr) {
            return;
        }
        const auto t_now = std::chrono::steady_clock::now();
        if (decode_loop_tokens > 0) {
            const double decode_ms =
                std::chrono::duration<double, std::milli>(t_now - t_decode_start).count();
            if (decode_ms > 0.0) {
                live->last_decode_tok_s.store(
                    static_cast<double>(decode_loop_tokens) * 1000.0 / decode_ms,
                    std::memory_order_relaxed);
            }
        } else if (out_stats.completion_tokens > 0) {
            const double single_ms =
                std::chrono::duration<double, std::milli>(t_now - t_prefill_end).count();
            if (single_ms > 0.0) {
                live->last_decode_tok_s.store(
                    static_cast<double>(out_stats.completion_tokens) * 1000.0 / single_ms,
                    std::memory_order_relaxed);
            }
        }
    };

    ++out_stats.completion_tokens;
    if (on_piece) {
        if (!on_piece(model.tokenizer().decode_token(cur_tok))) {
            out_stats.finish_reason = "stop";
            publish_decode_speed();
            return Status::ok();
        }
    }
    if (out_stats.completion_tokens >= effective_max) {
        out_stats.finish_reason = "length";
        publish_decode_speed();
        return Status::ok();
    }

    std::vector<int32_t> history = prompt_ids;
    t_decode_start = std::chrono::steady_clock::now();

    if (use_mtp && drafter.is_ready()) {
        int32_t last_tok = cur_tok;
        std::vector<int32_t> step_accepted;
        std::vector<float> next_hidden(hc_dim, 0.0f);
        std::vector<float> next_logits(static_cast<size_t>(vocab_size), 0.0f);

        while (out_stats.completion_tokens < effective_max) {
            const int remaining = effective_max - out_stats.completion_tokens;
            const int rem_ctx = max_ctx - model.kv_state().pos;
            if (rem_ctx <= 0) {
                out_stats.finish_reason = "length";
                break;
            }
            const int step_k = std::clamp(std::min(draft_k, remaining - 1), 0, 2);
            st = drafter.draft_and_verify_step(
                model, sampler, params, history,
                last_tok, hidden.data(), step_k,
                step_accepted, next_hidden.data(), next_logits.data());
            if (!st.is_ok()) {
                return st;
            }
            if (live != nullptr) {
                const auto& ms = drafter.stats();
                live->mtp_draft_tokens.store(ms.draft_tokens, std::memory_order_relaxed);
                live->mtp_accepted_tokens.store(ms.accepted_tokens, std::memory_order_relaxed);
            }
            if (step_accepted.empty()) {
                break;
            }

            history.push_back(last_tok);
            for (size_t j = 0; j + 1 < step_accepted.size(); ++j) {
                history.push_back(step_accepted[j]);
            }

            bool stopped = false;
            for (int32_t tok : step_accepted) {
                if (is_stop_token(tok)) {
                    out_stats.finish_reason = "stop";
                    stopped = true;
                    break;
                }
                ++out_stats.completion_tokens;
                ++decode_loop_tokens;
                if (on_piece) {
                    if (!on_piece(model.tokenizer().decode_token(tok))) {
                        out_stats.finish_reason = "stop";
                        stopped = true;
                        break;
                    }
                }
                if (out_stats.completion_tokens >= effective_max) {
                    out_stats.finish_reason = "length";
                    stopped = true;
                    break;
                }
            }
            publish_decode_speed();
            if (stopped) {
                break;
            }

            last_tok = step_accepted.back();
            hidden.swap(next_hidden);
            thermal_pace_safe(thermal, live);
        }
    } else {
        history.push_back(cur_tok);
        while (out_stats.completion_tokens < effective_max) {
            if (model.kv_state().pos >= max_ctx) {
                out_stats.finish_reason = "length";
                break;
            }
            st = model.forward(&cur_tok, 1, logits.data(), nullptr);
            if (!st.is_ok()) {
                return st;
            }
            cur_tok = sampler.sample(logits.data(), vocab_size, history, params);
            if (is_stop_token(cur_tok)) {
                out_stats.finish_reason = "stop";
                break;
            }
            ++out_stats.completion_tokens;
            ++decode_loop_tokens;
            history.push_back(cur_tok);
            if (on_piece) {
                if (!on_piece(model.tokenizer().decode_token(cur_tok))) {
                    out_stats.finish_reason = "stop";
                    break;
                }
            }
            publish_decode_speed();
            if (out_stats.completion_tokens >= effective_max) {
                out_stats.finish_reason = "length";
                break;
            }
            thermal_pace_safe(thermal, live);
        }
    }

    publish_decode_speed();
    thermal_sample_safe(thermal, live);
    return Status::ok();
}

std::vector<int32_t> build_bench_prompt(const Tokenizer& tok, int prompt_len) {
    const std::string header = "<|im_start|>user\nReference context:\n";
    const std::string unit =
        "Modern processor pipelines fetch, decode, and execute instructions while branch predictors "
        "and multi-level caches reduce memory latency across L1, L2, and L3 SRAM hierarchies. ";
    const std::string tail =
        "\n\nQuestion: Explain how binary search and hash tables work in C++ with concise examples."
        "<|im_end|>\n<|im_start|>assistant\n<think></think>";

    std::vector<int32_t> tail_ids = tok.encode(tail, true);
    if (static_cast<int>(tail_ids.size()) >= prompt_len) {
        const std::vector<int32_t> short_ids =
            tok.encode("Explain how binary search works in C++ with an example:", true);
        std::vector<int32_t> out;
        out.reserve(static_cast<size_t>(prompt_len));
        while (static_cast<int>(out.size()) < prompt_len) {
            for (int32_t id : short_ids) {
                out.push_back(id);
                if (static_cast<int>(out.size()) == prompt_len) {
                    break;
                }
            }
        }
        return out;
    }

    std::vector<int32_t> hdr_ids = tok.encode(header, true);
    if (static_cast<int>(hdr_ids.size() + tail_ids.size()) > prompt_len) {
        hdr_ids.resize(static_cast<size_t>(prompt_len) - tail_ids.size());
    }

    const int filler_need = prompt_len - static_cast<int>(hdr_ids.size() + tail_ids.size());
    std::vector<int32_t> unit_ids = tok.encode(unit, false);
    if (unit_ids.empty()) {
        unit_ids.push_back(std::max<int32_t>(0, tok.bos_id()));
    }

    std::vector<int32_t> out;
    out.reserve(static_cast<size_t>(prompt_len));
    out.insert(out.end(), hdr_ids.begin(), hdr_ids.end());
    while (static_cast<int>(out.size()) < static_cast<int>(hdr_ids.size()) + filler_need) {
        for (int32_t id : unit_ids) {
            out.push_back(id);
            if (static_cast<int>(out.size()) == static_cast<int>(hdr_ids.size()) + filler_need) {
                break;
            }
        }
    }
    out.insert(out.end(), tail_ids.begin(), tail_ids.end());
    return out;
}

int run_bench_mode(Qwen4Model& model, MtpDrafter& drafter, ThermalGuard& thermal, const CliOptions& opts) {
    const int prompt_len = opts.bench_prompt_len;
    const int gen_len = opts.bench_gen_len;
    const int max_ctx = model.kv_state().max_ctx();

    if (prompt_len + gen_len + 1 > max_ctx) {
        std::fprintf(stderr,
                     "Error: --bench %d,%d exceeds effective context length %d\n",
                     prompt_len, gen_len, max_ctx);
        return 1;
    }

    const std::vector<int32_t> prompt_ids = build_bench_prompt(model.tokenizer(), prompt_len);
    if (static_cast<int>(prompt_ids.size()) != prompt_len) {
        std::fprintf(stderr, "Error: failed to construct %d-token benchmark prompt\n", prompt_len);
        return 1;
    }

    Status st = model.reset();
    if (!st.is_ok()) {
        std::fprintf(stderr, "Error resetting model: %s\n", st.message().c_str());
        return 1;
    }
    model.profiler().reset();
    drafter.reset_stats();
    thermal.reset_telemetry();

    size_t total_vram = 0;
    size_t min_free_vram = 0;
    sample_vram_usage(total_vram, min_free_vram);

    const int vocab_size = model.config().vocab_size;
    const size_t hc_dim = static_cast<size_t>(model.config().hc) * static_cast<size_t>(model.config().dim);
    std::vector<float> logits(static_cast<size_t>(vocab_size), 0.0f);
    std::vector<float> hidden(hc_dim, 0.0f);

    std::printf("Running benchmark: profile=%s, prompt=%d tokens, generate=%d tokens, mtp=%s (k=%d), "
                "expert_io=%s, lm_head=%s, cpu_moe=%s, max_gpu_temp=%d°C...\n",
                opts.profile.empty() ? "custom" : opts.profile.c_str(),
                prompt_len, gen_len,
                (opts.enable_mtp && drafter.is_ready()) ? "ON" : "OFF",
                opts.draft_k,
                model.expert_cache().is_mmap_mode() ? "mmap" : "direct",
                model.memory_plan().lm_head_on_gpu ? "GPU" : "CPU",
                model.use_cpu_vnni() ? "vnni" : "fp32",
                opts.max_gpu_temp_c);

    // 1. Timed Prefill
    const auto t_prefill_start = std::chrono::steady_clock::now();
    st = model.forward(prompt_ids.data(), prompt_len, logits.data(), hidden.data());
    const auto t_prefill_end = std::chrono::steady_clock::now();
    if (!st.is_ok()) {
        std::fprintf(stderr, "Prefill failed: %s\n", st.message().c_str());
        return 1;
    }
    const double prompt_ms =
        std::chrono::duration<double, std::milli>(t_prefill_end - t_prefill_start).count();
    sample_vram_usage(total_vram, min_free_vram);
    thermal.sample();

    SamplingParams bench_params;
    bench_params.temp = opts.temp_explicit ? opts.temp : 0.0f;
    bench_params.top_k = opts.top_k;
    bench_params.top_p = opts.top_p;
    bench_params.min_p = opts.min_p;
    bench_params.repeat_penalty = opts.repeat_penalty;
    bench_params.presence_penalty = opts.presence_penalty;
    bench_params.seed = opts.seed;

    Sampler sampler(bench_params.seed);
    int32_t cur_tok = sampler.sample(logits.data(), vocab_size, prompt_ids, bench_params);

    std::vector<int32_t> generated;
    generated.reserve(static_cast<size_t>(gen_len) + 1ULL);
    generated.push_back(cur_tok);

    std::vector<int32_t> history = prompt_ids;

    // 2. Timed Decode (gen_len decode tokens)
    int decoded_count = 0;
    const auto t_gen_start = std::chrono::steady_clock::now();

    if (opts.enable_mtp && drafter.is_ready()) {
        int32_t last_tok = cur_tok;
        std::vector<int32_t> step_accepted;
        std::vector<float> next_hidden(hc_dim, 0.0f);
        std::vector<float> next_logits(static_cast<size_t>(vocab_size), 0.0f);

        while (decoded_count < gen_len) {
            const int remaining = gen_len - decoded_count;
            const int step_k = std::clamp(std::min(opts.draft_k, remaining - 1), 0, 2);
            st = drafter.draft_and_verify_step(
                model, sampler, bench_params, history,
                last_tok, hidden.data(), step_k,
                step_accepted, next_hidden.data(), next_logits.data());
            if (!st.is_ok()) {
                std::fprintf(stderr, "MTP decode failed: %s\n", st.message().c_str());
                return 1;
            }
            if (step_accepted.empty()) {
                break;
            }
            history.push_back(last_tok);
            for (size_t j = 0; j + 1 < step_accepted.size(); ++j) {
                history.push_back(step_accepted[j]);
            }
            for (int32_t tok : step_accepted) {
                generated.push_back(tok);
                ++decoded_count;
            }
            last_tok = step_accepted.back();
            hidden.swap(next_hidden);
            if ((decoded_count & 15) == 0) {
                sample_vram_usage(total_vram, min_free_vram);
            }
            if (decoded_count < gen_len) {
                thermal.pace_if_hot();
            }
        }
    } else {
        history.push_back(cur_tok);
        while (decoded_count < gen_len) {
            st = model.forward(&cur_tok, 1, logits.data(), nullptr);
            if (!st.is_ok()) {
                std::fprintf(stderr, "Decode failed: %s\n", st.message().c_str());
                return 1;
            }
            cur_tok = sampler.sample(logits.data(), vocab_size, history, bench_params);
            history.push_back(cur_tok);
            generated.push_back(cur_tok);
            ++decoded_count;
            if ((decoded_count & 15) == 0) {
                sample_vram_usage(total_vram, min_free_vram);
            }
            if (decoded_count < gen_len) {
                thermal.pace_if_hot();
            }
        }
    }

    const auto t_gen_end = std::chrono::steady_clock::now();
    const double gen_ms =
        std::chrono::duration<double, std::milli>(t_gen_end - t_gen_start).count();
    sample_vram_usage(total_vram, min_free_vram);
    thermal.sample();

    std::printf("\nConfig:     profile=%s, expert_io=%s, lm_head=%s, cpu_moe=%s, mtp=%s (k=%d), max_gpu_temp=%d°C\n",
                opts.profile.empty() ? "custom" : opts.profile.c_str(),
                model.expert_cache().is_mmap_mode() ? "mmap" : "direct",
                model.memory_plan().lm_head_on_gpu ? "GPU" : "CPU",
                model.use_cpu_vnni() ? "vnni" : "fp32",
                (opts.enable_mtp && drafter.is_ready()) ? "ON" : "OFF",
                opts.draft_k,
                opts.max_gpu_temp_c);
    std::printf("MemoryPlan: %s\n\n", model.memory_plan().summary.c_str());
    std::printf("%s\n", model.profiler().format_report(prompt_len, prompt_ms, decoded_count, gen_ms).c_str());
    print_runtime_memory_telemetry(drafter, thermal, total_vram, min_free_vram);

    const std::string text = model.tokenizer().decode(generated);
    std::printf("\n=== Sample Greedy Output (%zu tokens) ===\n%s\n",
                generated.size(), text.c_str());
    return 0;
}

int run_one_shot_mode(Qwen4Model& model, MtpDrafter& drafter, ThermalGuard& thermal, const CliOptions& opts) {
    SamplingParams params;
    params.temp = opts.temp;
    params.top_k = opts.top_k;
    params.top_p = opts.top_p;
    params.min_p = opts.min_p;
    params.repeat_penalty = opts.repeat_penalty;
    params.presence_penalty = opts.presence_penalty;
    params.seed = opts.seed;

    const std::vector<ChatMessage> msgs = {{"user", opts.prompt}};
    GenerateStats stats;
    Status st = generate_chat_turn(
        model, drafter, &thermal, msgs, params, opts.max_tokens,
        opts.enable_thinking, opts.enable_mtp, opts.draft_k,
        [](const std::string& piece) -> bool {
            if (!piece.empty()) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
            }
            return true;
        },
        stats);
    std::printf("\n");
    if (!st.is_ok()) {
        std::fprintf(stderr, "Generation error: %s\n", st.message().c_str());
        return 1;
    }
    return 0;
}

int run_interactive_mode(Qwen4Model& model, MtpDrafter& drafter, ThermalGuard& thermal, const CliOptions& opts) {
    SamplingParams params;
    params.temp = opts.temp;
    params.top_k = opts.top_k;
    params.top_p = opts.top_p;
    params.min_p = opts.min_p;
    params.repeat_penalty = opts.repeat_penalty;
    params.presence_penalty = opts.presence_penalty;
    params.seed = opts.seed;

    const std::string active_model_id = derive_model_id(
        model.model_path().empty() ? narrow_to_wide(opts.model_path) : model.model_path(),
        model.gguf().get_str("general.name"));

    std::printf("q4engine interactive chat ready — %s\n", active_model_id.c_str());
    std::printf("MemoryPlan: %s\n", model.memory_plan().summary.c_str());
    std::printf("MTP: %s (draft_k=%d) | Thinking: %s | GPU Temp Guard: %s\n",
                (opts.enable_mtp && drafter.is_ready()) ? "ON" : "OFF",
                opts.draft_k,
                opts.enable_thinking ? "ON" : "OFF",
                opts.max_gpu_temp_c > 0 ? (std::to_string(opts.max_gpu_temp_c) + "°C").c_str() : "OFF");
    std::printf("Commands: /clear, /stats, /quit\n");

    std::vector<ChatMessage> history;
    int total_prompt_toks = 0;
    double total_prompt_ms = 0.0;
    int total_gen_toks = 0;
    double total_gen_ms = 0.0;
    size_t total_vram = 0;
    size_t min_free_vram = 0;
    sample_vram_usage(total_vram, min_free_vram);

    std::string line;
    while (true) {
        std::printf("\n> ");
        std::fflush(stdout);
        if (!std::getline(std::cin, line)) {
            break;
        }
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line == "/quit" || line == "/exit") {
            break;
        }
        if (line == "/clear") {
            history.clear();
            (void)model.reset();
            model.profiler().reset();
            drafter.reset_stats();
            thermal.reset_telemetry();
            total_prompt_toks = 0;
            total_prompt_ms = 0.0;
            total_gen_toks = 0;
            total_gen_ms = 0.0;
            std::printf("[Conversation cleared]\n");
            continue;
        }
        if (line == "/stats") {
            sample_vram_usage(total_vram, min_free_vram);
            thermal.sample();
            std::printf("%s\n",
                        model.profiler().format_report(
                            total_prompt_toks, total_prompt_ms,
                            total_gen_toks, total_gen_ms).c_str());
            print_runtime_memory_telemetry(drafter, thermal, total_vram, min_free_vram);
            continue;
        }

        history.push_back(ChatMessage{"user", line});

        ThinkStreamSplitter splitter(false);
        std::string clean_content;
        GenerateStats stats;
        bool first_token_seen = false;
        const auto t_start = std::chrono::steady_clock::now();
        auto t_first = t_start;

        Status st = generate_chat_turn(
            model, drafter, &thermal, history, params, opts.max_tokens,
            opts.enable_thinking, opts.enable_mtp, opts.draft_k,
            [&](const std::string& piece) -> bool {
                if (!first_token_seen) {
                    first_token_seen = true;
                    t_first = std::chrono::steady_clock::now();
                }
                if (!piece.empty()) {
                    std::fwrite(piece.data(), 1, piece.size(), stdout);
                    std::fflush(stdout);
                }
                splitter.feed(
                    piece,
                    [](const std::string&) {},
                    [&](const std::string& c) { clean_content += c; });
                return true;
            },
            stats);
        splitter.finish(
            [](const std::string&) {},
            [&](const std::string& c) { clean_content += c; });
        const auto t_end = std::chrono::steady_clock::now();
        std::printf("\n");

        if (!st.is_ok()) {
            std::fprintf(stderr, "Error: %s\n", st.message().c_str());
            history.pop_back();
            continue;
        }

        const double p_ms =
            std::chrono::duration<double, std::milli>(
                (first_token_seen ? t_first : t_end) - t_start).count();
        const double g_ms =
            std::chrono::duration<double, std::milli>(
                t_end - (first_token_seen ? t_first : t_end)).count();
        total_prompt_toks += stats.prompt_tokens;
        total_prompt_ms += p_ms;
        total_gen_toks += stats.completion_tokens;
        total_gen_ms += g_ms;
        sample_vram_usage(total_vram, min_free_vram);

        history.push_back(ChatMessage{"assistant", std::move(clean_content)});
    }
    return 0;
}

int run_server_mode(Qwen4Model& model, MtpDrafter& drafter, ThermalGuard& thermal, const CliOptions& opts) {
    g_stop_requested.store(false, std::memory_order_release);
    ::SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

    const std::string active_model_id = derive_model_id(
        model.model_path().empty() ? narrow_to_wide(opts.model_path) : model.model_path(),
        model.gguf().get_str("general.name"));

    HttpServer::Config scfg;
    scfg.host = opts.host;
    scfg.port = opts.port;
    scfg.model_id = active_model_id;
    scfg.default_temp = opts.temp;
    scfg.default_top_p = opts.top_p;
    scfg.default_top_k = opts.top_k;
    scfg.default_min_p = opts.min_p;
    scfg.default_repeat_penalty = opts.repeat_penalty;
    scfg.default_presence_penalty = opts.presence_penalty;
    scfg.default_seed = opts.seed;
    scfg.default_max_tokens = opts.max_tokens;
    scfg.default_enable_thinking = opts.enable_thinking;

    LiveServerTelemetry live;

    HttpServer server(scfg, [&](const ChatCompletionRequest& req,
                                const TokenSink& on_piece,
                                GenerateStats& out_stats) -> Status {
        SamplingParams sp;
        sp.temp = req.temperature;
        sp.top_p = req.top_p;
        sp.top_k = req.top_k;
        sp.min_p = req.min_p;
        sp.repeat_penalty = req.repeat_penalty;
        sp.presence_penalty = req.presence_penalty;
        sp.seed = req.seed;
        return generate_chat_turn(
            model, drafter, &thermal, req.messages, sp, req.max_tokens,
            req.enable_thinking, opts.enable_mtp, opts.draft_k,
            on_piece, out_stats, &live);
    });

    server.set_stats_fn([&]() -> std::string {
        auto finite_or_zero = [](double v) -> double {
            return std::isfinite(v) ? v : 0.0;
        };

        const std::string model_name = active_model_id;
        const std::string profile_name = opts.profile.empty() ? std::string("custom") : opts.profile;
        const char* expert_io_str = model.expert_cache().is_mmap_mode() ? "mmap" : "direct";
        const int ctx_val = model.kv_state().max_ctx();

        ThermalTelemetry tt{};
        {
            std::lock_guard<std::mutex> tlock(live.thermal_mu);
            thermal.sample();
            tt = thermal.telemetry();
        }
        const int gpu_temp_c = tt.available ? tt.last_temp_c : 0;
        const int gpu_peak_temp_c = tt.available ? tt.peak_temp_c : 0;
        const double gpu_power_w =
            tt.available ? finite_or_zero(static_cast<double>(tt.last_power_mw) / 1000.0) : 0.0;

        size_t free_vram = 0;
        size_t total_vram = 0;
        double vram_used_mib = 0.0;
        double vram_total_mib = 0.0;
        if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess && total_vram >= free_vram) {
            constexpr double kMiB = 1024.0 * 1024.0;
            vram_used_mib = finite_or_zero(static_cast<double>(total_vram - free_vram) / kMiB);
            vram_total_mib = finite_or_zero(static_cast<double>(total_vram) / kMiB);
        }

        const ProcessMemStats pmem = query_process_memory();
        const double ram_ws_mib = finite_or_zero(pmem.cur_ws_mib);

        const double last_decode_tok_s =
            finite_or_zero(live.last_decode_tok_s.load(std::memory_order_relaxed));
        const double last_prefill_tok_s =
            finite_or_zero(live.last_prefill_tok_s.load(std::memory_order_relaxed));

        const bool mtp_enabled = (opts.enable_mtp && drafter.is_ready());
        double mtp_acceptance_pct = 0.0;
        if (mtp_enabled) {
            const uint64_t drafts = live.mtp_draft_tokens.load(std::memory_order_relaxed);
            const uint64_t accepted = live.mtp_accepted_tokens.load(std::memory_order_relaxed);
            if (drafts > 0) {
                mtp_acceptance_pct = finite_or_zero(
                    100.0 * static_cast<double>(accepted) / static_cast<double>(drafts));
            }
        }

        const uint64_t t1 = model.profiler().tier_hits(1);
        const uint64_t t2 = model.profiler().tier_hits(2);
        const uint64_t t3 = model.profiler().tier_hits(3);
        const uint64_t total_hits = t1 + t2 + t3;
        const double tier_vram_pct =
            total_hits > 0 ? finite_or_zero(100.0 * static_cast<double>(t1) / static_cast<double>(total_hits)) : 0.0;
        const double tier_ram_pct =
            total_hits > 0 ? finite_or_zero(100.0 * static_cast<double>(t2) / static_cast<double>(total_hits)) : 0.0;
        const double tier_nvme_pct =
            total_hits > 0 ? finite_or_zero(100.0 * static_cast<double>(t3) / static_cast<double>(total_hits)) : 0.0;

        char num_buf[1024];
        std::snprintf(
            num_buf, sizeof(num_buf),
            "\"expert_io\":%s,"
            "\"ctx\":%d,"
            "\"threads\":%d,"
            "\"gpu_temp_c\":%d,"
            "\"gpu_peak_temp_c\":%d,"
            "\"gpu_power_w\":%.1f,"
            "\"max_gpu_temp_c\":%d,"
            "\"vram_used_mib\":%.1f,"
            "\"vram_total_mib\":%.1f,"
            "\"ram_ws_mib\":%.1f,"
            "\"last_decode_tok_s\":%.2f,"
            "\"last_prefill_tok_s\":%.1f,"
            "\"mtp_enabled\":%s,"
            "\"mtp_acceptance_pct\":%.1f,"
            "\"tier_vram_pct\":%.1f,"
            "\"tier_ram_pct\":%.1f,"
            "\"tier_nvme_pct\":%.1f}",
            json::quote_string(expert_io_str).c_str(),
            ctx_val,
            opts.threads,
            gpu_temp_c,
            gpu_peak_temp_c,
            gpu_power_w,
            opts.max_gpu_temp_c,
            vram_used_mib,
            vram_total_mib,
            ram_ws_mib,
            last_decode_tok_s,
            last_prefill_tok_s,
            mtp_enabled ? "true" : "false",
            mtp_acceptance_pct,
            tier_vram_pct,
            tier_ram_pct,
            tier_nvme_pct);

        std::string out;
        out.reserve(128 + model_name.size() + profile_name.size() + sizeof(num_buf));
        out += "{\"model\":";
        out += json::quote_string(model_name);
        out += ",\"profile\":";
        out += json::quote_string(profile_name);
        out += ",";
        out += num_buf;
        return out;
    });

    Status st = server.start();
    if (!st.is_ok()) {
        std::fprintf(stderr, "Failed to start HTTP server: %s\n", st.message().c_str());
        ::SetConsoleCtrlHandler(console_ctrl_handler, FALSE);
        return 1;
    }

    std::printf("q4engine OpenAI server listening on http://%s:%u\n",
                opts.host.c_str(), static_cast<unsigned int>(server.bound_port()));
    std::printf("Model:      %s\n", active_model_id.c_str());
    std::printf("MemoryPlan: %s\n", model.memory_plan().summary.c_str());
    std::printf("Endpoints:\n");
    std::printf("  GET  /health\n");
    std::printf("  GET  /v1/models\n");
    std::printf("  GET  /v1/stats\n");
    std::printf("  POST /v1/chat/completions\n");
    std::printf("Press Ctrl+C to stop.\n");
    std::fflush(stdout);

    {
        std::unique_lock<std::mutex> lock(g_stop_mu);
        g_stop_cv.wait(lock, []() { return g_stop_requested.load(std::memory_order_acquire); });
    }

    std::printf("\nShutting down HTTP server...\n");
    server.stop();
    ::SetConsoleCtrlHandler(console_ctrl_handler, FALSE);
    return 0;
}

} // namespace

std::wstring resolve_model_path_with_roots(const std::wstring& requested_path,
                                           const std::wstring& env_home,
                                           const std::wstring& exe_dir) {
    if (requested_path.empty()) {
        return requested_path;
    }

    const std::filesystem::path req(requested_path);
    if (req.is_absolute() || req.has_root_name() || req.has_root_directory()) {
        return requested_path;
    }

    if (regular_file_exists_w(requested_path)) {
        return requested_path;
    }

    if (!env_home.empty()) {
        const std::filesystem::path candidate =
            (std::filesystem::path(strip_trailing_seps(env_home)) / req).lexically_normal();
        if (regular_file_exists_w(candidate.wstring())) {
            return candidate.wstring();
        }
    }

    if (!exe_dir.empty()) {
        const std::filesystem::path base(strip_trailing_seps(exe_dir));
        const std::filesystem::path candidates[] = {
            (base / req).lexically_normal(),
            (base / L".." / req).lexically_normal(),
            (base / L".." / L".." / req).lexically_normal(),
        };
        for (const auto& candidate : candidates) {
            if (regular_file_exists_w(candidate.wstring())) {
                return candidate.wstring();
            }
        }
    }

    return requested_path;
}

std::wstring resolve_model_path(const std::wstring& requested_path) {
    return resolve_model_path_with_roots(
        requested_path,
        get_env_var_w(L"Q4ENGINE_HOME"),
        get_executable_dir_w());
}

std::string derive_model_id(const std::wstring& model_path,
                            const std::string& gguf_general_name) {
    auto trim = [](std::string s) -> std::string {
        size_t b = 0;
        while (b < s.size() && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
            ++b;
        }
        size_t e = s.size();
        while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) {
            --e;
        }
        return s.substr(b, e - b);
    };

    if (!model_path.empty()) {
        std::filesystem::path p(model_path);
        std::string stem = trim(wide_to_narrow(p.stem().wstring()));
        if (!stem.empty()) {
            return stem;
        }
        std::string fname = trim(wide_to_narrow(p.filename().wstring()));
        if (!fname.empty()) {
            return fname;
        }
    }

    const std::string meta = trim(gguf_general_name);
    if (!meta.empty()) {
        return meta;
    }
    return "Qwen4-35B-A3B-Uncensored";
}

void print_cli_usage(const char* argv0) {
    const char* exe = (argv0 != nullptr && *argv0 != '\0') ? argv0 : "q4engine.exe";
    std::printf(
        "q4engine — Qwen4-35B-A3B 3-Tier Hybrid Inference Engine (CUDA sm_86 + AVX-512 + Direct NVMe)\n\n"
        "Usage: %s [options]\n\n"
        "Model & Memory Options:\n"
        "  --profile <name>           Quant & thermal preset (explicit flags override):\n"
        "                             fast-2bit (2bit, fast) | quality-3bit (3bit, quality)\n"
        "  -m, --model <path>         Path to qwen4exp GGUF file\n"
        "                             (default: models\\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf)\n"
        "  --ctx <int>                Maximum context length (default: 16384)\n"
        "  --ram-budget <MB>          Tier-2 expert RAM arena cap in MiB (default: 0 = auto min(10240, avail-2048))\n"
        "  --vram-reserve <MB>        Free VRAM headroom reserved for Windows WDDM (default: 256)\n"
        "  --threads <int>            CPU thread pool worker count (default: 8)\n"
        "  --expert-io <mmap|direct>  Routed expert I/O mode (default: mmap; 11.52 GB PLE always direct NVMe)\n"
        "  --lm-head-cpu              Place 540 MiB output.weight on CPU (+~350 Tier-1 VRAM hot experts)\n"
        "  --cpu-vnni                 Enable experimental VNNI Q8_K quantization for CPU MoE (default: off / FP32 exact)\n"
        "  --mtp / --no-mtp           Enable/disable blk.40 MTP speculative decoding (default: --mtp)\n"
        "  --draft-k <int>            MTP speculative draft length 1..2 (default: 2)\n"
        "  --max-gpu-temp <C>         NVML GPU thermal pacing limit in C (default: 78, 0 = monitor only)\n\n"
        "Sampling & Prompt Options:\n"
        "  --temp <float>             Sampling temperature, 0 for greedy (default: 0.6)\n"
        "  --top-k <int>              Top-k truncation (default: 20)\n"
        "  --top-p <float>            Nucleus top-p cutoff (default: 0.95)\n"
        "  --min-p <float>            Min-p probability cutoff (default: 0.0)\n"
        "  --repeat-penalty <float>   Repetition penalty (default: 1.0)\n"
        "  --presence-penalty <float> Presence penalty (default: 0.0)\n"
        "  --seed <u64>               Sampler PRNG seed (default: 42)\n"
        "  --max-tokens <int>         Maximum tokens to generate (default: 1024)\n"
        "  --no-thinking              Disable <think> reasoning block in prompt template\n"
        "  --prompt <text>            Run one-shot generation and exit\n\n"
        "Execution Modes:\n"
        "  -i, --interactive          Interactive streaming chat REPL (/clear, /stats, /quit)\n"
        "  --bench <p,g>              Benchmark prefill p tokens and generate g tokens (e.g., --bench 512,128)\n"
        "  --server                   Run native Winsock2 OpenAI-compatible HTTP/SSE server\n"
        "  --host <ip>                HTTP bind IPv4 address (default: 127.0.0.1)\n"
        "  --port <int>               HTTP bind port (default: 8080)\n"
        "  -h, --help                 Show this help message and exit\n",
        exe);
}

Status parse_cli_args(int argc, char** argv, CliOptions& out) {
    out = CliOptions{};
    if (argc <= 1) {
        out.mode = RunMode::Help;
        return Status::ok();
    }

    bool has_prompt = false;
    bool has_interactive = false;
    bool has_bench = false;
    bool has_server = false;

    struct ExplicitFlags {
        bool model_path = false;
        bool ctx = false;
        bool vram_reserve_mb = false;
        bool threads = false;
        bool expert_io = false;
        bool enable_mtp = false;
        bool draft_k = false;
        bool max_gpu_temp_c = false;
    } explicit_flags;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_val = [&](const char*& val) -> Status {
            if (i + 1 >= argc) {
                return Status::error("Missing value after flag: " + arg);
            }
            val = argv[++i];
            return Status::ok();
        };

        if (arg == "-h" || arg == "--help") {
            out.mode = RunMode::Help;
            return Status::ok();
        }
        if (arg == "--profile") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!resolve_profile_name(v, out.profile)) {
                return Status::error("Invalid --profile value (expected fast-2bit|2bit|fast or quality-3bit|3bit|quality): " +
                                     std::string(v));
            }
        } else if (arg == "-m" || arg == "--model") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            out.model_path = v;
            explicit_flags.model_path = true;
        } else if (arg == "--ctx") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_int_strict(v, out.ctx) || out.ctx <= 0) {
                return Status::error("Invalid --ctx value: " + std::string(v));
            }
            explicit_flags.ctx = true;
        } else if (arg == "--ram-budget") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            uint64_t mb = 0;
            if (!parse_u64_strict(v, mb)) {
                return Status::error("Invalid --ram-budget value: " + std::string(v));
            }
            out.ram_budget_mb = static_cast<size_t>(mb);
        } else if (arg == "--vram-reserve") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            uint64_t mb = 0;
            if (!parse_u64_strict(v, mb)) {
                return Status::error("Invalid --vram-reserve value: " + std::string(v));
            }
            out.vram_reserve_mb = static_cast<size_t>(mb);
            explicit_flags.vram_reserve_mb = true;
        } else if (arg == "--threads") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_int_strict(v, out.threads) || out.threads <= 0) {
                return Status::error("Invalid --threads value: " + std::string(v));
            }
            explicit_flags.threads = true;
        } else if (arg == "--expert-io") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            const std::string mode(v);
            if (mode == "mmap") {
                out.expert_io = ExpertIoMode::Mmap;
            } else if (mode == "direct") {
                out.expert_io = ExpertIoMode::Direct;
            } else {
                return Status::error("Invalid --expert-io value (expected mmap or direct): " + mode);
            }
            explicit_flags.expert_io = true;
        } else if (arg == "--lm-head-cpu") {
            out.force_lm_head_cpu = true;
        } else if (arg == "--cpu-vnni") {
            out.cpu_vnni = true;
        } else if (arg == "--mtp") {
            out.enable_mtp = true;
            explicit_flags.enable_mtp = true;
        } else if (arg == "--no-mtp") {
            out.enable_mtp = false;
            explicit_flags.enable_mtp = true;
        } else if (arg == "--draft-k") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_int_strict(v, out.draft_k) || out.draft_k < 1 || out.draft_k > 2) {
                return Status::error("Invalid --draft-k value (must be 1 or 2): " + std::string(v));
            }
            explicit_flags.draft_k = true;
        } else if (arg == "--max-gpu-temp") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_int_strict(v, out.max_gpu_temp_c) || out.max_gpu_temp_c < 0) {
                return Status::error("Invalid --max-gpu-temp value (expected >= 0): " + std::string(v));
            }
            explicit_flags.max_gpu_temp_c = true;
        } else if (arg == "--temp") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_float_strict(v, out.temp) || out.temp < 0.0f) {
                return Status::error("Invalid --temp value: " + std::string(v));
            }
            out.temp_explicit = true;
        } else if (arg == "--top-k") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_int_strict(v, out.top_k) || out.top_k < 0) {
                return Status::error("Invalid --top-k value: " + std::string(v));
            }
        } else if (arg == "--top-p") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_float_strict(v, out.top_p) || out.top_p <= 0.0f || out.top_p > 1.0f) {
                return Status::error("Invalid --top-p value: " + std::string(v));
            }
        } else if (arg == "--min-p") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_float_strict(v, out.min_p) || out.min_p < 0.0f || out.min_p > 1.0f) {
                return Status::error("Invalid --min-p value: " + std::string(v));
            }
        } else if (arg == "--repeat-penalty") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_float_strict(v, out.repeat_penalty) || out.repeat_penalty <= 0.0f) {
                return Status::error("Invalid --repeat-penalty value: " + std::string(v));
            }
        } else if (arg == "--presence-penalty") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_float_strict(v, out.presence_penalty)) {
                return Status::error("Invalid --presence-penalty value: " + std::string(v));
            }
        } else if (arg == "--seed") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_u64_strict(v, out.seed)) {
                return Status::error("Invalid --seed value: " + std::string(v));
            }
        } else if (arg == "--max-tokens") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_int_strict(v, out.max_tokens) || out.max_tokens <= 0) {
                return Status::error("Invalid --max-tokens value: " + std::string(v));
            }
        } else if (arg == "--no-thinking") {
            out.enable_thinking = false;
        } else if (arg == "--prompt") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            out.prompt = v;
            has_prompt = true;
        } else if (arg == "-i" || arg == "--interactive") {
            has_interactive = true;
        } else if (arg == "--bench") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            if (!parse_bench_pair(v, out.bench_prompt_len, out.bench_gen_len)) {
                return Status::error("Invalid --bench format (expected <prompt_len,gen_len>): " +
                                     std::string(v));
            }
            has_bench = true;
        } else if (arg == "--server") {
            has_server = true;
        } else if (arg == "--host") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            out.host = v;
        } else if (arg == "--port") {
            const char* v = nullptr;
            Status st = require_val(v);
            if (!st.is_ok()) return st;
            int p = 0;
            if (!parse_int_strict(v, p) || p < 0 || p > 65535) {
                return Status::error("Invalid --port value: " + std::string(v));
            }
            out.port = static_cast<uint16_t>(p);
        } else {
            return Status::error("Unknown argument: " + arg);
        }
    }

    if (out.profile == "fast-2bit") {
        if (!explicit_flags.model_path) out.model_path = "models\\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf";
        if (!explicit_flags.expert_io) out.expert_io = ExpertIoMode::Mmap;
        if (!explicit_flags.ctx) out.ctx = 8192;
        if (!explicit_flags.vram_reserve_mb) out.vram_reserve_mb = 384;
        if (!explicit_flags.threads) out.threads = 6;
        if (!explicit_flags.enable_mtp) out.enable_mtp = true;
        if (!explicit_flags.draft_k) out.draft_k = 1;
        if (!explicit_flags.max_gpu_temp_c) out.max_gpu_temp_c = 78;
    } else if (out.profile == "quality-3bit") {
        if (!explicit_flags.model_path) out.model_path = "models\\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf";
        if (!explicit_flags.expert_io) out.expert_io = ExpertIoMode::Direct;
        if (!explicit_flags.ctx) out.ctx = 16384;
        if (!explicit_flags.vram_reserve_mb) out.vram_reserve_mb = 384;
        if (!explicit_flags.threads) out.threads = 6;
        if (!explicit_flags.enable_mtp) out.enable_mtp = true;
        if (!explicit_flags.draft_k) out.draft_k = 2;
        if (!explicit_flags.max_gpu_temp_c) out.max_gpu_temp_c = 78;
    }

    const int mode_count =
        (has_prompt ? 1 : 0) + (has_interactive ? 1 : 0) + (has_bench ? 1 : 0) + (has_server ? 1 : 0);
    if (mode_count > 1) {
        return Status::error("Specify only one mode among --prompt, --interactive, --bench, --server");
    }

    if (has_bench) {
        out.mode = RunMode::Bench;
    } else if (has_server) {
        out.mode = RunMode::Server;
    } else if (has_prompt) {
        out.mode = RunMode::OneShot;
    } else {
        out.mode = RunMode::Interactive;
    }

    return Status::ok();
}

int run_cli(const CliOptions& opts) {
    if (opts.mode == RunMode::Help) {
        print_cli_usage("q4engine.exe");
        return 0;
    }

    const std::wstring wpath = resolve_model_path(narrow_to_wide(opts.model_path));
    const std::string resolved_display = wide_to_narrow(wpath);
    std::printf("Loading model: %s\n", resolved_display.c_str());

    Qwen4Model model;
    Status st = model.load(wpath, opts.ctx, opts.ram_budget_mb, opts.vram_reserve_mb,
                           opts.enable_mtp, opts.threads,
                           opts.expert_io == ExpertIoMode::Mmap,
                           opts.force_lm_head_cpu,
                           opts.cpu_vnni);
    if (!st.is_ok()) {
        std::fprintf(stderr, "Failed to load model: %s\n", st.message().c_str());
        return 1;
    }

    MtpDrafter drafter;
    if (opts.enable_mtp) {
        st = drafter.load(model);
        if (!st.is_ok()) {
            std::fprintf(stderr, "Warning: MTP drafter failed to load (%s); continuing without MTP.\n",
                         st.message().c_str());
        }
    }

    ThermalGuard thermal;
    thermal.init(opts.max_gpu_temp_c);

    switch (opts.mode) {
        case RunMode::Bench:
            return run_bench_mode(model, drafter, thermal, opts);
        case RunMode::OneShot:
            return run_one_shot_mode(model, drafter, thermal, opts);
        case RunMode::Interactive:
            return run_interactive_mode(model, drafter, thermal, opts);
        case RunMode::Server:
            return run_server_mode(model, drafter, thermal, opts);
        case RunMode::Help:
            print_cli_usage("q4engine.exe");
            return 0;
    }
    return 0;
}

} // namespace q4
