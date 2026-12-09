#include "test_framework.h"
#include "app/cli.h"
#include "core/thermal.h"

#include <windows.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

q4::Status parse_list(const std::vector<const char*>& args, q4::CliOptions& out) {
    std::vector<char*> argv_mut;
    argv_mut.reserve(args.size());
    for (const char* s : args) {
        argv_mut.push_back(const_cast<char*>(s));
    }
    return q4::parse_cli_args(static_cast<int>(argv_mut.size()), argv_mut.data(), out);
}

void expect_fast_2bit_defaults(const q4::CliOptions& opts) {
    Q4_EXPECT_EQ(opts.profile, std::string("fast-2bit"));
    Q4_EXPECT_EQ(opts.model_path, std::string("models\\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"));
    Q4_EXPECT_TRUE(opts.expert_io == q4::ExpertIoMode::Mmap);
    Q4_EXPECT_EQ(opts.ctx, 8192);
    Q4_EXPECT_EQ(opts.vram_reserve_mb, static_cast<size_t>(384));
    Q4_EXPECT_EQ(opts.threads, 6);
    Q4_EXPECT_TRUE(opts.enable_mtp);
    Q4_EXPECT_EQ(opts.draft_k, 1);
    Q4_EXPECT_EQ(opts.max_gpu_temp_c, 78);
}

void expect_quality_3bit_defaults(const q4::CliOptions& opts) {
    Q4_EXPECT_EQ(opts.profile, std::string("quality-3bit"));
    Q4_EXPECT_EQ(opts.model_path, std::string("models\\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf"));
    Q4_EXPECT_TRUE(opts.expert_io == q4::ExpertIoMode::Direct);
    Q4_EXPECT_EQ(opts.ctx, 16384);
    Q4_EXPECT_EQ(opts.vram_reserve_mb, static_cast<size_t>(384));
    Q4_EXPECT_EQ(opts.threads, 6);
    Q4_EXPECT_TRUE(opts.enable_mtp);
    Q4_EXPECT_EQ(opts.draft_k, 2);
    Q4_EXPECT_EQ(opts.max_gpu_temp_c, 78);
}

} // namespace

Q4_TEST(cli_profile_fast_2bit_and_aliases) {
    for (const char* alias : {"fast-2bit", "2bit", "fast"}) {
        q4::CliOptions opts;
        const q4::Status st = parse_list({"q4engine.exe", "--profile", alias, "--bench", "512,128"}, opts);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(opts.mode == q4::RunMode::Bench);
        expect_fast_2bit_defaults(opts);
    }
}

Q4_TEST(cli_profile_quality_3bit_and_aliases) {
    for (const char* alias : {"quality-3bit", "3bit", "quality"}) {
        q4::CliOptions opts;
        const q4::Status st = parse_list({"q4engine.exe", "--profile", alias, "-i"}, opts);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(opts.mode == q4::RunMode::Interactive);
        expect_quality_3bit_defaults(opts);
    }
}

Q4_TEST(cli_explicit_flags_override_profiles_in_any_order) {
    {
        q4::CliOptions opts;
        const q4::Status st = parse_list({
            "q4engine.exe",
            "--profile", "fast-2bit",
            "--threads", "8",
            "--max-gpu-temp", "0",
            "--ctx", "4096",
            "--draft-k", "2",
            "--bench", "512,128"
        }, opts);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_EQ(opts.profile, std::string("fast-2bit"));
        Q4_EXPECT_EQ(opts.threads, 8);
        Q4_EXPECT_EQ(opts.max_gpu_temp_c, 0);
        Q4_EXPECT_EQ(opts.ctx, 4096);
        Q4_EXPECT_EQ(opts.draft_k, 2);
        Q4_EXPECT_EQ(opts.vram_reserve_mb, static_cast<size_t>(384));
        Q4_EXPECT_TRUE(opts.expert_io == q4::ExpertIoMode::Mmap);
        Q4_EXPECT_EQ(opts.model_path, std::string("models\\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf"));
    }

    {
        // Explicit flags placed BEFORE --profile must still win.
        q4::CliOptions opts;
        const q4::Status st = parse_list({
            "q4engine.exe",
            "--threads", "4",
            "--max-gpu-temp", "74",
            "--ctx", "2048",
            "--vram-reserve", "512",
            "--expert-io", "mmap",
            "--no-mtp",
            "--draft-k", "1",
            "-m", "models\\custom.gguf",
            "--profile", "quality-3bit",
            "--prompt", "hello"
        }, opts);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(opts.mode == q4::RunMode::OneShot);
        Q4_EXPECT_EQ(opts.profile, std::string("quality-3bit"));
        Q4_EXPECT_EQ(opts.threads, 4);
        Q4_EXPECT_EQ(opts.max_gpu_temp_c, 74);
        Q4_EXPECT_EQ(opts.ctx, 2048);
        Q4_EXPECT_EQ(opts.vram_reserve_mb, static_cast<size_t>(512));
        Q4_EXPECT_TRUE(opts.expert_io == q4::ExpertIoMode::Mmap);
        Q4_EXPECT_TRUE(!opts.enable_mtp);
        Q4_EXPECT_EQ(opts.draft_k, 1);
        Q4_EXPECT_EQ(opts.model_path, std::string("models\\custom.gguf"));
    }

    {
        q4::CliOptions opts;
        const q4::Status st = parse_list({
            "q4engine.exe",
            "--profile", "fast-2bit",
            "--lm-head-cpu",
            "--bench", "512,128"
        }, opts);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(opts.force_lm_head_cpu);
        expect_fast_2bit_defaults(opts);
    }

    {
        // Unprofiled baseline defaults keep max_gpu_temp_c=78 unless overridden.
        q4::CliOptions opts;
        const q4::Status st = parse_list({"q4engine.exe", "--server"}, opts);
        Q4_EXPECT_TRUE(st.is_ok());
        Q4_EXPECT_TRUE(opts.mode == q4::RunMode::Server);
        Q4_EXPECT_TRUE(opts.profile.empty());
        Q4_EXPECT_EQ(opts.max_gpu_temp_c, 78);
        Q4_EXPECT_EQ(opts.threads, 8);
    }
}

Q4_TEST(cli_invalid_profile_and_temp_rejected) {
    {
        q4::CliOptions opts;
        const q4::Status st = parse_list({"q4engine.exe", "--profile", "turbo-1bit", "--bench", "64,32"}, opts);
        Q4_EXPECT_TRUE(!st.is_ok());
    }
    {
        q4::CliOptions opts;
        const q4::Status st = parse_list({"q4engine.exe", "--profile"}, opts);
        Q4_EXPECT_TRUE(!st.is_ok());
    }
    {
        q4::CliOptions opts;
        const q4::Status st = parse_list({"q4engine.exe", "--max-gpu-temp", "-1", "-i"}, opts);
        Q4_EXPECT_TRUE(!st.is_ok());
    }
    {
        q4::CliOptions opts;
        const q4::Status st = parse_list({"q4engine.exe", "--max-gpu-temp", "hot", "-i"}, opts);
        Q4_EXPECT_TRUE(!st.is_ok());
    }
}

Q4_TEST(thermal_compute_pace_ms_curve) {
    // Disabled / monitor-only limit (<= 0) never paces.
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(60, 0), 0);
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(95, 0), 0);
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(95, -5), 0);

    // Below threshold -> 0 ms.
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(55, 78), 0);
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(77, 78), 0);

    // At limit up to limit + 2 -> 8 ms.
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(78, 78), 8);
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(79, 78), 8);
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(80, 78), 8);

    // >= limit + 3 -> 20 ms.
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(81, 78), 20);
    Q4_EXPECT_EQ(q4::ThermalGuard::compute_pace_ms(87, 78), 20);
}

Q4_TEST(thermal_live_nvml_smoke_or_graceful_skip) {
    q4::ThermalGuard guard;
    const bool ok = guard.init(78);
    Q4_EXPECT_EQ(ok, guard.available());
    Q4_EXPECT_EQ(ok, guard.telemetry().available);
    Q4_EXPECT_EQ(guard.max_gpu_temp_c(), 78);

    if (!ok) {
        std::printf("Skipping live NVML read (nvml.dll unavailable on this host)\n");
        guard.sample();
        guard.pace_if_hot();
        guard.reset_telemetry();
        Q4_EXPECT_TRUE(!guard.available());
        Q4_EXPECT_EQ(guard.telemetry().pace_events, static_cast<uint64_t>(0));
        Q4_EXPECT_NEAR(guard.telemetry().total_cool_ms, 0.0, 1e-9);
        return;
    }

    guard.sample();
    const auto& t = guard.telemetry();
    std::printf("Live NVML: start=%dC peak=%dC last=%dC power=%.1fW\n",
                t.start_temp_c, t.peak_temp_c, t.last_temp_c,
                static_cast<double>(t.last_power_mw) / 1000.0);
    Q4_EXPECT_TRUE(t.start_temp_c > 0 && t.start_temp_c < 130);
    Q4_EXPECT_TRUE(t.peak_temp_c >= t.start_temp_c);
    Q4_EXPECT_TRUE(t.last_temp_c > 0 && t.last_temp_c < 130);
    Q4_EXPECT_TRUE(t.last_power_mw >= 0);

    guard.reset_telemetry();
    Q4_EXPECT_TRUE(guard.available());
    Q4_EXPECT_EQ(guard.telemetry().pace_events, static_cast<uint64_t>(0));
    Q4_EXPECT_NEAR(guard.telemetry().total_cool_ms, 0.0, 1e-9);
    Q4_EXPECT_TRUE(guard.telemetry().start_temp_c > 0);

    // Monitor-only mode (0) must never insert pacing delays.
    q4::ThermalGuard monitor;
    Q4_EXPECT_TRUE(monitor.init(0));
    Q4_EXPECT_EQ(monitor.max_gpu_temp_c(), 0);
    monitor.pace_if_hot();
    Q4_EXPECT_EQ(monitor.telemetry().pace_events, static_cast<uint64_t>(0));
}

namespace {

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(const std::wstring& suffix) {
        std::error_code ec;
        const std::filesystem::path base = std::filesystem::temp_directory_path(ec);
        dir = base / (L"q4_cli_path_test_" + std::to_wstring(::GetCurrentProcessId()) + L"_" + suffix);
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

struct CwdGuard {
    std::filesystem::path orig;
    explicit CwdGuard(const std::filesystem::path& next) {
        std::error_code ec;
        orig = std::filesystem::current_path(ec);
        std::filesystem::current_path(next, ec);
    }
    ~CwdGuard() {
        std::error_code ec;
        if (!orig.empty()) {
            std::filesystem::current_path(orig, ec);
        }
    }
};

struct EnvVarGuard {
    std::wstring name;
    std::wstring prev_val;
    bool had_prev = false;

    EnvVarGuard(const wchar_t* var_name, const std::wstring& new_val)
        : name(var_name) {
        const DWORD len = ::GetEnvironmentVariableW(name.c_str(), nullptr, 0);
        if (len > 0) {
            std::wstring buf(len, L'\0');
            const DWORD written = ::GetEnvironmentVariableW(name.c_str(), buf.data(), len);
            if (written > 0 && written < len) {
                buf.resize(written);
                prev_val = std::move(buf);
                had_prev = true;
            }
        }
        ::SetEnvironmentVariableW(name.c_str(), new_val.empty() ? nullptr : new_val.c_str());
    }

    ~EnvVarGuard() {
        ::SetEnvironmentVariableW(name.c_str(), had_prev ? prev_val.c_str() : nullptr);
    }
};

void write_dummy_file(const std::filesystem::path& p) {
    std::error_code ec;
    std::filesystem::create_directories(p.parent_path(), ec);
    std::ofstream ofs(p, std::ios::binary);
    ofs << "GGUF";
}

} // namespace

Q4_TEST(cli_resolve_model_path_with_roots_precedence) {
    TempDirGuard sandbox(L"roots");
    const std::filesystem::path cwd_dir = sandbox.dir / L"cwd";
    const std::filesystem::path home_dir = sandbox.dir / L"home";
    const std::filesystem::path repo_dir = sandbox.dir / L"repo";
    const std::filesystem::path bin_dir = repo_dir / L"bin";
    const std::filesystem::path build_rel_dir = repo_dir / L"build" / L"Release";

    std::error_code ec;
    std::filesystem::create_directories(cwd_dir, ec);
    std::filesystem::create_directories(home_dir, ec);
    std::filesystem::create_directories(bin_dir, ec);
    std::filesystem::create_directories(build_rel_dir, ec);

    CwdGuard cwd_guard(cwd_dir);
    const std::wstring rel = L"models\\q4_test_dummy.gguf";

    // 1. Unresolved relative path returns requested path unchanged.
    Q4_EXPECT_EQ(
        q4::resolve_model_path_with_roots(rel, home_dir.wstring(), build_rel_dir.wstring()),
        rel);

    // 2. <exe_dir>\..\..\<req> (build\Release\q4engine.exe -> repo\models\...)
    const std::filesystem::path repo_model = (repo_dir / L"models" / L"q4_test_dummy.gguf").lexically_normal();
    write_dummy_file(repo_model);
    Q4_EXPECT_EQ(
        q4::resolve_model_path_with_roots(rel, L"", build_rel_dir.wstring()),
        repo_model.wstring());

    // 3. <exe_dir>\..\<req> (bin\q4engine.exe -> repo\models\...)
    Q4_EXPECT_EQ(
        q4::resolve_model_path_with_roots(rel, L"", bin_dir.wstring()),
        repo_model.wstring());

    // 4. <exe_dir>\<req> beats <exe_dir>\..\<req>.
    const std::filesystem::path bin_model = (bin_dir / L"models" / L"q4_test_dummy.gguf").lexically_normal();
    write_dummy_file(bin_model);
    Q4_EXPECT_EQ(
        q4::resolve_model_path_with_roots(rel, L"", bin_dir.wstring()),
        bin_model.wstring());

    // 5. Q4ENGINE_HOME beats <exe_dir> (and handles trailing separator).
    const std::filesystem::path home_model = (home_dir / L"models" / L"q4_test_dummy.gguf").lexically_normal();
    write_dummy_file(home_model);
    Q4_EXPECT_EQ(
        q4::resolve_model_path_with_roots(rel, home_dir.wstring() + L"\\", bin_dir.wstring()),
        home_model.wstring());

    // 6. Existing CWD file beats Q4ENGINE_HOME and <exe_dir>.
    const std::filesystem::path cwd_model = cwd_dir / L"models" / L"q4_test_dummy.gguf";
    write_dummy_file(cwd_model);
    Q4_EXPECT_EQ(
        q4::resolve_model_path_with_roots(rel, home_dir.wstring(), bin_dir.wstring()),
        rel);

    // 7. Absolute path is returned unchanged without probing roots.
    const std::wstring abs_missing = (sandbox.dir / L"nonexistent" / L"abs.gguf").wstring();
    Q4_EXPECT_EQ(
        q4::resolve_model_path_with_roots(abs_missing, home_dir.wstring(), bin_dir.wstring()),
        abs_missing);

    // 8. Live resolve_model_path reads %Q4ENGINE_HOME% when absent from CWD.
    std::filesystem::remove(cwd_model, ec);
    EnvVarGuard env_guard(L"Q4ENGINE_HOME", home_dir.wstring());
    Q4_EXPECT_EQ(q4::resolve_model_path(rel), home_model.wstring());
}

Q4_TEST(cli_derive_model_id_uses_downloaded_name) {
    Q4_EXPECT_EQ(
        q4::derive_model_id(L"models\\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf", "Qwen4-35B-A3B-Uncensored"),
        std::string("Qwen4-35B-A3B-Uncensored-AD-IQ2_XS"));
    Q4_EXPECT_EQ(
        q4::derive_model_id(L"models/Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf", ""),
        std::string("Qwen4-35B-A3B-Uncensored-AD-IQ3_S"));
    Q4_EXPECT_EQ(
        q4::derive_model_id(L"", "Qwen4-35B-A3B-Uncensored"),
        std::string("Qwen4-35B-A3B-Uncensored"));
    Q4_EXPECT_EQ(
        q4::derive_model_id(L"", ""),
        std::string("Qwen4-35B-A3B-Uncensored"));
}

int main() {
    return q4test::run_all();
}
