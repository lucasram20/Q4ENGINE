#pragma once
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>

namespace q4test {
struct Case {
    std::string name;
    std::function<void()> fn;
};

inline std::vector<Case>& registry() {
    static std::vector<Case> r;
    return r;
}

inline int& failures() {
    static int f = 0;
    return f;
}

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) {
        registry().push_back({name, std::move(fn)});
    }
};

inline int run_all() {
    int passed = 0;
    for (const auto& c : registry()) {
        int before = failures();
        c.fn();
        if (failures() == before) {
            std::printf("[PASS] %s\n", c.name.c_str());
            ++passed;
        } else {
            std::printf("[FAIL] %s\n", c.name.c_str());
        }
    }
    std::printf("Summary: %d/%zu passed\n", passed, registry().size());
    return failures() == 0 ? 0 : 1;
}

inline std::wstring find_model_file(const std::wstring& filename) {
    if (filename.empty()) {
        return {};
    }
    namespace fs = std::filesystem;
    std::error_code ec;

    auto is_regular_model = [&](const fs::path& p) -> bool {
        return !p.empty() && fs::exists(p, ec) && !fs::is_directory(p, ec);
    };

    const DWORD env_len = ::GetEnvironmentVariableW(L"Q4ENGINE_HOME", nullptr, 0);
    if (env_len > 0) {
        std::wstring env_home(env_len, L'\0');
        const DWORD written = ::GetEnvironmentVariableW(L"Q4ENGINE_HOME", env_home.data(), env_len);
        if (written > 0 && written < env_len) {
            env_home.resize(written);
            const fs::path candidate = (fs::path(env_home) / L"models" / filename).lexically_normal();
            if (is_regular_model(candidate)) {
                return candidate.wstring();
            }
        }
    }

    static constexpr const wchar_t* kRelPrefixes[] = {
        L"models",
        L"..\\models",
        L"..\\..\\models",
        L"..\\..\\..\\models",
    };

    const fs::path cwd = fs::current_path(ec);
    if (!ec) {
        for (const wchar_t* prefix : kRelPrefixes) {
            const fs::path candidate = (cwd / prefix / filename).lexically_normal();
            if (is_regular_model(candidate)) {
                return candidate.wstring();
            }
        }
    }

    std::wstring exe_buf(MAX_PATH, L'\0');
    while (true) {
        const DWORD n = ::GetModuleFileNameW(nullptr, exe_buf.data(), static_cast<DWORD>(exe_buf.size()));
        if (n == 0) {
            exe_buf.clear();
            break;
        }
        if (n < exe_buf.size() - 1) {
            exe_buf.resize(n);
            break;
        }
        if (exe_buf.size() >= 32768) {
            exe_buf.clear();
            break;
        }
        exe_buf.resize(exe_buf.size() * 2);
    }
    if (!exe_buf.empty()) {
        const fs::path exe_dir = fs::path(exe_buf).parent_path();
        for (const wchar_t* prefix : kRelPrefixes) {
            const fs::path candidate = (exe_dir / prefix / filename).lexically_normal();
            if (is_regular_model(candidate)) {
                return candidate.wstring();
            }
        }
    }

    return {};
}
} // namespace q4test

#define Q4_TEST(name) \
    static void test_fn_##name(); \
    static q4test::Registrar reg_##name(#name, test_fn_##name); \
    static void test_fn_##name()

#define Q4_EXPECT_EQ(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (!(_a == _b)) { \
        std::fprintf(stderr, "  %s:%d: EXPECT_EQ failed\n", __FILE__, __LINE__); \
        ++q4test::failures(); \
    } \
} while (0)

#define Q4_EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "  %s:%d: EXPECT_TRUE failed: %s\n", __FILE__, __LINE__, #cond); \
        ++q4test::failures(); \
    } \
} while (0)

#define Q4_EXPECT_NEAR(a, b, tol) do { \
    double _d = std::fabs(static_cast<double>(a) - static_cast<double>(b)); \
    if (_d > static_cast<double>(tol) || std::isnan(_d)) { \
        std::fprintf(stderr, "  %s:%d: EXPECT_NEAR failed: got %.6f expected %.6f (tol %.6f)\n", \
                     __FILE__, __LINE__, static_cast<double>(a), static_cast<double>(b), static_cast<double>(tol)); \
        ++q4test::failures(); \
    } \
} while (0)
