#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
