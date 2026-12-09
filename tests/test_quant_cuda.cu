#include "test_framework.h"
#include "core/iq_tables.h"
#include "core/status.h"
#include "core/types.h"
#include "kernels/cpu/quant_cpu.h"
#include "kernels/cuda/cuda_utils.cuh"
#include "kernels/cuda/quant_cuda.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
#include <vector>

namespace {

// Deterministic SplitMix64 PRNG for reproducible tests.
struct Rng {
    uint64_t state = 0x9E3779B97F4A7C15ULL;

    explicit Rng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }

    float next_uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

uint16_t fp32_to_fp16_round(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs_bits = bits & 0x7FFFFFFFu;
    if (abs_bits >= 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u | ((abs_bits > 0x7F800000u) ? 0x0200u : 0u));
    }
    const int exp = static_cast<int>(abs_bits >> 23) - 127 + 15;
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t mant = (abs_bits & 0x007FFFFFu) | 0x00800000u;
        const int shift = 14 - exp;
        uint32_t sub = mant >> shift;
        if ((mant >> (shift - 1)) & 1u) {
            sub += 1u;
        }
        return static_cast<uint16_t>(sign | sub);
    }
    const uint32_t mant = (abs_bits >> 13) & 0x03FFu;
    const uint32_t round_bit = (abs_bits >> 12) & 1u;
    uint32_t h = sign | (static_cast<uint32_t>(exp) << 10) | mant;
    h += round_bit;
    return static_cast<uint16_t>(h);
}

uint16_t fp32_to_bf16_trunc(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

void fill_random_bytes(Rng& rng, uint8_t* dst, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    }
}

std::vector<uint8_t> make_random_matrix(q4::GGMLType type, int rows, int cols, uint64_t seed, float scale = 0.25f) {
    Rng rng(seed);
    const size_t rb = q4::row_bytes(type, cols);
    std::vector<uint8_t> buf(static_cast<size_t>(rows) * rb, 0);

    for (int r = 0; r < rows; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * rb;
        switch (type) {
            case q4::GGMLType::F32: {
                auto* p = reinterpret_cast<float*>(row);
                for (int c = 0; c < cols; ++c) {
                    p[c] = rng.next_uniform(-scale, scale);
                }
                break;
            }
            case q4::GGMLType::F16: {
                auto* p = reinterpret_cast<uint16_t*>(row);
                for (int c = 0; c < cols; ++c) {
                    p[c] = fp32_to_fp16_round(rng.next_uniform(-scale, scale));
                }
                break;
            }
            case q4::GGMLType::BF16: {
                auto* p = reinterpret_cast<uint16_t*>(row);
                for (int c = 0; c < cols; ++c) {
                    p[c] = fp32_to_bf16_trunc(rng.next_uniform(-scale, scale));
                }
                break;
            }
            case q4::GGMLType::Q4_0: {
                const int nb = cols / 32;
                auto* b = reinterpret_cast<q4::BlockQ4_0*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.01f, 0.08f) * scale);
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                }
                break;
            }
            case q4::GGMLType::Q8_0: {
                const int nb = cols / 32;
                auto* b = reinterpret_cast<q4::BlockQ8_0*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.001f, 0.008f) * scale);
                    fill_random_bytes(rng, reinterpret_cast<uint8_t*>(b[i].qs), sizeof(b[i].qs));
                }
                break;
            }
            case q4::GGMLType::Q4_K: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockQ4_K*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    b[i].dmin = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                }
                break;
            }
            case q4::GGMLType::Q5_K: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockQ5_K*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    b[i].dmin = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                    fill_random_bytes(rng, b[i].qh, sizeof(b[i].qh));
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                }
                break;
            }
            case q4::GGMLType::Q6_K: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockQ6_K*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0001f, 0.0005f) * scale);
                    fill_random_bytes(rng, b[i].ql, sizeof(b[i].ql));
                    fill_random_bytes(rng, b[i].qh, sizeof(b[i].qh));
                    fill_random_bytes(rng, reinterpret_cast<uint8_t*>(b[i].scales), sizeof(b[i].scales));
                }
                break;
            }
            case q4::GGMLType::IQ2_XS: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ2_XS*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, reinterpret_cast<uint8_t*>(b[i].qs), sizeof(b[i].qs));
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                }
                break;
            }
            case q4::GGMLType::IQ2_S: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ2_S*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                    fill_random_bytes(rng, b[i].qh, sizeof(b[i].qh));
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                }
                break;
            }
            case q4::GGMLType::IQ3_XXS: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ3_XXS*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                }
                break;
            }
            case q4::GGMLType::IQ3_S: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ3_S*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0005f, 0.002f) * scale);
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                    fill_random_bytes(rng, b[i].qh, sizeof(b[i].qh));
                    fill_random_bytes(rng, b[i].signs, sizeof(b[i].signs));
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                }
                break;
            }
            case q4::GGMLType::IQ4_XS: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ4_XS*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0001f, 0.0005f) * scale);
                    b[i].scales_h = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
                    fill_random_bytes(rng, b[i].scales_l, sizeof(b[i].scales_l));
                    fill_random_bytes(rng, b[i].qs, sizeof(b[i].qs));
                }
                break;
            }
        }
    }
    return buf;
}

std::vector<float> make_random_vec(int n, uint64_t seed) {
    Rng rng(seed);
    std::vector<float> x(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
        x[static_cast<size_t>(i)] = rng.next_uniform(-1.0f, 1.0f);
    }
    return x;
}

const char* type_name(q4::GGMLType t) {
    switch (t) {
        case q4::GGMLType::F32: return "F32";
        case q4::GGMLType::F16: return "F16";
        case q4::GGMLType::BF16: return "BF16";
        case q4::GGMLType::Q4_0: return "Q4_0";
        case q4::GGMLType::Q8_0: return "Q8_0";
        case q4::GGMLType::Q4_K:    return "Q4_K";
        case q4::GGMLType::Q5_K:    return "Q5_K";
        case q4::GGMLType::Q6_K:    return "Q6_K";
        case q4::GGMLType::IQ2_XS:  return "IQ2_XS";
        case q4::GGMLType::IQ2_S:   return "IQ2_S";
        case q4::GGMLType::IQ3_XXS: return "IQ3_XXS";
        case q4::GGMLType::IQ3_S:   return "IQ3_S";
        case q4::GGMLType::IQ4_XS:  return "IQ4_XS";
        default: return "UNKNOWN";
    }
}

constexpr q4::GGMLType kAllTypes[] = {
    q4::GGMLType::F32,
    q4::GGMLType::F16,
    q4::GGMLType::BF16,
    q4::GGMLType::Q4_0,
    q4::GGMLType::Q8_0,
    q4::GGMLType::Q4_K,
    q4::GGMLType::Q5_K,
    q4::GGMLType::Q6_K,
    q4::GGMLType::IQ2_XS,
    q4::GGMLType::IQ2_S,
    q4::GGMLType::IQ3_XXS,
    q4::GGMLType::IQ3_S,
    q4::GGMLType::IQ4_XS,
};

#if defined(_MSC_VER)
__declspec(noinline)
#endif
q4::Status check_macro_with(cudaError_t err) {
    Q4_CUDA_CHECK(err);
    return q4::Status::ok();
}

void verify_parity(const std::vector<float>& got, const std::vector<float>& ref,
                   int rows, int n_tokens, float max_abs_tol, double min_cos_sim, const char* label) {
    Q4_EXPECT_EQ(got.size(), ref.size());
    Q4_EXPECT_EQ(got.size(), static_cast<size_t>(rows) * static_cast<size_t>(n_tokens));

    float max_abs = 0.0f;
    size_t worst_idx = 0;
    double dot = 0.0;
    double norm_got = 0.0;
    double norm_ref = 0.0;

    for (size_t i = 0; i < ref.size(); ++i) {
        Q4_EXPECT_TRUE(std::isfinite(got[i]));
        const float err = std::fabs(got[i] - ref[i]);
        if (err > max_abs) {
            max_abs = err;
            worst_idx = i;
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        dot += g * r;
        norm_got += g * g;
        norm_ref += r * r;
    }

    const double denom = std::sqrt(norm_got) * std::sqrt(norm_ref);
    const double cos_sim = (denom > 0.0) ? (dot / denom) : 1.0;

    if (max_abs >= max_abs_tol || cos_sim <= min_cos_sim) {
        std::fprintf(stderr,
                     "  [%s] worst idx=%zu got=%.7f ref=%.7f max_abs=%.3e (tol %.3e) cos_sim=%.8f (min %.8f)\n",
                     label, worst_idx, got[worst_idx], ref[worst_idx], max_abs, max_abs_tol, cos_sim, min_cos_sim);
    }
    Q4_EXPECT_TRUE(max_abs < max_abs_tol);
    Q4_EXPECT_TRUE(cos_sim > min_cos_sim);
}

void run_matrix_suite(q4::GGMLType t, int rows, int cols, int n_tokens, float add_scale,
                      q4::cuda::CudaContext& ctx, uint64_t seed_base) {
    const auto W = make_random_matrix(t, rows, cols, seed_base);
    const auto x = make_random_vec(n_tokens * cols, seed_base + 17ULL);
    const auto y0 = make_random_vec(n_tokens * rows, seed_base + 31ULL);

    const size_t rb = q4::row_bytes(t, cols);
    const size_t w_bytes = static_cast<size_t>(rows) * rb;
    const size_t x_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(rows) * sizeof(float);

    std::vector<float> ref_gemv(static_cast<size_t>(n_tokens) * static_cast<size_t>(rows), 0.0f);
    std::vector<float> ref_add(static_cast<size_t>(n_tokens) * static_cast<size_t>(rows), 0.0f);
    for (int tok = 0; tok < n_tokens; ++tok) {
        const float* x_tok = x.data() + static_cast<size_t>(tok) * static_cast<size_t>(cols);
        for (int r = 0; r < rows; ++r) {
            const size_t idx = static_cast<size_t>(tok) * static_cast<size_t>(rows) + static_cast<size_t>(r);
            const float dot = q4::cpu::dot_row_scalar(t, W.data() + static_cast<size_t>(r) * rb, x_tok, cols);
            ref_gemv[idx] = dot;
            ref_add[idx] = y0[idx] + add_scale * dot;
        }
    }

    void* d_W = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    Q4_EXPECT_EQ(cudaMalloc(&d_W, w_bytes), cudaSuccess);
    Q4_EXPECT_EQ(cudaMalloc(&d_x, x_bytes), cudaSuccess);
    Q4_EXPECT_EQ(cudaMalloc(&d_y, y_bytes), cudaSuccess);

    Q4_EXPECT_EQ(cudaMemcpyAsync(d_W, W.data(), w_bytes, cudaMemcpyHostToDevice, ctx.compute_stream), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpyAsync(d_x, x.data(), x_bytes, cudaMemcpyHostToDevice, ctx.compute_stream), cudaSuccess);

    q4::cuda::gemv(t, d_W, rows, cols, d_x, d_y, n_tokens, ctx.compute_stream);
    Q4_EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<float> got_gemv(static_cast<size_t>(n_tokens) * static_cast<size_t>(rows), 0.0f);
    Q4_EXPECT_EQ(cudaMemcpyAsync(got_gemv.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, ctx.compute_stream), cudaSuccess);
    Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.compute_stream), cudaSuccess);

    char label[128];
    std::snprintf(label, sizeof(label), "gemv %s (%d x %d) n=%d", type_name(t), rows, cols, n_tokens);
    verify_parity(got_gemv, ref_gemv, rows, n_tokens, 1e-3f, 0.99999, label);

    Q4_EXPECT_EQ(cudaMemcpyAsync(d_y, y0.data(), y_bytes, cudaMemcpyHostToDevice, ctx.compute_stream), cudaSuccess);
    q4::cuda::gemv_add(t, d_W, rows, cols, d_x, d_y, add_scale, n_tokens, ctx.compute_stream);
    Q4_EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<float> got_add(static_cast<size_t>(n_tokens) * static_cast<size_t>(rows), 0.0f);
    Q4_EXPECT_EQ(cudaMemcpyAsync(got_add.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, ctx.compute_stream), cudaSuccess);
    Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.compute_stream), cudaSuccess);

    std::snprintf(label, sizeof(label), "gemv_add %s (%d x %d) n=%d", type_name(t), rows, cols, n_tokens);
    verify_parity(got_add, ref_add, rows, n_tokens, 1e-3f, 0.99999, label);

    Q4_EXPECT_EQ(cudaFree(d_W), cudaSuccess);
    Q4_EXPECT_EQ(cudaFree(d_x), cudaSuccess);
    Q4_EXPECT_EQ(cudaFree(d_y), cudaSuccess);
}

void run_two_byte_aligned_suite(q4::GGMLType t, int rows, int cols, int n_tokens,
                                q4::cuda::CudaContext& ctx, uint64_t seed) {
    const auto W = make_random_matrix(t, rows, cols, seed);
    const auto x = make_random_vec(n_tokens * cols, seed + 17ULL);
    const size_t rb = q4::row_bytes(t, cols);
    const size_t w_bytes = static_cast<size_t>(rows) * rb;
    const size_t x_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(cols) * sizeof(float);
    const size_t y_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(rows) * sizeof(float);

    std::vector<float> ref(static_cast<size_t>(n_tokens) * static_cast<size_t>(rows), 0.0f);
    for (int tok = 0; tok < n_tokens; ++tok) {
        const float* x_tok = x.data() + static_cast<size_t>(tok) * static_cast<size_t>(cols);
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<size_t>(tok) * static_cast<size_t>(rows) + static_cast<size_t>(r)] =
                q4::cpu::dot_row_scalar(t, W.data() + static_cast<size_t>(r) * rb, x_tok, cols);
        }
    }

    uint8_t* d_W_raw = nullptr;
    float* d_x = nullptr;
    float* d_y = nullptr;
    Q4_EXPECT_EQ(cudaMalloc(&d_W_raw, w_bytes + 2u), cudaSuccess);
    Q4_EXPECT_EQ(cudaMalloc(&d_x, x_bytes), cudaSuccess);
    Q4_EXPECT_EQ(cudaMalloc(&d_y, y_bytes), cudaSuccess);

    void* d_W = d_W_raw + 2; // Deliberately 2-byte aligned (addr % 4 == 2).
    Q4_EXPECT_EQ(cudaMemcpyAsync(d_W, W.data(), w_bytes, cudaMemcpyHostToDevice, ctx.compute_stream), cudaSuccess);
    Q4_EXPECT_EQ(cudaMemcpyAsync(d_x, x.data(), x_bytes, cudaMemcpyHostToDevice, ctx.compute_stream), cudaSuccess);

    q4::cuda::gemv(t, d_W, rows, cols, d_x, d_y, n_tokens, ctx.compute_stream);
    Q4_EXPECT_EQ(cudaGetLastError(), cudaSuccess);

    std::vector<float> got(static_cast<size_t>(n_tokens) * static_cast<size_t>(rows), 0.0f);
    Q4_EXPECT_EQ(cudaMemcpyAsync(got.data(), d_y, y_bytes, cudaMemcpyDeviceToHost, ctx.compute_stream), cudaSuccess);
    Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.compute_stream), cudaSuccess);

    char label[128];
    std::snprintf(label, sizeof(label), "gemv_2byte_align %s (%d x %d) n=%d", type_name(t), rows, cols, n_tokens);
    verify_parity(got, ref, rows, n_tokens, 1e-3f, 0.99999, label);

    Q4_EXPECT_EQ(cudaFree(d_W_raw), cudaSuccess);
    Q4_EXPECT_EQ(cudaFree(d_x), cudaSuccess);
    Q4_EXPECT_EQ(cudaFree(d_y), cudaSuccess);
}

} // namespace

Q4_TEST(cuda_utils_check_and_context_lifecycle) {
    static_assert(!std::is_copy_constructible_v<q4::cuda::CudaContext>, "CudaContext must not be copy constructible");
    static_assert(!std::is_copy_assignable_v<q4::cuda::CudaContext>, "CudaContext must not be copy assignable");
    static_assert(std::is_move_constructible_v<q4::cuda::CudaContext>, "CudaContext must be move constructible");
    static_assert(std::is_move_assignable_v<q4::cuda::CudaContext>, "CudaContext must be move assignable");

    Q4_EXPECT_TRUE(check_macro_with(cudaSuccess).is_ok());
    const q4::Status err = check_macro_with(cudaErrorInvalidValue);
    Q4_EXPECT_TRUE(!err.is_ok());
    Q4_EXPECT_TRUE(err.message().find("test_quant_cuda.cu:") != std::string::npos);
    Q4_EXPECT_TRUE(err.message().find(cudaGetErrorString(cudaErrorInvalidValue)) != std::string::npos);

    q4::cuda::CudaContext ctx;
    Q4_EXPECT_TRUE(ctx.init(16ULL * 1024ULL * 1024ULL).is_ok());
    Q4_EXPECT_TRUE(ctx.compute_stream != nullptr);
    Q4_EXPECT_TRUE(ctx.copy_stream != nullptr);
    Q4_EXPECT_TRUE(ctx.router_done_event != nullptr);
    Q4_EXPECT_TRUE(ctx.pinned_mailbox != nullptr);
    Q4_EXPECT_EQ(ctx.pinned_mailbox_bytes, 16ULL * 1024ULL * 1024ULL);

    // Move construction and move assignment transfer ownership cleanly.
    q4::cuda::CudaContext moved(std::move(ctx));
    Q4_EXPECT_TRUE(ctx.compute_stream == nullptr);
    Q4_EXPECT_TRUE(ctx.copy_stream == nullptr);
    Q4_EXPECT_TRUE(ctx.router_done_event == nullptr);
    Q4_EXPECT_TRUE(ctx.pinned_mailbox == nullptr);
    Q4_EXPECT_EQ(ctx.pinned_mailbox_bytes, size_t(0));
    Q4_EXPECT_TRUE(moved.compute_stream != nullptr);
    Q4_EXPECT_TRUE(moved.pinned_mailbox != nullptr);

    q4::cuda::CudaContext assigned;
    assigned = std::move(moved);
    Q4_EXPECT_TRUE(moved.compute_stream == nullptr);
    Q4_EXPECT_TRUE(moved.pinned_mailbox == nullptr);
    Q4_EXPECT_TRUE(assigned.compute_stream != nullptr);
    Q4_EXPECT_TRUE(assigned.pinned_mailbox != nullptr);

    // Enforce the 64 MiB hard cap on cudaHostAlloc.
    q4::cuda::CudaContext too_big;
    const q4::Status cap_err = too_big.init(65ULL * 1024ULL * 1024ULL);
    Q4_EXPECT_TRUE(!cap_err.is_ok());
    Q4_EXPECT_TRUE(too_big.pinned_mailbox == nullptr);
    Q4_EXPECT_EQ(too_big.pinned_mailbox_bytes, size_t(0));

    assigned.destroy();
    assigned.destroy(); // idempotent
    Q4_EXPECT_TRUE(assigned.compute_stream == nullptr);
    Q4_EXPECT_TRUE(assigned.copy_stream == nullptr);
    Q4_EXPECT_TRUE(assigned.router_done_event == nullptr);
    Q4_EXPECT_TRUE(assigned.pinned_mailbox == nullptr);
}

Q4_TEST(init_device_tables_idempotent) {
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());
}

Q4_TEST(gemv_and_add_all_13_types_512x2048_and_2048x512) {
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());
    q4::cuda::CudaContext ctx;
    Q4_EXPECT_TRUE(ctx.init(1024ULL * 1024ULL).is_ok());

    const int shapes[2][2] = {{512, 2048}, {2048, 512}};
    const int token_counts[2] = {1, 8};

    uint64_t seed = 1000ULL;
    for (int s = 0; s < 2; ++s) {
        const int rows = shapes[s][0];
        const int cols = shapes[s][1];
        for (int tc = 0; tc < 2; ++tc) {
            const int n_tokens = token_counts[tc];
            for (auto t : kAllTypes) {
                seed += 137ULL;
                const float scale = (tc == 0) ? 0.75f : -0.5f;
                run_matrix_suite(t, rows, cols, n_tokens, scale, ctx, seed);
            }
        }
    }
}

Q4_TEST(gemv_decode_2_to_4_and_chunked_prefill_to_64_and_edge_shapes) {
    Q4_EXPECT_TRUE(q4::cuda::init_device_tables().is_ok());
    q4::cuda::CudaContext ctx;
    Q4_EXPECT_TRUE(ctx.init(1024ULL * 1024ULL).is_ok());

    // Multi-token decode (n=3) and chunked prefill (n=13, 32, 64) on odd row counts.
    run_matrix_suite(q4::GGMLType::IQ3_S, 67, 512, 3, 1.25f, ctx, 41001ULL);
    run_matrix_suite(q4::GGMLType::IQ4_XS, 67, 512, 13, 0.5f, ctx, 42001ULL);
    run_matrix_suite(q4::GGMLType::Q4_K, 65, 512, 32, -0.25f, ctx, 43001ULL);
    run_matrix_suite(q4::GGMLType::Q8_0, 65, 512, 64, 0.8f, ctx, 44001ULL);
    run_matrix_suite(q4::GGMLType::Q5_K, 67, 512, 3, -0.75f, ctx, 44101ULL);
    run_matrix_suite(q4::GGMLType::Q6_K, 67, 512, 13, 0.65f, ctx, 44201ULL);
    run_matrix_suite(q4::GGMLType::IQ2_XS, 67, 512, 64, -0.5f, ctx, 44301ULL);
    run_matrix_suite(q4::GGMLType::IQ2_S, 65, 512, 4, 0.9f, ctx, 44401ULL);
    run_matrix_suite(q4::GGMLType::IQ3_XXS, 69, 512, 17, -1.1f, ctx, 44501ULL);

    // Smaller valid block-aligned column sizes (non-multiple of 256 for F32/F16/BF16/Q4_0/Q8_0),
    // and cols=256 (nb=1) to exercise 2-byte aligned odd-row strides (Q6_K=210B, IQ2_XS=74B,
    // IQ3_XXS=98B, IQ2_S=82B).
    run_matrix_suite(q4::GGMLType::F32, 17, 37, 5, 1.0f, ctx, 45001ULL);
    run_matrix_suite(q4::GGMLType::F16, 17, 37, 5, 1.0f, ctx, 45101ULL);
    run_matrix_suite(q4::GGMLType::BF16, 17, 37, 5, 1.0f, ctx, 45201ULL);
    run_matrix_suite(q4::GGMLType::Q4_0, 17, 32, 4, 0.6f, ctx, 45251ULL);
    run_matrix_suite(q4::GGMLType::Q4_0, 19, 128, 4, 0.6f, ctx, 45301ULL);
    run_matrix_suite(q4::GGMLType::Q8_0, 19, 32, 4, 0.6f, ctx, 45401ULL);
    run_matrix_suite(q4::GGMLType::Q4_K, 17, 256, 3, 1.0f, ctx, 45501ULL);
    run_matrix_suite(q4::GGMLType::Q5_K, 17, 256, 3, 1.0f, ctx, 45551ULL);
    run_matrix_suite(q4::GGMLType::Q6_K, 17, 256, 3, 1.0f, ctx, 45581ULL);
    run_matrix_suite(q4::GGMLType::IQ2_XS, 17, 256, 3, 1.0f, ctx, 45591ULL);
    run_matrix_suite(q4::GGMLType::IQ2_S, 17, 256, 3, 1.0f, ctx, 45595ULL);
    run_matrix_suite(q4::GGMLType::IQ3_XXS, 17, 256, 3, 1.0f, ctx, 45599ULL);
    run_matrix_suite(q4::GGMLType::IQ3_S, 17, 256, 3, 1.0f, ctx, 45601ULL);
    run_matrix_suite(q4::GGMLType::IQ4_XS, 17, 256, 3, 1.0f, ctx, 45701ULL);
    run_matrix_suite(q4::GGMLType::IQ3_S, 1, 256, 1, 1.0f, ctx, 45801ULL);
    run_matrix_suite(q4::GGMLType::IQ2_XS, 1, 256, 1, 1.0f, ctx, 45851ULL);

    // Explicitly 2-byte aligned base + odd-row strides for all 2-mod-4 byte row types.
    run_two_byte_aligned_suite(q4::GGMLType::Q6_K, 17, 256, 5, ctx, 46001ULL);
    run_two_byte_aligned_suite(q4::GGMLType::IQ2_XS, 17, 256, 5, ctx, 46101ULL);
    run_two_byte_aligned_suite(q4::GGMLType::IQ2_S, 17, 256, 5, ctx, 46201ULL);
    run_two_byte_aligned_suite(q4::GGMLType::IQ3_XXS, 17, 256, 5, ctx, 46301ULL);
    run_two_byte_aligned_suite(q4::GGMLType::IQ3_S, 17, 256, 5, ctx, 46401ULL);

    // Zero/null edge cases must be safe no-ops.
    float* d_dummy = nullptr;
    Q4_EXPECT_EQ(cudaMalloc(&d_dummy, sizeof(float)), cudaSuccess);
    const float sentinel = 42.0f;
    Q4_EXPECT_EQ(cudaMemcpy(d_dummy, &sentinel, sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    q4::cuda::gemv(q4::GGMLType::F32, nullptr, 0, 32, nullptr, d_dummy, 1, ctx.compute_stream);
    q4::cuda::gemv_add(q4::GGMLType::F32, nullptr, 4, 32, nullptr, d_dummy, 1.0f, 0, ctx.compute_stream);
    Q4_EXPECT_EQ(cudaStreamSynchronize(ctx.compute_stream), cudaSuccess);
    float after = 0.0f;
    Q4_EXPECT_EQ(cudaMemcpy(&after, d_dummy, sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
    Q4_EXPECT_EQ(after, sentinel);
    Q4_EXPECT_EQ(cudaFree(d_dummy), cudaSuccess);
}

int main() {
    return q4test::run_all();
}
