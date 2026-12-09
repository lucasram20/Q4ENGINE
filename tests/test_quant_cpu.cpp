#include "test_framework.h"
#include "core/iq_tables.h"
#include "core/thread_pool.h"
#include "core/types.h"
#include "kernels/cpu/quant_avx512.h"
#include "kernels/cpu/quant_cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.0003f, 0.001f) * scale);
                    b[i].dmin = fp32_to_fp16_round(rng.next_uniform(0.0003f, 0.001f) * scale);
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
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.001f, 0.005f) * scale);
                    for (int j = 0; j < 32; ++j) {
                        b[i].qs[j] = static_cast<uint16_t>(rng.next_u32() & 0xFFFFu);
                    }
                    fill_random_bytes(rng, b[i].scales, sizeof(b[i].scales));
                }
                break;
            }
            case q4::GGMLType::IQ2_S: {
                const int nb = cols / 256;
                auto* b = reinterpret_cast<q4::BlockIQ2_S*>(row);
                for (int i = 0; i < nb; ++i) {
                    b[i].d = fp32_to_fp16_round(rng.next_uniform(0.001f, 0.005f) * scale);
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

float silu_ref(float v) {
    if (v < -88.0f) {
        return 0.0f;
    }
    return static_cast<float>(static_cast<double>(v) / (1.0 + std::exp(-static_cast<double>(v))));
}

void ref_get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

void verify_close_vectors(const std::vector<float>& got, const std::vector<float>& ref,
                          float max_abs_tol, float max_rel_tol, const char* label) {
    Q4_EXPECT_EQ(got.size(), ref.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t worst_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        Q4_EXPECT_TRUE(std::isfinite(got[i]));
        const float abs_err = std::fabs(got[i] - ref[i]);
        if (abs_err > max_abs) {
            max_abs = abs_err;
            worst_idx = i;
        }
        const float denom = std::fabs(ref[i]);
        if (denom > 0.5f) {
            const float rel_err = abs_err / denom;
            if (rel_err > max_rel) {
                max_rel = rel_err;
            }
        }
    }
    if (max_abs >= max_abs_tol || max_rel >= max_rel_tol) {
        std::fprintf(stderr,
                     "  [%s] worst idx=%zu got=%.7f ref=%.7f max_abs=%.3e (tol %.3e) max_rel=%.3e (tol %.3e)\n",
                     label, worst_idx, got[worst_idx], ref[worst_idx], max_abs, max_abs_tol, max_rel, max_rel_tol);
    }
    Q4_EXPECT_TRUE(max_abs < max_abs_tol);
    Q4_EXPECT_TRUE(max_rel < max_rel_tol);
}

double compute_cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0;
    double na = 0.0;
    double nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(a[i]);
        const double vb = static_cast<double>(b[i]);
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
    }
    if (na <= 0.0 || nb <= 0.0) {
        return (na == nb) ? 1.0 : 0.0;
    }
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

void verify_vnni_parity(const std::vector<float>& got, const std::vector<float>& ref,
                        float max_abs_tol, float max_rel_tol, double min_cos_sim, const char* label) {
    Q4_EXPECT_EQ(got.size(), ref.size());
    float max_abs = 0.0f;
    float max_rel = 0.0f;
    size_t worst_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        Q4_EXPECT_TRUE(std::isfinite(got[i]));
        const float abs_err = std::fabs(got[i] - ref[i]);
        if (abs_err > max_abs) {
            max_abs = abs_err;
            worst_idx = i;
        }
        const float denom = std::fabs(ref[i]);
        if (denom > 0.5f) {
            const float rel_err = abs_err / denom;
            if (rel_err > max_rel) {
                max_rel = rel_err;
            }
        }
    }
    const double cos_sim = compute_cosine_sim(got, ref);
    if (max_abs >= max_abs_tol || max_rel >= max_rel_tol || cos_sim <= min_cos_sim) {
        std::fprintf(stderr,
                     "  [%s] worst idx=%zu got=%.7f ref=%.7f max_abs=%.3e (tol %.3e) max_rel=%.3e (tol %.3e) cos=%.7f\n",
                     label, worst_idx, got[worst_idx], ref[worst_idx],
                     max_abs, max_abs_tol, max_rel, max_rel_tol, cos_sim);
    }
    Q4_EXPECT_TRUE(max_abs < max_abs_tol);
    Q4_EXPECT_TRUE(max_rel < max_rel_tol);
    Q4_EXPECT_TRUE(cos_sim > min_cos_sim);
}

bool is_vnni_type(q4::GGMLType t) {
    return t == q4::GGMLType::Q8_0 || t == q4::GGMLType::Q4_K ||
           t == q4::GGMLType::Q5_K || t == q4::GGMLType::Q6_K ||
           t == q4::GGMLType::IQ2_XS || t == q4::GGMLType::IQ2_S ||
           t == q4::GGMLType::IQ3_XXS || t == q4::GGMLType::IQ3_S ||
           t == q4::GGMLType::IQ4_XS;
}

std::vector<float> dequant_q8_k_vec(const float* x, int cols) {
    const int nb = (cols + 255) / 256;
    std::vector<q4::cpu::BlockQ8_K> blks(static_cast<size_t>(nb));
    q4::cpu::quantize_row_q8_k(x, blks.data(), cols);
    std::vector<float> out(static_cast<size_t>(cols), 0.0f);
    for (int i = 0; i < cols; ++i) {
        const auto& b = blks[static_cast<size_t>(i / 256)];
        out[static_cast<size_t>(i)] = b.d * static_cast<float>(b.qs[i % 256]);
    }
    return out;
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

} // namespace

Q4_TEST(dequant_q4_0_128_bit_exact) {
    std::vector<q4::BlockQ4_0> blocks(4);
    for (int b = 0; b < 4; ++b) {
        blocks[static_cast<size_t>(b)].d = fp32_to_fp16_round((b == 2) ? -0.25f : (0.125f * (b + 1)));
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = static_cast<uint8_t>((j + b * 3) & 0x0F);
            const uint8_t hi = static_cast<uint8_t>((15 - j + b) & 0x0F);
            blocks[static_cast<size_t>(b)].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    std::vector<float> got(128, 0.0f);
    std::vector<float> expected(128, 0.0f);
    q4::cpu::dequant_row(q4::GGMLType::Q4_0, blocks.data(), got.data(), 128);

    for (int b = 0; b < 4; ++b) {
        const float d = q4::fp16_to_fp32(blocks[static_cast<size_t>(b)].d);
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = blocks[static_cast<size_t>(b)].qs[j];
            const int x0 = static_cast<int>(byte & 0x0F) - 8;
            const int x1 = static_cast<int>(byte >> 4) - 8;
            expected[static_cast<size_t>(b * 32 + j + 0)] = static_cast<float>(x0) * d;
            expected[static_cast<size_t>(b * 32 + j + 16)] = static_cast<float>(x1) * d;
        }
    }

    Q4_EXPECT_EQ(std::memcmp(got.data(), expected.data(), 128 * sizeof(float)), 0);
}

Q4_TEST(dequant_all_8_formats_exact_ggml_formulas) {
    // 1. F32, F16, BF16 (including non-multiple-of-16 length = 19)
    {
        const auto f32_bytes = make_random_matrix(q4::GGMLType::F32, 1, 19, 101);
        std::vector<float> out(19, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::F32, f32_bytes.data(), out.data(), 19);
        Q4_EXPECT_EQ(std::memcmp(out.data(), f32_bytes.data(), 19 * sizeof(float)), 0);

        const auto f16_bytes = make_random_matrix(q4::GGMLType::F16, 1, 19, 102);
        q4::cpu::dequant_row(q4::GGMLType::F16, f16_bytes.data(), out.data(), 19);
        const auto* h16 = reinterpret_cast<const uint16_t*>(f16_bytes.data());
        for (int i = 0; i < 19; ++i) {
            Q4_EXPECT_EQ(out[static_cast<size_t>(i)], q4::fp16_to_fp32(h16[i]));
        }

        const auto bf16_bytes = make_random_matrix(q4::GGMLType::BF16, 1, 19, 103);
        q4::cpu::dequant_row(q4::GGMLType::BF16, bf16_bytes.data(), out.data(), 19);
        const auto* b16 = reinterpret_cast<const uint16_t*>(bf16_bytes.data());
        for (int i = 0; i < 19; ++i) {
            Q4_EXPECT_EQ(out[static_cast<size_t>(i)], q4::bf16_to_fp32(b16[i]));
        }
    }

    // 2. Q8_0 (256 cols)
    {
        const auto raw = make_random_matrix(q4::GGMLType::Q8_0, 1, 256, 201);
        std::vector<float> out(256, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::Q8_0, raw.data(), out.data(), 256);
        const auto* blks = reinterpret_cast<const q4::BlockQ8_0*>(raw.data());
        for (int b = 0; b < 8; ++b) {
            const float d = q4::fp16_to_fp32(blks[b].d);
            for (int j = 0; j < 32; ++j) {
                Q4_EXPECT_EQ(out[static_cast<size_t>(b * 32 + j)], static_cast<float>(blks[b].qs[j]) * d);
            }
        }
    }

    // 3. Q4_K (512 cols: exercises both j < 4 and j >= 4 scale/min unpacking)
    {
        const auto raw = make_random_matrix(q4::GGMLType::Q4_K, 1, 512, 301);
        std::vector<float> out(512, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::Q4_K, raw.data(), out.data(), 512);
        const auto* blks = reinterpret_cast<const q4::BlockQ4_K*>(raw.data());
        for (int b = 0; b < 2; ++b) {
            const float d = q4::fp16_to_fp32(blks[b].d);
            const float dmin = q4::fp16_to_fp32(blks[b].dmin);
            const uint8_t* q = blks[b].qs;
            int out_idx = b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1 = 0, m1_u = 0, sc2 = 0, m2_u = 0;
                ref_get_scale_min_k4(is + 0, blks[b].scales, &sc1, &m1_u);
                ref_get_scale_min_k4(is + 1, blks[b].scales, &sc2, &m2_u);
                const float d1 = d * sc1;
                const float m1 = dmin * m1_u;
                const float d2 = d * sc2;
                const float m2 = dmin * m2_u;
                for (int l = 0; l < 32; ++l) {
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + l)], d1 * static_cast<float>(q[l] & 0x0Fu) - m1);
                }
                for (int l = 0; l < 32; ++l) {
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + 32 + l)], d2 * static_cast<float>(q[l] >> 4) - m2);
                }
                out_idx += 64;
                q += 32;
                is += 2;
            }
        }
    }

    // 4. IQ3_S (256 cols: verifies qh 9th bit, signs byte bit-order, and 1 + 2*s sub-scales)
    {
        q4::BlockIQ3_S blk{};
        blk.d = fp32_to_fp16_round(0.0625f);
        for (int i = 0; i < 64; ++i) {
            blk.qs[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
        }
        for (int i = 0; i < 8; ++i) {
            blk.qh[i] = static_cast<uint8_t>(0xA5u ^ (i * 29));
        }
        for (int i = 0; i < 32; ++i) {
            blk.signs[i] = static_cast<uint8_t>(0x5Au + i * 7);
        }
        for (int i = 0; i < 4; ++i) {
            blk.scales[i] = static_cast<uint8_t>((i & 0xF) | (((15 - i) & 0xF) << 4));
        }

        std::vector<float> out(256, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::IQ3_S, &blk, out.data(), 256);

        const float d = q4::fp16_to_fp32(blk.d);
        const uint8_t* qs = blk.qs;
        const uint8_t* qh = blk.qh;
        const uint8_t* signs = blk.signs;
        int idx = 0;
        for (int ib32 = 0; ib32 < 8; ib32 += 2) {
            const float db1 = d * static_cast<float>(1 + 2 * (blk.scales[ib32 / 2] & 0x0Fu));
            const float db2 = d * static_cast<float>(1 + 2 * (blk.scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = q4::kIQ3SGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = q4::kIQ3SGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u)];
                for (int j = 0; j < 4; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    const float s1 = (signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f;
                    const float s2 = (signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f;
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 0)], db1 * m1 * s1);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 4)], db1 * m2 * s2);
                }
                idx += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint32_t g1 = q4::kIQ3SGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u)];
                const uint32_t g2 = q4::kIQ3SGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u)];
                for (int j = 0; j < 4; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    const float s1 = (signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f;
                    const float s2 = (signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f;
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 0)], db2 * m1 * s1);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 4)], db2 * m2 * s2);
                }
                idx += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }

    // 5. IQ4_XS (256 cols: verifies scales_l/scales_h 6-bit (ls - 32) and kIQ4NLValues[16])
    {
        q4::BlockIQ4_XS blk{};
        blk.d = fp32_to_fp16_round(0.03125f);
        // Pick ls values covering 0 (-32), 32 (0), 63 (+31) across all 8 sub-blocks.
        const int ls_vals[8] = {0, 15, 31, 32, 33, 47, 63, 7};
        blk.scales_h = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ls_vals[ib];
            blk.scales_l[ib / 2] |= static_cast<uint8_t>((ls & 0xF) << (4 * (ib % 2)));
            blk.scales_h |= static_cast<uint16_t>(((ls >> 4) & 3) << (2 * ib));
        }
        for (int i = 0; i < 128; ++i) {
            blk.qs[i] = static_cast<uint8_t>((i & 0x0F) | (((15 - i) & 0x0F) << 4));
        }

        std::vector<float> out(256, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::IQ4_XS, &blk, out.data(), 256);

        const float d = q4::fp16_to_fp32(blk.d);
        const uint8_t* qs = blk.qs;
        int idx = 0;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                           (((blk.scales_h >> (2 * ib)) & 3) << 4);
            Q4_EXPECT_EQ(ls, ls_vals[ib]);
            const float dl = d * static_cast<float>(ls - 32);
            for (int j = 0; j < 16; ++j) {
                Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 0)],
                             dl * static_cast<float>(q4::kIQ4NLValues[qs[j] & 0x0Fu]));
                Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 16)],
                             dl * static_cast<float>(q4::kIQ4NLValues[qs[j] >> 4]));
            }
            idx += 32;
            qs += 16;
        }
    }
}

Q4_TEST(dequant_v12_5_formats_exact_ggml_formulas) {
    // 1. Q5_K (512 cols: verifies get_scale_min_k4 and qh high bit u1/u2 progression)
    {
        const auto raw = make_random_matrix(q4::GGMLType::Q5_K, 1, 512, 1301);
        std::vector<float> out(512, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::Q5_K, raw.data(), out.data(), 512);
        const auto* blks = reinterpret_cast<const q4::BlockQ5_K*>(raw.data());
        for (int b = 0; b < 2; ++b) {
            const float d = q4::fp16_to_fp32(blks[b].d);
            const float dmin = q4::fp16_to_fp32(blks[b].dmin);
            const uint8_t* ql = blks[b].qs;
            const uint8_t* qh = blks[b].qh;
            int out_idx = b * 256;
            int is = 0;
            uint8_t u1 = 1;
            uint8_t u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc1 = 0, m1_u = 0, sc2 = 0, m2_u = 0;
                ref_get_scale_min_k4(is + 0, blks[b].scales, &sc1, &m1_u);
                ref_get_scale_min_k4(is + 1, blks[b].scales, &sc2, &m2_u);
                const float d1 = d * sc1;
                const float m1 = dmin * m1_u;
                const float d2 = d * sc2;
                const float m2 = dmin * m2_u;
                for (int l = 0; l < 32; ++l) {
                    const int q = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + l)], d1 * static_cast<float>(q) - m1);
                }
                for (int l = 0; l < 32; ++l) {
                    const int q = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + 32 + l)], d2 * static_cast<float>(q) - m2);
                }
                out_idx += 64;
                ql += 32;
                is += 2;
                u1 = static_cast<uint8_t>(u1 << 2);
                u2 = static_cast<uint8_t>(u2 << 2);
            }
        }
    }

    // 2. Q6_K (512 cols: verifies signed int8 scales, ql/qh interleaving, and -32 offset)
    {
        const auto raw = make_random_matrix(q4::GGMLType::Q6_K, 1, 512, 1401);
        std::vector<float> out(512, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::Q6_K, raw.data(), out.data(), 512);
        const auto* blks = reinterpret_cast<const q4::BlockQ6_K*>(raw.data());
        for (int b = 0; b < 2; ++b) {
            const float d = q4::fp16_to_fp32(blks[b].d);
            const uint8_t* ql = blks[b].ql;
            const uint8_t* qh = blks[b].qh;
            const int8_t* sc = blks[b].scales;
            int out_idx = b * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + l + 0)], d * sc[is + 0] * q1);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + l + 32)], d * sc[is + 2] * q2);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + l + 64)], d * sc[is + 4] * q3);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(out_idx + l + 96)], d * sc[is + 6] * q4);
                }
                out_idx += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    }

    // 3. IQ2_XS (256 cols: verifies 9-bit grid, 7-bit kSignsIQ2XS, and (0.5 + sc)*0.25 multiplier)
    {
        q4::BlockIQ2_XS blk{};
        blk.d = fp32_to_fp16_round(0.0625f);
        for (int i = 0; i < 32; ++i) {
            blk.qs[i] = static_cast<uint16_t>(((i * 19 + 7) & 511u) | (((i * 11 + 3) & 127u) << 9));
        }
        for (int i = 0; i < 8; ++i) {
            blk.scales[i] = static_cast<uint8_t>((i & 0xFu) | (((15 - i) & 0xFu) << 4));
        }
        std::vector<float> out(256, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::IQ2_XS, &blk, out.data(), 256);

        const float d = q4::fp16_to_fp32(blk.d);
        int idx = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db[2] = {
                d * (0.5f + static_cast<float>(blk.scales[ib32] & 0x0Fu)) * 0.25f,
                d * (0.5f + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25f,
            };
            for (int l = 0; l < 4; ++l) {
                const uint16_t q = blk.qs[4 * ib32 + l];
                const uint64_t g = q4::kIQ2XSGrid[q & 511u];
                const uint8_t sg = q4::kSignsIQ2XS[q >> 9];
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((g >> (8 * j)) & 0xFFu);
                    const float s = (sg & (1u << j)) ? -1.0f : 1.0f;
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j)], db[l / 2] * mag * s);
                }
                idx += 8;
            }
        }
    }

    // 4. IQ2_S (256 cols: verifies 10-bit qh|qs grid, qs[32..63] signs, and (0.5 + sc)*0.25 multiplier)
    {
        q4::BlockIQ2_S blk{};
        blk.d = fp32_to_fp16_round(0.0625f);
        for (int i = 0; i < 64; ++i) {
            blk.qs[i] = static_cast<uint8_t>((i * 41 + 13) & 0xFFu);
        }
        for (int i = 0; i < 8; ++i) {
            blk.qh[i] = static_cast<uint8_t>(0xB6u ^ (i * 23));
            blk.scales[i] = static_cast<uint8_t>(((i * 3) & 0xFu) | (((15 - i) & 0xFu) << 4));
        }
        std::vector<float> out(256, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::IQ2_S, &blk, out.data(), 256);

        const float d = q4::fp16_to_fp32(blk.d);
        const uint8_t* qs = blk.qs;
        const uint8_t* sg = blk.qs + 32;
        int idx = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            const float db[2] = {
                d * (0.5f + static_cast<float>(blk.scales[ib32] & 0x0Fu)) * 0.25f,
                d * (0.5f + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25f,
            };
            for (int l = 0; l < 4; ++l) {
                const uint32_t gidx = static_cast<uint32_t>(qs[l]) |
                                      ((static_cast<uint32_t>(blk.qh[ib32]) << (8 - 2 * l)) & 0x300u);
                const uint64_t g = q4::kIQ2SGrid[gidx];
                for (int j = 0; j < 8; ++j) {
                    const float mag = static_cast<float>((g >> (8 * j)) & 0xFFu);
                    const float s = (sg[l] & (1u << j)) ? -1.0f : 1.0f;
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j)], db[l / 2] * mag * s);
                }
                idx += 8;
            }
            qs += 4;
            sg += 4;
        }
    }

    // 5. IQ3_XXS (256 cols: verifies aux32 packed 4x7b signs + 4b scale and (0.5 + sc)*0.5 multiplier)
    {
        q4::BlockIQ3_XXS blk{};
        blk.d = fp32_to_fp16_round(0.03125f);
        for (int i = 0; i < 96; ++i) {
            blk.qs[i] = static_cast<uint8_t>((i * 53 + 17) & 0xFFu);
        }
        std::vector<float> out(256, 0.0f);
        q4::cpu::dequant_row(q4::GGMLType::IQ3_XXS, &blk, out.data(), 256);

        const float d = q4::fp16_to_fp32(blk.d);
        const uint8_t* qs = blk.qs;
        const uint8_t* gas = blk.qs + 64;
        int idx = 0;
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            uint32_t aux32 = 0;
            std::memcpy(&aux32, gas + 4 * ib32, sizeof(aux32));
            const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = q4::kSignsIQ2XS[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = q4::kIQ3XXSGrid[qs[2 * l + 0]];
                const uint32_t g2 = q4::kIQ3XXSGrid[qs[2 * l + 1]];
                for (int j = 0; j < 4; ++j) {
                    const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                    const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                    const float s1 = (sg & (1u << (j + 0))) ? -1.0f : 1.0f;
                    const float s2 = (sg & (1u << (j + 4))) ? -1.0f : 1.0f;
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 0)], db * m1 * s1);
                    Q4_EXPECT_EQ(out[static_cast<size_t>(idx + j + 4)], db * m2 * s2);
                }
                idx += 8;
            }
            qs += 8;
        }
    }
}

Q4_TEST(dot_row_parity_all_8_types_512_and_2048) {
    const int col_sizes[] = {512, 2048};
    const bool has_avx2 = q4::cpu::cpu_has_avx2();
    const bool has_avx512 = q4::cpu::cpu_has_avx512f();
    std::printf("  CPUID: AVX2=%s, AVX-512F=%s\n", has_avx2 ? "YES" : "NO", has_avx512 ? "YES" : "NO");

    for (int cols : col_sizes) {
        const auto x = make_random_vec(cols, 1000ULL + static_cast<uint64_t>(cols));
        for (auto t : kAllTypes) {
            const int n_rows = 16;
            const auto W = make_random_matrix(t, n_rows, cols, 2000ULL + static_cast<uint64_t>(t) * 100ULL + cols);
            const size_t rb = q4::row_bytes(t, cols);

            std::vector<float> ref(static_cast<size_t>(n_rows));
            std::vector<float> got_scalar(static_cast<size_t>(n_rows));
            std::vector<float> got_avx2(static_cast<size_t>(n_rows));
            std::vector<float> got_avx512(static_cast<size_t>(n_rows));
            std::vector<float> deq(static_cast<size_t>(cols));

            for (int r = 0; r < n_rows; ++r) {
                const uint8_t* w_row = W.data() + static_cast<size_t>(r) * rb;
                q4::cpu::dequant_row(t, w_row, deq.data(), cols);
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) {
                    acc += static_cast<double>(deq[static_cast<size_t>(c)]) *
                           static_cast<double>(x[static_cast<size_t>(c)]);
                }
                ref[static_cast<size_t>(r)] = static_cast<float>(acc);
                got_scalar[static_cast<size_t>(r)] = q4::cpu::dot_row_scalar(t, w_row, x.data(), cols);
                if (has_avx2) {
                    got_avx2[static_cast<size_t>(r)] = q4::cpu::dot_row_avx2(t, w_row, x.data(), cols);
                }
                if (has_avx512) {
                    got_avx512[static_cast<size_t>(r)] = q4::cpu::dot_row_avx512(t, w_row, x.data(), cols);
                }
            }

            verify_close_vectors(got_scalar, ref, 1e-5f, 1e-6f, "dot_scalar");
            if (has_avx2) {
                verify_close_vectors(got_avx2, got_scalar, 1e-4f, 1e-5f, "dot_avx2");
            }
            if (has_avx512) {
                verify_close_vectors(got_avx512, got_scalar, 1e-4f, 1e-5f, "dot_avx512");
            }
        }
    }
}

Q4_TEST(gemv_f32_single_and_multithreaded_all_8_types) {
    q4::ThreadPool pool(8);
    const int col_sizes[] = {512, 2048};
    const int row_counts[] = {1, 7, 67};

    for (int cols : col_sizes) {
        const auto x = make_random_vec(cols, 5000ULL + static_cast<uint64_t>(cols));
        for (int rows : row_counts) {
            for (auto t : kAllTypes) {
                const auto W = make_random_matrix(t, rows, cols,
                                                  7000ULL + static_cast<uint64_t>(t) * 131ULL + rows * 17ULL + cols);
                const size_t rb = q4::row_bytes(t, cols);
                std::vector<float> ref(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) {
                    ref[static_cast<size_t>(r)] =
                        q4::cpu::dot_row_scalar(t, W.data() + static_cast<size_t>(r) * rb, x.data(), cols);
                }

                std::vector<float> y_st(static_cast<size_t>(rows), 0.0f);
                std::vector<float> y_mt(static_cast<size_t>(rows), 0.0f);
                q4::cpu::gemv_f32(t, W.data(), rows, cols, x.data(), y_st.data(), nullptr);
                q4::cpu::gemv_f32(t, W.data(), rows, cols, x.data(), y_mt.data(), &pool);

                verify_close_vectors(y_st, y_mt, 1e-5f, 1e-6f, "gemv_f32_st_vs_mt");
                if (q4::cpu::cpu_has_avx512_vnni() && is_vnni_type(t)) {
                    const auto x_q8 = dequant_q8_k_vec(x.data(), cols);
                    std::vector<float> ref_q8(static_cast<size_t>(rows));
                    for (int r = 0; r < rows; ++r) {
                        ref_q8[static_cast<size_t>(r)] =
                            q4::cpu::dot_row_scalar(t, W.data() + static_cast<size_t>(r) * rb, x_q8.data(), cols);
                    }
                    verify_close_vectors(y_st, ref_q8, 1e-4f, 1e-5f, "gemv_f32_vnni_exact_q8k");
                    if (rows >= 16) {
                        Q4_EXPECT_TRUE(compute_cosine_sim(y_st, ref) > 0.9999);
                    } else {
                        Q4_EXPECT_TRUE(compute_cosine_sim(y_st, ref) > 0.9998);
                    }
                } else {
                    verify_close_vectors(y_st, ref, 1e-4f, 1e-5f, "gemv_f32_st");
                    verify_close_vectors(y_mt, ref, 1e-4f, 1e-5f, "gemv_f32_mt");
                }

                if (q4::cpu::cpu_has_avx2()) {
                    std::vector<float> y_avx2(static_cast<size_t>(rows), 0.0f);
                    q4::cpu::gemv_f32_avx2(t, W.data(), rows, cols, x.data(), y_avx2.data(), &pool);
                    verify_close_vectors(y_avx2, ref, 1e-4f, 1e-5f, "gemv_f32_avx2");
                }
            }
        }
    }
}

Q4_TEST(gemv_dual_f32_same_and_mixed_types) {
    q4::ThreadPool pool(8);
    const int col_sizes[] = {512, 2048};
    const int rows = 67;

    struct TypePair {
        q4::GGMLType t_gate;
        q4::GGMLType t_up;
    };
    const TypePair pairs[] = {
        {q4::GGMLType::F32, q4::GGMLType::F32},
        {q4::GGMLType::F16, q4::GGMLType::F16},
        {q4::GGMLType::BF16, q4::GGMLType::BF16},
        {q4::GGMLType::Q4_0, q4::GGMLType::Q4_0},
        {q4::GGMLType::Q8_0, q4::GGMLType::Q8_0},
        {q4::GGMLType::Q4_K, q4::GGMLType::Q4_K},
        {q4::GGMLType::Q5_K, q4::GGMLType::Q5_K},
        {q4::GGMLType::Q6_K, q4::GGMLType::Q6_K},
        {q4::GGMLType::IQ2_XS, q4::GGMLType::IQ2_XS},
        {q4::GGMLType::IQ2_S, q4::GGMLType::IQ2_S},
        {q4::GGMLType::IQ3_XXS, q4::GGMLType::IQ3_XXS},
        {q4::GGMLType::IQ3_S, q4::GGMLType::IQ3_S},
        {q4::GGMLType::IQ4_XS, q4::GGMLType::IQ4_XS},
        // Mixed MoE & shared-expert pairs observed in AD-IQ3_S.gguf and AD-IQ2_XS.gguf
        {q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS},
        {q4::GGMLType::Q4_K, q4::GGMLType::Q8_0},
        {q4::GGMLType::Q5_K, q4::GGMLType::Q6_K},
        {q4::GGMLType::Q6_K, q4::GGMLType::Q5_K},
        {q4::GGMLType::IQ2_XS, q4::GGMLType::IQ2_S},
        {q4::GGMLType::IQ2_S, q4::GGMLType::IQ3_XXS},
        {q4::GGMLType::IQ2_XS, q4::GGMLType::IQ3_XXS},
    };

    for (int cols : col_sizes) {
        const auto x = make_random_vec(cols, 9000ULL + static_cast<uint64_t>(cols));
        for (size_t p = 0; p < sizeof(pairs) / sizeof(pairs[0]); ++p) {
            const auto W_gate = make_random_matrix(pairs[p].t_gate, rows, cols, 11000ULL + p * 31ULL + cols);
            const auto W_up = make_random_matrix(pairs[p].t_up, rows, cols, 12000ULL + p * 37ULL + cols);
            const size_t rb_g = q4::row_bytes(pairs[p].t_gate, cols);
            const size_t rb_u = q4::row_bytes(pairs[p].t_up, cols);

            std::vector<float> ref(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                const float g = q4::cpu::dot_row_scalar(
                    pairs[p].t_gate, W_gate.data() + static_cast<size_t>(r) * rb_g, x.data(), cols);
                const float u = q4::cpu::dot_row_scalar(
                    pairs[p].t_up, W_up.data() + static_cast<size_t>(r) * rb_u, x.data(), cols);
                ref[static_cast<size_t>(r)] = silu_ref(g) * u;
            }

            std::vector<float> y_st(static_cast<size_t>(rows), 0.0f);
            std::vector<float> y_mt(static_cast<size_t>(rows), 0.0f);
            q4::cpu::gemv_dual_f32(pairs[p].t_gate, W_gate.data(), pairs[p].t_up, W_up.data(),
                                   rows, cols, x.data(), y_st.data(), nullptr);
            q4::cpu::gemv_dual_f32(pairs[p].t_gate, W_gate.data(), pairs[p].t_up, W_up.data(),
                                   rows, cols, x.data(), y_mt.data(), &pool);

            verify_close_vectors(y_st, y_mt, 1e-5f, 1e-6f, "gemv_dual_st_vs_mt");
            if (q4::cpu::cpu_has_avx512_vnni() &&
                (is_vnni_type(pairs[p].t_gate) || is_vnni_type(pairs[p].t_up))) {
                const auto x_q8 = dequant_q8_k_vec(x.data(), cols);
                std::vector<float> ref_q8(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) {
                    const float g = is_vnni_type(pairs[p].t_gate)
                        ? q4::cpu::dot_row_scalar(pairs[p].t_gate, W_gate.data() + static_cast<size_t>(r) * rb_g, x_q8.data(), cols)
                        : q4::cpu::dot_row_scalar(pairs[p].t_gate, W_gate.data() + static_cast<size_t>(r) * rb_g, x.data(), cols);
                    const float u = is_vnni_type(pairs[p].t_up)
                        ? q4::cpu::dot_row_scalar(pairs[p].t_up, W_up.data() + static_cast<size_t>(r) * rb_u, x_q8.data(), cols)
                        : q4::cpu::dot_row_scalar(pairs[p].t_up, W_up.data() + static_cast<size_t>(r) * rb_u, x.data(), cols);
                    ref_q8[static_cast<size_t>(r)] = silu_ref(g) * u;
                }
                verify_close_vectors(y_st, ref_q8, 1e-4f, 1e-4f, "gemv_dual_vnni_exact_q8k");
                Q4_EXPECT_TRUE(compute_cosine_sim(y_st, ref) > 0.9999);
            } else {
                verify_close_vectors(y_st, ref, 1e-4f, 1e-4f, "gemv_dual_st");
                verify_close_vectors(y_mt, ref, 1e-4f, 1e-4f, "gemv_dual_mt");
            }

            if (q4::cpu::cpu_has_avx2()) {
                std::vector<float> y_avx2(static_cast<size_t>(rows), 0.0f);
                q4::cpu::gemv_dual_f32_avx2(pairs[p].t_gate, W_gate.data(), pairs[p].t_up, W_up.data(),
                                            rows, cols, x.data(), y_avx2.data(), &pool);
                verify_close_vectors(y_avx2, ref, 1e-4f, 1e-4f, "gemv_dual_avx2");
            }
        }
    }
}

Q4_TEST(edge_cases_non16_cols_and_empty_inputs) {
    // Non-multiple-of-16 cols for F32/F16/BF16 GEMV
    for (auto t : {q4::GGMLType::F32, q4::GGMLType::F16, q4::GGMLType::BF16}) {
        const int rows = 9;
        const int cols = 37;
        const auto W = make_random_matrix(t, rows, cols, 4242ULL + static_cast<uint64_t>(t));
        const auto x = make_random_vec(cols, 4343ULL);
        const size_t rb = q4::row_bytes(t, cols);
        std::vector<float> ref(static_cast<size_t>(rows));
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<size_t>(r)] =
                q4::cpu::dot_row_scalar(t, W.data() + static_cast<size_t>(r) * rb, x.data(), cols);
        }
        std::vector<float> y(static_cast<size_t>(rows), 0.0f);
        q4::cpu::gemv_f32(t, W.data(), rows, cols, x.data(), y.data(), nullptr);
        verify_close_vectors(y, ref, 1e-4f, 1e-5f, "gemv_non16_cols");
    }

    // Verify active_simd_backend consistency and scalar GEMV paths directly
    const auto backend = q4::cpu::active_simd_backend();
    if (q4::cpu::cpu_has_avx512f()) {
        Q4_EXPECT_EQ(backend, q4::cpu::SimdBackend::AVX512);
    } else if (q4::cpu::cpu_has_avx2()) {
        Q4_EXPECT_EQ(backend, q4::cpu::SimdBackend::AVX2);
    } else {
        Q4_EXPECT_EQ(backend, q4::cpu::SimdBackend::Scalar);
    }
    {
        q4::ThreadPool pool(4);
        const int rows = 13;
        const int cols = 256;
        const auto Wg = make_random_matrix(q4::GGMLType::IQ3_S, rows, cols, 6161ULL);
        const auto Wu = make_random_matrix(q4::GGMLType::IQ4_XS, rows, cols, 6262ULL);
        const auto x = make_random_vec(cols, 6363ULL);
        std::vector<float> yg(static_cast<size_t>(rows)), yd(static_cast<size_t>(rows));
        std::vector<float> ref_g(static_cast<size_t>(rows)), ref_d(static_cast<size_t>(rows));
        q4::cpu::gemv_f32_scalar(q4::GGMLType::IQ3_S, Wg.data(), rows, cols, x.data(), yg.data(), &pool);
        q4::cpu::gemv_dual_f32_scalar(q4::GGMLType::IQ3_S, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                                      rows, cols, x.data(), yd.data(), &pool);
        q4::cpu::gemv_f32(q4::GGMLType::IQ3_S, Wg.data(), rows, cols, x.data(), ref_g.data(), &pool);
        q4::cpu::gemv_dual_f32(q4::GGMLType::IQ3_S, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                               rows, cols, x.data(), ref_d.data(), &pool);
        if (q4::cpu::cpu_has_avx512_vnni()) {
            const auto x_q8 = dequant_q8_k_vec(x.data(), cols);
            std::vector<float> yg_q8(static_cast<size_t>(rows)), yd_q8(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                yg_q8[static_cast<size_t>(r)] = q4::cpu::dot_row_scalar(
                    q4::GGMLType::IQ3_S, Wg.data() + static_cast<size_t>(r) * q4::row_bytes(q4::GGMLType::IQ3_S, cols), x_q8.data(), cols);
                const float u = q4::cpu::dot_row_scalar(
                    q4::GGMLType::IQ4_XS, Wu.data() + static_cast<size_t>(r) * q4::row_bytes(q4::GGMLType::IQ4_XS, cols), x_q8.data(), cols);
                yd_q8[static_cast<size_t>(r)] = silu_ref(yg_q8[static_cast<size_t>(r)]) * u;
            }
            verify_close_vectors(ref_g, yg_q8, 1e-4f, 1e-5f, "dispatch_gemv_exact_q8k");
            verify_close_vectors(ref_d, yd_q8, 1e-4f, 1e-4f, "dispatch_dual_exact_q8k");
            Q4_EXPECT_TRUE(compute_cosine_sim(ref_g, yg) > 0.9998);
            Q4_EXPECT_TRUE(compute_cosine_sim(ref_d, yd) > 0.9998);
        } else {
            verify_close_vectors(ref_g, yg, 1e-4f, 1e-5f, "scalar_vs_dispatch_gemv");
            verify_close_vectors(ref_d, yd, 1e-4f, 1e-4f, "scalar_vs_dispatch_dual");
        }
    }

    // Zero rows / cols / null safety
    float dummy = 123.0f;
    q4::cpu::dequant_row(q4::GGMLType::Q4_0, nullptr, &dummy, 0);
    q4::cpu::gemv_f32(q4::GGMLType::Q4_0, nullptr, 0, 32, nullptr, &dummy, nullptr);
    q4::cpu::gemv_dual_f32(q4::GGMLType::Q4_0, nullptr, q4::GGMLType::Q4_0, nullptr, 0, 32, nullptr, &dummy, nullptr);
    q4::cpu::gemm_f32(q4::GGMLType::Q4_0, nullptr, 0, 32, nullptr, 2, &dummy, nullptr);
    q4::cpu::gemm_dual_f32(q4::GGMLType::Q4_0, nullptr, q4::GGMLType::Q4_0, nullptr, 0, 32, nullptr, 2, &dummy, nullptr);
    q4::cpu::gemv_rows_range(q4::GGMLType::Q4_0, nullptr, 4, 2, 32, nullptr, &dummy);
    q4::cpu::gemm_rows_range(q4::GGMLType::Q4_0, nullptr, 0, 4, 32, nullptr, 2, &dummy, 2);
    Q4_EXPECT_EQ(q4::cpu::dot_row_scalar(q4::GGMLType::Q4_0, nullptr, nullptr, 32), 0.0f);
    Q4_EXPECT_EQ(dummy, 123.0f);
}

Q4_TEST(vnni_cpuid_q8_k_quant_and_parity_512_and_2048) {
    const bool has_avx512 = q4::cpu::cpu_has_avx512f();
    const bool has_vnni = q4::cpu::cpu_has_avx512_vnni();
    std::printf("  CPUID VNNI: AVX-512F=%s, AVX-512_VNNI=%s\n",
                has_avx512 ? "YES" : "NO", has_vnni ? "YES" : "NO");
    if (has_vnni) {
        Q4_EXPECT_TRUE(has_avx512);
    }

    // Verify BlockQ8_K quantization including non-256-multiple length (cols=160) & zero vector.
    {
        std::vector<float> zeros(256, 0.0f);
        q4::cpu::BlockQ8_K zblk{};
        zblk.d = 99.0f;
        std::memset(zblk.qs, 0x55, sizeof(zblk.qs));
        std::memset(zblk.bsums, 0x33, sizeof(zblk.bsums));
        q4::cpu::quantize_row_q8_k(zeros.data(), &zblk, 256);
        Q4_EXPECT_EQ(zblk.d, 0.0f);
        for (int j = 0; j < 256; ++j) {
            Q4_EXPECT_EQ(zblk.qs[j], 0);
        }
        for (int s = 0; s < 16; ++s) {
            Q4_EXPECT_EQ(zblk.bsums[s], 0);
        }

        const auto x160 = make_random_vec(160, 7771ULL);
        q4::cpu::BlockQ8_K blk160{};
        q4::cpu::quantize_row_q8_k(x160.data(), &blk160, 160);
        Q4_EXPECT_TRUE(blk160.d > 0.0f);
        for (int j = 160; j < 256; ++j) {
            Q4_EXPECT_EQ(blk160.qs[j], 0);
        }
        for (int s = 0; s < 16; ++s) {
            int sum = 0;
            for (int j = 0; j < 16; ++j) {
                sum += blk160.qs[s * 16 + j];
            }
            Q4_EXPECT_EQ(static_cast<int>(blk160.bsums[s]), sum);
        }
        float max_recon_err = 0.0f;
        for (int j = 0; j < 160; ++j) {
            const float recon = blk160.d * static_cast<float>(blk160.qs[j]);
            max_recon_err = std::max(max_recon_err, std::fabs(recon - x160[static_cast<size_t>(j)]));
        }
        Q4_EXPECT_TRUE(max_recon_err <= blk160.d * 0.501f);
    }

    // Verify VNNI dot parity vs dot_row_scalar across IQ3_S, IQ4_XS, Q4_K, Q8_0 (cols=512 & 2048):
    // 1) Bit-exactness vs dot_row_scalar on the Q8_K quantized activation (< 1e-5f)
    // 2) Transformer-scale parity vs FP32 dot_row_scalar (max_abs_err < 2e-3f & cos > 0.9999)
    const q4::GGMLType vnni_types[] = {
        q4::GGMLType::IQ3_S,
        q4::GGMLType::IQ4_XS,
        q4::GGMLType::Q4_K,
        q4::GGMLType::Q5_K,
        q4::GGMLType::Q6_K,
        q4::GGMLType::IQ2_XS,
        q4::GGMLType::IQ2_S,
        q4::GGMLType::IQ3_XXS,
        q4::GGMLType::Q8_0,
    };
    for (int cols : {512, 2048}) {
        const auto x = make_random_vec(cols, 31000ULL + cols);
        const auto x_q8 = dequant_q8_k_vec(x.data(), cols);
        for (auto t : vnni_types) {
            const int rows = 32;
            const auto W = make_random_matrix(t, rows, cols, 32000ULL + static_cast<uint64_t>(t) * 19ULL + cols, 0.015f);
            const size_t rb = q4::row_bytes(t, cols);
            std::vector<float> ref(static_cast<size_t>(rows));
            std::vector<float> ref_q8(static_cast<size_t>(rows));
            std::vector<float> got_dot(static_cast<size_t>(rows));
            std::vector<float> got_gemv(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) {
                const uint8_t* w_row = W.data() + static_cast<size_t>(r) * rb;
                ref[static_cast<size_t>(r)] = q4::cpu::dot_row_scalar(t, w_row, x.data(), cols);
                ref_q8[static_cast<size_t>(r)] = q4::cpu::dot_row_scalar(t, w_row, x_q8.data(), cols);
                if (has_vnni) {
                    got_dot[static_cast<size_t>(r)] = q4::cpu::dot_row_avx512_vnni(t, w_row, x.data(), cols);
                }
            }
            q4::cpu::gemv_f32(t, W.data(), rows, cols, x.data(), got_gemv.data(), nullptr);
            if (has_vnni) {
                verify_close_vectors(got_dot, ref_q8, 1e-5f, 1e-5f, "vnni_dot_vs_q8k_ref");
                verify_vnni_parity(got_dot, ref, 2e-3f, 5e-3f, 0.9999, "vnni_dot_vs_fp32_scalar");
                verify_close_vectors(got_gemv, got_dot, 1e-6f, 1e-6f, "vnni_gemv_vs_dot");
            } else {
                verify_close_vectors(got_gemv, ref, 1e-4f, 1e-5f, "fallback_gemv_vs_scalar");
            }
        }
    }

    // Verify Q8_0 non-256-multiple cols (cols = 160 = 5 * 32) VNNI tail handling
    if (has_vnni) {
        const int rows = 11;
        const int cols = 160;
        const auto W = make_random_matrix(q4::GGMLType::Q8_0, rows, cols, 39991ULL, 0.02f);
        const auto x = make_random_vec(cols, 39992ULL);
        const auto x_q8 = dequant_q8_k_vec(x.data(), cols);
        std::vector<float> ref(static_cast<size_t>(rows));
        std::vector<float> ref_q8(static_cast<size_t>(rows));
        std::vector<float> got(static_cast<size_t>(rows));
        const size_t rb = q4::row_bytes(q4::GGMLType::Q8_0, cols);
        for (int r = 0; r < rows; ++r) {
            ref[static_cast<size_t>(r)] = q4::cpu::dot_row_scalar(
                q4::GGMLType::Q8_0, W.data() + static_cast<size_t>(r) * rb, x.data(), cols);
            ref_q8[static_cast<size_t>(r)] = q4::cpu::dot_row_scalar(
                q4::GGMLType::Q8_0, W.data() + static_cast<size_t>(r) * rb, x_q8.data(), cols);
        }
        q4::cpu::gemv_f32(q4::GGMLType::Q8_0, W.data(), rows, cols, x.data(), got.data(), nullptr);
        verify_close_vectors(got, ref_q8, 1e-5f, 1e-5f, "q8_0_cols160_vs_q8k_ref");
        verify_vnni_parity(got, ref, 2e-3f, 5e-3f, 0.9999, "q8_0_cols160_vnni");
    }
}

Q4_TEST(gemm_and_gemm_dual_batched_parity_n1_2_3_4_7_16) {
    q4::ThreadPool pool(8);
    const int token_counts[] = {1, 2, 3, 4, 7, 16};
    const int cols = 512;
    const int rows = 37;

    for (int n_tokens : token_counts) {
        const auto X = make_random_vec(n_tokens * cols, 41000ULL + n_tokens);
        for (auto t : kAllTypes) {
            const auto W = make_random_matrix(t, rows, cols, 42000ULL + static_cast<uint64_t>(t) * 23ULL + n_tokens, 0.02f);

            std::vector<float> ref_gemv(static_cast<size_t>(n_tokens) * rows, 0.0f);
            std::vector<float> ref_scalar(static_cast<size_t>(n_tokens) * rows, 0.0f);
            const size_t rb = q4::row_bytes(t, cols);
            for (int tok = 0; tok < n_tokens; ++tok) {
                const float* xt = X.data() + static_cast<size_t>(tok) * cols;
                float* yt = ref_gemv.data() + static_cast<size_t>(tok) * rows;
                q4::cpu::gemv_f32(t, W.data(), rows, cols, xt, yt, nullptr);
                for (int r = 0; r < rows; ++r) {
                    ref_scalar[static_cast<size_t>(tok) * rows + r] =
                        q4::cpu::dot_row_scalar(t, W.data() + static_cast<size_t>(r) * rb, xt, cols);
                }
            }

            std::vector<float> y_st(static_cast<size_t>(n_tokens) * rows, 0.0f);
            std::vector<float> y_mt(static_cast<size_t>(n_tokens) * rows, 0.0f);
            q4::cpu::gemm_f32(t, W.data(), rows, cols, X.data(), n_tokens, y_st.data(), nullptr);
            q4::cpu::gemm_f32(t, W.data(), rows, cols, X.data(), n_tokens, y_mt.data(), &pool);

            verify_close_vectors(y_st, ref_gemv, 1e-5f, 1e-5f, "gemm_vs_gemv_st");
            verify_close_vectors(y_mt, ref_gemv, 1e-5f, 1e-5f, "gemm_vs_gemv_mt");
            verify_vnni_parity(y_mt, ref_scalar, 2e-3f, 6e-3f, 0.9999, "gemm_vs_scalar");

            if (q4::cpu::cpu_has_avx2()) {
                std::vector<float> y_avx2(static_cast<size_t>(n_tokens) * rows, 0.0f);
                q4::cpu::gemm_f32_avx2(t, W.data(), rows, cols, X.data(), n_tokens, y_avx2.data(), &pool);
                verify_close_vectors(y_avx2, ref_scalar, 1e-4f, 1e-5f, "gemm_avx2_vs_scalar");
            }
        }

        // Mixed and same-type gemm_dual_f32
        struct Pair { q4::GGMLType g; q4::GGMLType u; };
        const Pair dual_pairs[] = {
            {q4::GGMLType::IQ3_S, q4::GGMLType::IQ3_S},
            {q4::GGMLType::IQ4_XS, q4::GGMLType::IQ4_XS},
            {q4::GGMLType::Q4_K, q4::GGMLType::Q4_K},
            {q4::GGMLType::Q5_K, q4::GGMLType::Q5_K},
            {q4::GGMLType::Q6_K, q4::GGMLType::Q6_K},
            {q4::GGMLType::IQ2_XS, q4::GGMLType::IQ2_XS},
            {q4::GGMLType::IQ2_S, q4::GGMLType::IQ2_S},
            {q4::GGMLType::IQ3_XXS, q4::GGMLType::IQ3_XXS},
            {q4::GGMLType::Q8_0, q4::GGMLType::Q8_0},
            {q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS},
            {q4::GGMLType::Q5_K, q4::GGMLType::Q6_K},
            {q4::GGMLType::IQ2_XS, q4::GGMLType::IQ3_XXS},
            {q4::GGMLType::F16, q4::GGMLType::F16},
        };
        for (size_t pi = 0; pi < sizeof(dual_pairs) / sizeof(dual_pairs[0]); ++pi) {
            const auto Wg = make_random_matrix(dual_pairs[pi].g, rows, cols, 43000ULL + pi * 13ULL + n_tokens, 0.05f);
            const auto Wu = make_random_matrix(dual_pairs[pi].u, rows, cols, 44000ULL + pi * 17ULL + n_tokens, 0.05f);

            std::vector<float> ref_dual(static_cast<size_t>(n_tokens) * rows, 0.0f);
            for (int tok = 0; tok < n_tokens; ++tok) {
                q4::cpu::gemv_dual_f32(dual_pairs[pi].g, Wg.data(), dual_pairs[pi].u, Wu.data(),
                                       rows, cols, X.data() + static_cast<size_t>(tok) * cols,
                                       ref_dual.data() + static_cast<size_t>(tok) * rows, nullptr);
            }

            std::vector<float> y_st(static_cast<size_t>(n_tokens) * rows, 0.0f);
            std::vector<float> y_mt(static_cast<size_t>(n_tokens) * rows, 0.0f);
            q4::cpu::gemm_dual_f32(dual_pairs[pi].g, Wg.data(), dual_pairs[pi].u, Wu.data(),
                                   rows, cols, X.data(), n_tokens, y_st.data(), nullptr);
            q4::cpu::gemm_dual_f32(dual_pairs[pi].g, Wg.data(), dual_pairs[pi].u, Wu.data(),
                                   rows, cols, X.data(), n_tokens, y_mt.data(), &pool);

            verify_close_vectors(y_st, ref_dual, 1e-5f, 1e-5f, "gemm_dual_vs_gemv_st");
            verify_close_vectors(y_mt, ref_dual, 1e-5f, 1e-5f, "gemm_dual_vs_gemv_mt");
        }
    }
}

Q4_TEST(rows_range_slicing_and_stride_isolation) {
    const int rows = 45;
    const int cols = 512;
    const int n_tokens = 6;
    const int y_stride = rows + 7;
    const float kSentinel = -98765.0f;

    const auto X = make_random_vec(n_tokens * cols, 51000ULL);
    for (auto t : kAllTypes) {
        const auto Wg = make_random_matrix(t, rows, cols, 52000ULL + static_cast<uint64_t>(t), 0.05f);
        const auto Wu = make_random_matrix(q4::GGMLType::IQ4_XS, rows, cols, 53000ULL + static_cast<uint64_t>(t), 0.05f);

        std::vector<float> full_gemv(static_cast<size_t>(rows), 0.0f);
        std::vector<float> full_dual_gemv(static_cast<size_t>(rows), 0.0f);
        std::vector<float> full_gemm(static_cast<size_t>(n_tokens) * rows, 0.0f);
        std::vector<float> full_dual_gemm(static_cast<size_t>(n_tokens) * rows, 0.0f);

        q4::cpu::gemv_f32(t, Wg.data(), rows, cols, X.data(), full_gemv.data(), nullptr);
        q4::cpu::gemv_dual_f32(t, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                               rows, cols, X.data(), full_dual_gemv.data(), nullptr);
        q4::cpu::gemm_f32(t, Wg.data(), rows, cols, X.data(), n_tokens, full_gemm.data(), nullptr);
        q4::cpu::gemm_dual_f32(t, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                               rows, cols, X.data(), n_tokens, full_dual_gemm.data(), nullptr);

        // Slice [7, 33) leaving [0, 7) and [33, y_stride) untouched as sentinels.
        const int row0 = 7;
        const int row1 = 33;
        std::vector<float> slice_gemv(static_cast<size_t>(y_stride), kSentinel);
        std::vector<float> slice_dual_gemv(static_cast<size_t>(y_stride), kSentinel);
        std::vector<float> slice_gemm(static_cast<size_t>(n_tokens) * y_stride, kSentinel);
        std::vector<float> slice_dual_gemm(static_cast<size_t>(n_tokens) * y_stride, kSentinel);

        q4::cpu::gemv_rows_range(t, Wg.data(), row0, row1, cols, X.data(), slice_gemv.data());
        q4::cpu::gemv_dual_rows_range(t, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                                      row0, row1, cols, X.data(), slice_dual_gemv.data());
        q4::cpu::gemm_rows_range(t, Wg.data(), row0, row1, cols, X.data(), n_tokens,
                                 slice_gemm.data(), y_stride);
        q4::cpu::gemm_dual_rows_range(t, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                                      row0, row1, cols, X.data(), n_tokens,
                                      slice_dual_gemm.data(), y_stride);

        // Also verify FP32-activation batched & row-range entry points (< 1e-4f vs scalar golden).
        std::vector<float> fp32_gemm(static_cast<size_t>(n_tokens) * rows, 0.0f);
        std::vector<float> fp32_dual(static_cast<size_t>(n_tokens) * rows, 0.0f);
        std::vector<float> fp32_slice(static_cast<size_t>(n_tokens) * y_stride, kSentinel);
        std::vector<float> fp32_dual_slice(static_cast<size_t>(n_tokens) * y_stride, kSentinel);
        q4::cpu::gemm_f32_fp32(t, Wg.data(), rows, cols, X.data(), n_tokens, fp32_gemm.data(), nullptr);
        q4::cpu::gemm_dual_f32_fp32(t, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                                    rows, cols, X.data(), n_tokens, fp32_dual.data(), nullptr);
        q4::cpu::gemm_rows_range_fp32(t, Wg.data(), row0, row1, cols, X.data(), n_tokens,
                                      fp32_slice.data(), y_stride);
        q4::cpu::gemm_dual_rows_range_fp32(t, Wg.data(), q4::GGMLType::IQ4_XS, Wu.data(),
                                           row0, row1, cols, X.data(), n_tokens,
                                           fp32_dual_slice.data(), y_stride);
        const size_t rb_t = q4::row_bytes(t, cols);
        const size_t rb_u = q4::row_bytes(q4::GGMLType::IQ4_XS, cols);
        for (int tok = 0; tok < n_tokens; ++tok) {
            const float* xt = X.data() + static_cast<size_t>(tok) * cols;
            for (int r = 0; r < rows; ++r) {
                const float ref_g = q4::cpu::dot_row_scalar(t, Wg.data() + static_cast<size_t>(r) * rb_t, xt, cols);
                const float ref_u = q4::cpu::dot_row_scalar(q4::GGMLType::IQ4_XS, Wu.data() + static_cast<size_t>(r) * rb_u, xt, cols);
                Q4_EXPECT_NEAR(fp32_gemm[static_cast<size_t>(tok) * rows + r], ref_g, 1e-4f);
                Q4_EXPECT_NEAR(fp32_dual[static_cast<size_t>(tok) * rows + r], silu_ref(ref_g) * ref_u, 1e-4f);
            }
            for (int r = 0; r < y_stride; ++r) {
                const size_t sidx = static_cast<size_t>(tok) * y_stride + r;
                if (r < row0 || r >= row1) {
                    Q4_EXPECT_EQ(fp32_slice[sidx], kSentinel);
                    Q4_EXPECT_EQ(fp32_dual_slice[sidx], kSentinel);
                } else {
                    const size_t fidx = static_cast<size_t>(tok) * rows + r;
                    Q4_EXPECT_NEAR(fp32_slice[sidx], fp32_gemm[fidx], 1e-6f);
                    Q4_EXPECT_NEAR(fp32_dual_slice[sidx], fp32_dual[fidx], 1e-6f);
                }
            }
        }

        for (int r = 0; r < y_stride; ++r) {
            if (r < row0 || r >= row1) {
                Q4_EXPECT_EQ(slice_gemv[static_cast<size_t>(r)], kSentinel);
                Q4_EXPECT_EQ(slice_dual_gemv[static_cast<size_t>(r)], kSentinel);
            } else {
                Q4_EXPECT_NEAR(slice_gemv[static_cast<size_t>(r)], full_gemv[static_cast<size_t>(r)], 1e-6f);
                Q4_EXPECT_NEAR(slice_dual_gemv[static_cast<size_t>(r)], full_dual_gemv[static_cast<size_t>(r)], 1e-6f);
            }
        }
        for (int tok = 0; tok < n_tokens; ++tok) {
            for (int r = 0; r < y_stride; ++r) {
                const size_t sidx = static_cast<size_t>(tok) * y_stride + r;
                if (r < row0 || r >= row1) {
                    Q4_EXPECT_EQ(slice_gemm[sidx], kSentinel);
                    Q4_EXPECT_EQ(slice_dual_gemm[sidx], kSentinel);
                } else {
                    const size_t fidx = static_cast<size_t>(tok) * rows + r;
                    Q4_EXPECT_NEAR(slice_gemm[sidx], full_gemm[fidx], 1e-6f);
                    Q4_EXPECT_NEAR(slice_dual_gemm[sidx], full_dual_gemm[fidx], 1e-6f);
                }
            }
        }
    }
}

Q4_TEST(microbench_iq3s_and_iq4xs_512x2048_single_vs_batched) {
    q4::ThreadPool pool(8);
    constexpr int kRows = 512;
    constexpr int kCols = 2048;
    constexpr int kIters = 400;

    const auto x1 = make_random_vec(kCols, 60001ULL);
    const auto x3 = make_random_vec(3 * kCols, 60003ULL);
    const auto x16 = make_random_vec(16 * kCols, 60016ULL);
    const auto s1 = make_random_vec(kRows, 60101ULL);
    const auto s3 = make_random_vec(3 * kRows, 60103ULL);
    const auto s16 = make_random_vec(16 * kRows, 60116ULL);

    for (auto t : {q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS}) {
        const auto Wg = make_random_matrix(t, kRows, kCols, 61000ULL + static_cast<uint64_t>(t), 0.04f);
        const auto Wu = make_random_matrix(t, kRows, kCols, 62000ULL + static_cast<uint64_t>(t), 0.04f);
        const auto Wd = make_random_matrix(t, kCols, kRows, 63000ULL + static_cast<uint64_t>(t), 0.04f);

        const double weight_bytes_single = static_cast<double>(kRows) * q4::row_bytes(t, kCols);
        const double expert_bytes = 3.0 * weight_bytes_single;
        std::vector<float> y(static_cast<size_t>(16) * kCols, 0.0f);

        // Warmup
        for (int w = 0; w < 20; ++w) {
            q4::cpu::gemv_dual_f32(t, Wg.data(), t, Wu.data(), kRows, kCols, x1.data(), y.data(), &pool);
            q4::cpu::gemv_f32(t, Wd.data(), kCols, kRows, s1.data(), y.data(), &pool);
        }

        auto bench_gemv = [&](int n_tok, const float* X, const float* S, int mode) {
            // mode: 0 = VNNI, 1 = AVX2, 2 = AVX-512F FP32
            double best_ms = 1e9;
            for (int rep = 0; rep < 3; ++rep) {
                const auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < kIters; ++it) {
                    if (mode == 1) {
                        if (n_tok == 1) {
                            q4::cpu::gemv_dual_f32_avx2(t, Wg.data(), t, Wu.data(), kRows, kCols, X, y.data(), &pool);
                            q4::cpu::gemv_f32_avx2(t, Wd.data(), kCols, kRows, S, y.data(), &pool);
                        } else {
                            q4::cpu::gemm_dual_f32_avx2(t, Wg.data(), t, Wu.data(), kRows, kCols, X, n_tok, y.data(), &pool);
                            q4::cpu::gemm_f32_avx2(t, Wd.data(), kCols, kRows, S, n_tok, y.data(), &pool);
                        }
                    } else if (mode == 2) {
                        q4::cpu::gemm_dual_f32_fp32(t, Wg.data(), t, Wu.data(), kRows, kCols, X, n_tok, y.data(), &pool);
                        q4::cpu::gemm_f32_fp32(t, Wd.data(), kCols, kRows, S, n_tok, y.data(), &pool);
                    } else {
                        if (n_tok == 1) {
                            q4::cpu::gemv_dual_f32(t, Wg.data(), t, Wu.data(), kRows, kCols, X, y.data(), &pool);
                            q4::cpu::gemv_f32(t, Wd.data(), kCols, kRows, S, y.data(), &pool);
                        } else {
                            q4::cpu::gemm_dual_f32(t, Wg.data(), t, Wu.data(), kRows, kCols, X, n_tok, y.data(), &pool);
                            q4::cpu::gemm_f32(t, Wd.data(), kCols, kRows, S, n_tok, y.data(), &pool);
                        }
                    }
                }
                const auto t1 = std::chrono::steady_clock::now();
                best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters);
            }
            return best_ms;
        };

        const double ms_avx2_1 = bench_gemv(1, x1.data(), s1.data(), 1);
        const double ms_fp32_1 = bench_gemv(1, x1.data(), s1.data(), 2);
        const double ms_fp32_3 = bench_gemv(3, x3.data(), s3.data(), 2);
        const double ms_fp32_16 = bench_gemv(16, x16.data(), s16.data(), 2);
        const double ms_1 = bench_gemv(1, x1.data(), s1.data(), 0);
        const double ms_3 = bench_gemv(3, x3.data(), s3.data(), 0);
        const double ms_16 = bench_gemv(16, x16.data(), s16.data(), 0);
        const double gbps_1 = (expert_bytes / 1e9) / (ms_1 / 1e3);
        const double gbps_3_eff = (3.0 * expert_bytes / 1e9) / (ms_3 / 1e3);
        const double gbps_16_eff = (16.0 * expert_bytes / 1e9) / (ms_16 / 1e3);
        const double speedup_3 = (3.0 * ms_1) / ms_3;
        const double speedup_16 = (16.0 * ms_1) / ms_16;

        const char* tname = (t == q4::GGMLType::IQ3_S) ? "IQ3_S" : "IQ4_XS";
        std::printf("  [BENCH %s 512x2048 expert] AVX2 M=1: %.3f ms | FP32-AVX512F M=1/3/16: %.3f / %.3f / %.3f ms | "
                    "VNNI M=1: %.3f ms/exp (%.2f GB/s, %.2fx vs AVX2) | "
                    "M=3: %.3f ms/3tok (%.2f eff GB/s, %.2fx/tok) | "
                    "M=16: %.3f ms/16tok (%.2f eff GB/s, %.2fx/tok)\n",
                    tname, ms_avx2_1, ms_fp32_1, ms_fp32_3, ms_fp32_16,
                    ms_1, gbps_1, ms_avx2_1 / ms_1,
                    ms_3, gbps_3_eff, speedup_3, ms_16, gbps_16_eff, speedup_16);
        Q4_EXPECT_TRUE(ms_1 > 0.0 && ms_3 > 0.0 && ms_16 > 0.0);
    }
}

Q4_TEST(fp32_batched_and_dual_all_13_types_parity) {
    q4::ThreadPool pool(6);
    const int cols = 512;
    const int rows = 37;
    for (int n_tokens : {1, 2, 3, 4, 7}) {
        const auto X = make_random_vec(n_tokens * cols, 71000ULL + n_tokens);
        for (auto t : kAllTypes) {
            const auto Wg = make_random_matrix(t, rows, cols, 72000ULL + static_cast<uint64_t>(t) * 29ULL + n_tokens, 0.25f);
            const auto Wu = make_random_matrix(q4::GGMLType::IQ2_XS, rows, cols, 73000ULL + static_cast<uint64_t>(t) * 31ULL + n_tokens, 0.25f);
            const size_t rb_g = q4::row_bytes(t, cols);
            const size_t rb_u = q4::row_bytes(q4::GGMLType::IQ2_XS, cols);

            std::vector<float> ref(static_cast<size_t>(n_tokens) * rows);
            std::vector<float> ref_dual(static_cast<size_t>(n_tokens) * rows);
            for (int tok = 0; tok < n_tokens; ++tok) {
                const float* xt = X.data() + static_cast<size_t>(tok) * cols;
                for (int r = 0; r < rows; ++r) {
                    const float g = q4::cpu::dot_row_scalar(t, Wg.data() + static_cast<size_t>(r) * rb_g, xt, cols);
                    const float u = q4::cpu::dot_row_scalar(q4::GGMLType::IQ2_XS, Wu.data() + static_cast<size_t>(r) * rb_u, xt, cols);
                    ref[static_cast<size_t>(tok) * rows + r] = g;
                    ref_dual[static_cast<size_t>(tok) * rows + r] = silu_ref(g) * u;
                }
            }

            std::vector<float> got(static_cast<size_t>(n_tokens) * rows, 0.0f);
            std::vector<float> got_dual(static_cast<size_t>(n_tokens) * rows, 0.0f);
            q4::cpu::gemm_f32_fp32(t, Wg.data(), rows, cols, X.data(), n_tokens, got.data(), &pool);
            q4::cpu::gemm_dual_f32_fp32(t, Wg.data(), q4::GGMLType::IQ2_XS, Wu.data(),
                                        rows, cols, X.data(), n_tokens, got_dual.data(), &pool);
            verify_close_vectors(got, ref, 1e-4f, 1e-4f, "fp32_all13_gemm");
            verify_close_vectors(got_dual, ref_dual, 1e-4f, 1e-4f, "fp32_all13_gemm_dual");
        }
    }
}

Q4_TEST(microbench_iq2_xs_iq2_s_iq3_xxs_6_vs_8_threads) {
    constexpr int kRows = 512;
    constexpr int kCols = 2048;
    constexpr int kIters = 400;

    const auto x1 = make_random_vec(kCols, 80001ULL);
    const auto x3 = make_random_vec(3 * kCols, 80003ULL);
    const auto s1 = make_random_vec(kRows, 80101ULL);
    const auto s3 = make_random_vec(3 * kRows, 80103ULL);

    for (auto t : {q4::GGMLType::IQ2_XS, q4::GGMLType::IQ2_S, q4::GGMLType::IQ3_XXS}) {
        const char* tname = (t == q4::GGMLType::IQ2_XS) ? "IQ2_XS"
                            : (t == q4::GGMLType::IQ2_S) ? "IQ2_S"
                                                         : "IQ3_XXS";
        const auto Wg = make_random_matrix(t, kRows, kCols, 81000ULL + static_cast<uint64_t>(t), 0.04f);
        const auto Wu = make_random_matrix(t, kRows, kCols, 82000ULL + static_cast<uint64_t>(t), 0.04f);
        const auto Wd = make_random_matrix(t, kCols, kRows, 83000ULL + static_cast<uint64_t>(t), 0.04f);
        const double expert_bytes = 3.0 * static_cast<double>(kRows) * q4::row_bytes(t, kCols);
        std::vector<float> y(static_cast<size_t>(3) * kCols, 0.0f);

        for (int n_threads : {6, 8}) {
            q4::ThreadPool pool(n_threads);
            for (int w = 0; w < 20; ++w) {
                q4::cpu::gemm_dual_f32_fp32(t, Wg.data(), t, Wu.data(), kRows, kCols, x1.data(), 1, y.data(), &pool);
                q4::cpu::gemm_f32_fp32(t, Wd.data(), kCols, kRows, s1.data(), 1, y.data(), &pool);
            }

            auto run_bench = [&](int n_tok, const float* X, const float* S, int mode) {
                // mode: 0 = FP32-AVX512F, 1 = VNNI-Q8K, 2 = AVX2
                double best_ms = 1e9;
                for (int rep = 0; rep < 3; ++rep) {
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int it = 0; it < kIters; ++it) {
                        if (mode == 0) {
                            q4::cpu::gemm_dual_f32_fp32(t, Wg.data(), t, Wu.data(), kRows, kCols, X, n_tok, y.data(), &pool);
                            q4::cpu::gemm_f32_fp32(t, Wd.data(), kCols, kRows, S, n_tok, y.data(), &pool);
                        } else if (mode == 1) {
                            q4::cpu::gemm_dual_f32(t, Wg.data(), t, Wu.data(), kRows, kCols, X, n_tok, y.data(), &pool);
                            q4::cpu::gemm_f32(t, Wd.data(), kCols, kRows, S, n_tok, y.data(), &pool);
                        } else {
                            q4::cpu::gemm_dual_f32_avx2(t, Wg.data(), t, Wu.data(), kRows, kCols, X, n_tok, y.data(), &pool);
                            q4::cpu::gemm_f32_avx2(t, Wd.data(), kCols, kRows, S, n_tok, y.data(), &pool);
                        }
                    }
                    const auto t1 = std::chrono::steady_clock::now();
                    best_ms = std::min(best_ms, std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters);
                }
                return best_ms;
            };

            const double ms_fp32_1 = run_bench(1, x1.data(), s1.data(), 0);
            const double ms_fp32_3 = run_bench(3, x3.data(), s3.data(), 0);
            const double ms_vnni_1 = run_bench(1, x1.data(), s1.data(), 1);
            const double ms_vnni_3 = run_bench(3, x3.data(), s3.data(), 1);
            const double ms_avx2_1 = run_bench(1, x1.data(), s1.data(), 2);

            const double gbps_fp32_1 = (expert_bytes / 1e9) / (ms_fp32_1 / 1e3);
            const double gbps_vnni_1 = (expert_bytes / 1e9) / (ms_vnni_1 / 1e3);
            std::printf("  [BENCH %s 512x2048 %.2f MiB | %dT] AVX2 M=1: %.3f ms | "
                        "FP32-AVX512F M=1: %.3f ms (%.2f GB/s), M=3: %.3f ms (%.2fx/tok) | "
                        "VNNI M=1: %.3f ms (%.2f GB/s), M=3: %.3f ms (%.2fx/tok)\n",
                        tname, expert_bytes / (1024.0 * 1024.0), n_threads,
                        ms_avx2_1,
                        ms_fp32_1, gbps_fp32_1, ms_fp32_3, (3.0 * ms_fp32_1) / ms_fp32_3,
                        ms_vnni_1, gbps_vnni_1, ms_vnni_3, (3.0 * ms_vnni_1) / ms_vnni_3);
            Q4_EXPECT_TRUE(ms_fp32_1 > 0.0 && ms_fp32_3 > 0.0 && ms_vnni_1 > 0.0);
        }
    }
}

int main() {
    return q4test::run_all();
}
