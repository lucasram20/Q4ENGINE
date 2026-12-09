#include "test_framework.h"
#include "core/iq_tables.h"
#include "core/thread_pool.h"
#include "core/types.h"
#include "kernels/cpu/quant_avx512.h"
#include "kernels/cpu/quant_cpu.h"

#include <algorithm>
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

constexpr q4::GGMLType kAllTypes[] = {
    q4::GGMLType::F32,
    q4::GGMLType::F16,
    q4::GGMLType::BF16,
    q4::GGMLType::Q4_0,
    q4::GGMLType::Q8_0,
    q4::GGMLType::Q4_K,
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

                verify_close_vectors(y_st, ref, 1e-4f, 1e-5f, "gemv_f32_st");
                verify_close_vectors(y_mt, ref, 1e-4f, 1e-5f, "gemv_f32_mt");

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
        {q4::GGMLType::IQ3_S, q4::GGMLType::IQ3_S},
        {q4::GGMLType::IQ4_XS, q4::GGMLType::IQ4_XS},
        // Mixed MoE pairs observed in AD-IQ3_S.gguf
        {q4::GGMLType::IQ3_S, q4::GGMLType::IQ4_XS},
        {q4::GGMLType::Q4_K, q4::GGMLType::Q8_0},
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

            verify_close_vectors(y_st, ref, 1e-4f, 1e-4f, "gemv_dual_st");
            verify_close_vectors(y_mt, ref, 1e-4f, 1e-4f, "gemv_dual_mt");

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
        verify_close_vectors(ref_g, yg, 1e-4f, 1e-5f, "scalar_vs_dispatch_gemv");
        verify_close_vectors(ref_d, yd, 1e-4f, 1e-4f, "scalar_vs_dispatch_dual");
    }

    // Zero rows / cols / null safety
    float dummy = 123.0f;
    q4::cpu::dequant_row(q4::GGMLType::Q4_0, nullptr, &dummy, 0);
    q4::cpu::gemv_f32(q4::GGMLType::Q4_0, nullptr, 0, 32, nullptr, &dummy, nullptr);
    q4::cpu::gemv_dual_f32(q4::GGMLType::Q4_0, nullptr, q4::GGMLType::Q4_0, nullptr, 0, 32, nullptr, &dummy, nullptr);
    Q4_EXPECT_EQ(q4::cpu::dot_row_scalar(q4::GGMLType::Q4_0, nullptr, nullptr, 32), 0.0f);
    Q4_EXPECT_EQ(dummy, 123.0f);
}

int main() {
    return q4test::run_all();
}
