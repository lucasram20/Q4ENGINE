#include "kernels/cpu/quant_cpu.h"

#include "core/iq_tables.h"
#include "core/thread_pool.h"
#include "kernels/cpu/quant_avx512.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace q4::cpu {
namespace {

// -----------------------------------------------------------------------------
// Runtime CPUID detection (probed once, thread-safe magic static)
// -----------------------------------------------------------------------------

struct CpuFeatures {
    bool avx2 = false;
    bool avx512 = false;
    bool avx512_vnni = false;
};

CpuFeatures detect_cpu_features() {
    CpuFeatures f{};
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    int regs[4] = {};
    __cpuid(regs, 0);
    const int max_leaf = regs[0];
    if (max_leaf < 1) {
        return f;
    }
    __cpuid(regs, 1);
    const bool has_osxsave = (regs[2] & (1 << 27)) != 0;
    const bool has_avx = (regs[2] & (1 << 28)) != 0;
    const bool has_fma = (regs[2] & (1 << 12)) != 0;
    const bool has_f16c = (regs[2] & (1 << 29)) != 0;
    if (!has_osxsave || !has_avx || !has_fma || !has_f16c) {
        return f;
    }
    const unsigned long long xcr0 = _xgetbv(0);
    const bool xcr0_avx = (xcr0 & 0x06ULL) == 0x06ULL;
    const bool xcr0_avx512 = (xcr0 & 0xE6ULL) == 0xE6ULL;
    if (!xcr0_avx || max_leaf < 7) {
        return f;
    }
    int regs7[4] = {};
    __cpuidex(regs7, 7, 0);
    const uint32_t ebx7 = static_cast<uint32_t>(regs7[1]);
    const uint32_t ecx7 = static_cast<uint32_t>(regs7[2]);
    f.avx2 = (ebx7 & (1u << 5)) != 0;
    // MSVC /arch:AVX512 enables AVX512F, DQ, CD, BW, and VL.
    constexpr uint32_t kAvx512Mask =
        (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    f.avx512 = f.avx2 && xcr0_avx512 && ((ebx7 & kAvx512Mask) == kAvx512Mask);
    // AVX512_VNNI is CPUID leaf 7 subleaf 0 ECX bit 11.
    f.avx512_vnni = f.avx512 && ((ecx7 & (1u << 11)) != 0);
#elif defined(__x86_64__) || defined(__i386__)
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) {
        return f;
    }
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return f;
    }
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    const bool has_avx = (ecx & (1u << 28)) != 0;
    const bool has_fma = (ecx & (1u << 12)) != 0;
    const bool has_f16c = (ecx & (1u << 29)) != 0;
    if (!has_osxsave || !has_avx || !has_fma || !has_f16c) {
        return f;
    }
    unsigned int xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    const bool xcr0_avx = (xcr0_lo & 0x06u) == 0x06u;
    const bool xcr0_avx512 = (xcr0_lo & 0xE6u) == 0xE6u;
    if (!xcr0_avx) {
        return f;
    }
    __cpuid_count(7, 0, eax, ebx, ecx, edx);
    f.avx2 = (ebx & (1u << 5)) != 0;
    constexpr uint32_t kAvx512Mask =
        (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    f.avx512 = f.avx2 && xcr0_avx512 && ((ebx & kAvx512Mask) == kAvx512Mask);
    f.avx512_vnni = f.avx512 && ((ecx & (1u << 11)) != 0);
#endif
    return f;
}

const CpuFeatures& cpu_features() {
    static const CpuFeatures kFeatures = detect_cpu_features();
    return kFeatures;
}

// -----------------------------------------------------------------------------
// Scalar golden block-dequantization helpers (shared by dequant_row & dot_row_scalar)
// -----------------------------------------------------------------------------

inline void dequant_block_q4_0(const BlockQ4_0& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    for (int j = 0; j < 16; ++j) {
        const uint8_t q = blk.qs[j];
        const int x0 = static_cast<int>(q & 0x0Fu) - 8;
        const int x1 = static_cast<int>(q >> 4) - 8;
        dst[j] = static_cast<float>(x0) * d;
        dst[j + 16] = static_cast<float>(x1) * d;
    }
}

inline void dequant_block_q8_0(const BlockQ8_0& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    for (int j = 0; j < 32; ++j) {
        dst[j] = static_cast<float>(blk.qs[j]) * d;
    }
}

inline void dequant_block_q4_k(const BlockQ4_K& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    const float dmin = fp16_to_fp32(blk.dmin);
    const uint8_t* q = blk.qs;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0;
        uint8_t m = 0;
        detail::get_scale_min_k4(is + 0, blk.scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        detail::get_scale_min_k4(is + 1, blk.scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            dst[l] = d1 * static_cast<float>(q[l] & 0x0Fu) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            dst[l + 32] = d2 * static_cast<float>(q[l] >> 4) - m2;
        }
        dst += 64;
        q += 32;
        is += 2;
    }
}

inline void dequant_block_q5_k(const BlockQ5_K& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    const float dmin = fp16_to_fp32(blk.dmin);
    const uint8_t* ql = blk.qs;
    const uint8_t* qh = blk.qh;
    int is = 0;
    uint8_t u1 = 1;
    uint8_t u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc = 0;
        uint8_t m = 0;
        detail::get_scale_min_k4(is + 0, blk.scales, sc, m);
        const float d1 = d * static_cast<float>(sc);
        const float m1 = dmin * static_cast<float>(m);
        detail::get_scale_min_k4(is + 1, blk.scales, sc, m);
        const float d2 = d * static_cast<float>(sc);
        const float m2 = dmin * static_cast<float>(m);
        for (int l = 0; l < 32; ++l) {
            const int q = static_cast<int>(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
            dst[l] = d1 * static_cast<float>(q) - m1;
        }
        for (int l = 0; l < 32; ++l) {
            const int q = static_cast<int>(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
            dst[l + 32] = d2 * static_cast<float>(q) - m2;
        }
        dst += 64;
        ql += 32;
        is += 2;
        u1 = static_cast<uint8_t>(u1 << 2);
        u2 = static_cast<uint8_t>(u2 << 2);
    }
}

inline void dequant_block_q6_k(const BlockQ6_K& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    const uint8_t* ql = blk.ql;
    const uint8_t* qh = blk.qh;
    const int8_t* sc = blk.scales;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q1 = static_cast<int>((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            dst[l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
            dst[l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
            dst[l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
            dst[l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
        }
        dst += 128;
        ql += 64;
        qh += 32;
        sc += 8;
    }
}

inline void dequant_block_iq2_xs(const BlockIQ2_XS& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {
            d * (0.5f + static_cast<float>(blk.scales[ib32] & 0x0Fu)) * 0.25f,
            d * (0.5f + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25f,
        };
        for (int l = 0; l < 4; ++l) {
            const uint16_t q = blk.qs[4 * ib32 + l];
            const uint64_t grid = kIQ2XSGrid[q & 511u];
            const uint8_t signs = kSignsIQ2XS[q >> 9];
            const float dl = db[l / 2];
            for (int j = 0; j < 8; ++j) {
                const float mag = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                const float s = (signs & (1u << j)) ? -1.0f : 1.0f;
                dst[j] = dl * mag * s;
            }
            dst += 8;
        }
    }
}

inline void dequant_block_iq2_s(const BlockIQ2_S& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    const uint8_t* qs = blk.qs;
    const uint8_t* signs = blk.qs + 32;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        const float db[2] = {
            d * (0.5f + static_cast<float>(blk.scales[ib32] & 0x0Fu)) * 0.25f,
            d * (0.5f + static_cast<float>(blk.scales[ib32] >> 4)) * 0.25f,
        };
        const uint32_t qh_byte = static_cast<uint32_t>(blk.qh[ib32]);
        for (int l = 0; l < 4; ++l) {
            const uint32_t grid_idx = static_cast<uint32_t>(qs[l]) |
                                      ((qh_byte << (8 - 2 * l)) & 0x300u);
            const uint64_t grid = kIQ2SGrid[grid_idx];
            const uint8_t sg = signs[l];
            const float dl = db[l / 2];
            for (int j = 0; j < 8; ++j) {
                const float mag = static_cast<float>((grid >> (8 * j)) & 0xFFu);
                const float s = (sg & (1u << j)) ? -1.0f : 1.0f;
                dst[j] = dl * mag * s;
            }
            dst += 8;
        }
        qs += 4;
        signs += 4;
    }
}

inline void dequant_block_iq3_xxs(const BlockIQ3_XXS& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    const uint8_t* qs = blk.qs;
    const uint8_t* scales_and_signs = blk.qs + 64;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32 = 0;
        std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(aux32));
        const float db = d * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = kSignsIQ2XS[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = kIQ3XXSGrid[qs[2 * l + 0]];
            const uint32_t g2 = kIQ3XXSGrid[qs[2 * l + 1]];
            for (int j = 0; j < 4; ++j) {
                const float m1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                const float m2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                const float s1 = (signs & (1u << (j + 0))) ? -1.0f : 1.0f;
                const float s2 = (signs & (1u << (j + 4))) ? -1.0f : 1.0f;
                dst[j + 0] = db * m1 * s1;
                dst[j + 4] = db * m2 * s2;
            }
            dst += 8;
        }
        qs += 8;
    }
}

inline void dequant_block_iq3_s(const BlockIQ3_S& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    const uint8_t* qs = blk.qs;
    const uint8_t* qh = blk.qh;
    const uint8_t* signs = blk.signs;

    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * static_cast<float>(1 + 2 * (blk.scales[ib32 / 2] & 0x0Fu));
        const float db2 = d * static_cast<float>(1 + 2 * (blk.scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = kIQ3SGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh[0]) << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh[0]) << (7 - 2 * l)) & 256u)];
            for (int j = 0; j < 4; ++j) {
                const float mag1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                const float mag2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                const float s1 = (signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f;
                const float s2 = (signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f;
                dst[j + 0] = db1 * mag1 * s1;
                dst[j + 4] = db1 * mag2 * s2;
            }
            dst += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = kIQ3SGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh[1]) << (8 - 2 * l)) & 256u)];
            const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh[1]) << (7 - 2 * l)) & 256u)];
            for (int j = 0; j < 4; ++j) {
                const float mag1 = static_cast<float>((g1 >> (8 * j)) & 0xFFu);
                const float mag2 = static_cast<float>((g2 >> (8 * j)) & 0xFFu);
                const float s1 = (signs[l] & (1u << (j + 0))) ? -1.0f : 1.0f;
                const float s2 = (signs[l] & (1u << (j + 4))) ? -1.0f : 1.0f;
                dst[j + 0] = db2 * mag1 * s1;
                dst[j + 4] = db2 * mag2 * s2;
            }
            dst += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

inline void dequant_block_iq4_xs(const BlockIQ4_XS& blk, float* dst) {
    const float d = fp16_to_fp32(blk.d);
    const uint8_t* qs = blk.qs;
    for (int ib = 0; ib < 8; ++ib) {
        const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                       (((blk.scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * static_cast<float>(ls - 32);
        for (int j = 0; j < 16; ++j) {
            dst[j + 0] = dl * static_cast<float>(kIQ4NLValues[qs[j] & 0x0Fu]);
            dst[j + 16] = dl * static_cast<float>(kIQ4NLValues[qs[j] >> 4]);
        }
        dst += 32;
        qs += 16;
    }
}

template <typename BlockT, int kBlockElems, typename DequantFn>
double dot_blocked_scalar(const void* w_row, const float* x, int cols, DequantFn dequant_blk) {
    const int nb = cols / kBlockElems;
    const auto* blks = static_cast<const BlockT*>(w_row);
    float tmp[kBlockElems];
    double acc = 0.0;
    for (int b = 0; b < nb; ++b) {
        dequant_blk(blks[b], tmp);
        const float* xp = x + static_cast<size_t>(b) * kBlockElems;
        for (int j = 0; j < kBlockElems; ++j) {
            acc += static_cast<double>(tmp[j]) * static_cast<double>(xp[j]);
        }
    }
    return acc;
}

inline void quantize_block_q8_k_scalar(const float* x256, BlockQ8_K& dst) {
    float amax = 0.0f;
    for (int i = 0; i < 256; ++i) {
        const float ax = std::fabs(x256[i]);
        if (ax > amax) {
            amax = ax;
        }
    }
    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        dst.d = 0.0f;
        std::memset(dst.qs, 0, sizeof(dst.qs));
        std::memset(dst.bsums, 0, sizeof(dst.bsums));
        return;
    }
    dst.d = amax / 127.0f;
    const float id = 127.0f / amax;
    for (int s = 0; s < 16; ++s) {
        int bsum = 0;
        for (int j = 0; j < 16; ++j) {
            const int idx = s * 16 + j;
            int q = static_cast<int>(std::nearbyint(x256[idx] * id));
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            dst.qs[idx] = static_cast<int8_t>(q);
            bsum += q;
        }
        dst.bsums[s] = static_cast<int16_t>(bsum);
    }
}

void scalar_gemm_range(GGMLType type, const uint8_t* base, size_t rb,
                       int r_begin, int r_end, int cols,
                       const float* X, int n_tokens, float* Y, int y_stride) {
    for (int tok = 0; tok < n_tokens; ++tok) {
        const float* xt = X + static_cast<size_t>(tok) * cols;
        float* yt = Y + static_cast<size_t>(tok) * y_stride;
        for (int r = r_begin; r < r_end; ++r) {
            yt[r] = dot_row_scalar(type, base + static_cast<size_t>(r) * rb, xt, cols);
        }
    }
}

void scalar_gemm_dual_range(GGMLType t_gate, const uint8_t* base_g, size_t rb_g,
                            GGMLType t_up, const uint8_t* base_u, size_t rb_u,
                            int r_begin, int r_end, int cols,
                            const float* X, int n_tokens, float* Y_swiglu, int y_stride) {
    for (int tok = 0; tok < n_tokens; ++tok) {
        const float* xt = X + static_cast<size_t>(tok) * cols;
        float* yt = Y_swiglu + static_cast<size_t>(tok) * y_stride;
        for (int r = r_begin; r < r_end; ++r) {
            const float g = dot_row_scalar(t_gate, base_g + static_cast<size_t>(r) * rb_g, xt, cols);
            const float u = dot_row_scalar(t_up, base_u + static_cast<size_t>(r) * rb_u, xt, cols);
            yt[r] = detail::silu_f32(g) * u;
        }
    }
}

// -----------------------------------------------------------------------------
// AVX2 + FMA + F16C fallback kernels (compiled cleanly without /arch:AVX512)
// -----------------------------------------------------------------------------

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)

inline float hsum256_ps(__m256 v) {
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    const __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    const __m128 shuf = _mm_movehl_ps(s, s);
    s = _mm_add_ps(s, shuf);
    const __m128 shuf2 = _mm_shuffle_ps(s, s, 0x55);
    s = _mm_add_ss(s, shuf2);
    return _mm_cvtss_f32(s);
}

inline float fp16_to_fp32_f16c(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

template <int kRows, int kTokens>
void avx2_f32_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    __m256 acc[kRows][kTokens];
    float tail[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
            tail[r][t] = 0.0f;
        }
    }
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m256 vx[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            vx[t] = _mm256_loadu_ps(x_ptrs[t] + c);
        }
        for (int r = 0; r < kRows; ++r) {
            const __m256 vw = _mm256_loadu_ps(reinterpret_cast<const float*>(row_ptrs[r]) + c);
            for (int t = 0; t < kTokens; ++t) {
                acc[r][t] = _mm256_fmadd_ps(vw, vx[t], acc[r][t]);
            }
        }
    }
    for (; c < cols; ++c) {
        for (int r = 0; r < kRows; ++r) {
            const float wv = reinterpret_cast<const float*>(row_ptrs[r])[c];
            for (int t = 0; t < kTokens; ++t) {
                tail[r][t] += wv * x_ptrs[t][c];
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]) + tail[r][t];
        }
    }
}

template <int kRows, int kTokens>
void avx2_f16_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    __m256 acc[kRows][kTokens];
    float tail[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
            tail[r][t] = 0.0f;
        }
    }
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m256 vx[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            vx[t] = _mm256_loadu_ps(x_ptrs[t] + c);
        }
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m256 vw = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wp)));
            for (int t = 0; t < kTokens; ++t) {
                acc[r][t] = _mm256_fmadd_ps(vw, vx[t], acc[r][t]);
            }
        }
    }
    for (; c < cols; ++c) {
        for (int r = 0; r < kRows; ++r) {
            const float wv = fp16_to_fp32_f16c(reinterpret_cast<const uint16_t*>(row_ptrs[r])[c]);
            for (int t = 0; t < kTokens; ++t) {
                tail[r][t] += wv * x_ptrs[t][c];
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]) + tail[r][t];
        }
    }
}

template <int kRows, int kTokens>
void avx2_bf16_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    __m256 acc[kRows][kTokens];
    float tail[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
            tail[r][t] = 0.0f;
        }
    }
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        __m256 vx[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            vx[t] = _mm256_loadu_ps(x_ptrs[t] + c);
        }
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
            const __m256 vw = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            for (int t = 0; t < kTokens; ++t) {
                acc[r][t] = _mm256_fmadd_ps(vw, vx[t], acc[r][t]);
            }
        }
    }
    for (; c < cols; ++c) {
        for (int r = 0; r < kRows; ++r) {
            const float wv = bf16_to_fp32(reinterpret_cast<const uint16_t*>(row_ptrs[r])[c]);
            for (int t = 0; t < kTokens; ++t) {
                tail[r][t] += wv * x_ptrs[t][c];
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]) + tail[r][t];
        }
    }
}

template <int kRows, int kTokens>
void avx2_q4_0_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 32;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        __m256 x0[kTokens], x1[kTokens], x2[kTokens], x3[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 32;
            x0[t] = _mm256_loadu_ps(xp + 0);
            x1[t] = _mm256_loadu_ps(xp + 8);
            x2[t] = _mm256_loadu_ps(xp + 16);
            x3[t] = _mm256_loadu_ps(xp + 24);
        }
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ4_0*>(row_ptrs[r])[b];
            const __m256 vd = _mm256_set1_ps(fp16_to_fp32_f16c(blk.d));
            const __m128i q_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 0));
            const __m128i q_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 8));
            const __m256i b0 = _mm256_cvtepu8_epi32(q_lo);
            const __m256i b1 = _mm256_cvtepu8_epi32(q_hi);
            const __m256 lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b0, mask0f), eight));
            const __m256 lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b1, mask0f), eight));
            const __m256 hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b0, 4), eight));
            const __m256 hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b1, 4), eight));
            for (int t = 0; t < kTokens; ++t) {
                __m256 p = _mm256_mul_ps(lo0, x0[t]);
                p = _mm256_fmadd_ps(lo1, x1[t], p);
                p = _mm256_fmadd_ps(hi0, x2[t], p);
                p = _mm256_fmadd_ps(hi1, x3[t], p);
                acc[r][t] = _mm256_fmadd_ps(vd, p, acc[r][t]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_q8_0_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 32;
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        __m256 x0[kTokens], x1[kTokens], x2[kTokens], x3[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 32;
            x0[t] = _mm256_loadu_ps(xp + 0);
            x1[t] = _mm256_loadu_ps(xp + 8);
            x2[t] = _mm256_loadu_ps(xp + 16);
            x3[t] = _mm256_loadu_ps(xp + 24);
        }
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ8_0*>(row_ptrs[r])[b];
            const __m256 vd = _mm256_set1_ps(fp16_to_fp32_f16c(blk.d));
            const __m256 w0 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 0))));
            const __m256 w1 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 8))));
            const __m256 w2 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 16))));
            const __m256 w3 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 24))));
            for (int t = 0; t < kTokens; ++t) {
                __m256 p = _mm256_mul_ps(w0, x0[t]);
                p = _mm256_fmadd_ps(w1, x1[t], p);
                p = _mm256_fmadd_ps(w2, x2[t], p);
                p = _mm256_fmadd_ps(w3, x3[t], p);
                acc[r][t] = _mm256_fmadd_ps(vd, p, acc[r][t]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_q4_k_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int c = 0; c < 4; ++c) {
            __m256 x0[kTokens], x1[kTokens], x2[kTokens], x3[kTokens];
            __m256 x4[kTokens], x5[kTokens], x6[kTokens], x7[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(c) * 64;
                x0[t] = _mm256_loadu_ps(xp + 0);
                x1[t] = _mm256_loadu_ps(xp + 8);
                x2[t] = _mm256_loadu_ps(xp + 16);
                x3[t] = _mm256_loadu_ps(xp + 24);
                x4[t] = _mm256_loadu_ps(xp + 32);
                x5[t] = _mm256_loadu_ps(xp + 40);
                x6[t] = _mm256_loadu_ps(xp + 48);
                x7[t] = _mm256_loadu_ps(xp + 56);
            }
            const int is = 2 * c;

            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockQ4_K*>(row_ptrs[r])[b];
                const float d_blk = fp16_to_fp32_f16c(blk.d);
                const float dmin_blk = fp16_to_fp32_f16c(blk.dmin);
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                detail::get_scale_min_k4(is + 0, blk.scales, sc1, m1);
                detail::get_scale_min_k4(is + 1, blk.scales, sc2, m2);
                const __m256 vd1 = _mm256_set1_ps(d_blk * static_cast<float>(sc1));
                const __m256 vnm1 = _mm256_set1_ps(-dmin_blk * static_cast<float>(m1));
                const __m256 vd2 = _mm256_set1_ps(d_blk * static_cast<float>(sc2));
                const __m256 vnm2 = _mm256_set1_ps(-dmin_blk * static_cast<float>(m2));

                const uint8_t* q = blk.qs + static_cast<size_t>(c) * 32;
                const __m256i b0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 0)));
                const __m256i b1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 8)));
                const __m256i b2 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 16)));
                const __m256i b3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + 24)));

                const __m256 w0 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_and_si256(b0, mask0f)), vnm1);
                const __m256 w1 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_and_si256(b1, mask0f)), vnm1);
                const __m256 w2 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_and_si256(b2, mask0f)), vnm1);
                const __m256 w3 = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(_mm256_and_si256(b3, mask0f)), vnm1);

                const __m256 w4 = _mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_srli_epi32(b0, 4)), vnm2);
                const __m256 w5 = _mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_srli_epi32(b1, 4)), vnm2);
                const __m256 w6 = _mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_srli_epi32(b2, 4)), vnm2);
                const __m256 w7 = _mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(_mm256_srli_epi32(b3, 4)), vnm2);

                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm256_fmadd_ps(w0, x0[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w1, x1[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w2, x2[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w3, x3[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w4, x4[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w5, x5[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w6, x6[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w7, x7[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

inline __m256 avx2_iq_decode8_u64(uint64_t grid64, uint8_t signs, __m256i shifts, __m256i sign_mask) {
    const __m128i g_bytes = _mm_cvtsi64_si128(static_cast<long long>(grid64));
    const __m256 w_mag = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g_bytes));
    const __m256i sb = _mm256_set1_epi32(static_cast<int>(signs));
    const __m256i sbit = _mm256_and_si256(_mm256_sllv_epi32(sb, shifts), sign_mask);
    return _mm256_xor_ps(w_mag, _mm256_castsi256_ps(sbit));
}

template <int kRows, int kTokens>
void avx2_q5_k_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i sixteen = _mm256_set1_epi32(16);
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int c = 0; c < 4; ++c) {
            __m256 x0[kTokens], x1[kTokens], x2[kTokens], x3[kTokens];
            __m256 x4[kTokens], x5[kTokens], x6[kTokens], x7[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(c) * 64;
                x0[t] = _mm256_loadu_ps(xp + 0);
                x1[t] = _mm256_loadu_ps(xp + 8);
                x2[t] = _mm256_loadu_ps(xp + 16);
                x3[t] = _mm256_loadu_ps(xp + 24);
                x4[t] = _mm256_loadu_ps(xp + 32);
                x5[t] = _mm256_loadu_ps(xp + 40);
                x6[t] = _mm256_loadu_ps(xp + 48);
                x7[t] = _mm256_loadu_ps(xp + 56);
            }
            const int is = 2 * c;
            const __m256i v_u1 = _mm256_set1_epi32(static_cast<int>(1u << (2 * c)));
            const __m256i v_u2 = _mm256_set1_epi32(static_cast<int>(2u << (2 * c)));

            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockQ5_K*>(row_ptrs[r])[b];
                const float d_blk = fp16_to_fp32_f16c(blk.d);
                const float dmin_blk = fp16_to_fp32_f16c(blk.dmin);
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                detail::get_scale_min_k4(is + 0, blk.scales, sc1, m1);
                detail::get_scale_min_k4(is + 1, blk.scales, sc2, m2);
                const __m256 vd1 = _mm256_set1_ps(d_blk * static_cast<float>(sc1));
                const __m256 vnm1 = _mm256_set1_ps(-dmin_blk * static_cast<float>(m1));
                const __m256 vd2 = _mm256_set1_ps(d_blk * static_cast<float>(sc2));
                const __m256 vnm2 = _mm256_set1_ps(-dmin_blk * static_cast<float>(m2));

                const uint8_t* q = blk.qs + static_cast<size_t>(c) * 32;
                __m256 w[8];
                for (int i = 0; i < 4; ++i) {
                    const __m256i bi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(q + i * 8)));
                    const __m256i hi = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qh + i * 8)));
                    const __m256i hb_lo = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(hi, v_u1), v_u1), sixteen);
                    const __m256i hb_hi = _mm256_and_si256(_mm256_cmpeq_epi32(_mm256_and_si256(hi, v_u2), v_u2), sixteen);
                    const __m256i q_lo = _mm256_add_epi32(_mm256_and_si256(bi, mask0f), hb_lo);
                    const __m256i q_hi = _mm256_add_epi32(_mm256_srli_epi32(bi, 4), hb_hi);
                    w[i + 0] = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(q_lo), vnm1);
                    w[i + 4] = _mm256_fmadd_ps(vd2, _mm256_cvtepi32_ps(q_hi), vnm2);
                }

                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm256_fmadd_ps(w[0], x0[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w[1], x1[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w[2], x2[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w[3], x3[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w[4], x4[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w[5], x5[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w[6], x6[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(w[7], x7[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_q6_k_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i mask03 = _mm256_set1_epi32(0x03);
    const __m256i thirty_two = _mm256_set1_epi32(32);
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int n = 0; n < 2; ++n) {
            for (int quarter = 0; quarter < 4; ++quarter) {
                __m256 xs[kTokens][4];
                for (int t = 0; t < kTokens; ++t) {
                    const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 +
                                      static_cast<size_t>(n) * 128 + static_cast<size_t>(quarter) * 32;
                    xs[t][0] = _mm256_loadu_ps(xp + 0);
                    xs[t][1] = _mm256_loadu_ps(xp + 8);
                    xs[t][2] = _mm256_loadu_ps(xp + 16);
                    xs[t][3] = _mm256_loadu_ps(xp + 24);
                }
                const int ql_off = n * 64 + (quarter & 1) * 32;
                const int qh_off = n * 32;
                const int qh_shift = quarter * 2;
                const bool hi_nib = (quarter >= 2);
                const int sc_base = n * 8 + quarter * 2;

                for (int r = 0; r < kRows; ++r) {
                    const auto& blk = reinterpret_cast<const BlockQ6_K*>(row_ptrs[r])[b];
                    const float d = fp16_to_fp32_f16c(blk.d);
                    const __m256 vds0 = _mm256_set1_ps(d * static_cast<float>(blk.scales[sc_base + 0]));
                    const __m256 vds1 = _mm256_set1_ps(d * static_cast<float>(blk.scales[sc_base + 1]));

                    for (int i = 0; i < 4; ++i) {
                        const __m256i ql8 = _mm256_cvtepu8_epi32(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.ql + ql_off + i * 8)));
                        const __m256i qh8 = _mm256_cvtepu8_epi32(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qh + qh_off + i * 8)));
                        const __m256i lo4 = hi_nib ? _mm256_srli_epi32(ql8, 4) : _mm256_and_si256(ql8, mask0f);
                        const __m256i hi2 = _mm256_slli_epi32(
                            _mm256_and_si256(_mm256_srli_epi32(qh8, qh_shift), mask03), 4);
                        const __m256i q_i = _mm256_sub_epi32(_mm256_or_si256(lo4, hi2), thirty_two);
                        const __m256 w = _mm256_mul_ps(_mm256_cvtepi32_ps(q_i), (i < 2) ? vds0 : vds1);
                        for (int t = 0; t < kTokens; ++t) {
                            acc[r][t] = _mm256_fmadd_ps(w, xs[t][i], acc[r][t]);
                        }
                    }
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_iq2_xs_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m256i shifts = _mm256_set_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m256 xs[kTokens][4];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib32) * 32;
                xs[t][0] = _mm256_loadu_ps(xp + 0);
                xs[t][1] = _mm256_loadu_ps(xp + 8);
                xs[t][2] = _mm256_loadu_ps(xp + 16);
                xs[t][3] = _mm256_loadu_ps(xp + 24);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ2_XS*>(row_ptrs[r])[b];
                const float d4 = fp16_to_fp32_f16c(blk.d) * 0.25f;
                const uint8_t sc = blk.scales[ib32];
                const __m256 vdb0 = _mm256_set1_ps(d4 * (0.5f + static_cast<float>(sc & 0x0Fu)));
                const __m256 vdb1 = _mm256_set1_ps(d4 * (0.5f + static_cast<float>(sc >> 4)));
                const uint16_t* q2 = blk.qs + static_cast<size_t>(ib32) * 4;

                __m256 p0[kTokens], p1[kTokens];
                for (int t = 0; t < kTokens; ++t) {
                    p0[t] = _mm256_setzero_ps();
                    p1[t] = _mm256_setzero_ps();
                }
                for (int l = 0; l < 2; ++l) {
                    const __m256 w0 = avx2_iq_decode8_u64(kIQ2XSGrid[q2[l] & 511u], kSignsIQ2XS[q2[l] >> 9], shifts, sign_mask);
                    const __m256 w1 = avx2_iq_decode8_u64(kIQ2XSGrid[q2[l + 2] & 511u], kSignsIQ2XS[q2[l + 2] >> 9], shifts, sign_mask);
                    for (int t = 0; t < kTokens; ++t) {
                        p0[t] = _mm256_fmadd_ps(w0, xs[t][l], p0[t]);
                        p1[t] = _mm256_fmadd_ps(w1, xs[t][l + 2], p1[t]);
                    }
                }
                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm256_fmadd_ps(vdb0, p0[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(vdb1, p1[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_iq2_s_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m256i shifts = _mm256_set_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m256 xs[kTokens][4];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib32) * 32;
                xs[t][0] = _mm256_loadu_ps(xp + 0);
                xs[t][1] = _mm256_loadu_ps(xp + 8);
                xs[t][2] = _mm256_loadu_ps(xp + 16);
                xs[t][3] = _mm256_loadu_ps(xp + 24);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ2_S*>(row_ptrs[r])[b];
                const float d4 = fp16_to_fp32_f16c(blk.d) * 0.25f;
                const uint8_t sc = blk.scales[ib32];
                const __m256 vdb0 = _mm256_set1_ps(d4 * (0.5f + static_cast<float>(sc & 0x0Fu)));
                const __m256 vdb1 = _mm256_set1_ps(d4 * (0.5f + static_cast<float>(sc >> 4)));
                const uint32_t qh = static_cast<uint32_t>(blk.qh[ib32]);
                const uint8_t* qs = blk.qs + static_cast<size_t>(ib32) * 4;
                const uint8_t* signs = blk.qs + 32 + static_cast<size_t>(ib32) * 4;

                __m256 p0[kTokens], p1[kTokens];
                for (int t = 0; t < kTokens; ++t) {
                    p0[t] = _mm256_setzero_ps();
                    p1[t] = _mm256_setzero_ps();
                }
                for (int l = 0; l < 2; ++l) {
                    const uint32_t idx0 = static_cast<uint32_t>(qs[l]) | ((qh << (8 - 2 * l)) & 0x300u);
                    const uint32_t idx1 = static_cast<uint32_t>(qs[l + 2]) | ((qh << (4 - 2 * l)) & 0x300u);
                    const __m256 w0 = avx2_iq_decode8_u64(kIQ2SGrid[idx0], signs[l], shifts, sign_mask);
                    const __m256 w1 = avx2_iq_decode8_u64(kIQ2SGrid[idx1], signs[l + 2], shifts, sign_mask);
                    for (int t = 0; t < kTokens; ++t) {
                        p0[t] = _mm256_fmadd_ps(w0, xs[t][l], p0[t]);
                        p1[t] = _mm256_fmadd_ps(w1, xs[t][l + 2], p1[t]);
                    }
                }
                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm256_fmadd_ps(vdb0, p0[t], acc[r][t]);
                    acc[r][t] = _mm256_fmadd_ps(vdb1, p1[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_iq3_xxs_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m256i shifts = _mm256_set_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m256 xs[kTokens][4];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib32) * 32;
                xs[t][0] = _mm256_loadu_ps(xp + 0);
                xs[t][1] = _mm256_loadu_ps(xp + 8);
                xs[t][2] = _mm256_loadu_ps(xp + 16);
                xs[t][3] = _mm256_loadu_ps(xp + 24);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ3_XXS*>(row_ptrs[r])[b];
                const float d2 = fp16_to_fp32_f16c(blk.d) * 0.5f;
                uint32_t aux32 = 0;
                std::memcpy(&aux32, blk.qs + 64 + static_cast<size_t>(ib32) * 4, sizeof(aux32));
                const __m256 vdb = _mm256_set1_ps(d2 * (0.5f + static_cast<float>(aux32 >> 28)));
                const uint8_t* qs = blk.qs + static_cast<size_t>(ib32) * 8;

                __m256 p[kTokens];
                for (int t = 0; t < kTokens; ++t) {
                    p[t] = _mm256_setzero_ps();
                }
                for (int l = 0; l < 4; ++l) {
                    const uint64_t g64 = static_cast<uint64_t>(kIQ3XXSGrid[qs[2 * l + 0]]) |
                                         (static_cast<uint64_t>(kIQ3XXSGrid[qs[2 * l + 1]]) << 32);
                    const uint8_t signs = kSignsIQ2XS[(aux32 >> (7 * l)) & 127u];
                    const __m256 w = avx2_iq_decode8_u64(g64, signs, shifts, sign_mask);
                    for (int t = 0; t < kTokens; ++t) {
                        p[t] = _mm256_fmadd_ps(w, xs[t][l], p[t]);
                    }
                }
                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm256_fmadd_ps(vdb, p[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_iq3_s_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m256i shifts = _mm256_set_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int sub = 0; sub < 8; ++sub) {
            __m256 xs[kTokens][4];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(sub) * 32;
                xs[t][0] = _mm256_loadu_ps(xp + 0);
                xs[t][1] = _mm256_loadu_ps(xp + 8);
                xs[t][2] = _mm256_loadu_ps(xp + 16);
                xs[t][3] = _mm256_loadu_ps(xp + 24);
            }

            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ3_S*>(row_ptrs[r])[b];
                const float d = fp16_to_fp32_f16c(blk.d);
                const uint8_t sc_byte = blk.scales[sub / 2];
                const int sc_nib = (sub & 1) ? (sc_byte >> 4) : (sc_byte & 0x0F);
                const __m256 vdb = _mm256_set1_ps(d * static_cast<float>(1 + 2 * sc_nib));
                const uint8_t qh_byte = blk.qh[sub];
                const uint8_t* qs = blk.qs + static_cast<size_t>(sub) * 8;
                const uint8_t* signs = blk.signs + static_cast<size_t>(sub) * 4;

                __m256 p[kTokens];
                for (int t = 0; t < kTokens; ++t) {
                    p[t] = _mm256_setzero_ps();
                }
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = kIQ3SGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh_byte) << (8 - 2 * l)) & 256u)];
                    const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh_byte) << (7 - 2 * l)) & 256u)];
                    const __m128i g_bytes = _mm_set_epi32(0, 0, static_cast<int>(g2), static_cast<int>(g1));
                    const __m256 w_mag = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g_bytes));
                    const __m256i sb = _mm256_set1_epi32(static_cast<int>(signs[l]));
                    const __m256i sbit = _mm256_and_si256(_mm256_sllv_epi32(sb, shifts), sign_mask);
                    const __m256 w = _mm256_xor_ps(w_mag, _mm256_castsi256_ps(sbit));
                    for (int t = 0; t < kTokens; ++t) {
                        p[t] = _mm256_fmadd_ps(w, xs[t][l], p[t]);
                    }
                }
                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm256_fmadd_ps(vdb, p[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_iq4_xs_tile(const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    const int nb = cols / 256;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIQ4NLValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm256_setzero_ps();
        }
    }

    for (int b = 0; b < nb; ++b) {
        for (int ib = 0; ib < 8; ++ib) {
            __m256 x0[kTokens], x1[kTokens], x2[kTokens], x3[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib) * 32;
                x0[t] = _mm256_loadu_ps(xp + 0);
                x1[t] = _mm256_loadu_ps(xp + 8);
                x2[t] = _mm256_loadu_ps(xp + 16);
                x3[t] = _mm256_loadu_ps(xp + 24);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ4_XS*>(row_ptrs[r])[b];
                const float d = fp16_to_fp32_f16c(blk.d);
                const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                               (((blk.scales_h >> (2 * ib)) & 3) << 4);
                const __m256 vdl = _mm256_set1_ps(d * static_cast<float>(ls - 32));

                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + static_cast<size_t>(ib) * 16));
                const __m128i lo_idx = _mm_and_si128(raw, mask0f);
                const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                const __m128i lo_i8 = _mm_shuffle_epi8(lut128, lo_idx);
                const __m128i hi_i8 = _mm_shuffle_epi8(lut128, hi_idx);

                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

                for (int t = 0; t < kTokens; ++t) {
                    __m256 p = _mm256_mul_ps(w0, x0[t]);
                    p = _mm256_fmadd_ps(w1, x1[t], p);
                    p = _mm256_fmadd_ps(w2, x2[t], p);
                    p = _mm256_fmadd_ps(w3, x3[t], p);
                    acc[r][t] = _mm256_fmadd_ps(vdl, p, acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx2_dispatch_tile(GGMLType type, const uint8_t* const row_ptrs[kRows], const float* const x_ptrs[kTokens], int cols, float out[kRows][4]) {
    switch (type) {
        case GGMLType::F32:    avx2_f32_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::F16:    avx2_f16_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::BF16:   avx2_bf16_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q4_0:   avx2_q4_0_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q8_0:   avx2_q8_0_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q4_K:    avx2_q4_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q5_K:    avx2_q5_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q6_K:    avx2_q6_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ2_XS:  avx2_iq2_xs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ2_S:   avx2_iq2_s_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ3_XXS: avx2_iq3_xxs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ3_S:   avx2_iq3_s_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ4_XS: avx2_iq4_xs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        default:
            for (int r = 0; r < kRows; ++r) {
                for (int t = 0; t < kTokens; ++t) {
                    out[r][t] = 0.0f;
                }
            }
            break;
    }
}

template <int kTokens>
void avx2_gemm_chunk_tokens(GGMLType type, const uint8_t* base, size_t rb, int r_begin, int r_end,
                            int cols, const float* const x_ptrs[kTokens], float* y_base, int y_stride) {
    int r = r_begin;
    for (; r + 4 <= r_end; r += 4) {
        const uint8_t* ptrs[4] = {
            base + static_cast<size_t>(r + 0) * rb,
            base + static_cast<size_t>(r + 1) * rb,
            base + static_cast<size_t>(r + 2) * rb,
            base + static_cast<size_t>(r + 3) * rb,
        };
        float out[4][4];
        avx2_dispatch_tile<4, kTokens>(type, ptrs, x_ptrs, cols, out);
        for (int t = 0; t < kTokens; ++t) {
            float* dst = y_base + static_cast<size_t>(t) * y_stride + r;
            dst[0] = out[0][t];
            dst[1] = out[1][t];
            dst[2] = out[2][t];
            dst[3] = out[3][t];
        }
    }
    for (; r < r_end; ++r) {
        const uint8_t* ptrs[1] = {base + static_cast<size_t>(r) * rb};
        float out[1][4];
        avx2_dispatch_tile<1, kTokens>(type, ptrs, x_ptrs, cols, out);
        for (int t = 0; t < kTokens; ++t) {
            y_base[static_cast<size_t>(t) * y_stride + r] = out[0][t];
        }
    }
}

template <int kTokens>
void avx2_gemm_dual_chunk_tokens(GGMLType t_gate, const uint8_t* base_g, size_t rb_g,
                                 GGMLType t_up, const uint8_t* base_u, size_t rb_u,
                                 int r_begin, int r_end, int cols,
                                 const float* const x_ptrs[kTokens], float* y_base, int y_stride) {
    int r = r_begin;
    for (; r + 4 <= r_end; r += 4) {
        const uint8_t* ptrs_g[4] = {
            base_g + static_cast<size_t>(r + 0) * rb_g,
            base_g + static_cast<size_t>(r + 1) * rb_g,
            base_g + static_cast<size_t>(r + 2) * rb_g,
            base_g + static_cast<size_t>(r + 3) * rb_g,
        };
        const uint8_t* ptrs_u[4] = {
            base_u + static_cast<size_t>(r + 0) * rb_u,
            base_u + static_cast<size_t>(r + 1) * rb_u,
            base_u + static_cast<size_t>(r + 2) * rb_u,
            base_u + static_cast<size_t>(r + 3) * rb_u,
        };
        float g_out[4][4];
        float u_out[4][4];
        avx2_dispatch_tile<4, kTokens>(t_gate, ptrs_g, x_ptrs, cols, g_out);
        avx2_dispatch_tile<4, kTokens>(t_up, ptrs_u, x_ptrs, cols, u_out);
        for (int t = 0; t < kTokens; ++t) {
            float* dst = y_base + static_cast<size_t>(t) * y_stride + r;
            dst[0] = detail::silu_f32(g_out[0][t]) * u_out[0][t];
            dst[1] = detail::silu_f32(g_out[1][t]) * u_out[1][t];
            dst[2] = detail::silu_f32(g_out[2][t]) * u_out[2][t];
            dst[3] = detail::silu_f32(g_out[3][t]) * u_out[3][t];
        }
    }
    for (; r < r_end; ++r) {
        const uint8_t* ptrs_g[1] = {base_g + static_cast<size_t>(r) * rb_g};
        const uint8_t* ptrs_u[1] = {base_u + static_cast<size_t>(r) * rb_u};
        float g_out[1][4];
        float u_out[1][4];
        avx2_dispatch_tile<1, kTokens>(t_gate, ptrs_g, x_ptrs, cols, g_out);
        avx2_dispatch_tile<1, kTokens>(t_up, ptrs_u, x_ptrs, cols, u_out);
        for (int t = 0; t < kTokens; ++t) {
            y_base[static_cast<size_t>(t) * y_stride + r] = detail::silu_f32(g_out[0][t]) * u_out[0][t];
        }
    }
}

void avx2_gemm_range(GGMLType type, const uint8_t* base, size_t rb, int r_begin, int r_end,
                     int cols, const float* X, int n_tokens, float* Y, int y_stride) {
    const int r_step = (n_tokens > 4) ? 16 : (r_end - r_begin);
    for (int r0 = r_begin; r0 < r_end; r0 += r_step) {
        const int r1 = std::min(r0 + r_step, r_end);
        for (int t0 = 0; t0 < n_tokens; t0 += 4) {
            const int m = std::min(4, n_tokens - t0);
            const float* xp[4] = {};
            for (int t = 0; t < m; ++t) {
                xp[t] = X + static_cast<size_t>(t0 + t) * cols;
            }
            float* yb = Y + static_cast<size_t>(t0) * y_stride;
            switch (m) {
                case 1: avx2_gemm_chunk_tokens<1>(type, base, rb, r0, r1, cols, xp, yb, y_stride); break;
                case 2: avx2_gemm_chunk_tokens<2>(type, base, rb, r0, r1, cols, xp, yb, y_stride); break;
                case 3: avx2_gemm_chunk_tokens<3>(type, base, rb, r0, r1, cols, xp, yb, y_stride); break;
                case 4: avx2_gemm_chunk_tokens<4>(type, base, rb, r0, r1, cols, xp, yb, y_stride); break;
                default: break;
            }
        }
    }
    _mm256_zeroupper();
}

void avx2_gemm_dual_range(GGMLType t_gate, const uint8_t* base_g, size_t rb_g,
                          GGMLType t_up, const uint8_t* base_u, size_t rb_u,
                          int r_begin, int r_end, int cols,
                          const float* X, int n_tokens, float* Y_swiglu, int y_stride) {
    const int r_step = (n_tokens > 4) ? 16 : (r_end - r_begin);
    for (int r0 = r_begin; r0 < r_end; r0 += r_step) {
        const int r1 = std::min(r0 + r_step, r_end);
        for (int t0 = 0; t0 < n_tokens; t0 += 4) {
            const int m = std::min(4, n_tokens - t0);
            const float* xp[4] = {};
            for (int t = 0; t < m; ++t) {
                xp[t] = X + static_cast<size_t>(t0 + t) * cols;
            }
            float* yb = Y_swiglu + static_cast<size_t>(t0) * y_stride;
            switch (m) {
                case 1: avx2_gemm_dual_chunk_tokens<1>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xp, yb, y_stride); break;
                case 2: avx2_gemm_dual_chunk_tokens<2>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xp, yb, y_stride); break;
                case 3: avx2_gemm_dual_chunk_tokens<3>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xp, yb, y_stride); break;
                case 4: avx2_gemm_dual_chunk_tokens<4>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xp, yb, y_stride); break;
                default: break;
            }
        }
    }
    _mm256_zeroupper();
}

#endif // x86/x64

} // namespace

namespace detail {

void run_row_tiles(int rows, ThreadPool* pool, const std::function<void(int r_begin, int r_end)>& fn) {
    if (rows <= 0) {
        return;
    }
    if (pool == nullptr || pool->size() <= 1 || rows <= 4) {
        fn(0, rows);
        return;
    }
    const int n_threads = pool->size();
    const int target_chunks = n_threads * 4;
    int tile = (rows + target_chunks - 1) / target_chunks;
    tile = ((tile + 3) / 4) * 4;
    if (tile < 4) {
        tile = 4;
    }
    const int n_tasks = (rows + tile - 1) / tile;
    if (n_tasks <= 1) {
        fn(0, rows);
        return;
    }
    pool->parallel_for(n_tasks, [&](int task_idx, int /*worker_id*/) {
        const int r0 = task_idx * tile;
        const int r1 = std::min(r0 + tile, rows);
        fn(r0, r1);
    });
}

} // namespace detail

bool cpu_has_avx2() {
    return cpu_features().avx2;
}

bool cpu_has_avx512f() {
    return cpu_features().avx512;
}

bool cpu_has_avx512_vnni() {
    return cpu_features().avx512_vnni;
}

SimdBackend active_simd_backend() {
    const auto& f = cpu_features();
    if (f.avx512) {
        return SimdBackend::AVX512;
    }
    if (f.avx2) {
        return SimdBackend::AVX2;
    }
    return SimdBackend::Scalar;
}

void quantize_row_q8_k(const float* x, BlockQ8_K* out, int cols) {
    if (x == nullptr || out == nullptr || cols <= 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (cpu_has_avx512f()) {
        quantize_row_q8_k_avx512(x, out, cols);
        return;
    }
#endif
    const int nb_full = cols / 256;
    for (int b = 0; b < nb_full; ++b) {
        quantize_block_q8_k_scalar(x + static_cast<size_t>(b) * 256, out[b]);
    }
    const int rem = cols - nb_full * 256;
    if (rem > 0) {
        float tail[256] = {};
        std::memcpy(tail, x + static_cast<size_t>(nb_full) * 256, static_cast<size_t>(rem) * sizeof(float));
        quantize_block_q8_k_scalar(tail, out[nb_full]);
    }
}

void dequant_row(GGMLType type, const void* src, float* dst, int cols) {
    if (src == nullptr || dst == nullptr || cols <= 0) {
        return;
    }
    if (row_bytes(type, cols) == 0) {
        return;
    }

    switch (type) {
        case GGMLType::F32:
            std::memcpy(dst, src, static_cast<size_t>(cols) * sizeof(float));
            break;
        case GGMLType::F16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) {
                dst[i] = fp16_to_fp32(p[i]);
            }
            break;
        }
        case GGMLType::BF16: {
            const auto* p = static_cast<const uint16_t*>(src);
            for (int i = 0; i < cols; ++i) {
                dst[i] = bf16_to_fp32(p[i]);
            }
            break;
        }
        case GGMLType::Q4_0: {
            const int nb = cols / 32;
            const auto* blks = static_cast<const BlockQ4_0*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_q4_0(blks[b], dst + static_cast<size_t>(b) * 32);
            }
            break;
        }
        case GGMLType::Q8_0: {
            const int nb = cols / 32;
            const auto* blks = static_cast<const BlockQ8_0*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_q8_0(blks[b], dst + static_cast<size_t>(b) * 32);
            }
            break;
        }
        case GGMLType::Q4_K: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockQ4_K*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_q4_k(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        case GGMLType::Q5_K: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockQ5_K*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_q5_k(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        case GGMLType::Q6_K: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockQ6_K*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_q6_k(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        case GGMLType::IQ2_XS: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockIQ2_XS*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_iq2_xs(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        case GGMLType::IQ2_S: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockIQ2_S*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_iq2_s(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        case GGMLType::IQ3_XXS: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockIQ3_XXS*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_iq3_xxs(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        case GGMLType::IQ3_S: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockIQ3_S*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_iq3_s(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        case GGMLType::IQ4_XS: {
            const int nb = cols / 256;
            const auto* blks = static_cast<const BlockIQ4_XS*>(src);
            for (int b = 0; b < nb; ++b) {
                dequant_block_iq4_xs(blks[b], dst + static_cast<size_t>(b) * 256);
            }
            break;
        }
        default:
            break;
    }
}

float dot_row_scalar(GGMLType type, const void* w_row, const float* x, int cols) {
    if (w_row == nullptr || x == nullptr || cols <= 0) {
        return 0.0f;
    }
    if (row_bytes(type, cols) == 0) {
        return 0.0f;
    }

    double acc = 0.0;
    switch (type) {
        case GGMLType::F32: {
            const auto* p = static_cast<const float*>(w_row);
            for (int i = 0; i < cols; ++i) {
                acc += static_cast<double>(p[i]) * static_cast<double>(x[i]);
            }
            break;
        }
        case GGMLType::F16: {
            const auto* p = static_cast<const uint16_t*>(w_row);
            for (int i = 0; i < cols; ++i) {
                acc += static_cast<double>(fp16_to_fp32(p[i])) * static_cast<double>(x[i]);
            }
            break;
        }
        case GGMLType::BF16: {
            const auto* p = static_cast<const uint16_t*>(w_row);
            for (int i = 0; i < cols; ++i) {
                acc += static_cast<double>(bf16_to_fp32(p[i])) * static_cast<double>(x[i]);
            }
            break;
        }
        case GGMLType::Q4_0:
            acc = dot_blocked_scalar<BlockQ4_0, 32>(w_row, x, cols, dequant_block_q4_0);
            break;
        case GGMLType::Q8_0:
            acc = dot_blocked_scalar<BlockQ8_0, 32>(w_row, x, cols, dequant_block_q8_0);
            break;
        case GGMLType::Q4_K:
            acc = dot_blocked_scalar<BlockQ4_K, 256>(w_row, x, cols, dequant_block_q4_k);
            break;
        case GGMLType::Q5_K:
            acc = dot_blocked_scalar<BlockQ5_K, 256>(w_row, x, cols, dequant_block_q5_k);
            break;
        case GGMLType::Q6_K:
            acc = dot_blocked_scalar<BlockQ6_K, 256>(w_row, x, cols, dequant_block_q6_k);
            break;
        case GGMLType::IQ2_XS:
            acc = dot_blocked_scalar<BlockIQ2_XS, 256>(w_row, x, cols, dequant_block_iq2_xs);
            break;
        case GGMLType::IQ2_S:
            acc = dot_blocked_scalar<BlockIQ2_S, 256>(w_row, x, cols, dequant_block_iq2_s);
            break;
        case GGMLType::IQ3_XXS:
            acc = dot_blocked_scalar<BlockIQ3_XXS, 256>(w_row, x, cols, dequant_block_iq3_xxs);
            break;
        case GGMLType::IQ3_S:
            acc = dot_blocked_scalar<BlockIQ3_S, 256>(w_row, x, cols, dequant_block_iq3_s);
            break;
        case GGMLType::IQ4_XS:
            acc = dot_blocked_scalar<BlockIQ4_XS, 256>(w_row, x, cols, dequant_block_iq4_xs);
            break;
        default:
            return 0.0f;
    }
    return static_cast<float>(acc);
}

float dot_row_avx2(GGMLType type, const void* w_row, const float* x, int cols) {
    if (w_row == nullptr || x == nullptr || cols <= 0 || row_bytes(type, cols) == 0) {
        return 0.0f;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx2()) {
        return dot_row_scalar(type, w_row, x, cols);
    }
    const uint8_t* ptrs[1] = {static_cast<const uint8_t*>(w_row)};
    const float* xp[1] = {x};
    float out[1][4] = {};
    avx2_dispatch_tile<1, 1>(type, ptrs, xp, cols, out);
    _mm256_zeroupper();
    return out[0][0];
#else
    return dot_row_scalar(type, w_row, x, cols);
#endif
}

void gemv_f32_scalar(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                     ThreadPool* pool) {
    gemm_f32_scalar(type, W, rows, cols, x, 1, y, pool);
}

void gemv_f32_avx2(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                   ThreadPool* pool) {
    gemm_f32_avx2(type, W, rows, cols, x, 1, y, pool);
}

void gemv_dual_f32_scalar(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* x, float* y_swiglu,
                          ThreadPool* pool) {
    gemm_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, x, 1, y_swiglu, pool);
}

void gemv_dual_f32_avx2(GGMLType t_gate, const void* W_gate,
                        GGMLType t_up, const void* W_up,
                        int rows, int cols, const float* x, float* y_swiglu,
                        ThreadPool* pool) {
    gemm_dual_f32_avx2(t_gate, W_gate, t_up, W_up, rows, cols, x, 1, y_swiglu, pool);
}

void gemm_f32_scalar(GGMLType type, const void* W, int rows, int cols,
                     const float* X, int n_tokens, float* Y,
                     ThreadPool* pool) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y == nullptr || rows <= 0 || cols <= 0 || n_tokens <= 0 || rb == 0) {
        return;
    }
    const auto* base = static_cast<const uint8_t*>(W);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        scalar_gemm_range(type, base, rb, r0, r1, cols, X, n_tokens, Y, rows);
    });
}

void gemm_f32_avx2(GGMLType type, const void* W, int rows, int cols,
                   const float* X, int n_tokens, float* Y,
                   ThreadPool* pool) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y == nullptr || rows <= 0 || cols <= 0 || n_tokens <= 0 || rb == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx2()) {
        gemm_f32_scalar(type, W, rows, cols, X, n_tokens, Y, pool);
        return;
    }
    const auto* base = static_cast<const uint8_t*>(W);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx2_gemm_range(type, base, rb, r0, r1, cols, X, n_tokens, Y, rows);
    });
#else
    gemm_f32_scalar(type, W, rows, cols, X, n_tokens, Y, pool);
#endif
}

void gemm_dual_f32_scalar(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* X, int n_tokens,
                          float* Y_swiglu, ThreadPool* pool) {
    const size_t rb_g = row_bytes(t_gate, cols);
    const size_t rb_u = row_bytes(t_up, cols);
    if (W_gate == nullptr || W_up == nullptr || X == nullptr || Y_swiglu == nullptr ||
        rows <= 0 || cols <= 0 || n_tokens <= 0 || rb_g == 0 || rb_u == 0) {
        return;
    }
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        scalar_gemm_dual_range(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, X, n_tokens, Y_swiglu, rows);
    });
}

void gemm_dual_f32_avx2(GGMLType t_gate, const void* W_gate,
                        GGMLType t_up, const void* W_up,
                        int rows, int cols, const float* X, int n_tokens,
                        float* Y_swiglu, ThreadPool* pool) {
    const size_t rb_g = row_bytes(t_gate, cols);
    const size_t rb_u = row_bytes(t_up, cols);
    if (W_gate == nullptr || W_up == nullptr || X == nullptr || Y_swiglu == nullptr ||
        rows <= 0 || cols <= 0 || n_tokens <= 0 || rb_g == 0 || rb_u == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx2()) {
        gemm_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
        return;
    }
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx2_gemm_dual_range(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, X, n_tokens, Y_swiglu, rows);
    });
#else
    gemm_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
#endif
}

void gemv_f32(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
              ThreadPool* pool) {
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemv_f32_avx512(type, W, rows, cols, x, y, pool);
            break;
        case SimdBackend::AVX2:
            gemv_f32_avx2(type, W, rows, cols, x, y, pool);
            break;
        case SimdBackend::Scalar:
        default:
            gemv_f32_scalar(type, W, rows, cols, x, y, pool);
            break;
    }
}

void gemv_dual_f32(GGMLType t_gate, const void* W_gate,
                   GGMLType t_up, const void* W_up,
                   int rows, int cols, const float* x, float* y_swiglu,
                   ThreadPool* pool) {
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemv_dual_f32_avx512(t_gate, W_gate, t_up, W_up, rows, cols, x, y_swiglu, pool);
            break;
        case SimdBackend::AVX2:
            gemv_dual_f32_avx2(t_gate, W_gate, t_up, W_up, rows, cols, x, y_swiglu, pool);
            break;
        case SimdBackend::Scalar:
        default:
            gemv_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, x, y_swiglu, pool);
            break;
    }
}

void gemm_f32(GGMLType type, const void* W, int rows, int cols,
              const float* X, int n_tokens, float* Y,
              ThreadPool* pool) {
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_f32_avx512(type, W, rows, cols, X, n_tokens, Y, pool);
            break;
        case SimdBackend::AVX2:
            gemm_f32_avx2(type, W, rows, cols, X, n_tokens, Y, pool);
            break;
        case SimdBackend::Scalar:
        default:
            gemm_f32_scalar(type, W, rows, cols, X, n_tokens, Y, pool);
            break;
    }
}

void gemm_dual_f32(GGMLType t_gate, const void* W_gate,
                   GGMLType t_up, const void* W_up,
                   int rows, int cols, const float* X, int n_tokens,
                   float* Y_swiglu, ThreadPool* pool) {
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_dual_f32_avx512(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
            break;
        case SimdBackend::AVX2:
            gemm_dual_f32_avx2(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
            break;
        case SimdBackend::Scalar:
        default:
            gemm_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
            break;
    }
}

void gemv_rows_range(GGMLType type, const void* W, int row0, int row1, int cols,
                     const float* x, float* y_out) {
    gemm_rows_range(type, W, row0, row1, cols, x, 1, y_out, row1);
}

void gemv_dual_rows_range(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int row0, int row1, int cols,
                          const float* x, float* y_swiglu_out) {
    gemm_dual_rows_range(t_gate, W_gate, t_up, W_up, row0, row1, cols, x, 1, y_swiglu_out, row1);
}

void gemm_rows_range(GGMLType type, const void* W, int row0, int row1, int cols,
                     const float* X, int n_tokens, float* Y_out, int y_stride) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y_out == nullptr ||
        row0 < 0 || row1 <= row0 || cols <= 0 || n_tokens <= 0 || y_stride < row1 || rb == 0) {
        return;
    }
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_rows_range_avx512(type, W, row0, row1, cols, X, n_tokens, Y_out, y_stride);
            break;
        case SimdBackend::AVX2:
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
            avx2_gemm_range(type, static_cast<const uint8_t*>(W), rb,
                            row0, row1, cols, X, n_tokens, Y_out, y_stride);
            break;
#endif
        case SimdBackend::Scalar:
        default:
            scalar_gemm_range(type, static_cast<const uint8_t*>(W), rb,
                              row0, row1, cols, X, n_tokens, Y_out, y_stride);
            break;
    }
}

void gemm_dual_rows_range(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int row0, int row1, int cols,
                          const float* X, int n_tokens,
                          float* Y_swiglu_out, int y_stride) {
    const size_t rb_g = row_bytes(t_gate, cols);
    const size_t rb_u = row_bytes(t_up, cols);
    if (W_gate == nullptr || W_up == nullptr || X == nullptr || Y_swiglu_out == nullptr ||
        row0 < 0 || row1 <= row0 || cols <= 0 || n_tokens <= 0 || y_stride < row1 ||
        rb_g == 0 || rb_u == 0) {
        return;
    }
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_dual_rows_range_avx512(t_gate, W_gate, t_up, W_up,
                                        row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
            break;
        case SimdBackend::AVX2:
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
            avx2_gemm_dual_range(t_gate, static_cast<const uint8_t*>(W_gate), rb_g,
                                 t_up, static_cast<const uint8_t*>(W_up), rb_u,
                                 row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
            break;
#endif
        case SimdBackend::Scalar:
        default:
            scalar_gemm_dual_range(t_gate, static_cast<const uint8_t*>(W_gate), rb_g,
                                   t_up, static_cast<const uint8_t*>(W_up), rb_u,
                                   row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
            break;
    }
}

void gemm_f32_fp32(GGMLType type, const void* W, int rows, int cols,
                   const float* X, int n_tokens, float* Y,
                   ThreadPool* pool) {
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_f32_avx512_fp32(type, W, rows, cols, X, n_tokens, Y, pool);
            break;
        case SimdBackend::AVX2:
            gemm_f32_avx2(type, W, rows, cols, X, n_tokens, Y, pool);
            break;
        case SimdBackend::Scalar:
        default:
            gemm_f32_scalar(type, W, rows, cols, X, n_tokens, Y, pool);
            break;
    }
}

void gemm_dual_f32_fp32(GGMLType t_gate, const void* W_gate,
                        GGMLType t_up, const void* W_up,
                        int rows, int cols, const float* X, int n_tokens,
                        float* Y_swiglu, ThreadPool* pool) {
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_dual_f32_avx512_fp32(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
            break;
        case SimdBackend::AVX2:
            gemm_dual_f32_avx2(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
            break;
        case SimdBackend::Scalar:
        default:
            gemm_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
            break;
    }
}

void gemv_rows_range_fp32(GGMLType type, const void* W, int row0, int row1, int cols,
                          const float* x, float* y_out) {
    gemm_rows_range_fp32(type, W, row0, row1, cols, x, 1, y_out, row1);
}

void gemv_dual_rows_range_fp32(GGMLType t_gate, const void* W_gate,
                               GGMLType t_up, const void* W_up,
                               int row0, int row1, int cols,
                               const float* x, float* y_swiglu_out) {
    gemm_dual_rows_range_fp32(t_gate, W_gate, t_up, W_up, row0, row1, cols, x, 1, y_swiglu_out, row1);
}

void gemm_rows_range_fp32(GGMLType type, const void* W, int row0, int row1, int cols,
                          const float* X, int n_tokens, float* Y_out, int y_stride) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y_out == nullptr ||
        row0 < 0 || row1 <= row0 || cols <= 0 || n_tokens <= 0 || y_stride < row1 || rb == 0) {
        return;
    }
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_fp32_rows_range_avx512(type, W, row0, row1, cols, X, n_tokens, Y_out, y_stride);
            break;
        case SimdBackend::AVX2:
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
            avx2_gemm_range(type, static_cast<const uint8_t*>(W), rb,
                            row0, row1, cols, X, n_tokens, Y_out, y_stride);
            break;
#endif
        case SimdBackend::Scalar:
        default:
            scalar_gemm_range(type, static_cast<const uint8_t*>(W), rb,
                              row0, row1, cols, X, n_tokens, Y_out, y_stride);
            break;
    }
}

void gemm_dual_rows_range_fp32(GGMLType t_gate, const void* W_gate,
                               GGMLType t_up, const void* W_up,
                               int row0, int row1, int cols,
                               const float* X, int n_tokens,
                               float* Y_swiglu_out, int y_stride) {
    const size_t rb_g = row_bytes(t_gate, cols);
    const size_t rb_u = row_bytes(t_up, cols);
    if (W_gate == nullptr || W_up == nullptr || X == nullptr || Y_swiglu_out == nullptr ||
        row0 < 0 || row1 <= row0 || cols <= 0 || n_tokens <= 0 || y_stride < row1 ||
        rb_g == 0 || rb_u == 0) {
        return;
    }
    switch (active_simd_backend()) {
        case SimdBackend::AVX512:
            gemm_dual_fp32_rows_range_avx512(t_gate, W_gate, t_up, W_up,
                                             row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
            break;
        case SimdBackend::AVX2:
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
            avx2_gemm_dual_range(t_gate, static_cast<const uint8_t*>(W_gate), rb_g,
                                 t_up, static_cast<const uint8_t*>(W_up), rb_u,
                                 row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
            break;
#endif
        case SimdBackend::Scalar:
        default:
            scalar_gemm_dual_range(t_gate, static_cast<const uint8_t*>(W_gate), rb_g,
                                   t_up, static_cast<const uint8_t*>(W_up), rb_u,
                                   row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
            break;
    }
}

} // namespace q4::cpu
