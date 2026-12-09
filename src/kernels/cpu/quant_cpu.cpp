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
    f.avx2 = (ebx7 & (1u << 5)) != 0;
    // MSVC /arch:AVX512 enables AVX512F, DQ, CD, BW, and VL.
    constexpr uint32_t kAvx512Mask =
        (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
    f.avx512 = f.avx2 && xcr0_avx512 && ((ebx7 & kAvx512Mask) == kAvx512Mask);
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

template <int kRows>
void avx2_f32_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    __m256 acc[kRows];
    float tail[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
        tail[r] = 0.0f;
    }
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m256 vx = _mm256_loadu_ps(x + c);
        for (int r = 0; r < kRows; ++r) {
            const float* wp = reinterpret_cast<const float*>(row_ptrs[r]) + c;
            acc[r] = _mm256_fmadd_ps(_mm256_loadu_ps(wp), vx, acc[r]);
        }
    }
    for (; c < cols; ++c) {
        const float xv = x[c];
        for (int r = 0; r < kRows; ++r) {
            const float* wp = reinterpret_cast<const float*>(row_ptrs[r]);
            tail[r] += wp[c] * xv;
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]) + tail[r];
    }
}

template <int kRows>
void avx2_f16_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    __m256 acc[kRows];
    float tail[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
        tail[r] = 0.0f;
    }
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m256 vx = _mm256_loadu_ps(x + c);
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
            acc[r] = _mm256_fmadd_ps(_mm256_cvtph_ps(h), vx, acc[r]);
        }
    }
    for (; c < cols; ++c) {
        const float xv = x[c];
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]);
            tail[r] += fp16_to_fp32_f16c(wp[c]) * xv;
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]) + tail[r];
    }
}

template <int kRows>
void avx2_bf16_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    __m256 acc[kRows];
    float tail[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
        tail[r] = 0.0f;
    }
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
        const __m256 vx = _mm256_loadu_ps(x + c);
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wp));
            const __m256 w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            acc[r] = _mm256_fmadd_ps(w, vx, acc[r]);
        }
    }
    for (; c < cols; ++c) {
        const float xv = x[c];
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]);
            tail[r] += bf16_to_fp32(wp[c]) * xv;
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]) + tail[r];
    }
}

template <int kRows>
void avx2_q4_0_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 32;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    const __m256i eight = _mm256_set1_epi32(8);
    __m256 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
    }
    for (int b = 0; b < nb; ++b) {
        const float* xp = x + static_cast<size_t>(b) * 32;
        const __m256 x0 = _mm256_loadu_ps(xp + 0);
        const __m256 x1 = _mm256_loadu_ps(xp + 8);
        const __m256 x2 = _mm256_loadu_ps(xp + 16);
        const __m256 x3 = _mm256_loadu_ps(xp + 24);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ4_0*>(row_ptrs[r])[b];
            const float d = fp16_to_fp32_f16c(blk.d);
            const __m128i q_lo = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 0));
            const __m128i q_hi = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 8));
            const __m256i b0 = _mm256_cvtepu8_epi32(q_lo);
            const __m256i b1 = _mm256_cvtepu8_epi32(q_hi);
            const __m256 lo0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b0, mask0f), eight));
            const __m256 lo1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_and_si256(b1, mask0f), eight));
            const __m256 hi0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b0, 4), eight));
            const __m256 hi1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_srli_epi32(b1, 4), eight));
            __m256 p = _mm256_mul_ps(lo0, x0);
            p = _mm256_fmadd_ps(lo1, x1, p);
            p = _mm256_fmadd_ps(hi0, x2, p);
            p = _mm256_fmadd_ps(hi1, x3, p);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), p, acc[r]);
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]);
    }
}

template <int kRows>
void avx2_q8_0_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 32;
    __m256 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
    }
    for (int b = 0; b < nb; ++b) {
        const float* xp = x + static_cast<size_t>(b) * 32;
        const __m256 x0 = _mm256_loadu_ps(xp + 0);
        const __m256 x1 = _mm256_loadu_ps(xp + 8);
        const __m256 x2 = _mm256_loadu_ps(xp + 16);
        const __m256 x3 = _mm256_loadu_ps(xp + 24);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ8_0*>(row_ptrs[r])[b];
            const float d = fp16_to_fp32_f16c(blk.d);
            const __m256 w0 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 0))));
            const __m256 w1 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 8))));
            const __m256 w2 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 16))));
            const __m256 w3 = _mm256_cvtepi32_ps(
                _mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(blk.qs + 24))));
            __m256 p = _mm256_mul_ps(w0, x0);
            p = _mm256_fmadd_ps(w1, x1, p);
            p = _mm256_fmadd_ps(w2, x2, p);
            p = _mm256_fmadd_ps(w3, x3, p);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), p, acc[r]);
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]);
    }
}

template <int kRows>
void avx2_q4_k_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 256;
    const __m256i mask0f = _mm256_set1_epi32(0x0F);
    __m256 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const float* xp_blk = x + static_cast<size_t>(b) * 256;
        for (int c = 0; c < 4; ++c) {
            const float* xp = xp_blk + static_cast<size_t>(c) * 64;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            const __m256 x4 = _mm256_loadu_ps(xp + 32);
            const __m256 x5 = _mm256_loadu_ps(xp + 40);
            const __m256 x6 = _mm256_loadu_ps(xp + 48);
            const __m256 x7 = _mm256_loadu_ps(xp + 56);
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

                acc[r] = _mm256_fmadd_ps(w0, x0, acc[r]);
                acc[r] = _mm256_fmadd_ps(w1, x1, acc[r]);
                acc[r] = _mm256_fmadd_ps(w2, x2, acc[r]);
                acc[r] = _mm256_fmadd_ps(w3, x3, acc[r]);
                acc[r] = _mm256_fmadd_ps(w4, x4, acc[r]);
                acc[r] = _mm256_fmadd_ps(w5, x5, acc[r]);
                acc[r] = _mm256_fmadd_ps(w6, x6, acc[r]);
                acc[r] = _mm256_fmadd_ps(w7, x7, acc[r]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]);
    }
}

template <int kRows>
void avx2_iq3_s_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 256;
    const __m256i shifts = _mm256_set_epi32(24, 25, 26, 27, 28, 29, 30, 31);
    const __m256i sign_mask = _mm256_set1_epi32(static_cast<int>(0x80000000u));
    __m256 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const float* xp_blk = x + static_cast<size_t>(b) * 256;
        for (int sub = 0; sub < 8; ++sub) {
            const float* xp = xp_blk + static_cast<size_t>(sub) * 32;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            const __m256 xs[4] = {x0, x1, x2, x3};

            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ3_S*>(row_ptrs[r])[b];
                const float d = fp16_to_fp32_f16c(blk.d);
                const uint8_t sc_byte = blk.scales[sub / 2];
                const int sc_nib = (sub & 1) ? (sc_byte >> 4) : (sc_byte & 0x0F);
                const float db = d * static_cast<float>(1 + 2 * sc_nib);
                const uint8_t qh_byte = blk.qh[sub];
                const uint8_t* qs = blk.qs + static_cast<size_t>(sub) * 8;
                const uint8_t* signs = blk.signs + static_cast<size_t>(sub) * 4;

                __m256 p = _mm256_setzero_ps();
                for (int l = 0; l < 4; ++l) {
                    const uint32_t g1 = kIQ3SGrid[qs[2 * l + 0] | ((static_cast<uint32_t>(qh_byte) << (8 - 2 * l)) & 256u)];
                    const uint32_t g2 = kIQ3SGrid[qs[2 * l + 1] | ((static_cast<uint32_t>(qh_byte) << (7 - 2 * l)) & 256u)];
                    const __m128i g_bytes = _mm_set_epi32(0, 0, static_cast<int>(g2), static_cast<int>(g1));
                    const __m256 w_mag = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(g_bytes));
                    const __m256i sb = _mm256_set1_epi32(static_cast<int>(signs[l]));
                    const __m256i sbit = _mm256_and_si256(_mm256_sllv_epi32(sb, shifts), sign_mask);
                    const __m256 w = _mm256_xor_ps(w_mag, _mm256_castsi256_ps(sbit));
                    p = _mm256_fmadd_ps(w, xs[l], p);
                }
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(db), p, acc[r]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]);
    }
}

template <int kRows>
void avx2_iq4_xs_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 256;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIQ4NLValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m256 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm256_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const float* xp_blk = x + static_cast<size_t>(b) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const float* xp = xp_blk + static_cast<size_t>(ib) * 32;
            const __m256 x0 = _mm256_loadu_ps(xp + 0);
            const __m256 x1 = _mm256_loadu_ps(xp + 8);
            const __m256 x2 = _mm256_loadu_ps(xp + 16);
            const __m256 x3 = _mm256_loadu_ps(xp + 24);
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ4_XS*>(row_ptrs[r])[b];
                const float d = fp16_to_fp32_f16c(blk.d);
                const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                               (((blk.scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);

                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + static_cast<size_t>(ib) * 16));
                const __m128i lo_idx = _mm_and_si128(raw, mask0f);
                const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                const __m128i lo_i8 = _mm_shuffle_epi8(lut128, lo_idx);
                const __m128i hi_i8 = _mm_shuffle_epi8(lut128, hi_idx);

                const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
                const __m256 w2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                const __m256 w3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));

                __m256 p = _mm256_mul_ps(w0, x0);
                p = _mm256_fmadd_ps(w1, x1, p);
                p = _mm256_fmadd_ps(w2, x2, p);
                p = _mm256_fmadd_ps(w3, x3, p);
                acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dl), p, acc[r]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = hsum256_ps(acc[r]);
    }
}

template <int kRows>
void avx2_dispatch_rows(GGMLType type, const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    switch (type) {
        case GGMLType::F32:    avx2_f32_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::F16:    avx2_f16_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::BF16:   avx2_bf16_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::Q4_0:   avx2_q4_0_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::Q8_0:   avx2_q8_0_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::Q4_K:   avx2_q4_k_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::IQ3_S:  avx2_iq3_s_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::IQ4_XS: avx2_iq4_xs_rows<kRows>(row_ptrs, x, cols, out); break;
        default:
            for (int r = 0; r < kRows; ++r) {
                out[r] = 0.0f;
            }
            break;
    }
}

void avx2_gemv_range(GGMLType type, const uint8_t* base, size_t rb, int r_begin, int r_end,
                     int cols, const float* x, float* y) {
    int r = r_begin;
    for (; r + 4 <= r_end; r += 4) {
        const uint8_t* ptrs[4] = {
            base + static_cast<size_t>(r + 0) * rb,
            base + static_cast<size_t>(r + 1) * rb,
            base + static_cast<size_t>(r + 2) * rb,
            base + static_cast<size_t>(r + 3) * rb,
        };
        float out[4];
        avx2_dispatch_rows<4>(type, ptrs, x, cols, out);
        y[r + 0] = out[0];
        y[r + 1] = out[1];
        y[r + 2] = out[2];
        y[r + 3] = out[3];
    }
    for (; r < r_end; ++r) {
        const uint8_t* ptrs[1] = {base + static_cast<size_t>(r) * rb};
        float out[1] = {0.0f};
        avx2_dispatch_rows<1>(type, ptrs, x, cols, out);
        y[r] = out[0];
    }
    _mm256_zeroupper();
}

void avx2_gemv_dual_range(GGMLType t_gate, const uint8_t* base_g, size_t rb_g,
                          GGMLType t_up, const uint8_t* base_u, size_t rb_u,
                          int r_begin, int r_end, int cols, const float* x, float* y_swiglu) {
    constexpr int kTile = 16;
    float gate_buf[kTile];
    float up_buf[kTile];
    for (int r0 = r_begin; r0 < r_end; r0 += kTile) {
        const int r1 = std::min(r0 + kTile, r_end);
        const int count = r1 - r0;
        if (t_gate == t_up) {
            int r = r0;
            for (; r + 2 <= r1; r += 2) {
                const uint8_t* ptrs[4] = {
                    base_g + static_cast<size_t>(r + 0) * rb_g,
                    base_g + static_cast<size_t>(r + 1) * rb_g,
                    base_u + static_cast<size_t>(r + 0) * rb_u,
                    base_u + static_cast<size_t>(r + 1) * rb_u,
                };
                float out4[4];
                avx2_dispatch_rows<4>(t_gate, ptrs, x, cols, out4);
                y_swiglu[r + 0] = detail::silu_f32(out4[0]) * out4[2];
                y_swiglu[r + 1] = detail::silu_f32(out4[1]) * out4[3];
            }
            if (r < r1) {
                const uint8_t* ptrs[2] = {
                    base_g + static_cast<size_t>(r) * rb_g,
                    base_u + static_cast<size_t>(r) * rb_u,
                };
                float out2[2];
                avx2_dispatch_rows<2>(t_gate, ptrs, x, cols, out2);
                y_swiglu[r] = detail::silu_f32(out2[0]) * out2[1];
            }
        } else {
            avx2_gemv_range(t_gate, base_g + static_cast<size_t>(r0) * rb_g, rb_g, 0, count, cols, x, gate_buf);
            avx2_gemv_range(t_up, base_u + static_cast<size_t>(r0) * rb_u, rb_u, 0, count, cols, x, up_buf);
            for (int k = 0; k < count; ++k) {
                y_swiglu[r0 + k] = detail::silu_f32(gate_buf[k]) * up_buf[k];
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
    float out[1] = {0.0f};
    avx2_dispatch_rows<1>(type, ptrs, x, cols, out);
    _mm256_zeroupper();
    return out[0];
#else
    return dot_row_scalar(type, w_row, x, cols);
#endif
}

void gemv_f32_scalar(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                     ThreadPool* pool) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0 || rb == 0) {
        return;
    }
    const auto* base = static_cast<const uint8_t*>(W);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            y[r] = dot_row_scalar(type, base + static_cast<size_t>(r) * rb, x, cols);
        }
    });
}

void gemv_f32_avx2(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                   ThreadPool* pool) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0 || rb == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx2()) {
        gemv_f32_scalar(type, W, rows, cols, x, y, pool);
        return;
    }
    const auto* base = static_cast<const uint8_t*>(W);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx2_gemv_range(type, base, rb, r0, r1, cols, x, y);
    });
#else
    gemv_f32_scalar(type, W, rows, cols, x, y, pool);
#endif
}

void gemv_dual_f32_scalar(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* x, float* y_swiglu,
                          ThreadPool* pool) {
    const size_t rb_g = row_bytes(t_gate, cols);
    const size_t rb_u = row_bytes(t_up, cols);
    if (W_gate == nullptr || W_up == nullptr || x == nullptr || y_swiglu == nullptr ||
        rows <= 0 || cols <= 0 || rb_g == 0 || rb_u == 0) {
        return;
    }
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        for (int r = r0; r < r1; ++r) {
            const float g = dot_row_scalar(t_gate, base_g + static_cast<size_t>(r) * rb_g, x, cols);
            const float u = dot_row_scalar(t_up, base_u + static_cast<size_t>(r) * rb_u, x, cols);
            y_swiglu[r] = detail::silu_f32(g) * u;
        }
    });
}

void gemv_dual_f32_avx2(GGMLType t_gate, const void* W_gate,
                        GGMLType t_up, const void* W_up,
                        int rows, int cols, const float* x, float* y_swiglu,
                        ThreadPool* pool) {
    const size_t rb_g = row_bytes(t_gate, cols);
    const size_t rb_u = row_bytes(t_up, cols);
    if (W_gate == nullptr || W_up == nullptr || x == nullptr || y_swiglu == nullptr ||
        rows <= 0 || cols <= 0 || rb_g == 0 || rb_u == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx2()) {
        gemv_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, x, y_swiglu, pool);
        return;
    }
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx2_gemv_dual_range(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, x, y_swiglu);
    });
#else
    gemv_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, x, y_swiglu, pool);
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

} // namespace q4::cpu
