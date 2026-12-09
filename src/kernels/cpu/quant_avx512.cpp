#include "kernels/cpu/quant_avx512.h"

#include "core/iq_tables.h"
#include "core/thread_pool.h"
#include "kernels/cpu/quant_cpu.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#endif

namespace q4::cpu {
namespace {

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)

// Unsigned (+128 biased) IQ4_NL LUT for _mm512_dpbusd_epi32 (u8 * s8 -> s32).
alignas(16) constexpr uint8_t kIQ4NLValuesU8[16] = {
    1, 24, 45, 63, 79, 93, 106, 118, 129, 141, 153, 166, 181, 197, 217, 241,
};

inline float fp16_to_fp32_fast(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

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

inline int32_t hsum128_epi32(__m128i v) {
    const __m128i shuf = _mm_shuffle_epi32(v, _MM_SHUFFLE(1, 0, 3, 2));
    const __m128i s1 = _mm_add_epi32(v, shuf);
    const __m128i shuf2 = _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1));
    const __m128i s2 = _mm_add_epi32(s1, shuf2);
    return _mm_cvtsi128_si32(s2);
}

inline int32_t hsum256_epi32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    return hsum128_epi32(_mm_add_epi32(lo, hi));
}

template <int kTokens>
inline __m128i reduce_blk_acc_4x(const __m512i blk_acc[kTokens]) {
    if constexpr (kTokens == 1) {
        return _mm_cvtsi32_si128(_mm512_reduce_add_epi32(blk_acc[0]));
    } else if constexpr (kTokens == 2) {
        const int32_t s0 = _mm512_reduce_add_epi32(blk_acc[0]);
        const int32_t s1 = _mm512_reduce_add_epi32(blk_acc[1]);
        return _mm_set_epi32(0, 0, s1, s0);
    } else {
        const __m256i b0 = _mm256_add_epi32(_mm512_castsi512_si256(blk_acc[0]),
                                            _mm512_extracti64x4_epi64(blk_acc[0], 1));
        const __m256i b1 = _mm256_add_epi32(_mm512_castsi512_si256(blk_acc[1]),
                                            _mm512_extracti64x4_epi64(blk_acc[1], 1));
        const __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(blk_acc[2]),
                                            _mm512_extracti64x4_epi64(blk_acc[2], 1));
        const __m256i b3 = [&]() {
            if constexpr (kTokens == 4) {
                return _mm256_add_epi32(_mm512_castsi512_si256(blk_acc[3]),
                                        _mm512_extracti64x4_epi64(blk_acc[3], 1));
            } else {
                return _mm256_setzero_si256();
            }
        }();
        const __m256i c01 = _mm256_hadd_epi32(b0, b1);
        const __m256i c23 = _mm256_hadd_epi32(b2, b3);
        const __m256i d0123 = _mm256_hadd_epi32(c01, c23);
        return _mm_add_epi32(_mm256_castsi256_si128(d0123),
                             _mm256_extracti128_si256(d0123, 1));
    }
}

inline __m128i pack_sub_bsums_8x16(const int16_t bsums[16]) {
    const __m256i bs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bsums));
    const __m256i h = _mm256_hadd_epi16(bs, bs);
    return _mm_unpacklo_epi64(_mm256_castsi256_si128(h),
                              _mm256_extracti128_si256(h, 1));
}

template <int kTokens>
inline __m128 load_xd_f4(const BlockQ8_K* const x_ptrs[kTokens], int blk_idx) {
    if constexpr (kTokens == 1) {
        return _mm_set1_ps(x_ptrs[0][blk_idx].d);
    } else if constexpr (kTokens == 2) {
        return _mm_set_ps(0.0f, 0.0f, x_ptrs[1][blk_idx].d, x_ptrs[0][blk_idx].d);
    } else if constexpr (kTokens == 3) {
        return _mm_set_ps(0.0f, x_ptrs[2][blk_idx].d, x_ptrs[1][blk_idx].d, x_ptrs[0][blk_idx].d);
    } else {
        return _mm_set_ps(x_ptrs[3][blk_idx].d, x_ptrs[2][blk_idx].d,
                          x_ptrs[1][blk_idx].d, x_ptrs[0][blk_idx].d);
    }
}

template <int kRows, int kTokens>
inline void store_tile_out(const __m128 acc_f4[kRows], float out[kRows][4]) {
    for (int r = 0; r < kRows; ++r) {
        alignas(16) float tmp[4];
        _mm_storeu_ps(tmp, acc_f4[r]);
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = tmp[t];
        }
    }
}

inline bool is_vnni_supported_type(GGMLType type) {
    return type == GGMLType::IQ3_S || type == GGMLType::IQ4_XS ||
           type == GGMLType::Q4_K || type == GGMLType::Q8_0 ||
           type == GGMLType::Q5_K || type == GGMLType::Q6_K ||
           type == GGMLType::IQ2_XS || type == GGMLType::IQ2_S ||
           type == GGMLType::IQ3_XXS;
}

inline void avx512_unpack_k4_scales(const uint8_t scales_in[12], uint8_t sc_out[8], __m128i& v_m_i16) {
    uint32_t utmp[4] = {};
    std::memcpy(utmp, scales_in, 12);
    constexpr uint32_t kmask1 = 0x3f3f3f3fu;
    constexpr uint32_t kmask2 = 0x0f0f0f0fu;
    constexpr uint32_t kmask3 = 0x03030303u;
    utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
    utmp[2] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
    utmp[1] = utmp[1] & kmask1;
    utmp[0] = utmp[0] & kmask1;

    const uint64_t sc64 = static_cast<uint64_t>(utmp[0]) | (static_cast<uint64_t>(utmp[2]) << 32);
    const uint64_t m64 = static_cast<uint64_t>(utmp[1]) | (static_cast<uint64_t>(utmp[3]) << 32);
    std::memcpy(sc_out, &sc64, 8);
    v_m_i16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128(static_cast<long long>(m64)));
}

inline __m512 avx512_iq_decode16_u64(uint64_t g0, uint64_t g1, uint8_t sg0, uint8_t sg1, __m512i zero_i) {
    const __m128i g01 = _mm_set_epi64x(static_cast<long long>(g1), static_cast<long long>(g0));
    __m512i m = _mm512_cvtepu8_epi32(g01);
    const __mmask16 sm = static_cast<__mmask16>(
        static_cast<uint16_t>(sg0) | (static_cast<uint16_t>(sg1) << 8));
    m = _mm512_mask_sub_epi32(m, sm, zero_i, m);
    return _mm512_cvtepi32_ps(m);
}

inline __m512 avx512_iq_decode16_u32(uint32_t g0, uint32_t g1, uint32_t g2, uint32_t g3,
                                     uint8_t sg0, uint8_t sg1, __m512i zero_i) {
    const __m128i g = _mm_set_epi32(
        static_cast<int>(g3), static_cast<int>(g2), static_cast<int>(g1), static_cast<int>(g0));
    __m512i m = _mm512_cvtepu8_epi32(g);
    const __mmask16 sm = static_cast<__mmask16>(
        static_cast<uint16_t>(sg0) | (static_cast<uint16_t>(sg1) << 8));
    m = _mm512_mask_sub_epi32(m, sm, zero_i, m);
    return _mm512_cvtepi32_ps(m);
}

inline __m512i avx512_pack_8xu64(uint64_t u0, uint64_t u1, uint64_t u2, uint64_t u3,
                                    uint64_t u4, uint64_t u5, uint64_t u6, uint64_t u7) {
    const __m128i v01 = _mm_set_epi64x(static_cast<long long>(u1), static_cast<long long>(u0));
    const __m128i v23 = _mm_set_epi64x(static_cast<long long>(u3), static_cast<long long>(u2));
    const __m128i v45 = _mm_set_epi64x(static_cast<long long>(u5), static_cast<long long>(u4));
    const __m128i v67 = _mm_set_epi64x(static_cast<long long>(u7), static_cast<long long>(u6));
    const __m256i lo = _mm256_inserti128_si256(_mm256_castsi128_si256(v01), v23, 1);
    const __m256i hi = _mm256_inserti128_si256(_mm256_castsi128_si256(v45), v67, 1);
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

inline __m512i avx512_broadcast_4x_scales(int s0, int s1, int s2, int s3) {
    __m512i v = _mm512_set1_epi32(s0);
    v = _mm512_mask_set1_epi32(v, 0x00F0u, s1);
    v = _mm512_mask_set1_epi32(v, 0x0F00u, s2);
    v = _mm512_mask_set1_epi32(v, 0xF000u, s3);
    return v;
}

alignas(64) constexpr float kHalfPlusNibble[16] = {
    0.5f, 1.5f, 2.5f, 3.5f, 4.5f, 5.5f, 6.5f, 7.5f,
    8.5f, 9.5f, 10.5f, 11.5f, 12.5f, 13.5f, 14.5f, 15.5f,
};

// Reusable scratch for Q8_K activation blocks: stack-allocated up to 64 blocks
// (zero heap alloc for cols <= 4096 at M <= 4 or cols <= 16384 at M = 1),
// thread_local reusable fallback for larger GEMM batches (with re-entrancy guard).
class Q8KBuffer {
public:
    static constexpr int kStackCap = 64;

    ~Q8KBuffer() {
        if (used_tl_flag_ != nullptr) {
            *used_tl_flag_ = false;
        }
    }

    Q8KBuffer() = default;
    Q8KBuffer(const Q8KBuffer&) = delete;
    Q8KBuffer& operator=(const Q8KBuffer&) = delete;

    BlockQ8_K* acquire(int total_blocks) {
        if (total_blocks <= kStackCap) {
            return stack_;
        }
        struct TlPool {
            std::vector<BlockQ8_K> vec;
            bool in_use = false;
        };
        thread_local TlPool tl;
        if (!tl.in_use) {
            tl.in_use = true;
            used_tl_flag_ = &tl.in_use;
            if (tl.vec.size() < static_cast<size_t>(total_blocks)) {
                tl.vec.resize(static_cast<size_t>(total_blocks));
            }
            return tl.vec.data();
        }
        heap_fallback_.resize(static_cast<size_t>(total_blocks));
        return heap_fallback_.data();
    }

private:
    BlockQ8_K stack_[kStackCap]{};
    std::vector<BlockQ8_K> heap_fallback_;
    bool* used_tl_flag_ = nullptr;
};

void quantize_block_q8_k_avx512(const float* x256, BlockQ8_K& dst) {
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    __m512 vmax0 = _mm512_setzero_ps();
    __m512 vmax1 = _mm512_setzero_ps();
    __m512 vmax2 = _mm512_setzero_ps();
    __m512 vmax3 = _mm512_setzero_ps();

    for (int k = 0; k < 4; ++k) {
        const float* p = x256 + static_cast<size_t>(k) * 64;
        const __m512 v0 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(p + 0)), abs_mask));
        const __m512 v1 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(p + 16)), abs_mask));
        const __m512 v2 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(p + 32)), abs_mask));
        const __m512 v3 = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(_mm512_loadu_ps(p + 48)), abs_mask));
        vmax0 = _mm512_max_ps(vmax0, v0);
        vmax1 = _mm512_max_ps(vmax1, v1);
        vmax2 = _mm512_max_ps(vmax2, v2);
        vmax3 = _mm512_max_ps(vmax3, v3);
    }
    const __m512 vmax = _mm512_max_ps(_mm512_max_ps(vmax0, vmax1), _mm512_max_ps(vmax2, vmax3));
    const float amax = _mm512_reduce_max_ps(vmax);

    if (!(amax > 0.0f) || !std::isfinite(amax)) {
        dst.d = 0.0f;
        std::memset(dst.qs, 0, sizeof(dst.qs));
        std::memset(dst.bsums, 0, sizeof(dst.bsums));
        return;
    }

    dst.d = amax / 127.0f;
    const __m512 vid = _mm512_set1_ps(127.0f / amax);
    const __m512i lo_clamp = _mm512_set1_epi32(-127);
    const __m512i hi_clamp = _mm512_set1_epi32(127);

    for (int s = 0; s < 16; ++s) {
        const __m512 vx = _mm512_loadu_ps(x256 + static_cast<size_t>(s) * 16);
        __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(vx, vid));
        q = _mm512_min_epi32(_mm512_max_epi32(q, lo_clamp), hi_clamp);
        dst.bsums[s] = static_cast<int16_t>(_mm512_reduce_add_epi32(q));
        const __m128i b = _mm512_cvtepi32_epi8(q);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst.qs + static_cast<size_t>(s) * 16), b);
    }
}

// -----------------------------------------------------------------------------
// AVX-512 VNNI Q8_K Multi-Token / Multi-Row Kernels
// -----------------------------------------------------------------------------

template <int kRows, int kTokens>
void avx512_vnni_iq3_s_tile(const uint8_t* const row_ptrs[kRows],
                            const BlockQ8_K* const x_ptrs[kTokens],
                            int cols,
                            float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockIQ3_S*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d);
            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int p = 0; p < 4; ++p) {
                const uint32_t qh0 = static_cast<uint32_t>(blk.qh[2 * p + 0]);
                const uint32_t qh1 = static_cast<uint32_t>(blk.qh[2 * p + 1]);
                const uint8_t* qs = blk.qs + static_cast<size_t>(p) * 16;

                auto pair64 = [](uint32_t a, uint32_t b) -> long long {
                    return static_cast<long long>(static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32));
                };
                const long long q0 = pair64(kIQ3SGrid[qs[0]  | ((qh0 << 8) & 256u)], kIQ3SGrid[qs[1]  | ((qh0 << 7) & 256u)]);
                const long long q1 = pair64(kIQ3SGrid[qs[2]  | ((qh0 << 6) & 256u)], kIQ3SGrid[qs[3]  | ((qh0 << 5) & 256u)]);
                const long long q2 = pair64(kIQ3SGrid[qs[4]  | ((qh0 << 4) & 256u)], kIQ3SGrid[qs[5]  | ((qh0 << 3) & 256u)]);
                const long long q3 = pair64(kIQ3SGrid[qs[6]  | ((qh0 << 2) & 256u)], kIQ3SGrid[qs[7]  | ((qh0 << 1) & 256u)]);
                const long long q4 = pair64(kIQ3SGrid[qs[8]  | ((qh1 << 8) & 256u)], kIQ3SGrid[qs[9]  | ((qh1 << 7) & 256u)]);
                const long long q5 = pair64(kIQ3SGrid[qs[10] | ((qh1 << 6) & 256u)], kIQ3SGrid[qs[11] | ((qh1 << 5) & 256u)]);
                const long long q6 = pair64(kIQ3SGrid[qs[12] | ((qh1 << 4) & 256u)], kIQ3SGrid[qs[13] | ((qh1 << 3) & 256u)]);
                const long long q7 = pair64(kIQ3SGrid[qs[14] | ((qh1 << 2) & 256u)], kIQ3SGrid[qs[15] | ((qh1 << 1) & 256u)]);
                const __m512i mag_512 = _mm512_set_epi64(q7, q6, q5, q4, q3, q2, q1, q0);

                uint64_t sign_bits = 0;
                std::memcpy(&sign_bits, blk.signs + static_cast<size_t>(p) * 8, sizeof(sign_bits));
                const __mmask64 smask = static_cast<__mmask64>(sign_bits);

                const uint8_t sc_byte = blk.scales[p];
                const int s0 = 1 + 2 * static_cast<int>(sc_byte & 0x0Fu);
                const int s1 = 1 + 2 * static_cast<int>(sc_byte >> 4);
                // v_scale holds s0/s1 in low 16 bits and 0 in high 16 bits of each 32-bit lane;
                // |dot_p[i]| <= 7620 fits in signed int16_t, so _mm512_madd_epi16 computes dot_p * s exact!
                const __m512i v_scale = _mm512_mask_set1_epi32(_mm512_set1_epi32(s0), 0xFF00u, s1);

                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x_t = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + static_cast<size_t>(p) * 64));
                    const __m512i x_signed = _mm512_mask_sub_epi8(x_t, smask, zero_i, x_t);
                    const __m512i dot_p = _mm512_dpbusd_epi32(zero_i, mag_512, x_signed);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_madd_epi16(dot_p, v_scale));
                }
            }

            const __m128i res128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(res128), d_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_iq4_xs_tile(const uint8_t* const row_ptrs[kRows],
                             const BlockQ8_K* const x_ptrs[kTokens],
                             int cols,
                             float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i lut_u8 = _mm512_broadcast_i32x4(
        _mm_load_si128(reinterpret_cast<const __m128i*>(kIQ4NLValuesU8)));
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    const __m512i perm_idx = _mm512_set_epi64(7, 6, 3, 2, 5, 4, 1, 0);

    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        __m128i sub_bsum_i16[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            sub_bsum_i16[t] = pack_sub_bsums_8x16(x_ptrs[t][b].bsums);
        }

        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockIQ4_XS*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d);

            int16_t scales_s16[8];
            uint32_t scl = 0;
            std::memcpy(&scl, blk.scales_l, sizeof(scl));
            const uint32_t sch = blk.scales_h;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = static_cast<int>((scl >> (4 * ib)) & 0x0Fu) |
                               static_cast<int>(((sch >> (2 * ib)) & 3u) << 4);
                scales_s16[ib] = static_cast<int16_t>(ls - 32);
            }

            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int p = 0; p < 4; ++p) {
                const __m256i raw = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(blk.qs + static_cast<size_t>(p) * 32));
                const __m256i lo_256 = _mm256_and_si256(raw, mask0f_256);
                const __m256i hi_256 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f_256);
                const __m512i idx_512 = _mm512_permutexvar_epi64(
                    perm_idx, _mm512_inserti64x4(_mm512_castsi256_si512(lo_256), hi_256, 1));
                const __m512i w_u8 = _mm512_shuffle_epi8(lut_u8, idx_512);
                const __m512i v_scale = _mm512_mask_set1_epi32(
                    _mm512_set1_epi32(scales_s16[2 * p]), 0xFF00u, scales_s16[2 * p + 1]);

                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x_t = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + static_cast<size_t>(p) * 64));
                    const __m512i dot_p = _mm512_dpbusd_epi32(zero_i, w_u8, x_t);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_mullo_epi32(dot_p, v_scale));
                }
            }

            const __m128i res128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            const __m128i v_scales_i16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(scales_s16));
            int32_t bias_vals[4] = {};
            for (int t = 0; t < kTokens; ++t) {
                const int32_t bsum_w = hsum128_epi32(_mm_madd_epi16(v_scales_i16, sub_bsum_i16[t]));
                bias_vals[t] = bsum_w << 7;
            }
            const __m128i bias_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_vals));
            const __m128i exact_i32 = _mm_sub_epi32(res128, bias_vec);
            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(exact_i32), d_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_q4_k_tile(const uint8_t* const row_ptrs[kRows],
                           const BlockQ8_K* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);

    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        __m128i sub_bsum_i16[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            sub_bsum_i16[t] = pack_sub_bsums_8x16(x_ptrs[t][b].bsums);
        }

        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ4_K*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d);
            const float dmin_w = fp16_to_fp32_fast(blk.dmin);

            uint8_t sc[8];
            __m128i v_m_i16;
            avx512_unpack_k4_scales(blk.scales, sc, v_m_i16);

            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int c = 0; c < 4; ++c) {
                const __m256i raw = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(blk.qs + static_cast<size_t>(c) * 32));
                const __m256i lo_256 = _mm256_and_si256(raw, mask0f_256);
                const __m256i hi_256 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f_256);
                const __m512i q_512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo_256), hi_256, 1);
                const __m512i v_scale = _mm512_mask_set1_epi32(
                    _mm512_set1_epi32(static_cast<int>(sc[2 * c])), 0xFF00u, static_cast<int>(sc[2 * c + 1]));

                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x_t = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + static_cast<size_t>(c) * 64));
                    const __m512i dot_c = _mm512_dpbusd_epi32(zero_i, q_512, x_t);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_madd_epi16(dot_c, v_scale));
                }
            }

            const __m128i pos128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            int32_t neg_vals[4] = {};
            for (int t = 0; t < kTokens; ++t) {
                neg_vals[t] = hsum128_epi32(_mm_madd_epi16(v_m_i16, sub_bsum_i16[t]));
            }
            const __m128i neg128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(neg_vals));

            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            const __m128 dmin_wx = _mm_mul_ps(_mm_set1_ps(dmin_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(pos128), d_wx, acc_f4[r]);
            acc_f4[r] = _mm_fnmadd_ps(_mm_cvtepi32_ps(neg128), dmin_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_q5_k_tile(const uint8_t* const row_ptrs[kRows],
                           const BlockQ8_K* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    const __m256i mask0f_256 = _mm256_set1_epi8(0x0F);
    const __m512i v_16 = _mm512_set1_epi8(16);

    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        __m128i sub_bsum_i16[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            sub_bsum_i16[t] = pack_sub_bsums_8x16(x_ptrs[t][b].bsums);
        }

        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ5_K*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d);
            const float dmin_w = fp16_to_fp32_fast(blk.dmin);

            uint8_t sc[8];
            __m128i v_m_i16;
            avx512_unpack_k4_scales(blk.scales, sc, v_m_i16);

            const __m256i qh_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));

            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int c = 0; c < 4; ++c) {
                const __m256i raw = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(blk.qs + static_cast<size_t>(c) * 32));
                const __m256i lo_256 = _mm256_and_si256(raw, mask0f_256);
                const __m256i hi_256 = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f_256);
                __m512i q_512 = _mm512_inserti64x4(_mm512_castsi256_si512(lo_256), hi_256, 1);

                const __mmask32 m_lo = _mm256_test_epi8_mask(
                    qh_256, _mm256_set1_epi8(static_cast<char>(1u << (2 * c))));
                const __mmask32 m_hi = _mm256_test_epi8_mask(
                    qh_256, _mm256_set1_epi8(static_cast<char>(2u << (2 * c))));
                const __mmask64 m_64 = static_cast<__mmask64>(static_cast<uint32_t>(m_lo)) |
                                       (static_cast<__mmask64>(static_cast<uint32_t>(m_hi)) << 32);
                q_512 = _mm512_mask_add_epi8(q_512, m_64, q_512, v_16);

                const __m512i v_scale = _mm512_mask_set1_epi32(
                    _mm512_set1_epi32(static_cast<int>(sc[2 * c])), 0xFF00u, static_cast<int>(sc[2 * c + 1]));

                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x_t = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + static_cast<size_t>(c) * 64));
                    const __m512i dot_c = _mm512_dpbusd_epi32(zero_i, q_512, x_t);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_madd_epi16(dot_c, v_scale));
                }
            }

            const __m128i pos128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            int32_t neg_vals[4] = {};
            for (int t = 0; t < kTokens; ++t) {
                neg_vals[t] = hsum128_epi32(_mm_madd_epi16(v_m_i16, sub_bsum_i16[t]));
            }
            const __m128i neg128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(neg_vals));

            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            const __m128 dmin_wx = _mm_mul_ps(_mm_set1_ps(dmin_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(pos128), d_wx, acc_f4[r]);
            acc_f4[r] = _mm_fnmadd_ps(_mm_cvtepi32_ps(neg128), dmin_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_q6_k_tile(const uint8_t* const row_ptrs[kRows],
                           const BlockQ8_K* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i mask0f_512 = _mm512_set1_epi8(0x0F);
    const __m512i mask30_512 = _mm512_set1_epi8(0x30);
    const __m512i perm_sc = _mm512_set_epi32(3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0, 0);

    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        __m256i x_bsum_i16[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            x_bsum_i16[t] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x_ptrs[t][b].bsums));
        }

        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ6_K*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d);
            const __m256i v_scales_i16 = _mm256_cvtepi8_epi16(
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.scales)));

            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int n = 0; n < 2; ++n) {
                const __m512i ql_64 = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(blk.ql + static_cast<size_t>(n) * 64));
                const __m256i qh_32 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(blk.qh + static_cast<size_t>(n) * 32));

                const __m512i qh_lo = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_slli_epi16(qh_32, 4)),
                    _mm256_slli_epi16(qh_32, 2), 1);
                const __m512i qh_hi = _mm512_inserti64x4(
                    _mm512_castsi256_si512(qh_32),
                    _mm256_srli_epi16(qh_32, 2), 1);

                const __m512i u0 = _mm512_or_si512(
                    _mm512_and_si512(ql_64, mask0f_512),
                    _mm512_and_si512(qh_lo, mask30_512));
                const __m512i u1 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16(ql_64, 4), mask0f_512),
                    _mm512_and_si512(qh_hi, mask30_512));

                int32_t sc_lo4 = 0;
                int32_t sc_hi4 = 0;
                std::memcpy(&sc_lo4, blk.scales + n * 8 + 0, sizeof(sc_lo4));
                std::memcpy(&sc_hi4, blk.scales + n * 8 + 4, sizeof(sc_hi4));
                const __m512i v_sc0 = _mm512_permutexvar_epi32(
                    perm_sc, _mm512_broadcast_i32x4(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(sc_lo4))));
                const __m512i v_sc1 = _mm512_permutexvar_epi32(
                    perm_sc, _mm512_broadcast_i32x4(_mm_cvtepi8_epi32(_mm_cvtsi32_si128(sc_hi4))));

                const size_t x_off0 = static_cast<size_t>(n) * 128;
                const size_t x_off1 = x_off0 + 64;
                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x0 = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + x_off0));
                    const __m512i x1 = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + x_off1));
                    const __m512i dot0 = _mm512_dpbusd_epi32(zero_i, u0, x0);
                    const __m512i dot1 = _mm512_dpbusd_epi32(zero_i, u1, x1);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_mullo_epi32(dot0, v_sc0));
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_mullo_epi32(dot1, v_sc1));
                }
            }

            const __m128i pos128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            int32_t bias_vals[4] = {};
            for (int t = 0; t < kTokens; ++t) {
                bias_vals[t] = hsum256_epi32(_mm256_madd_epi16(v_scales_i16, x_bsum_i16[t])) << 5;
            }
            const __m128i bias_vec = _mm_loadu_si128(reinterpret_cast<const __m128i*>(bias_vals));
            const __m128i exact_i32 = _mm_sub_epi32(pos128, bias_vec);
            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(exact_i32), d_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_iq2_xs_tile(const uint8_t* const row_ptrs[kRows],
                             const BlockQ8_K* const x_ptrs[kTokens],
                             int cols,
                             float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockIQ2_XS*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d) * 0.125f;
            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int p = 0; p < 4; ++p) {
                const uint16_t* q2 = blk.qs + static_cast<size_t>(p) * 8;
                const __m512i mag_512 = avx512_pack_8xu64(
                    kIQ2XSGrid[q2[0] & 511u], kIQ2XSGrid[q2[1] & 511u],
                    kIQ2XSGrid[q2[2] & 511u], kIQ2XSGrid[q2[3] & 511u],
                    kIQ2XSGrid[q2[4] & 511u], kIQ2XSGrid[q2[5] & 511u],
                    kIQ2XSGrid[q2[6] & 511u], kIQ2XSGrid[q2[7] & 511u]);

                const uint64_t sign_bits =
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[0] >> 9]) << 0) |
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[1] >> 9]) << 8) |
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[2] >> 9]) << 16) |
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[3] >> 9]) << 24) |
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[4] >> 9]) << 32) |
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[5] >> 9]) << 40) |
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[6] >> 9]) << 48) |
                    (static_cast<uint64_t>(kSignsIQ2XS[q2[7] >> 9]) << 56);
                const __mmask64 smask = static_cast<__mmask64>(sign_bits);

                const uint8_t sc0 = blk.scales[2 * p + 0];
                const uint8_t sc1 = blk.scales[2 * p + 1];
                const __m512i v_scale = avx512_broadcast_4x_scales(
                    1 + 2 * static_cast<int>(sc0 & 0x0Fu),
                    1 + 2 * static_cast<int>(sc0 >> 4),
                    1 + 2 * static_cast<int>(sc1 & 0x0Fu),
                    1 + 2 * static_cast<int>(sc1 >> 4));

                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x_t = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + static_cast<size_t>(p) * 64));
                    const __m512i x_signed = _mm512_mask_sub_epi8(x_t, smask, zero_i, x_t);
                    const __m512i dot_p = _mm512_dpbusd_epi32(zero_i, mag_512, x_signed);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_madd_epi16(dot_p, v_scale));
                }
            }

            const __m128i res128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(res128), d_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_iq2_s_tile(const uint8_t* const row_ptrs[kRows],
                            const BlockQ8_K* const x_ptrs[kTokens],
                            int cols,
                            float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockIQ2_S*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d) * 0.125f;
            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int p = 0; p < 4; ++p) {
                const uint32_t qh0 = static_cast<uint32_t>(blk.qh[2 * p + 0]);
                const uint32_t qh1 = static_cast<uint32_t>(blk.qh[2 * p + 1]);
                const uint8_t* qs = blk.qs + static_cast<size_t>(p) * 8;
                const __m512i mag_512 = avx512_pack_8xu64(
                    kIQ2SGrid[qs[0] | ((qh0 << 8) & 0x300u)],
                    kIQ2SGrid[qs[1] | ((qh0 << 6) & 0x300u)],
                    kIQ2SGrid[qs[2] | ((qh0 << 4) & 0x300u)],
                    kIQ2SGrid[qs[3] | ((qh0 << 2) & 0x300u)],
                    kIQ2SGrid[qs[4] | ((qh1 << 8) & 0x300u)],
                    kIQ2SGrid[qs[5] | ((qh1 << 6) & 0x300u)],
                    kIQ2SGrid[qs[6] | ((qh1 << 4) & 0x300u)],
                    kIQ2SGrid[qs[7] | ((qh1 << 2) & 0x300u)]);

                uint64_t sign_bits = 0;
                std::memcpy(&sign_bits, blk.qs + 32 + static_cast<size_t>(p) * 8, sizeof(sign_bits));
                const __mmask64 smask = static_cast<__mmask64>(sign_bits);

                const uint8_t sc0 = blk.scales[2 * p + 0];
                const uint8_t sc1 = blk.scales[2 * p + 1];
                const __m512i v_scale = avx512_broadcast_4x_scales(
                    1 + 2 * static_cast<int>(sc0 & 0x0Fu),
                    1 + 2 * static_cast<int>(sc0 >> 4),
                    1 + 2 * static_cast<int>(sc1 & 0x0Fu),
                    1 + 2 * static_cast<int>(sc1 >> 4));

                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x_t = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + static_cast<size_t>(p) * 64));
                    const __m512i x_signed = _mm512_mask_sub_epi8(x_t, smask, zero_i, x_t);
                    const __m512i dot_p = _mm512_dpbusd_epi32(zero_i, mag_512, x_signed);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_madd_epi16(dot_p, v_scale));
                }
            }

            const __m128i res128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(res128), d_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_iq3_xxs_tile(const uint8_t* const row_ptrs[kRows],
                              const BlockQ8_K* const x_ptrs[kTokens],
                              int cols,
                              float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    __m128 acc_f4[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc_f4[r] = _mm_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const __m128 xd4 = load_xd_f4<kTokens>(x_ptrs, b);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockIQ3_XXS*>(row_ptrs[r])[b];
            const float d_w = fp16_to_fp32_fast(blk.d) * 0.25f;
            __m512i blk_acc[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                blk_acc[t] = zero_i;
            }

            for (int p = 0; p < 4; ++p) {
                uint32_t aux0 = 0;
                uint32_t aux1 = 0;
                std::memcpy(&aux0, blk.qs + 64 + static_cast<size_t>(p) * 8 + 0, sizeof(aux0));
                std::memcpy(&aux1, blk.qs + 64 + static_cast<size_t>(p) * 8 + 4, sizeof(aux1));
                const uint8_t* qs = blk.qs + static_cast<size_t>(p) * 16;

                auto pair64 = [](uint32_t a, uint32_t b32) -> uint64_t {
                    return static_cast<uint64_t>(a) | (static_cast<uint64_t>(b32) << 32);
                };
                const __m512i mag_512 = avx512_pack_8xu64(
                    pair64(kIQ3XXSGrid[qs[0]],  kIQ3XXSGrid[qs[1]]),
                    pair64(kIQ3XXSGrid[qs[2]],  kIQ3XXSGrid[qs[3]]),
                    pair64(kIQ3XXSGrid[qs[4]],  kIQ3XXSGrid[qs[5]]),
                    pair64(kIQ3XXSGrid[qs[6]],  kIQ3XXSGrid[qs[7]]),
                    pair64(kIQ3XXSGrid[qs[8]],  kIQ3XXSGrid[qs[9]]),
                    pair64(kIQ3XXSGrid[qs[10]], kIQ3XXSGrid[qs[11]]),
                    pair64(kIQ3XXSGrid[qs[12]], kIQ3XXSGrid[qs[13]]),
                    pair64(kIQ3XXSGrid[qs[14]], kIQ3XXSGrid[qs[15]]));

                const uint64_t sign_bits =
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux0 >> 0) & 127u]) << 0) |
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux0 >> 7) & 127u]) << 8) |
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux0 >> 14) & 127u]) << 16) |
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux0 >> 21) & 127u]) << 24) |
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux1 >> 0) & 127u]) << 32) |
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux1 >> 7) & 127u]) << 40) |
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux1 >> 14) & 127u]) << 48) |
                    (static_cast<uint64_t>(kSignsIQ2XS[(aux1 >> 21) & 127u]) << 56);
                const __mmask64 smask = static_cast<__mmask64>(sign_bits);

                const int s0 = 1 + 2 * static_cast<int>(aux0 >> 28);
                const int s1 = 1 + 2 * static_cast<int>(aux1 >> 28);
                const __m512i v_scale = _mm512_mask_set1_epi32(_mm512_set1_epi32(s0), 0xFF00u, s1);

                for (int t = 0; t < kTokens; ++t) {
                    const __m512i x_t = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(x_ptrs[t][b].qs + static_cast<size_t>(p) * 64));
                    const __m512i x_signed = _mm512_mask_sub_epi8(x_t, smask, zero_i, x_t);
                    const __m512i dot_p = _mm512_dpbusd_epi32(zero_i, mag_512, x_signed);
                    blk_acc[t] = _mm512_add_epi32(blk_acc[t], _mm512_madd_epi16(dot_p, v_scale));
                }
            }

            const __m128i res128 = reduce_blk_acc_4x<kTokens>(blk_acc);
            const __m128 d_wx = _mm_mul_ps(_mm_set1_ps(d_w), xd4);
            acc_f4[r] = _mm_fmadd_ps(_mm_cvtepi32_ps(res128), d_wx, acc_f4[r]);
        }
    }

    store_tile_out<kRows, kTokens>(acc_f4, out);
}

template <int kRows, int kTokens>
void avx512_vnni_q8_0_tile(const uint8_t* const row_ptrs[kRows],
                           const BlockQ8_K* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 32;
    const int nb_full256 = nb / 8;
    const int nb_tail = nb % 8;

    const __m512i zero_i = _mm512_setzero_si512();
    const __m512i x80_512 = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m256i zero_256 = _mm256_setzero_si256();
    const __m256i x80_256 = _mm256_set1_epi8(static_cast<char>(0x80));

    __m256 acc_8[kRows][kTokens];
    float tail_f[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc_8[r][t] = _mm256_setzero_ps();
            tail_f[r][t] = 0.0f;
        }
    }

    for (int b256 = 0; b256 < nb_full256; ++b256) {
        __m256i bias_i32[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            const __m128i sb16 = pack_sub_bsums_8x16(x_ptrs[t][b256].bsums);
            bias_i32[t] = _mm256_slli_epi32(_mm256_cvtepi16_epi32(sb16), 7);
        }

        for (int r = 0; r < kRows; ++r) {
            const auto* blks = reinterpret_cast<const BlockQ8_0*>(row_ptrs[r]) + static_cast<size_t>(b256) * 8;
            const __m128i d16 = _mm_set_epi16(
                static_cast<short>(blks[7].d), static_cast<short>(blks[6].d),
                static_cast<short>(blks[5].d), static_cast<short>(blks[4].d),
                static_cast<short>(blks[3].d), static_cast<short>(blks[2].d),
                static_cast<short>(blks[1].d), static_cast<short>(blks[0].d));
            const __m256 d_f32 = _mm256_cvtph_ps(d16);

            auto load_pair_u8 = [&](int j0, int j1) {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[j0].qs));
                const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[j1].qs));
                return _mm512_xor_si512(_mm512_inserti64x4(_mm512_castsi256_si512(a), b, 1), x80_512);
            };
            const __m512i w01 = load_pair_u8(0, 1);
            const __m512i w23 = load_pair_u8(2, 3);
            const __m512i w45 = load_pair_u8(4, 5);
            const __m512i w67 = load_pair_u8(6, 7);

            for (int t = 0; t < kTokens; ++t) {
                const int8_t* xp = x_ptrs[t][b256].qs;
                const __m512i p01 = _mm512_dpbusd_epi32(zero_i, w01, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xp + 0)));
                const __m512i p23 = _mm512_dpbusd_epi32(zero_i, w23, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xp + 64)));
                const __m512i p45 = _mm512_dpbusd_epi32(zero_i, w45, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xp + 128)));
                const __m512i p67 = _mm512_dpbusd_epi32(zero_i, w67, _mm512_loadu_si512(reinterpret_cast<const __m512i*>(xp + 192)));

                const __m256i a0 = _mm256_hadd_epi32(_mm512_castsi512_si256(p01), _mm512_extracti64x4_epi64(p01, 1));
                const __m256i a1 = _mm256_hadd_epi32(_mm512_castsi512_si256(p23), _mm512_extracti64x4_epi64(p23, 1));
                const __m256i a2 = _mm256_hadd_epi32(_mm512_castsi512_si256(p45), _mm512_extracti64x4_epi64(p45, 1));
                const __m256i a3 = _mm256_hadd_epi32(_mm512_castsi512_si256(p67), _mm512_extracti64x4_epi64(p67, 1));
                const __m256i b0 = _mm256_hadd_epi32(a0, a1);
                const __m256i b1 = _mm256_hadd_epi32(a2, a3);
                const __m256i sum8 = _mm256_add_epi32(
                    _mm256_permute2x128_si256(b0, b1, 0x20),
                    _mm256_permute2x128_si256(b0, b1, 0x31));

                const __m256i exact8 = _mm256_sub_epi32(sum8, bias_i32[t]);
                const __m256 prod8 = _mm256_mul_ps(_mm256_cvtepi32_ps(exact8), d_f32);
                acc_8[r][t] = _mm256_fmadd_ps(prod8, _mm256_set1_ps(x_ptrs[t][b256].d), acc_8[r][t]);
            }
        }
    }

    if (nb_tail > 0) {
        for (int r = 0; r < kRows; ++r) {
            const auto* blks = reinterpret_cast<const BlockQ8_0*>(row_ptrs[r]) + static_cast<size_t>(nb_full256) * 8;
            for (int j = 0; j < nb_tail; ++j) {
                const float d_w = fp16_to_fp32_fast(blks[j].d);
                const __m256i w_u8 = _mm256_xor_si256(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blks[j].qs)), x80_256);
                for (int t = 0; t < kTokens; ++t) {
                    const BlockQ8_K& xblk = x_ptrs[t][nb_full256];
                    const __m256i x_s8 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(xblk.qs + static_cast<size_t>(j) * 32));
                    const __m256i dot_v = _mm256_dpbusd_epi32(zero_256, w_u8, x_s8);
                    const int32_t sum_x = static_cast<int32_t>(xblk.bsums[2 * j]) +
                                          static_cast<int32_t>(xblk.bsums[2 * j + 1]);
                    const int32_t exact = hsum256_epi32(dot_v) - (sum_x << 7);
                    tail_f[r][t] += static_cast<float>(exact) * (d_w * xblk.d);
                }
            }
        }
    }

    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = hsum256_ps(acc_8[r][t]) + tail_f[r][t];
        }
    }
}

template <int kRows, int kTokens>
void avx512_vnni_dispatch_tile(GGMLType type,
                               const uint8_t* const row_ptrs[kRows],
                               const BlockQ8_K* const x_ptrs[kTokens],
                               int cols,
                               float out[kRows][4]) {
    switch (type) {
        case GGMLType::IQ3_S:   avx512_vnni_iq3_s_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ4_XS:  avx512_vnni_iq4_xs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q4_K:    avx512_vnni_q4_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q5_K:    avx512_vnni_q5_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q6_K:    avx512_vnni_q6_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ2_XS:  avx512_vnni_iq2_xs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ2_S:   avx512_vnni_iq2_s_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ3_XXS: avx512_vnni_iq3_xxs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q8_0:    avx512_vnni_q8_0_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        default:
            for (int r = 0; r < kRows; ++r) {
                for (int t = 0; t < kTokens; ++t) {
                    out[r][t] = 0.0f;
                }
            }
            break;
    }
}

// -----------------------------------------------------------------------------
// AVX-512F FP32 Multi-Token / Multi-Row Kernels (F32, F16, BF16, Q4_0 + Fallback)
// -----------------------------------------------------------------------------

template <int kRows, int kTokens>
void avx512_fp32_f32_tile(const uint8_t* const row_ptrs[kRows],
                          const float* const x_ptrs[kTokens],
                          int cols,
                          float out[kRows][4]) {
    __m512 acc[kRows][kTokens];
    float tail[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
            tail[r][t] = 0.0f;
        }
    }
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m512 vx[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            vx[t] = _mm512_loadu_ps(x_ptrs[t] + c);
        }
        for (int r = 0; r < kRows; ++r) {
            const __m512 vw = _mm512_loadu_ps(reinterpret_cast<const float*>(row_ptrs[r]) + c);
            for (int t = 0; t < kTokens; ++t) {
                acc[r][t] = _mm512_fmadd_ps(vw, vx[t], acc[r][t]);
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
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]) + tail[r][t];
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_f16_tile(const uint8_t* const row_ptrs[kRows],
                          const float* const x_ptrs[kTokens],
                          int cols,
                          float out[kRows][4]) {
    __m512 acc[kRows][kTokens];
    float tail[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
            tail[r][t] = 0.0f;
        }
    }
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m512 vx[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            vx[t] = _mm512_loadu_ps(x_ptrs[t] + c);
        }
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m512 vw = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)));
            for (int t = 0; t < kTokens; ++t) {
                acc[r][t] = _mm512_fmadd_ps(vw, vx[t], acc[r][t]);
            }
        }
    }
    for (; c < cols; ++c) {
        for (int r = 0; r < kRows; ++r) {
            const float wv = fp16_to_fp32_fast(reinterpret_cast<const uint16_t*>(row_ptrs[r])[c]);
            for (int t = 0; t < kTokens; ++t) {
                tail[r][t] += wv * x_ptrs[t][c];
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]) + tail[r][t];
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_bf16_tile(const uint8_t* const row_ptrs[kRows],
                           const float* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    __m512 acc[kRows][kTokens];
    float tail[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
            tail[r][t] = 0.0f;
        }
    }
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        __m512 vx[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            vx[t] = _mm512_loadu_ps(x_ptrs[t] + c);
        }
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
            const __m512 vw = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
            for (int t = 0; t < kTokens; ++t) {
                acc[r][t] = _mm512_fmadd_ps(vw, vx[t], acc[r][t]);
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
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]) + tail[r][t];
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_q4_0_tile(const uint8_t* const row_ptrs[kRows],
                           const float* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 32;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i eight = _mm512_set1_epi32(8);
    __m512 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        __m512 x0[kTokens], x1[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 32;
            x0[t] = _mm512_loadu_ps(xp + 0);
            x1[t] = _mm512_loadu_ps(xp + 16);
        }
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ4_0*>(row_ptrs[r])[b];
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_fast(blk.d));
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m512i b32 = _mm512_cvtepu8_epi32(raw);
            const __m512 lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b32, mask0f), eight));
            const __m512 hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b32, 4), eight));
            for (int t = 0; t < kTokens; ++t) {
                const __m512 p = _mm512_fmadd_ps(hi, x1[t], _mm512_mul_ps(lo, x0[t]));
                acc[r][t] = _mm512_fmadd_ps(vd, p, acc[r][t]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_q8_0_tile(const uint8_t* const row_ptrs[kRows],
                           const float* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 32;
    __m512 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        __m512 x0[kTokens], x1[kTokens];
        for (int t = 0; t < kTokens; ++t) {
            const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 32;
            x0[t] = _mm512_loadu_ps(xp + 0);
            x1[t] = _mm512_loadu_ps(xp + 16);
        }
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ8_0*>(row_ptrs[r])[b];
            const __m512 vd = _mm512_set1_ps(fp16_to_fp32_fast(blk.d));
            const __m512 w0 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 0))));
            const __m512 w1 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16))));
            for (int t = 0; t < kTokens; ++t) {
                const __m512 p = _mm512_fmadd_ps(w1, x1[t], _mm512_mul_ps(w0, x0[t]));
                acc[r][t] = _mm512_fmadd_ps(vd, p, acc[r][t]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_q4_k_tile(const uint8_t* const row_ptrs[kRows],
                           const float* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    __m512 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        float dmin_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ4_K*>(row_ptrs[r])[b];
            d_rows[r] = fp16_to_fp32_fast(blk.d);
            dmin_rows[r] = fp16_to_fp32_fast(blk.dmin);
        }
        for (int c = 0; c < 4; ++c) {
            __m512 x0[kTokens], x1[kTokens], x2[kTokens], x3[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(c) * 64;
                x0[t] = _mm512_loadu_ps(xp + 0);
                x1[t] = _mm512_loadu_ps(xp + 16);
                x2[t] = _mm512_loadu_ps(xp + 32);
                x3[t] = _mm512_loadu_ps(xp + 48);
            }
            const int is = 2 * c;
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockQ4_K*>(row_ptrs[r])[b];
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                detail::get_scale_min_k4(is + 0, blk.scales, sc1, m1);
                detail::get_scale_min_k4(is + 1, blk.scales, sc2, m2);
                const __m512 vd1 = _mm512_set1_ps(d_rows[r] * static_cast<float>(sc1));
                const __m512 vnm1 = _mm512_set1_ps(-dmin_rows[r] * static_cast<float>(m1));
                const __m512 vd2 = _mm512_set1_ps(d_rows[r] * static_cast<float>(sc2));
                const __m512 vnm2 = _mm512_set1_ps(-dmin_rows[r] * static_cast<float>(m2));

                const uint8_t* q = blk.qs + static_cast<size_t>(c) * 32;
                const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 0)));
                const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16)));
                const __m512 w0 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_and_si512(b0, mask0f)), vnm1);
                const __m512 w1 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_and_si512(b1, mask0f)), vnm1);
                const __m512 w2 = _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 4)), vnm2);
                const __m512 w3 = _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(_mm512_srli_epi32(b1, 4)), vnm2);

                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm512_fmadd_ps(w0, x0[t], acc[r][t]);
                    acc[r][t] = _mm512_fmadd_ps(w1, x1[t], acc[r][t]);
                    acc[r][t] = _mm512_fmadd_ps(w2, x2[t], acc[r][t]);
                    acc[r][t] = _mm512_fmadd_ps(w3, x3[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_q5_k_tile(const uint8_t* const row_ptrs[kRows],
                           const float* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i sixteen = _mm512_set1_epi32(16);
    __m512 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        float dmin_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ5_K*>(row_ptrs[r])[b];
            d_rows[r] = fp16_to_fp32_fast(blk.d);
            dmin_rows[r] = fp16_to_fp32_fast(blk.dmin);
        }
        for (int c = 0; c < 4; ++c) {
            __m512 x0[kTokens], x1[kTokens], x2[kTokens], x3[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(c) * 64;
                x0[t] = _mm512_loadu_ps(xp + 0);
                x1[t] = _mm512_loadu_ps(xp + 16);
                x2[t] = _mm512_loadu_ps(xp + 32);
                x3[t] = _mm512_loadu_ps(xp + 48);
            }
            const int is = 2 * c;
            const __m256i v_u1 = _mm256_set1_epi8(static_cast<char>(1u << (2 * c)));
            const __m256i v_u2 = _mm256_set1_epi8(static_cast<char>(2u << (2 * c)));

            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockQ5_K*>(row_ptrs[r])[b];
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                detail::get_scale_min_k4(is + 0, blk.scales, sc1, m1);
                detail::get_scale_min_k4(is + 1, blk.scales, sc2, m2);
                const __m512 vd1 = _mm512_set1_ps(d_rows[r] * static_cast<float>(sc1));
                const __m512 vnm1 = _mm512_set1_ps(-dmin_rows[r] * static_cast<float>(m1));
                const __m512 vd2 = _mm512_set1_ps(d_rows[r] * static_cast<float>(sc2));
                const __m512 vnm2 = _mm512_set1_ps(-dmin_rows[r] * static_cast<float>(m2));

                const __m256i qh_256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk.qh));
                const __mmask32 hm1 = _mm256_test_epi8_mask(qh_256, v_u1);
                const __mmask32 hm2 = _mm256_test_epi8_mask(qh_256, v_u2);

                const uint8_t* q = blk.qs + static_cast<size_t>(c) * 32;
                const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 0)));
                const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16)));

                const __m512i b0_lo = _mm512_and_si512(b0, mask0f);
                const __m512i b1_lo = _mm512_and_si512(b1, mask0f);
                const __m512i b0_hi = _mm512_srli_epi32(b0, 4);
                const __m512i b1_hi = _mm512_srli_epi32(b1, 4);

                const __m512i q_lo0 = _mm512_mask_add_epi32(b0_lo, static_cast<__mmask16>(hm1), b0_lo, sixteen);
                const __m512i q_lo1 = _mm512_mask_add_epi32(b1_lo, static_cast<__mmask16>(hm1 >> 16), b1_lo, sixteen);
                const __m512i q_hi0 = _mm512_mask_add_epi32(b0_hi, static_cast<__mmask16>(hm2), b0_hi, sixteen);
                const __m512i q_hi1 = _mm512_mask_add_epi32(b1_hi, static_cast<__mmask16>(hm2 >> 16), b1_hi, sixteen);

                const __m512 w0 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(q_lo0), vnm1);
                const __m512 w1 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(q_lo1), vnm1);
                const __m512 w2 = _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(q_hi0), vnm2);
                const __m512 w3 = _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(q_hi1), vnm2);

                for (int t = 0; t < kTokens; ++t) {
                    acc[r][t] = _mm512_fmadd_ps(w0, x0[t], acc[r][t]);
                    acc[r][t] = _mm512_fmadd_ps(w1, x1[t], acc[r][t]);
                    acc[r][t] = _mm512_fmadd_ps(w2, x2[t], acc[r][t]);
                    acc[r][t] = _mm512_fmadd_ps(w3, x3[t], acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_q6_k_tile(const uint8_t* const row_ptrs[kRows],
                           const float* const x_ptrs[kTokens],
                           int cols,
                           float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i mask03 = _mm512_set1_epi32(0x03);
    const __m512i thirty_two = _mm512_set1_epi32(32);
    __m512 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            d_rows[r] = fp16_to_fp32_fast(reinterpret_cast<const BlockQ6_K*>(row_ptrs[r])[b].d);
        }
        for (int n = 0; n < 2; ++n) {
            for (int quarter = 0; quarter < 4; ++quarter) {
                __m512 x0[kTokens], x1[kTokens];
                for (int t = 0; t < kTokens; ++t) {
                    const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 +
                                      static_cast<size_t>(n) * 128 + static_cast<size_t>(quarter) * 32;
                    x0[t] = _mm512_loadu_ps(xp + 0);
                    x1[t] = _mm512_loadu_ps(xp + 16);
                }
                const int ql_off = n * 64 + (quarter & 1) * 32;
                const int qh_off = n * 32;
                const int qh_shift = quarter * 2;
                const bool hi_nib = (quarter >= 2);
                const int sc_base = n * 8 + quarter * 2;

                for (int r = 0; r < kRows; ++r) {
                    const auto& blk = reinterpret_cast<const BlockQ6_K*>(row_ptrs[r])[b];
                    const __m512 vds0 = _mm512_set1_ps(d_rows[r] * static_cast<float>(blk.scales[sc_base + 0]));
                    const __m512 vds1 = _mm512_set1_ps(d_rows[r] * static_cast<float>(blk.scales[sc_base + 1]));

                    const __m512i ql0 = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.ql + ql_off + 0)));
                    const __m512i ql1 = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.ql + ql_off + 16)));
                    const __m512i qh0 = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qh + qh_off + 0)));
                    const __m512i qh1 = _mm512_cvtepu8_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qh + qh_off + 16)));

                    const __m512i lo0 = hi_nib ? _mm512_srli_epi32(ql0, 4) : _mm512_and_si512(ql0, mask0f);
                    const __m512i lo1 = hi_nib ? _mm512_srli_epi32(ql1, 4) : _mm512_and_si512(ql1, mask0f);
                    const __m512i hi0 = _mm512_slli_epi32(
                        _mm512_and_si512(_mm512_srli_epi32(qh0, qh_shift), mask03), 4);
                    const __m512i hi1 = _mm512_slli_epi32(
                        _mm512_and_si512(_mm512_srli_epi32(qh1, qh_shift), mask03), 4);

                    const __m512 w0 = _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(lo0, hi0), thirty_two)), vds0);
                    const __m512 w1 = _mm512_mul_ps(
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_or_si512(lo1, hi1), thirty_two)), vds1);

                    for (int t = 0; t < kTokens; ++t) {
                        acc[r][t] = _mm512_fmadd_ps(w0, x0[t], acc[r][t]);
                        acc[r][t] = _mm512_fmadd_ps(w1, x1[t], acc[r][t]);
                    }
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_iq2_xs_tile(const uint8_t* const row_ptrs[kRows],
                             const float* const x_ptrs[kTokens],
                             int cols,
                             float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    constexpr int kAccCols = (kTokens == 1) ? 2 : kTokens;
    __m512 acc[kRows][kAccCols];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kAccCols; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            d_rows[r] = fp16_to_fp32_fast(reinterpret_cast<const BlockIQ2_XS*>(row_ptrs[r])[b].d) * 0.25f;
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m512 x0[kTokens], x1[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib32) * 32;
                x0[t] = _mm512_loadu_ps(xp + 0);
                x1[t] = _mm512_loadu_ps(xp + 16);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ2_XS*>(row_ptrs[r])[b];
                const uint8_t sc = blk.scales[ib32];
                const __m512 vdb0 = _mm512_set1_ps(d_rows[r] * kHalfPlusNibble[sc & 0x0Fu]);
                const __m512 vdb1 = _mm512_set1_ps(d_rows[r] * kHalfPlusNibble[sc >> 4]);
                const uint16_t* q2 = blk.qs + static_cast<size_t>(ib32) * 4;

                const __m512 w0 = _mm512_mul_ps(
                    avx512_iq_decode16_u64(kIQ2XSGrid[q2[0] & 511u], kIQ2XSGrid[q2[1] & 511u],
                                           kSignsIQ2XS[q2[0] >> 9], kSignsIQ2XS[q2[1] >> 9], zero_i),
                    vdb0);
                const __m512 w1 = _mm512_mul_ps(
                    avx512_iq_decode16_u64(kIQ2XSGrid[q2[2] & 511u], kIQ2XSGrid[q2[3] & 511u],
                                           kSignsIQ2XS[q2[2] >> 9], kSignsIQ2XS[q2[3] >> 9], zero_i),
                    vdb1);

                if constexpr (kTokens == 1) {
                    acc[r][0] = _mm512_fmadd_ps(w0, x0[0], acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(w1, x1[0], acc[r][1]);
                } else {
                    for (int t = 0; t < kTokens; ++t) {
                        acc[r][t] = _mm512_fmadd_ps(w0, x0[t], acc[r][t]);
                        acc[r][t] = _mm512_fmadd_ps(w1, x1[t], acc[r][t]);
                    }
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        if constexpr (kTokens == 1) {
            out[r][0] = _mm512_reduce_add_ps(_mm512_add_ps(acc[r][0], acc[r][1]));
        } else {
            for (int t = 0; t < kTokens; ++t) {
                out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
            }
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_iq2_s_tile(const uint8_t* const row_ptrs[kRows],
                            const float* const x_ptrs[kTokens],
                            int cols,
                            float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    constexpr int kAccCols = (kTokens == 1) ? 2 : kTokens;
    __m512 acc[kRows][kAccCols];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kAccCols; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            d_rows[r] = fp16_to_fp32_fast(reinterpret_cast<const BlockIQ2_S*>(row_ptrs[r])[b].d) * 0.25f;
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m512 x0[kTokens], x1[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib32) * 32;
                x0[t] = _mm512_loadu_ps(xp + 0);
                x1[t] = _mm512_loadu_ps(xp + 16);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ2_S*>(row_ptrs[r])[b];
                const uint8_t sc = blk.scales[ib32];
                const __m512 vdb0 = _mm512_set1_ps(d_rows[r] * kHalfPlusNibble[sc & 0x0Fu]);
                const __m512 vdb1 = _mm512_set1_ps(d_rows[r] * kHalfPlusNibble[sc >> 4]);
                const uint32_t qh = static_cast<uint32_t>(blk.qh[ib32]);
                const uint8_t* qs = blk.qs + static_cast<size_t>(ib32) * 4;
                const uint8_t* signs = blk.qs + 32 + static_cast<size_t>(ib32) * 4;

                const __m512 w0 = _mm512_mul_ps(
                    avx512_iq_decode16_u64(
                        kIQ2SGrid[qs[0] | ((qh << 8) & 0x300u)],
                        kIQ2SGrid[qs[1] | ((qh << 6) & 0x300u)],
                        signs[0], signs[1], zero_i),
                    vdb0);
                const __m512 w1 = _mm512_mul_ps(
                    avx512_iq_decode16_u64(
                        kIQ2SGrid[qs[2] | ((qh << 4) & 0x300u)],
                        kIQ2SGrid[qs[3] | ((qh << 2) & 0x300u)],
                        signs[2], signs[3], zero_i),
                    vdb1);

                if constexpr (kTokens == 1) {
                    acc[r][0] = _mm512_fmadd_ps(w0, x0[0], acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(w1, x1[0], acc[r][1]);
                } else {
                    for (int t = 0; t < kTokens; ++t) {
                        acc[r][t] = _mm512_fmadd_ps(w0, x0[t], acc[r][t]);
                        acc[r][t] = _mm512_fmadd_ps(w1, x1[t], acc[r][t]);
                    }
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        if constexpr (kTokens == 1) {
            out[r][0] = _mm512_reduce_add_ps(_mm512_add_ps(acc[r][0], acc[r][1]));
        } else {
            for (int t = 0; t < kTokens; ++t) {
                out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
            }
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_iq3_xxs_tile(const uint8_t* const row_ptrs[kRows],
                              const float* const x_ptrs[kTokens],
                              int cols,
                              float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    constexpr int kAccCols = (kTokens == 1) ? 2 : kTokens;
    __m512 acc[kRows][kAccCols];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kAccCols; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            d_rows[r] = fp16_to_fp32_fast(reinterpret_cast<const BlockIQ3_XXS*>(row_ptrs[r])[b].d) * 0.5f;
        }
        for (int ib32 = 0; ib32 < 8; ++ib32) {
            __m512 x0[kTokens], x1[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib32) * 32;
                x0[t] = _mm512_loadu_ps(xp + 0);
                x1[t] = _mm512_loadu_ps(xp + 16);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ3_XXS*>(row_ptrs[r])[b];
                uint32_t aux32 = 0;
                std::memcpy(&aux32, blk.qs + 64 + static_cast<size_t>(ib32) * 4, sizeof(aux32));
                const __m512 vdb = _mm512_set1_ps(d_rows[r] * kHalfPlusNibble[aux32 >> 28]);
                const uint8_t* qs = blk.qs + static_cast<size_t>(ib32) * 8;

                const uint8_t sg0 = kSignsIQ2XS[(aux32 >> 0) & 127u];
                const uint8_t sg1 = kSignsIQ2XS[(aux32 >> 7) & 127u];
                const uint8_t sg2 = kSignsIQ2XS[(aux32 >> 14) & 127u];
                const uint8_t sg3 = kSignsIQ2XS[(aux32 >> 21) & 127u];

                const __m512 w0 = _mm512_mul_ps(
                    avx512_iq_decode16_u32(
                        kIQ3XXSGrid[qs[0]], kIQ3XXSGrid[qs[1]],
                        kIQ3XXSGrid[qs[2]], kIQ3XXSGrid[qs[3]], sg0, sg1, zero_i),
                    vdb);
                const __m512 w1 = _mm512_mul_ps(
                    avx512_iq_decode16_u32(
                        kIQ3XXSGrid[qs[4]], kIQ3XXSGrid[qs[5]],
                        kIQ3XXSGrid[qs[6]], kIQ3XXSGrid[qs[7]], sg2, sg3, zero_i),
                    vdb);

                if constexpr (kTokens == 1) {
                    acc[r][0] = _mm512_fmadd_ps(w0, x0[0], acc[r][0]);
                    acc[r][1] = _mm512_fmadd_ps(w1, x1[0], acc[r][1]);
                } else {
                    for (int t = 0; t < kTokens; ++t) {
                        acc[r][t] = _mm512_fmadd_ps(w0, x0[t], acc[r][t]);
                        acc[r][t] = _mm512_fmadd_ps(w1, x1[t], acc[r][t]);
                    }
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        if constexpr (kTokens == 1) {
            out[r][0] = _mm512_reduce_add_ps(_mm512_add_ps(acc[r][0], acc[r][1]));
        } else {
            for (int t = 0; t < kTokens; ++t) {
                out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
            }
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_iq3_s_tile(const uint8_t* const row_ptrs[kRows],
                            const float* const x_ptrs[kTokens],
                            int cols,
                            float out[kRows][4]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    __m512 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            d_rows[r] = fp16_to_fp32_fast(reinterpret_cast<const BlockIQ3_S*>(row_ptrs[r])[b].d);
        }
        for (int sub = 0; sub < 8; ++sub) {
            __m512 x0[kTokens], x1[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(sub) * 32;
                x0[t] = _mm512_loadu_ps(xp + 0);
                x1[t] = _mm512_loadu_ps(xp + 16);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ3_S*>(row_ptrs[r])[b];
                const uint8_t sc_byte = blk.scales[sub / 2];
                const int sc_nib = (sub & 1) ? (sc_byte >> 4) : (sc_byte & 0x0F);
                const __m512 vdb = _mm512_set1_ps(d_rows[r] * static_cast<float>(1 + 2 * sc_nib));
                const uint32_t qh_byte = static_cast<uint32_t>(blk.qh[sub]);
                const uint8_t* qs = blk.qs + static_cast<size_t>(sub) * 8;
                const uint8_t* signs = blk.signs + static_cast<size_t>(sub) * 4;

                const uint32_t g0 = kIQ3SGrid[qs[0] | ((qh_byte << 8) & 256u)];
                const uint32_t g1 = kIQ3SGrid[qs[1] | ((qh_byte << 7) & 256u)];
                const uint32_t g2 = kIQ3SGrid[qs[2] | ((qh_byte << 6) & 256u)];
                const uint32_t g3 = kIQ3SGrid[qs[3] | ((qh_byte << 5) & 256u)];
                const uint32_t g4 = kIQ3SGrid[qs[4] | ((qh_byte << 4) & 256u)];
                const uint32_t g5 = kIQ3SGrid[qs[5] | ((qh_byte << 3) & 256u)];
                const uint32_t g6 = kIQ3SGrid[qs[6] | ((qh_byte << 2) & 256u)];
                const uint32_t g7 = kIQ3SGrid[qs[7] | ((qh_byte << 1) & 256u)];

                const __m128i g_lo = _mm_set_epi32(
                    static_cast<int>(g3), static_cast<int>(g2), static_cast<int>(g1), static_cast<int>(g0));
                const __m128i g_hi = _mm_set_epi32(
                    static_cast<int>(g7), static_cast<int>(g6), static_cast<int>(g5), static_cast<int>(g4));
                __m512i m0 = _mm512_cvtepu8_epi32(g_lo);
                __m512i m1 = _mm512_cvtepu8_epi32(g_hi);

                const __mmask16 s0 = static_cast<__mmask16>(
                    static_cast<uint16_t>(signs[0]) | (static_cast<uint16_t>(signs[1]) << 8));
                const __mmask16 s1 = static_cast<__mmask16>(
                    static_cast<uint16_t>(signs[2]) | (static_cast<uint16_t>(signs[3]) << 8));
                m0 = _mm512_mask_sub_epi32(m0, s0, zero_i, m0);
                m1 = _mm512_mask_sub_epi32(m1, s1, zero_i, m1);

                const __m512 w0 = _mm512_cvtepi32_ps(m0);
                const __m512 w1 = _mm512_cvtepi32_ps(m1);
                for (int t = 0; t < kTokens; ++t) {
                    const __m512 p = _mm512_fmadd_ps(w1, x1[t], _mm512_mul_ps(w0, x0[t]));
                    acc[r][t] = _mm512_fmadd_ps(vdb, p, acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_iq4_xs_tile(const uint8_t* const row_ptrs[kRows],
                             const float* const x_ptrs[kTokens],
                             int cols,
                             float out[kRows][4]) {
    const int nb = cols / 256;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIQ4NLValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 acc[kRows][kTokens];
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            acc[r][t] = _mm512_setzero_ps();
        }
    }
    for (int b = 0; b < nb; ++b) {
        float d_rows[kRows];
        for (int r = 0; r < kRows; ++r) {
            d_rows[r] = fp16_to_fp32_fast(reinterpret_cast<const BlockIQ4_XS*>(row_ptrs[r])[b].d);
        }
        for (int ib = 0; ib < 8; ++ib) {
            __m512 x0[kTokens], x1[kTokens];
            for (int t = 0; t < kTokens; ++t) {
                const float* xp = x_ptrs[t] + static_cast<size_t>(b) * 256 + static_cast<size_t>(ib) * 32;
                x0[t] = _mm512_loadu_ps(xp + 0);
                x1[t] = _mm512_loadu_ps(xp + 16);
            }
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ4_XS*>(row_ptrs[r])[b];
                const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                               (((blk.scales_h >> (2 * ib)) & 3) << 4);
                const __m512 vdl = _mm512_set1_ps(d_rows[r] * static_cast<float>(ls - 32));

                const __m128i raw = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(blk.qs + static_cast<size_t>(ib) * 16));
                const __m128i lo_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(raw, mask0f));
                const __m128i hi_i8 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f));
                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
                for (int t = 0; t < kTokens; ++t) {
                    const __m512 p = _mm512_fmadd_ps(w1, x1[t], _mm512_mul_ps(w0, x0[t]));
                    acc[r][t] = _mm512_fmadd_ps(vdl, p, acc[r][t]);
                }
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        for (int t = 0; t < kTokens; ++t) {
            out[r][t] = _mm512_reduce_add_ps(acc[r][t]);
        }
    }
}

template <int kRows, int kTokens>
void avx512_fp32_dispatch_tile(GGMLType type,
                               const uint8_t* const row_ptrs[kRows],
                               const float* const x_ptrs[kTokens],
                               int cols,
                               float out[kRows][4]) {
    switch (type) {
        case GGMLType::F32:     avx512_fp32_f32_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::F16:     avx512_fp32_f16_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::BF16:    avx512_fp32_bf16_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q4_0:    avx512_fp32_q4_0_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q8_0:    avx512_fp32_q8_0_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q4_K:    avx512_fp32_q4_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q5_K:    avx512_fp32_q5_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::Q6_K:    avx512_fp32_q6_k_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ2_XS:  avx512_fp32_iq2_xs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ2_S:   avx512_fp32_iq2_s_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ3_XXS: avx512_fp32_iq3_xxs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ3_S:   avx512_fp32_iq3_s_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        case GGMLType::IQ4_XS:  avx512_fp32_iq4_xs_tile<kRows, kTokens>(row_ptrs, x_ptrs, cols, out); break;
        default:
            for (int r = 0; r < kRows; ++r) {
                for (int t = 0; t < kTokens; ++t) {
                    out[r][t] = 0.0f;
                }
            }
            break;
    }
}

// -----------------------------------------------------------------------------
// Unified Tile Drivers (Shared by GEMV, GEMM, Dual, and Row-Range)
// -----------------------------------------------------------------------------

template <int kTokens>
void avx512_gemm_chunk_tokens(GGMLType type, const uint8_t* base, size_t rb,
                              int r_begin, int r_end, int cols,
                              const float* const x_f32_ptrs[kTokens],
                              const BlockQ8_K* const x_q8_ptrs[kTokens],
                              bool use_vnni,
                              float* y_base, int y_stride) {
    int r = r_begin;
    for (; r + 4 <= r_end; r += 4) {
        const uint8_t* ptrs[4] = {
            base + static_cast<size_t>(r + 0) * rb,
            base + static_cast<size_t>(r + 1) * rb,
            base + static_cast<size_t>(r + 2) * rb,
            base + static_cast<size_t>(r + 3) * rb,
        };
        float out[4][4];
        if (use_vnni) {
            avx512_vnni_dispatch_tile<4, kTokens>(type, ptrs, x_q8_ptrs, cols, out);
        } else {
            avx512_fp32_dispatch_tile<4, kTokens>(type, ptrs, x_f32_ptrs, cols, out);
        }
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
        if (use_vnni) {
            avx512_vnni_dispatch_tile<1, kTokens>(type, ptrs, x_q8_ptrs, cols, out);
        } else {
            avx512_fp32_dispatch_tile<1, kTokens>(type, ptrs, x_f32_ptrs, cols, out);
        }
        for (int t = 0; t < kTokens; ++t) {
            y_base[static_cast<size_t>(t) * y_stride + r] = out[0][t];
        }
    }
}

template <int kTokens>
void avx512_gemm_dual_chunk_tokens(GGMLType t_gate, const uint8_t* base_g, size_t rb_g,
                                   GGMLType t_up, const uint8_t* base_u, size_t rb_u,
                                   int r_begin, int r_end, int cols,
                                   const float* const x_f32_ptrs[kTokens],
                                   const BlockQ8_K* const x_q8_ptrs[kTokens],
                                   bool use_vnni_g, bool use_vnni_u,
                                   float* y_base, int y_stride) {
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
        if (use_vnni_g) {
            avx512_vnni_dispatch_tile<4, kTokens>(t_gate, ptrs_g, x_q8_ptrs, cols, g_out);
        } else {
            avx512_fp32_dispatch_tile<4, kTokens>(t_gate, ptrs_g, x_f32_ptrs, cols, g_out);
        }
        if (use_vnni_u) {
            avx512_vnni_dispatch_tile<4, kTokens>(t_up, ptrs_u, x_q8_ptrs, cols, u_out);
        } else {
            avx512_fp32_dispatch_tile<4, kTokens>(t_up, ptrs_u, x_f32_ptrs, cols, u_out);
        }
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
        if (use_vnni_g) {
            avx512_vnni_dispatch_tile<1, kTokens>(t_gate, ptrs_g, x_q8_ptrs, cols, g_out);
        } else {
            avx512_fp32_dispatch_tile<1, kTokens>(t_gate, ptrs_g, x_f32_ptrs, cols, g_out);
        }
        if (use_vnni_u) {
            avx512_vnni_dispatch_tile<1, kTokens>(t_up, ptrs_u, x_q8_ptrs, cols, u_out);
        } else {
            avx512_fp32_dispatch_tile<1, kTokens>(t_up, ptrs_u, x_f32_ptrs, cols, u_out);
        }
        for (int t = 0; t < kTokens; ++t) {
            y_base[static_cast<size_t>(t) * y_stride + r] = detail::silu_f32(g_out[0][t]) * u_out[0][t];
        }
    }
}

void avx512_gemm_range_preq8(GGMLType type, const uint8_t* base, size_t rb,
                             int r_begin, int r_end, int cols,
                             const float* X, const BlockQ8_K* X_q8, int nb_q8,
                             int n_tokens, float* Y, int y_stride, bool use_vnni) {
    // Process in L1-friendly 16-row chunks when n_tokens > 4 so W stays cached across all tokens.
    const int r_step = (n_tokens > 4) ? 16 : (r_end - r_begin);
    for (int r0 = r_begin; r0 < r_end; r0 += r_step) {
        const int r1 = std::min(r0 + r_step, r_end);
        for (int t0 = 0; t0 < n_tokens; t0 += 4) {
            const int m = std::min(4, n_tokens - t0);
            const float* xf[4] = {};
            const BlockQ8_K* xq[4] = {};
            for (int t = 0; t < m; ++t) {
                xf[t] = X + static_cast<size_t>(t0 + t) * cols;
                xq[t] = (X_q8 != nullptr) ? (X_q8 + static_cast<size_t>(t0 + t) * nb_q8) : nullptr;
            }
            float* yb = Y + static_cast<size_t>(t0) * y_stride;
            switch (m) {
                case 1: avx512_gemm_chunk_tokens<1>(type, base, rb, r0, r1, cols, xf, xq, use_vnni, yb, y_stride); break;
                case 2: avx512_gemm_chunk_tokens<2>(type, base, rb, r0, r1, cols, xf, xq, use_vnni, yb, y_stride); break;
                case 3: avx512_gemm_chunk_tokens<3>(type, base, rb, r0, r1, cols, xf, xq, use_vnni, yb, y_stride); break;
                case 4: avx512_gemm_chunk_tokens<4>(type, base, rb, r0, r1, cols, xf, xq, use_vnni, yb, y_stride); break;
                default: break;
            }
        }
    }
}

void avx512_gemm_dual_range_preq8(GGMLType t_gate, const uint8_t* base_g, size_t rb_g,
                                  GGMLType t_up, const uint8_t* base_u, size_t rb_u,
                                  int r_begin, int r_end, int cols,
                                  const float* X, const BlockQ8_K* X_q8, int nb_q8,
                                  int n_tokens, float* Y_swiglu, int y_stride,
                                  bool use_vnni_g, bool use_vnni_u) {
    const int r_step = (n_tokens > 4) ? 16 : (r_end - r_begin);
    for (int r0 = r_begin; r0 < r_end; r0 += r_step) {
        const int r1 = std::min(r0 + r_step, r_end);
        for (int t0 = 0; t0 < n_tokens; t0 += 4) {
            const int m = std::min(4, n_tokens - t0);
            const float* xf[4] = {};
            const BlockQ8_K* xq[4] = {};
            for (int t = 0; t < m; ++t) {
                xf[t] = X + static_cast<size_t>(t0 + t) * cols;
                xq[t] = (X_q8 != nullptr) ? (X_q8 + static_cast<size_t>(t0 + t) * nb_q8) : nullptr;
            }
            float* yb = Y_swiglu + static_cast<size_t>(t0) * y_stride;
            switch (m) {
                case 1: avx512_gemm_dual_chunk_tokens<1>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xf, xq, use_vnni_g, use_vnni_u, yb, y_stride); break;
                case 2: avx512_gemm_dual_chunk_tokens<2>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xf, xq, use_vnni_g, use_vnni_u, yb, y_stride); break;
                case 3: avx512_gemm_dual_chunk_tokens<3>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xf, xq, use_vnni_g, use_vnni_u, yb, y_stride); break;
                case 4: avx512_gemm_dual_chunk_tokens<4>(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, xf, xq, use_vnni_g, use_vnni_u, yb, y_stride); break;
                default: break;
            }
        }
    }
}

const BlockQ8_K* prepare_q8_batch(Q8KBuffer& buf, const float* X, int n_tokens, int cols, int& nb_q8) {
    nb_q8 = (cols + 255) / 256;
    BlockQ8_K* x_q8 = buf.acquire(n_tokens * nb_q8);
    for (int t = 0; t < n_tokens; ++t) {
        quantize_row_q8_k_avx512(X + static_cast<size_t>(t) * cols,
                                 x_q8 + static_cast<size_t>(t) * nb_q8, cols);
    }
    return x_q8;
}

#endif // x86/x64

} // namespace

void quantize_row_q8_k_avx512(const float* x, BlockQ8_K* out, int cols) {
    if (x == nullptr || out == nullptr || cols <= 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    const int nb_full = cols / 256;
    for (int b = 0; b < nb_full; ++b) {
        quantize_block_q8_k_avx512(x + static_cast<size_t>(b) * 256, out[b]);
    }
    const int rem = cols - nb_full * 256;
    if (rem > 0) {
        float tail[256] = {};
        std::memcpy(tail, x + static_cast<size_t>(nb_full) * 256, static_cast<size_t>(rem) * sizeof(float));
        quantize_block_q8_k_avx512(tail, out[nb_full]);
    }
    _mm256_zeroupper();
#else
    quantize_row_q8_k(x, out, cols);
#endif
}

float dot_row_avx512(GGMLType type, const void* w_row, const float* x, int cols) {
    if (w_row == nullptr || x == nullptr || cols <= 0 || row_bytes(type, cols) == 0) {
        return 0.0f;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        return dot_row_avx2(type, w_row, x, cols);
    }
    const uint8_t* ptrs[1] = {static_cast<const uint8_t*>(w_row)};
    const float* xf[1] = {x};
    float out[1][4] = {};
    avx512_fp32_dispatch_tile<1, 1>(type, ptrs, xf, cols, out);
    _mm256_zeroupper();
    return out[0][0];
#else
    return dot_row_scalar(type, w_row, x, cols);
#endif
}

float dot_row_avx512_vnni(GGMLType type, const void* w_row, const float* x, int cols) {
    if (w_row == nullptr || x == nullptr || cols <= 0 || row_bytes(type, cols) == 0) {
        return 0.0f;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512_vnni() || !is_vnni_supported_type(type)) {
        return dot_row_avx512(type, w_row, x, cols);
    }
    Q8KBuffer buf;
    int nb_q8 = 0;
    const BlockQ8_K* x_q8 = prepare_q8_batch(buf, x, 1, cols, nb_q8);
    const uint8_t* ptrs[1] = {static_cast<const uint8_t*>(w_row)};
    const BlockQ8_K* xq[1] = {x_q8};
    float out[1][4] = {};
    avx512_vnni_dispatch_tile<1, 1>(type, ptrs, xq, cols, out);
    _mm256_zeroupper();
    return out[0][0];
#else
    return dot_row_scalar(type, w_row, x, cols);
#endif
}

void gemv_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                            const float* x, float* y_out) {
    gemm_rows_range_avx512(type, W, row0, row1, cols, x, 1, y_out, row1);
}

void gemv_dual_rows_range_avx512(GGMLType t_gate, const void* W_gate,
                                 GGMLType t_up, const void* W_up,
                                 int row0, int row1, int cols,
                                 const float* x, float* y_swiglu_out) {
    gemm_dual_rows_range_avx512(t_gate, W_gate, t_up, W_up, row0, row1, cols, x, 1, y_swiglu_out, row1);
}

void gemm_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                            const float* X, int n_tokens, float* Y_out, int y_stride) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y_out == nullptr ||
        row0 < 0 || row1 <= row0 || cols <= 0 || n_tokens <= 0 || y_stride < row1 || rb == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        const auto* base = static_cast<const uint8_t*>(W);
        for (int tok = 0; tok < n_tokens; ++tok) {
            const float* xt = X + static_cast<size_t>(tok) * cols;
            float* yt = Y_out + static_cast<size_t>(tok) * y_stride;
            for (int r = row0; r < row1; ++r) {
                yt[r] = dot_row_avx2(type, base + static_cast<size_t>(r) * rb, xt, cols);
            }
        }
        return;
    }
    const bool use_vnni = cpu_has_avx512_vnni() && is_vnni_supported_type(type);
    Q8KBuffer buf;
    int nb_q8 = 0;
    const BlockQ8_K* x_q8 = use_vnni ? prepare_q8_batch(buf, X, n_tokens, cols, nb_q8) : nullptr;
    avx512_gemm_range_preq8(type, static_cast<const uint8_t*>(W), rb,
                            row0, row1, cols, X, x_q8, nb_q8, n_tokens, Y_out, y_stride, use_vnni);
    _mm256_zeroupper();
#else
    const auto* base = static_cast<const uint8_t*>(W);
    for (int tok = 0; tok < n_tokens; ++tok) {
        const float* xt = X + static_cast<size_t>(tok) * cols;
        float* yt = Y_out + static_cast<size_t>(tok) * y_stride;
        for (int r = row0; r < row1; ++r) {
            yt[r] = dot_row_scalar(type, base + static_cast<size_t>(r) * rb, xt, cols);
        }
    }
#endif
}

void gemm_dual_rows_range_avx512(GGMLType t_gate, const void* W_gate,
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
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        const auto* base_g = static_cast<const uint8_t*>(W_gate);
        const auto* base_u = static_cast<const uint8_t*>(W_up);
        for (int tok = 0; tok < n_tokens; ++tok) {
            const float* xt = X + static_cast<size_t>(tok) * cols;
            float* yt = Y_swiglu_out + static_cast<size_t>(tok) * y_stride;
            for (int r = row0; r < row1; ++r) {
                const float g = dot_row_avx2(t_gate, base_g + static_cast<size_t>(r) * rb_g, xt, cols);
                const float u = dot_row_avx2(t_up, base_u + static_cast<size_t>(r) * rb_u, xt, cols);
                yt[r] = detail::silu_f32(g) * u;
            }
        }
        return;
    }
    const bool vnni_ok = cpu_has_avx512_vnni();
    const bool use_vnni_g = vnni_ok && is_vnni_supported_type(t_gate);
    const bool use_vnni_u = vnni_ok && is_vnni_supported_type(t_up);
    Q8KBuffer buf;
    int nb_q8 = 0;
    const BlockQ8_K* x_q8 = (use_vnni_g || use_vnni_u)
                                ? prepare_q8_batch(buf, X, n_tokens, cols, nb_q8)
                                : nullptr;
    avx512_gemm_dual_range_preq8(t_gate, static_cast<const uint8_t*>(W_gate), rb_g,
                                 t_up, static_cast<const uint8_t*>(W_up), rb_u,
                                 row0, row1, cols, X, x_q8, nb_q8, n_tokens, Y_swiglu_out, y_stride,
                                 use_vnni_g, use_vnni_u);
    _mm256_zeroupper();
#else
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    for (int tok = 0; tok < n_tokens; ++tok) {
        const float* xt = X + static_cast<size_t>(tok) * cols;
        float* yt = Y_swiglu_out + static_cast<size_t>(tok) * y_stride;
        for (int r = row0; r < row1; ++r) {
            const float g = dot_row_scalar(t_gate, base_g + static_cast<size_t>(r) * rb_g, xt, cols);
            const float u = dot_row_scalar(t_up, base_u + static_cast<size_t>(r) * rb_u, xt, cols);
            yt[r] = detail::silu_f32(g) * u;
        }
    }
#endif
}

void gemv_f32_avx512(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                     ThreadPool* pool) {
    gemm_f32_avx512(type, W, rows, cols, x, 1, y, pool);
}

void gemv_dual_f32_avx512(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* x, float* y_swiglu,
                          ThreadPool* pool) {
    gemm_dual_f32_avx512(t_gate, W_gate, t_up, W_up, rows, cols, x, 1, y_swiglu, pool);
}

void gemm_f32_avx512(GGMLType type, const void* W, int rows, int cols,
                     const float* X, int n_tokens, float* Y,
                     ThreadPool* pool) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y == nullptr || rows <= 0 || cols <= 0 || n_tokens <= 0 || rb == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        gemm_f32_avx2(type, W, rows, cols, X, n_tokens, Y, pool);
        return;
    }
    const bool use_vnni = cpu_has_avx512_vnni() && is_vnni_supported_type(type);
    Q8KBuffer buf;
    int nb_q8 = 0;
    const BlockQ8_K* x_q8 = use_vnni ? prepare_q8_batch(buf, X, n_tokens, cols, nb_q8) : nullptr;
    const auto* base = static_cast<const uint8_t*>(W);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx512_gemm_range_preq8(type, base, rb, r0, r1, cols, X, x_q8, nb_q8, n_tokens, Y, rows, use_vnni);
        _mm256_zeroupper();
    });
#else
    gemm_f32_scalar(type, W, rows, cols, X, n_tokens, Y, pool);
#endif
}

void gemm_dual_f32_avx512(GGMLType t_gate, const void* W_gate,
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
    if (!cpu_has_avx512f()) {
        gemm_dual_f32_avx2(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
        return;
    }
    const bool vnni_ok = cpu_has_avx512_vnni();
    const bool use_vnni_g = vnni_ok && is_vnni_supported_type(t_gate);
    const bool use_vnni_u = vnni_ok && is_vnni_supported_type(t_up);
    Q8KBuffer buf;
    int nb_q8 = 0;
    const BlockQ8_K* x_q8 = (use_vnni_g || use_vnni_u)
                                ? prepare_q8_batch(buf, X, n_tokens, cols, nb_q8)
                                : nullptr;
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx512_gemm_dual_range_preq8(t_gate, base_g, rb_g, t_up, base_u, rb_u,
                                     r0, r1, cols, X, x_q8, nb_q8, n_tokens, Y_swiglu, rows,
                                     use_vnni_g, use_vnni_u);
        _mm256_zeroupper();
    });
#else
    gemm_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
#endif
}

void gemv_fp32_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                                 const float* x, float* y_out) {
    gemm_fp32_rows_range_avx512(type, W, row0, row1, cols, x, 1, y_out, row1);
}

void gemv_dual_fp32_rows_range_avx512(GGMLType t_gate, const void* W_gate,
                                      GGMLType t_up, const void* W_up,
                                      int row0, int row1, int cols,
                                      const float* x, float* y_swiglu_out) {
    gemm_dual_fp32_rows_range_avx512(t_gate, W_gate, t_up, W_up, row0, row1, cols, x, 1, y_swiglu_out, row1);
}

void gemm_fp32_rows_range_avx512(GGMLType type, const void* W, int row0, int row1, int cols,
                                 const float* X, int n_tokens, float* Y_out, int y_stride) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y_out == nullptr ||
        row0 < 0 || row1 <= row0 || cols <= 0 || n_tokens <= 0 || y_stride < row1 || rb == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        gemm_rows_range_fp32(type, W, row0, row1, cols, X, n_tokens, Y_out, y_stride);
        return;
    }
    avx512_gemm_range_preq8(type, static_cast<const uint8_t*>(W), rb,
                            row0, row1, cols, X, nullptr, 0, n_tokens, Y_out, y_stride, false);
    _mm256_zeroupper();
#else
    gemm_rows_range_fp32(type, W, row0, row1, cols, X, n_tokens, Y_out, y_stride);
#endif
}

void gemm_dual_fp32_rows_range_avx512(GGMLType t_gate, const void* W_gate,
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
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        gemm_dual_rows_range_fp32(t_gate, W_gate, t_up, W_up,
                                  row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
        return;
    }
    avx512_gemm_dual_range_preq8(t_gate, static_cast<const uint8_t*>(W_gate), rb_g,
                                 t_up, static_cast<const uint8_t*>(W_up), rb_u,
                                 row0, row1, cols, X, nullptr, 0, n_tokens, Y_swiglu_out, y_stride,
                                 false, false);
    _mm256_zeroupper();
#else
    gemm_dual_rows_range_fp32(t_gate, W_gate, t_up, W_up,
                              row0, row1, cols, X, n_tokens, Y_swiglu_out, y_stride);
#endif
}

void gemm_f32_avx512_fp32(GGMLType type, const void* W, int rows, int cols,
                          const float* X, int n_tokens, float* Y,
                          ThreadPool* pool) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || X == nullptr || Y == nullptr || rows <= 0 || cols <= 0 || n_tokens <= 0 || rb == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        gemm_f32_avx2(type, W, rows, cols, X, n_tokens, Y, pool);
        return;
    }
    const auto* base = static_cast<const uint8_t*>(W);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx512_gemm_range_preq8(type, base, rb, r0, r1, cols, X, nullptr, 0, n_tokens, Y, rows, false);
        _mm256_zeroupper();
    });
#else
    gemm_f32_scalar(type, W, rows, cols, X, n_tokens, Y, pool);
#endif
}

void gemm_dual_f32_avx512_fp32(GGMLType t_gate, const void* W_gate,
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
    if (!cpu_has_avx512f()) {
        gemm_dual_f32_avx2(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
        return;
    }
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx512_gemm_dual_range_preq8(t_gate, base_g, rb_g, t_up, base_u, rb_u,
                                     r0, r1, cols, X, nullptr, 0, n_tokens, Y_swiglu, rows,
                                     false, false);
        _mm256_zeroupper();
    });
#else
    gemm_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, X, n_tokens, Y_swiglu, pool);
#endif
}

} // namespace q4::cpu
