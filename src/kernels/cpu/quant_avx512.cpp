#include "kernels/cpu/quant_avx512.h"

#include "core/iq_tables.h"
#include "core/thread_pool.h"
#include "kernels/cpu/quant_cpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#endif

namespace q4::cpu {
namespace {

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)

inline float fp16_to_fp32_fast(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(h))));
}

template <int kRows>
void avx512_f32_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    __m512 acc[kRows];
    float tail[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
        tail[r] = 0.0f;
    }
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m512 vx = _mm512_loadu_ps(x + c);
        for (int r = 0; r < kRows; ++r) {
            const float* wp = reinterpret_cast<const float*>(row_ptrs[r]) + c;
            acc[r] = _mm512_fmadd_ps(_mm512_loadu_ps(wp), vx, acc[r]);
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
        out[r] = _mm512_reduce_add_ps(acc[r]) + tail[r];
    }
}

template <int kRows>
void avx512_f16_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    __m512 acc[kRows];
    float tail[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
        tail[r] = 0.0f;
    }
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m512 vx = _mm512_loadu_ps(x + c);
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
            acc[r] = _mm512_fmadd_ps(_mm512_cvtph_ps(h), vx, acc[r]);
        }
    }
    for (; c < cols; ++c) {
        const float xv = x[c];
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]);
            tail[r] += fp16_to_fp32_fast(wp[c]) * xv;
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = _mm512_reduce_add_ps(acc[r]) + tail[r];
    }
}

template <int kRows>
void avx512_bf16_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    __m512 acc[kRows];
    float tail[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
        tail[r] = 0.0f;
    }
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        const __m512 vx = _mm512_loadu_ps(x + c);
        for (int r = 0; r < kRows; ++r) {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(row_ptrs[r]) + c;
            const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp));
            const __m512 w = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
            acc[r] = _mm512_fmadd_ps(w, vx, acc[r]);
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
        out[r] = _mm512_reduce_add_ps(acc[r]) + tail[r];
    }
}

template <int kRows>
void avx512_q4_0_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 32;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    const __m512i eight = _mm512_set1_epi32(8);
    __m512 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
    }
    for (int b = 0; b < nb; ++b) {
        const float* xp = x + static_cast<size_t>(b) * 32;
        const __m512 x0 = _mm512_loadu_ps(xp + 0);
        const __m512 x1 = _mm512_loadu_ps(xp + 16);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ4_0*>(row_ptrs[r])[b];
            const float d = fp16_to_fp32_fast(blk.d);
            const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs));
            const __m512i b32 = _mm512_cvtepu8_epi32(raw);
            const __m512 lo = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(b32, mask0f), eight));
            const __m512 hi = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(b32, 4), eight));
            const __m512 p = _mm512_fmadd_ps(hi, x1, _mm512_mul_ps(lo, x0));
            acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(d), p, acc[r]);
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = _mm512_reduce_add_ps(acc[r]);
    }
}

template <int kRows>
void avx512_q8_0_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 32;
    __m512 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
    }
    for (int b = 0; b < nb; ++b) {
        const float* xp = x + static_cast<size_t>(b) * 32;
        const __m512 x0 = _mm512_loadu_ps(xp + 0);
        const __m512 x1 = _mm512_loadu_ps(xp + 16);
        for (int r = 0; r < kRows; ++r) {
            const auto& blk = reinterpret_cast<const BlockQ8_0*>(row_ptrs[r])[b];
            const float d = fp16_to_fp32_fast(blk.d);
            const __m512 w0 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 0))));
            const __m512 w1 = _mm512_cvtepi32_ps(
                _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.qs + 16))));
            const __m512 p = _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0));
            acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(d), p, acc[r]);
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = _mm512_reduce_add_ps(acc[r]);
    }
}

template <int kRows>
void avx512_q4_k_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 256;
    const __m512i mask0f = _mm512_set1_epi32(0x0F);
    __m512 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const float* xp_blk = x + static_cast<size_t>(b) * 256;
        for (int c = 0; c < 4; ++c) {
            const float* xp = xp_blk + static_cast<size_t>(c) * 64;
            const __m512 x0 = _mm512_loadu_ps(xp + 0);
            const __m512 x1 = _mm512_loadu_ps(xp + 16);
            const __m512 x2 = _mm512_loadu_ps(xp + 32);
            const __m512 x3 = _mm512_loadu_ps(xp + 48);
            const int is = 2 * c;

            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockQ4_K*>(row_ptrs[r])[b];
                const float d_blk = fp16_to_fp32_fast(blk.d);
                const float dmin_blk = fp16_to_fp32_fast(blk.dmin);
                uint8_t sc1 = 0, m1 = 0, sc2 = 0, m2 = 0;
                detail::get_scale_min_k4(is + 0, blk.scales, sc1, m1);
                detail::get_scale_min_k4(is + 1, blk.scales, sc2, m2);
                const __m512 vd1 = _mm512_set1_ps(d_blk * static_cast<float>(sc1));
                const __m512 vnm1 = _mm512_set1_ps(-dmin_blk * static_cast<float>(m1));
                const __m512 vd2 = _mm512_set1_ps(d_blk * static_cast<float>(sc2));
                const __m512 vnm2 = _mm512_set1_ps(-dmin_blk * static_cast<float>(m2));

                const uint8_t* q = blk.qs + static_cast<size_t>(c) * 32;
                const __m512i b0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 0)));
                const __m512i b1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(q + 16)));

                const __m512 w0 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_and_si512(b0, mask0f)), vnm1);
                const __m512 w1 = _mm512_fmadd_ps(vd1, _mm512_cvtepi32_ps(_mm512_and_si512(b1, mask0f)), vnm1);
                const __m512 w2 = _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(_mm512_srli_epi32(b0, 4)), vnm2);
                const __m512 w3 = _mm512_fmadd_ps(vd2, _mm512_cvtepi32_ps(_mm512_srli_epi32(b1, 4)), vnm2);

                acc[r] = _mm512_fmadd_ps(w0, x0, acc[r]);
                acc[r] = _mm512_fmadd_ps(w1, x1, acc[r]);
                acc[r] = _mm512_fmadd_ps(w2, x2, acc[r]);
                acc[r] = _mm512_fmadd_ps(w3, x3, acc[r]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = _mm512_reduce_add_ps(acc[r]);
    }
}

template <int kRows>
void avx512_iq3_s_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 256;
    const __m512i zero_i = _mm512_setzero_si512();
    __m512 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const float* xp_blk = x + static_cast<size_t>(b) * 256;
        for (int sub = 0; sub < 8; ++sub) {
            const float* xp = xp_blk + static_cast<size_t>(sub) * 32;
            const __m512 x0 = _mm512_loadu_ps(xp + 0);
            const __m512 x1 = _mm512_loadu_ps(xp + 16);

            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ3_S*>(row_ptrs[r])[b];
                const float d = fp16_to_fp32_fast(blk.d);
                const uint8_t sc_byte = blk.scales[sub / 2];
                const int sc_nib = (sub & 1) ? (sc_byte >> 4) : (sc_byte & 0x0F);
                const float db = d * static_cast<float>(1 + 2 * sc_nib);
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
                const __m512 p = _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0));
                acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(db), p, acc[r]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = _mm512_reduce_add_ps(acc[r]);
    }
}

template <int kRows>
void avx512_iq4_xs_rows(const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    const int nb = cols / 256;
    const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kIQ4NLValues));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    __m512 acc[kRows];
    for (int r = 0; r < kRows; ++r) {
        acc[r] = _mm512_setzero_ps();
    }

    for (int b = 0; b < nb; ++b) {
        const float* xp_blk = x + static_cast<size_t>(b) * 256;
        for (int ib = 0; ib < 8; ++ib) {
            const float* xp = xp_blk + static_cast<size_t>(ib) * 32;
            const __m512 x0 = _mm512_loadu_ps(xp + 0);
            const __m512 x1 = _mm512_loadu_ps(xp + 16);
            for (int r = 0; r < kRows; ++r) {
                const auto& blk = reinterpret_cast<const BlockIQ4_XS*>(row_ptrs[r])[b];
                const float d = fp16_to_fp32_fast(blk.d);
                const int ls = ((blk.scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                               (((blk.scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);

                const __m128i raw = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(blk.qs + static_cast<size_t>(ib) * 16));
                const __m128i lo_idx = _mm_and_si128(raw, mask0f);
                const __m128i hi_idx = _mm_and_si128(_mm_srli_epi16(raw, 4), mask0f);
                const __m128i lo_i8 = _mm_shuffle_epi8(lut128, lo_idx);
                const __m128i hi_i8 = _mm_shuffle_epi8(lut128, hi_idx);

                const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_i8));
                const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_i8));
                const __m512 p = _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0));
                acc[r] = _mm512_fmadd_ps(_mm512_set1_ps(dl), p, acc[r]);
            }
        }
    }
    for (int r = 0; r < kRows; ++r) {
        out[r] = _mm512_reduce_add_ps(acc[r]);
    }
}

template <int kRows>
void avx512_dispatch_rows(GGMLType type, const uint8_t* const row_ptrs[kRows], const float* x, int cols, float out[kRows]) {
    switch (type) {
        case GGMLType::F32:    avx512_f32_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::F16:    avx512_f16_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::BF16:   avx512_bf16_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::Q4_0:   avx512_q4_0_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::Q8_0:   avx512_q8_0_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::Q4_K:   avx512_q4_k_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::IQ3_S:  avx512_iq3_s_rows<kRows>(row_ptrs, x, cols, out); break;
        case GGMLType::IQ4_XS: avx512_iq4_xs_rows<kRows>(row_ptrs, x, cols, out); break;
        default:
            for (int r = 0; r < kRows; ++r) {
                out[r] = 0.0f;
            }
            break;
    }
}

void avx512_gemv_range(GGMLType type, const uint8_t* base, size_t rb, int r_begin, int r_end,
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
        avx512_dispatch_rows<4>(type, ptrs, x, cols, out);
        y[r + 0] = out[0];
        y[r + 1] = out[1];
        y[r + 2] = out[2];
        y[r + 3] = out[3];
    }
    for (; r < r_end; ++r) {
        const uint8_t* ptrs[1] = {base + static_cast<size_t>(r) * rb};
        float out[1] = {0.0f};
        avx512_dispatch_rows<1>(type, ptrs, x, cols, out);
        y[r] = out[0];
    }
    _mm256_zeroupper();
}

void avx512_gemv_dual_range(GGMLType t_gate, const uint8_t* base_g, size_t rb_g,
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
            // Fused 4-gate + 4-up rows per pass: reads x once into ZMM registers.
            for (; r + 4 <= r1; r += 4) {
                const uint8_t* ptrs[8] = {
                    base_g + static_cast<size_t>(r + 0) * rb_g,
                    base_g + static_cast<size_t>(r + 1) * rb_g,
                    base_g + static_cast<size_t>(r + 2) * rb_g,
                    base_g + static_cast<size_t>(r + 3) * rb_g,
                    base_u + static_cast<size_t>(r + 0) * rb_u,
                    base_u + static_cast<size_t>(r + 1) * rb_u,
                    base_u + static_cast<size_t>(r + 2) * rb_u,
                    base_u + static_cast<size_t>(r + 3) * rb_u,
                };
                float out8[8];
                avx512_dispatch_rows<8>(t_gate, ptrs, x, cols, out8);
                y_swiglu[r + 0] = detail::silu_f32(out8[0]) * out8[4];
                y_swiglu[r + 1] = detail::silu_f32(out8[1]) * out8[5];
                y_swiglu[r + 2] = detail::silu_f32(out8[2]) * out8[6];
                y_swiglu[r + 3] = detail::silu_f32(out8[3]) * out8[7];
            }
            for (; r < r1; ++r) {
                const uint8_t* ptrs[2] = {
                    base_g + static_cast<size_t>(r) * rb_g,
                    base_u + static_cast<size_t>(r) * rb_u,
                };
                float out2[2];
                avx512_dispatch_rows<2>(t_gate, ptrs, x, cols, out2);
                y_swiglu[r] = detail::silu_f32(out2[0]) * out2[1];
            }
        } else {
            avx512_gemv_range(t_gate, base_g + static_cast<size_t>(r0) * rb_g, rb_g, 0, count, cols, x, gate_buf);
            avx512_gemv_range(t_up, base_u + static_cast<size_t>(r0) * rb_u, rb_u, 0, count, cols, x, up_buf);
            for (int k = 0; k < count; ++k) {
                y_swiglu[r0 + k] = detail::silu_f32(gate_buf[k]) * up_buf[k];
            }
        }
    }
    _mm256_zeroupper();
}

#endif // x86/x64

} // namespace

float dot_row_avx512(GGMLType type, const void* w_row, const float* x, int cols) {
    if (w_row == nullptr || x == nullptr || cols <= 0 || row_bytes(type, cols) == 0) {
        return 0.0f;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        return dot_row_avx2(type, w_row, x, cols);
    }
    const uint8_t* ptrs[1] = {static_cast<const uint8_t*>(w_row)};
    float out[1] = {0.0f};
    avx512_dispatch_rows<1>(type, ptrs, x, cols, out);
    _mm256_zeroupper();
    return out[0];
#else
    return dot_row_scalar(type, w_row, x, cols);
#endif
}

void gemv_f32_avx512(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                     ThreadPool* pool) {
    const size_t rb = row_bytes(type, cols);
    if (W == nullptr || x == nullptr || y == nullptr || rows <= 0 || cols <= 0 || rb == 0) {
        return;
    }
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
    if (!cpu_has_avx512f()) {
        gemv_f32_avx2(type, W, rows, cols, x, y, pool);
        return;
    }
    const auto* base = static_cast<const uint8_t*>(W);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx512_gemv_range(type, base, rb, r0, r1, cols, x, y);
    });
#else
    gemv_f32_scalar(type, W, rows, cols, x, y, pool);
#endif
}

void gemv_dual_f32_avx512(GGMLType t_gate, const void* W_gate,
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
    if (!cpu_has_avx512f()) {
        gemv_dual_f32_avx2(t_gate, W_gate, t_up, W_up, rows, cols, x, y_swiglu, pool);
        return;
    }
    const auto* base_g = static_cast<const uint8_t*>(W_gate);
    const auto* base_u = static_cast<const uint8_t*>(W_up);
    detail::run_row_tiles(rows, pool, [&](int r0, int r1) {
        avx512_gemv_dual_range(t_gate, base_g, rb_g, t_up, base_u, rb_u, r0, r1, cols, x, y_swiglu);
    });
#else
    gemv_dual_f32_scalar(t_gate, W_gate, t_up, W_up, rows, cols, x, y_swiglu, pool);
#endif
}

} // namespace q4::cpu
