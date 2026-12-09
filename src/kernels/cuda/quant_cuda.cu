#include "kernels/cuda/quant_cuda.cuh"

#include "core/iq_tables.h"
#include "kernels/cuda/cuda_utils.cuh"

#include <cuda_fp16.h>

#include <atomic>
#include <cstdint>
#include <mutex>

namespace q4::cuda {
namespace {

__constant__ int8_t c_iq4nl_values[16];
__constant__ uint32_t c_iq3s_grid[512];

std::atomic<bool> g_tables_ready{false};

constexpr int kWarpsPerCta = 4;
constexpr int kThreadsPerCta = kWarpsPerCta * 32;

__device__ __forceinline__ float dev_fp16_to_fp32(uint16_t h) {
    __half_raw raw;
    raw.x = h;
    return __half2float(__half(raw));
}

__device__ __forceinline__ float dev_bf16_to_fp32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void load_bytes_warp(int lane,
                                                const uint8_t* __restrict__ src,
                                                uint8_t* __restrict__ dst,
                                                int n_bytes) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(src);
    if (((addr | static_cast<uintptr_t>(n_bytes)) & 3u) == 0u) {
        const int n_u32 = n_bytes >> 2;
        const auto* src32 = reinterpret_cast<const uint32_t*>(src);
        auto* dst32 = reinterpret_cast<uint32_t*>(dst);
        for (int i = lane; i < n_u32; i += 32) {
            dst32[i] = src32[i];
        }
    } else if (((addr | static_cast<uintptr_t>(n_bytes)) & 1u) == 0u) {
        const int n_u16 = n_bytes >> 1;
        const auto* src16 = reinterpret_cast<const uint16_t*>(src);
        auto* dst16 = reinterpret_cast<uint16_t*>(dst);
        for (int i = lane; i < n_u16; i += 32) {
            dst16[i] = src16[i];
        }
    } else {
        for (int i = lane; i < n_bytes; i += 32) {
            dst[i] = src[i];
        }
    }
    __syncwarp();
}

__device__ __forceinline__ void dev_get_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = static_cast<uint8_t>(q[j] & 63u);
        m = static_cast<uint8_t>(q[j + 4] & 63u);
    } else {
        d = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

template <int kTileTokens, bool kAdd>
__device__ __forceinline__ void write_warp_results(int lane,
                                                   int r,
                                                   int rows,
                                                   int t0,
                                                   int active_tokens,
                                                   float scale,
                                                   const float acc[kTileTokens],
                                                   float* __restrict__ d_y) {
    #pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
        if (t < active_tokens) {
            const float sum = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                float* dst = d_y + static_cast<size_t>(t0 + t) * static_cast<size_t>(rows) + r;
                if constexpr (kAdd) {
                    *dst += scale * sum;
                } else {
                    *dst = sum;
                }
            }
        }
    }
}

template <int kTileTokens>
__device__ __forceinline__ void accum_tokens(int active_tokens,
                                             float w,
                                             const float* __restrict__ d_x,
                                             int t0,
                                             int cols,
                                             int col,
                                             float acc[kTileTokens]) {
    #pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
        if (t < active_tokens) {
            const float xv = d_x[static_cast<size_t>(t0 + t) * static_cast<size_t>(cols) + static_cast<size_t>(col)];
            acc[t] = fmaf(w, xv, acc[t]);
        }
    }
}

template <GGMLType kType, int kTileTokens, bool kAdd>
__global__ void kernel_gemv_unblocked(const void* __restrict__ d_W,
                                      int rows,
                                      int cols,
                                      const float* __restrict__ d_x,
                                      float* __restrict__ d_y,
                                      float scale,
                                      int n_tokens) {
    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp_id;
    const int t0 = static_cast<int>(blockIdx.y) * kTileTokens;
    if (r >= rows || t0 >= n_tokens) {
        return;
    }

    const int active_tokens = min(kTileTokens, n_tokens - t0);
    float acc[kTileTokens];
    #pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
        acc[t] = 0.0f;
    }

    if constexpr (kType == GGMLType::F32) {
        const float* w_row = static_cast<const float*>(d_W) + static_cast<size_t>(r) * static_cast<size_t>(cols);
        #pragma unroll 4
        for (int c = lane; c < cols; c += 32) {
            accum_tokens<kTileTokens>(active_tokens, w_row[c], d_x, t0, cols, c, acc);
        }
    } else if constexpr (kType == GGMLType::F16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(d_W) + static_cast<size_t>(r) * static_cast<size_t>(cols);
        #pragma unroll 4
        for (int c = lane; c < cols; c += 32) {
            accum_tokens<kTileTokens>(active_tokens, dev_fp16_to_fp32(w_row[c]), d_x, t0, cols, c, acc);
        }
    } else if constexpr (kType == GGMLType::BF16) {
        const uint16_t* w_row = static_cast<const uint16_t*>(d_W) + static_cast<size_t>(r) * static_cast<size_t>(cols);
        #pragma unroll 4
        for (int c = lane; c < cols; c += 32) {
            accum_tokens<kTileTokens>(active_tokens, dev_bf16_to_fp32(w_row[c]), d_x, t0, cols, c, acc);
        }
    }

    write_warp_results<kTileTokens, kAdd>(lane, r, rows, t0, active_tokens, scale, acc, d_y);
}

template <GGMLType kType, int kTileTokens, bool kAdd>
__global__ void kernel_gemv_q32(const void* __restrict__ d_W,
                                int rows,
                                int cols,
                                const float* __restrict__ d_x,
                                float* __restrict__ d_y,
                                float scale,
                                int n_tokens) {
    // 72 uint32_t (288 bytes) per warp fits 8 blocks of Q8_0 (272 B) or Q4_0 (144 B).
    __shared__ uint32_t s_warps[kWarpsPerCta][72];

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp_id;
    const int t0 = static_cast<int>(blockIdx.y) * kTileTokens;
    if (r >= rows || t0 >= n_tokens) {
        return;
    }

    const int active_tokens = min(kTileTokens, n_tokens - t0);
    const int nb = cols >> 5;
    constexpr int kBlkBytes = (kType == GGMLType::Q4_0) ? static_cast<int>(sizeof(BlockQ4_0))
                                                        : static_cast<int>(sizeof(BlockQ8_0));
    const uint8_t* w_row = static_cast<const uint8_t*>(d_W) +
                           static_cast<size_t>(r) * static_cast<size_t>(nb) * static_cast<size_t>(kBlkBytes);
    uint8_t* warp_smem = reinterpret_cast<uint8_t*>(s_warps[warp_id]);

    float acc[kTileTokens];
    #pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int b0 = 0; b0 < nb; b0 += 8) {
        const int nb_chunk = min(8, nb - b0);
        load_bytes_warp(lane, w_row + static_cast<size_t>(b0) * static_cast<size_t>(kBlkBytes),
                        warp_smem, nb_chunk * kBlkBytes);

        for (int b = 0; b < nb_chunk; ++b) {
            const uint8_t* blk_ptr = warp_smem + b * kBlkBytes;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(blk_ptr);
            const float d = dev_fp16_to_fp32(d_bits);

            float w = 0.0f;
            if constexpr (kType == GGMLType::Q4_0) {
                const uint8_t q_byte = blk_ptr[2 + (lane & 15)];
                const int nib = (lane < 16) ? static_cast<int>(q_byte & 0x0Fu) : static_cast<int>(q_byte >> 4);
                w = d * static_cast<float>(nib - 8);
            } else {
                const int8_t q = static_cast<int8_t>(blk_ptr[2 + lane]);
                w = d * static_cast<float>(q);
            }

            const int col = ((b0 + b) << 5) + lane;
            accum_tokens<kTileTokens>(active_tokens, w, d_x, t0, cols, col, acc);
        }
    }

    write_warp_results<kTileTokens, kAdd>(lane, r, rows, t0, active_tokens, scale, acc, d_y);
}

template <GGMLType kType>
struct SuperBlockTables {};

template <>
struct SuperBlockTables<GGMLType::Q4_K> {
    uint8_t unused;
};

template <>
struct SuperBlockTables<GGMLType::IQ3_S> {
    uint32_t grid[512];
};

template <>
struct SuperBlockTables<GGMLType::IQ4_XS> {
    float nl[16];
};

template <GGMLType kType, int kTileTokens, bool kAdd>
__global__ void kernel_gemv_q256(const void* __restrict__ d_W,
                                 int rows,
                                 int cols,
                                 const float* __restrict__ d_x,
                                 float* __restrict__ d_y,
                                 float scale,
                                 int n_tokens) {
    // 40 uint32_t (160 bytes) per warp fits BlockQ4_K (144B), BlockIQ4_XS (136B), BlockIQ3_S (110B).
    __shared__ uint32_t s_warps[kWarpsPerCta][40];
    __shared__ SuperBlockTables<kType> s_tbl;

    if constexpr (kType == GGMLType::IQ3_S) {
        for (int i = static_cast<int>(threadIdx.x); i < 512; i += kThreadsPerCta) {
            s_tbl.grid[i] = c_iq3s_grid[i];
        }
        __syncthreads();
    } else if constexpr (kType == GGMLType::IQ4_XS) {
        if (threadIdx.x < 16) {
            s_tbl.nl[threadIdx.x] = static_cast<float>(c_iq4nl_values[threadIdx.x]);
        }
        __syncthreads();
    }

    const int warp_id = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * kWarpsPerCta + warp_id;
    const int t0 = static_cast<int>(blockIdx.y) * kTileTokens;
    if (r >= rows || t0 >= n_tokens) {
        return;
    }

    const int active_tokens = min(kTileTokens, n_tokens - t0);
    const int nb = cols >> 8;
    constexpr int kBlkBytes =
        (kType == GGMLType::Q4_K)
            ? static_cast<int>(sizeof(BlockQ4_K))
            : ((kType == GGMLType::IQ3_S) ? static_cast<int>(sizeof(BlockIQ3_S))
                                          : static_cast<int>(sizeof(BlockIQ4_XS)));
    const uint8_t* w_row = static_cast<const uint8_t*>(d_W) +
                           static_cast<size_t>(r) * static_cast<size_t>(nb) * static_cast<size_t>(kBlkBytes);
    uint8_t* warp_smem = reinterpret_cast<uint8_t*>(s_warps[warp_id]);

    float acc[kTileTokens];
    #pragma unroll
    for (int t = 0; t < kTileTokens; ++t) {
        acc[t] = 0.0f;
    }

    for (int b = 0; b < nb; ++b) {
        load_bytes_warp(lane, w_row + static_cast<size_t>(b) * static_cast<size_t>(kBlkBytes),
                        warp_smem, kBlkBytes);
        const int base_col = b << 8;

        if constexpr (kType == GGMLType::Q4_K) {
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(warp_smem + 0);
            const uint16_t dmin_bits = *reinterpret_cast<const uint16_t*>(warp_smem + 2);
            const float d = dev_fp16_to_fp32(d_bits);
            const float dmin = dev_fp16_to_fp32(dmin_bits);
            const uint8_t* scales = warp_smem + 4;
            const uint8_t* qs = warp_smem + 16;

            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1 = 0, m1_u = 0, sc2 = 0, m2_u = 0;
                dev_get_scale_min_k4(2 * c + 0, scales, sc1, m1_u);
                dev_get_scale_min_k4(2 * c + 1, scales, sc2, m2_u);
                const float d1 = d * static_cast<float>(sc1);
                const float m1 = dmin * static_cast<float>(m1_u);
                const float d2 = d * static_cast<float>(sc2);
                const float m2 = dmin * static_cast<float>(m2_u);

                const uint8_t q_byte = qs[c * 32 + lane];
                const float w_lo = fmaf(d1, static_cast<float>(q_byte & 0x0Fu), -m1);
                const float w_hi = fmaf(d2, static_cast<float>(q_byte >> 4), -m2);

                const int col_lo = base_col + c * 64 + lane;
                const int col_hi = col_lo + 32;
                accum_tokens<kTileTokens>(active_tokens, w_lo, d_x, t0, cols, col_lo, acc);
                accum_tokens<kTileTokens>(active_tokens, w_hi, d_x, t0, cols, col_hi, acc);
            }
        } else if constexpr (kType == GGMLType::IQ3_S) {
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(warp_smem + 0);
            const float d = dev_fp16_to_fp32(d_bits);
            const uint8_t* qs = warp_smem + 2;
            const uint8_t* qh = warp_smem + 66;
            const uint8_t* signs = warp_smem + 74;
            const uint8_t* scales = warp_smem + 106;

            const int l = lane >> 3;
            const int half = (lane >> 2) & 1;
            const int j = lane & 3;
            const int shift = 8 - 2 * l - half;
            const uint8_t sign_mask = static_cast<uint8_t>(1u << (j + 4 * half));

            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const uint8_t sc_byte = scales[sub >> 1];
                const int sc_nib = (sub & 1) ? (sc_byte >> 4) : (sc_byte & 0x0Fu);
                const float db = d * static_cast<float>(1 + 2 * sc_nib);
                const uint32_t grid_idx = static_cast<uint32_t>(qs[sub * 8 + 2 * l + half]) |
                                          ((static_cast<uint32_t>(qh[sub]) << shift) & 256u);
                const uint32_t g = s_tbl.grid[grid_idx];
                const float mag = static_cast<float>((g >> (8 * j)) & 0xFFu);
                const float sgn = (signs[sub * 4 + l] & sign_mask) ? -1.0f : 1.0f;
                const float w = db * mag * sgn;

                const int col = base_col + (sub << 5) + lane;
                accum_tokens<kTileTokens>(active_tokens, w, d_x, t0, cols, col, acc);
            }
        } else if constexpr (kType == GGMLType::IQ4_XS) {
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(warp_smem + 0);
            const float d = dev_fp16_to_fp32(d_bits);
            const uint16_t scales_h = *reinterpret_cast<const uint16_t*>(warp_smem + 2);
            const uint8_t* scales_l = warp_smem + 4;
            const uint8_t* qs = warp_smem + 8;

            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                               (((scales_h >> (2 * ib)) & 3) << 4);
                const float dl = d * static_cast<float>(ls - 32);
                const uint8_t q_byte = qs[ib * 16 + (lane & 15)];
                const uint8_t nib = (lane < 16) ? (q_byte & 0x0Fu) : (q_byte >> 4);
                const float w = dl * s_tbl.nl[nib];

                const int col = base_col + (ib << 5) + lane;
                accum_tokens<kTileTokens>(active_tokens, w, d_x, t0, cols, col, acc);
            }
        }
    }

    write_warp_results<kTileTokens, kAdd>(lane, r, rows, t0, active_tokens, scale, acc, d_y);
}

template <int kTileTokens, bool kAdd>
void dispatch_type(GGMLType type,
                   const void* d_W,
                   int rows,
                   int cols,
                   const float* d_x,
                   float* d_y,
                   float scale,
                   int n_tokens,
                   cudaStream_t stream) {
    const dim3 grid(
        static_cast<unsigned int>((rows + kWarpsPerCta - 1) / kWarpsPerCta),
        static_cast<unsigned int>((n_tokens + kTileTokens - 1) / kTileTokens),
        1u);
    const dim3 block(static_cast<unsigned int>(kThreadsPerCta), 1u, 1u);

    switch (type) {
        case GGMLType::F32:
            kernel_gemv_unblocked<GGMLType::F32, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        case GGMLType::F16:
            kernel_gemv_unblocked<GGMLType::F16, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        case GGMLType::BF16:
            kernel_gemv_unblocked<GGMLType::BF16, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        case GGMLType::Q4_0:
            kernel_gemv_q32<GGMLType::Q4_0, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        case GGMLType::Q8_0:
            kernel_gemv_q32<GGMLType::Q8_0, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        case GGMLType::Q4_K:
            kernel_gemv_q256<GGMLType::Q4_K, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        case GGMLType::IQ3_S:
            kernel_gemv_q256<GGMLType::IQ3_S, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        case GGMLType::IQ4_XS:
            kernel_gemv_q256<GGMLType::IQ4_XS, kTileTokens, kAdd><<<grid, block, 0, stream>>>(
                d_W, rows, cols, d_x, d_y, scale, n_tokens);
            break;
        default:
            break;
    }
}

template <bool kAdd>
void launch_gemv_impl(GGMLType type,
                      const void* d_W,
                      int rows,
                      int cols,
                      const float* d_x,
                      float* d_y,
                      float scale,
                      int n_tokens,
                      cudaStream_t stream) {
    if (d_W == nullptr || d_x == nullptr || d_y == nullptr ||
        rows <= 0 || cols <= 0 || n_tokens <= 0 || row_bytes(type, cols) == 0) {
        return;
    }

    if ((type == GGMLType::IQ3_S || type == GGMLType::IQ4_XS) &&
        !g_tables_ready.load(std::memory_order_acquire)) {
        (void)init_device_tables();
    }

    if (n_tokens == 1) {
        dispatch_type<1, kAdd>(type, d_W, rows, cols, d_x, d_y, scale, n_tokens, stream);
    } else if (n_tokens <= 4) {
        dispatch_type<4, kAdd>(type, d_W, rows, cols, d_x, d_y, scale, n_tokens, stream);
    } else {
        dispatch_type<8, kAdd>(type, d_W, rows, cols, d_x, d_y, scale, n_tokens, stream);
    }
}

} // namespace

Status init_device_tables() {
    if (g_tables_ready.load(std::memory_order_acquire)) {
        return Status::ok();
    }
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    if (g_tables_ready.load(std::memory_order_relaxed)) {
        return Status::ok();
    }
    Q4_CUDA_CHECK(cudaMemcpyToSymbol(c_iq4nl_values, kIQ4NLValues, sizeof(kIQ4NLValues)));
    Q4_CUDA_CHECK(cudaMemcpyToSymbol(c_iq3s_grid, kIQ3SGrid, sizeof(kIQ3SGrid)));
    g_tables_ready.store(true, std::memory_order_release);
    return Status::ok();
}

void gemv(GGMLType type,
          const void* d_W,
          int rows,
          int cols,
          const float* d_x,
          float* d_y,
          int n_tokens,
          cudaStream_t stream) {
    launch_gemv_impl<false>(type, d_W, rows, cols, d_x, d_y, 1.0f, n_tokens, stream);
}

void gemv_add(GGMLType type,
              const void* d_W,
              int rows,
              int cols,
              const float* d_x,
              float* d_y,
              float scale,
              int n_tokens,
              cudaStream_t stream) {
    launch_gemv_impl<true>(type, d_W, rows, cols, d_x, d_y, scale, n_tokens, stream);
}

} // namespace q4::cuda
