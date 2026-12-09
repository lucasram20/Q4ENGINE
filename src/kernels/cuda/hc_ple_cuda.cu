#include "kernels/cuda/hc_ple_cuda.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace q4::cuda {
namespace detail_hc {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    constexpr int kWarps = kThreads / 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    float sum = (tid < kWarps) ? smem[tid] : 0.0f;
    if (wid == 0) {
        sum = warp_reduce_sum(sum);
        if (tid == 0) {
            smem[0] = sum;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t h) {
    const uint32_t bits = static_cast<uint32_t>(h) << 16;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void hc_rmsnorm_streams_kernel(
    const float* __restrict__ res,
    const float* __restrict__ w,
    float* __restrict__ xn,
    int hc, int D, float eps) {
    const int s = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    const size_t stream_off = (static_cast<size_t>(t) * hc + s) * D;
    const float* x = res + stream_off;
    const float* ws = w + static_cast<size_t>(s) * D;
    float* o = xn + stream_off;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }

    __shared__ float smem[8];
    const float total_ss = block_reduce_sum<256>(ss, smem);
    const float inv = rsqrtf(total_ss / static_cast<float>(D) + eps);

    for (int i = tid; i < D; i += blockDim.x) {
        o[i] = x[i] * inv * ws[i];
    }
}

__global__ void hc_silu_split_inject_kernel(
    float* __restrict__ lo_inj,
    float* __restrict__ inj,
    int hc, int hc_lr, int dw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    const float inv_hc = 1.0f / static_cast<float>(hc);

    if (i < hc_lr) {
        const size_t idx = static_cast<size_t>(t) * dw + i;
        lo_inj[idx] = silu_dev(lo_inj[idx] * inv_hc);
    } else if (inj != nullptr && i < hc_lr + hc && i < dw) {
        const int s_idx = i - hc_lr;
        inj[static_cast<size_t>(t) * hc + s_idx] = lo_inj[static_cast<size_t>(t) * dw + i] * inv_hc;
    }
}

__global__ void hc_gated_mean_kernel(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ h,
    int hc, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= D) {
        return;
    }

    const size_t base = static_cast<size_t>(t) * hc * D + i;
    float acc = 0.0f;
    for (int sh = 0; sh < hc; ++sh) {
        const size_t idx = base + static_cast<size_t>(sh) * D;
        acc += xn[idx] * sigmoid_dev(gate[idx]);
    }
    h[static_cast<size_t>(t) * D + i] = acc / static_cast<float>(hc);
}

__global__ void hc_combine_add_kernel(
    float* __restrict__ res,
    const float* __restrict__ out,
    const float* __restrict__ inj,
    int hc, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (i >= D) {
        return;
    }

    const float o_val = out[static_cast<size_t>(t) * D + i];
    const size_t res_base = static_cast<size_t>(t) * hc * D + i;
    const size_t inj_base = static_cast<size_t>(t) * hc;
    for (int sh = 0; sh < hc; ++sh) {
        const float w = 2.0f * sigmoid_dev(inj[inj_base + sh]);
        res[res_base + static_cast<size_t>(sh) * D] += w * o_val;
    }
}

__global__ void __launch_bounds__(512, 1) ple_gate_and_conv_fast_kernel(
    float* __restrict__ res,
    const float* __restrict__ key,
    const float* __restrict__ v,
    const float* __restrict__ norm_k,
    const float* __restrict__ norm_q,
    const float* __restrict__ norm_c,
    const uint16_t* __restrict__ conv_bf16,
    float* __restrict__ conv_hist,
    int n, int hc, int D, int K, int dil, float eps) {
    const int sh = blockIdx.x;
    const int tid = threadIdx.x;
    const int HD = hc * D;
    const int hist = (K - 1) * dil;

    constexpr int kElems = 4; // D <= 2048 with 512 threads
    constexpr int kMaxHist = 16;

    float h_reg[kElems][kMaxHist];
    for (int e = 0; e < kElems; ++e) {
        const int i = tid + e * 512;
        if (i < D) {
            const int ch = sh * D + i;
            for (int m = 0; m < hist; ++m) {
                h_reg[e][m] = conv_hist[static_cast<size_t>(m) * HD + ch];
            }
        }
    }

    __shared__ float smem[16];
    const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

    for (int t = 0; t < n; ++t) {
        const size_t stream_off = (static_cast<size_t>(t) * hc + sh) * D;
        const size_t v_off = static_cast<size_t>(t) * D;

        float k_val[kElems];
        float r_val[kElems];
        float sk = 0.0f;
        float sq = 0.0f;

        for (int e = 0; e < kElems; ++e) {
            const int i = tid + e * 512;
            if (i < D) {
                const float kv = key[stream_off + i];
                const float rv = res[stream_off + i];
                k_val[e] = kv;
                r_val[e] = rv;
                sk += kv * kv;
                sq += rv * rv;
            }
        }

        const float total_sk = block_reduce_sum<512>(sk, smem);
        const float total_sq = block_reduce_sum<512>(sq, smem);
        const float nk = rsqrtf(total_sk / static_cast<float>(D) + eps);
        const float nq = rsqrtf(total_sq / static_cast<float>(D) + eps);

        float dt = 0.0f;
        for (int e = 0; e < kElems; ++e) {
            const int i = tid + e * 512;
            if (i < D) {
                const int ch = sh * D + i;
                const float kn = k_val[e] * nk * norm_k[ch];
                const float qn = r_val[e] * nq * norm_q[ch];
                dt += kn * qn;
            }
        }

        const float total_dt = block_reduce_sum<512>(dt, smem);
        const float sc = total_dt * inv_sqrt_D;
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float signed_mag = (sc > 0.0f) ? mag : ((sc < 0.0f) ? -mag : 0.0f);
        const float g = sigmoid_dev(signed_mag);

        float gated[kElems];
        float sg = 0.0f;
        for (int e = 0; e < kElems; ++e) {
            const int i = tid + e * 512;
            if (i < D) {
                const float gv = g * v[v_off + i];
                gated[e] = gv;
                sg += gv * gv;
            }
        }

        const float total_sg = block_reduce_sum<512>(sg, smem);
        const float ng = rsqrtf(total_sg / static_cast<float>(D) + eps);

        for (int e = 0; e < kElems; ++e) {
            const int i = tid + e * 512;
            if (i < D) {
                const int ch = sh * D + i;
                const float conv_in = gated[e] * ng * norm_c[ch];
                const size_t w_base = static_cast<size_t>(ch) * K;
                float acc = bf16_to_f32_dev(conv_bf16[w_base + (K - 1)]) * conv_in;
                for (int k = 0; k < K - 1; ++k) {
                    acc += bf16_to_f32_dev(conv_bf16[w_base + k]) * h_reg[e][k * dil];
                }
                res[stream_off + i] = r_val[e] + gated[e] + silu_dev(acc);

                if (hist > 0) {
                    for (int m = 0; m < hist - 1; ++m) {
                        h_reg[e][m] = h_reg[e][m + 1];
                    }
                    h_reg[e][hist - 1] = conv_in;
                }
            }
        }
    }

    for (int e = 0; e < kElems; ++e) {
        const int i = tid + e * 512;
        if (i < D) {
            const int ch = sh * D + i;
            for (int m = 0; m < hist; ++m) {
                conv_hist[static_cast<size_t>(m) * HD + ch] = h_reg[e][m];
            }
        }
    }
}

__global__ void ple_gate_and_conv_generic_kernel(
    float* __restrict__ res,
    const float* __restrict__ key,
    const float* __restrict__ v,
    const float* __restrict__ norm_k,
    const float* __restrict__ norm_q,
    const float* __restrict__ norm_c,
    const uint16_t* __restrict__ conv_bf16,
    float* __restrict__ conv_hist,
    int n, int hc, int D, int K, int dil, float eps) {
    const int sh = blockIdx.x;
    const int tid = threadIdx.x;
    const int HD = hc * D;
    const int hist = (K - 1) * dil;

    __shared__ float smem[8];
    const float inv_sqrt_D = rsqrtf(static_cast<float>(D));

    for (int t = 0; t < n; ++t) {
        const size_t stream_off = (static_cast<size_t>(t) * hc + sh) * D;
        const size_t v_off = static_cast<size_t>(t) * D;

        float sk = 0.0f;
        float sq = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) {
            const float kv = key[stream_off + i];
            const float rv = res[stream_off + i];
            sk += kv * kv;
            sq += rv * rv;
        }

        const float total_sk = block_reduce_sum<256>(sk, smem);
        const float total_sq = block_reduce_sum<256>(sq, smem);
        const float nk = rsqrtf(total_sk / static_cast<float>(D) + eps);
        const float nq = rsqrtf(total_sq / static_cast<float>(D) + eps);

        float dt = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) {
            const int ch = sh * D + i;
            dt += (key[stream_off + i] * nk * norm_k[ch]) * (res[stream_off + i] * nq * norm_q[ch]);
        }

        const float total_dt = block_reduce_sum<256>(dt, smem);
        const float sc = total_dt * inv_sqrt_D;
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float signed_mag = (sc > 0.0f) ? mag : ((sc < 0.0f) ? -mag : 0.0f);
        const float g = sigmoid_dev(signed_mag);

        float sg = 0.0f;
        for (int i = tid; i < D; i += blockDim.x) {
            const float gv = g * v[v_off + i];
            sg += gv * gv;
        }
        const float total_sg = block_reduce_sum<256>(sg, smem);
        const float ng = rsqrtf(total_sg / static_cast<float>(D) + eps);

        for (int i = tid; i < D; i += blockDim.x) {
            const int ch = sh * D + i;
            const float gv = g * v[v_off + i];
            const float conv_in = gv * ng * norm_c[ch];
            const size_t w_base = static_cast<size_t>(ch) * K;
            float acc = bf16_to_f32_dev(conv_bf16[w_base + (K - 1)]) * conv_in;
            for (int k = 0; k < K - 1; ++k) {
                acc += bf16_to_f32_dev(conv_bf16[w_base + k]) * conv_hist[static_cast<size_t>(k * dil) * HD + ch];
            }
            res[stream_off + i] += gv + silu_dev(acc);

            if (hist > 0) {
                for (int m = 0; m < hist - 1; ++m) {
                    conv_hist[static_cast<size_t>(m) * HD + ch] =
                        conv_hist[static_cast<size_t>(m + 1) * HD + ch];
                }
                conv_hist[static_cast<size_t>(hist - 1) * HD + ch] = conv_in;
            }
        }
    }
}

} // namespace detail_hc

void hc_rmsnorm_streams(
    const float* res, const float* w, float* xn,
    int n, int hc, int D, float eps, cudaStream_t s) {
    if (n <= 0 || hc <= 0 || D <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(hc), static_cast<unsigned>(n));
    detail_hc::hc_rmsnorm_streams_kernel<<<grid, 256, 0, s>>>(res, w, xn, hc, D, eps);
}

void hc_silu_split_inject(
    float* lo_inj, float* inj,
    int n, int hc, int hc_lr, int dw, cudaStream_t s) {
    if (n <= 0 || hc <= 0 || hc_lr <= 0 || dw <= 0) {
        return;
    }
    const int total_cols = (inj != nullptr) ? (hc_lr + hc) : hc_lr;
    const dim3 grid(static_cast<unsigned>((total_cols + 255) / 256), static_cast<unsigned>(n));
    detail_hc::hc_silu_split_inject_kernel<<<grid, 256, 0, s>>>(lo_inj, inj, hc, hc_lr, dw);
}

void hc_gated_mean(
    const float* xn, const float* gate, float* h,
    int n, int hc, int D, cudaStream_t s) {
    if (n <= 0 || hc <= 0 || D <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(n));
    detail_hc::hc_gated_mean_kernel<<<grid, 256, 0, s>>>(xn, gate, h, hc, D);
}

void hc_combine_add(
    float* res, const float* out, const float* inj,
    int n, int hc, int D, cudaStream_t s) {
    if (n <= 0 || hc <= 0 || D <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>((D + 255) / 256), static_cast<unsigned>(n));
    detail_hc::hc_combine_add_kernel<<<grid, 256, 0, s>>>(res, out, inj, hc, D);
}

void ple_gate_and_conv(
    float* res, const float* key, const float* v,
    const float* norm_k, const float* norm_q, const float* norm_c,
    const uint16_t* conv_bf16, float* conv_hist,
    int n, int hc, int D, int K, int dil, float eps, cudaStream_t s) {
    if (n <= 0 || hc <= 0 || D <= 0 || K <= 0 || dil <= 0) {
        return;
    }
    const int hist = (K - 1) * dil;
    if (D <= 2048 && hist <= 16) {
        detail_hc::ple_gate_and_conv_fast_kernel<<<static_cast<unsigned>(hc), 512, 0, s>>>(
            res, key, v, norm_k, norm_q, norm_c, conv_bf16, conv_hist, n, hc, D, K, dil, eps);
    } else {
        detail_hc::ple_gate_and_conv_generic_kernel<<<static_cast<unsigned>(hc), 256, 0, s>>>(
            res, key, v, norm_k, norm_q, norm_c, conv_bf16, conv_hist, n, hc, D, K, dil, eps);
    }
}

} // namespace q4::cuda
