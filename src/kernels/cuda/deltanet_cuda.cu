#include "kernels/cuda/deltanet_cuda.cuh"

#include <cstddef>

namespace q4::cuda {
namespace detail_gdn {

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

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_dev(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void gdn_conv1d_silu_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ w_conv,
    float* __restrict__ conv_state,
    int n, int qkv_dim, int stride, int K) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= qkv_dim) {
        return;
    }

    const float* w = w_conv + static_cast<size_t>(ch) * K;

    if (K <= 16) {
        float st[15];
        for (int k = 0; k < K - 1; ++k) {
            st[k] = conv_state[static_cast<size_t>(k) * qkv_dim + ch];
        }
        for (int t = 0; t < n; ++t) {
            float* ptr = qkv + static_cast<size_t>(t) * stride + ch;
            const float xin = *ptr;
            float acc = w[K - 1] * xin;
            for (int k = 0; k < K - 1; ++k) {
                acc += w[k] * st[k];
            }
            if (K > 1) {
                for (int k = 0; k < K - 2; ++k) {
                    st[k] = st[k + 1];
                }
                st[K - 2] = xin;
            }
            *ptr = silu_dev(acc);
        }
        for (int k = 0; k < K - 1; ++k) {
            conv_state[static_cast<size_t>(k) * qkv_dim + ch] = st[k];
        }
    } else {
        for (int t = 0; t < n; ++t) {
            float* ptr = qkv + static_cast<size_t>(t) * stride + ch;
            const float xin = *ptr;
            float acc = w[K - 1] * xin;
            for (int k = 0; k < K - 1; ++k) {
                acc += w[k] * conv_state[static_cast<size_t>(k) * qkv_dim + ch];
            }
            if (K > 1) {
                for (int k = 0; k < K - 2; ++k) {
                    conv_state[static_cast<size_t>(k) * qkv_dim + ch] =
                        conv_state[static_cast<size_t>(k + 1) * qkv_dim + ch];
                }
                conv_state[static_cast<size_t>(K - 2) * qkv_dim + ch] = xin;
            }
            *ptr = silu_dev(acc);
        }
    }
}

__global__ void gdn_l2_norm_qk_kernel(
    float* __restrict__ qkv,
    int kh, int d, int stride, float eps) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;

    float* vec = qkv + static_cast<size_t>(t) * stride + static_cast<size_t>(h) * d;
    float ss = 0.0f;
    for (int i = tid; i < d; i += blockDim.x) {
        const float v = vec[i];
        ss += v * v;
    }

    __shared__ float smem[4];
    const float total_ss = block_reduce_sum<128>(ss, smem);
    float s = rsqrtf(total_ss + eps);
    if (h < kh) {
        s *= rsqrtf(static_cast<float>(d));
    }

    for (int i = tid; i < d; i += blockDim.x) {
        vec[i] *= s;
    }
}

__global__ void __launch_bounds__(512, 1) gdn_recurrence_d128_kernel(
    const float* __restrict__ qkv_z,
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state_S,
    float* __restrict__ out_4096,
    int n, int kh, int vh, int qkv_stride, float eps, bool gdn_sigmoid_gate) {
    constexpr int d = 128;
    const int j = blockIdx.x;
    const int kj = j % kh;
    const int tid = threadIdx.x;
    const int c = tid & 127;
    const int g = tid >> 7;
    const int i0 = g * 32;

    const int kd = kh * d;
    const int vd = vh * d;
    const int qkv_dim = 2 * kd + vd;

    const float a_val = ssm_a[j];
    const float dt_val = ssm_dt[j];
    const float norm_w = ssm_norm[c];

    float* S_base = state_S + static_cast<size_t>(j) * d * d + static_cast<size_t>(i0) * d + c;
    float S_reg[32];
    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        S_reg[r] = S_base[static_cast<size_t>(r) * d];
    }

    __shared__ float smem_q[d];
    __shared__ float smem_k[d];
    __shared__ float smem_red[512];
    __shared__ float smem_norm[4];

    for (int t = 0; t < n; ++t) {
        const float* row = qkv_z + static_cast<size_t>(t) * qkv_stride;
        if (tid < d) {
            smem_q[tid] = row[static_cast<size_t>(kj) * d + tid];
            smem_k[tid] = row[static_cast<size_t>(kd) + static_cast<size_t>(kj) * d + tid];
        }
        __syncthreads();

        // Verified ssm_beta_alpha layout: [beta(vh) | alpha(vh)]
        const float beta = ba[static_cast<size_t>(t) * 2 * vh + j];
        const float alpha = ba[static_cast<size_t>(t) * 2 * vh + vh + j];
        const float v_c = row[static_cast<size_t>(2 * kd) + static_cast<size_t>(j) * d + c];

        const float x = alpha + dt_val;
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        const float decay = expf(sp * a_val);
        const float b = sigmoid_dev(beta);

        float pred_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            S_reg[r] *= decay;
            pred_part += S_reg[r] * smem_k[i0 + r];
        }
        smem_red[tid] = pred_part;
        __syncthreads();

        const float pred = smem_red[c] + smem_red[c + 128] + smem_red[c + 256] + smem_red[c + 384];
        const float u = b * (v_c - pred);
        __syncthreads();

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; ++r) {
            S_reg[r] += smem_k[i0 + r] * u;
            o_part += S_reg[r] * smem_q[i0 + r];
        }
        smem_red[tid] = o_part;
        __syncthreads();

        float o_c = 0.0f;
        float ss = 0.0f;
        if (tid < d) {
            o_c = smem_red[c] + smem_red[c + 128] + smem_red[c + 256] + smem_red[c + 384];
            ss = o_c * o_c;
        }
        const int wid = tid >> 5;
        const int lane = tid & 31;
        if (wid < 4) {
            const float wsum = warp_reduce_sum(ss);
            if (lane == 0) {
                smem_norm[wid] = wsum;
            }
        }
        __syncthreads();

        if (tid < d) {
            const float total_ss = smem_norm[0] + smem_norm[1] + smem_norm[2] + smem_norm[3];
            const float inv_rms = rsqrtf(total_ss / static_cast<float>(d) + eps);
            const float z_c = row[static_cast<size_t>(qkv_dim) + static_cast<size_t>(j) * d + c];
            const float gate = gdn_sigmoid_gate ? sigmoid_dev(z_c) : silu_dev(z_c);
            out_4096[static_cast<size_t>(t) * vd + static_cast<size_t>(j) * d + c] =
                o_c * inv_rms * norm_w * gate;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 32; ++r) {
        S_base[static_cast<size_t>(r) * d] = S_reg[r];
    }
}

__global__ void gdn_recurrence_generic_kernel(
    const float* __restrict__ qkv_z,
    const float* __restrict__ ba,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt,
    const float* __restrict__ ssm_norm,
    float* __restrict__ state_S,
    float* __restrict__ out_4096,
    int n, int kh, int vh, int d, int qkv_stride, float eps, bool gdn_sigmoid_gate) {
    const int j = blockIdx.x;
    const int kj = j % kh;
    const int tid = threadIdx.x;

    const int kd = kh * d;
    const int vd = vh * d;
    const int qkv_dim = 2 * kd + vd;

    const float a_val = ssm_a[j];
    const float dt_val = ssm_dt[j];
    float* S = state_S + static_cast<size_t>(j) * d * d;

    __shared__ float smem_q[256];
    __shared__ float smem_k[256];
    __shared__ float smem_o[256];
    __shared__ float smem_red[8];

    for (int t = 0; t < n; ++t) {
        const float* row = qkv_z + static_cast<size_t>(t) * qkv_stride;
        for (int i = tid; i < d; i += blockDim.x) {
            smem_q[i] = row[static_cast<size_t>(kj) * d + i];
            smem_k[i] = row[static_cast<size_t>(kd) + static_cast<size_t>(kj) * d + i];
        }
        __syncthreads();

        const float beta = ba[static_cast<size_t>(t) * 2 * vh + j];
        const float alpha = ba[static_cast<size_t>(t) * 2 * vh + vh + j];
        const float x = alpha + dt_val;
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        const float decay = expf(sp * a_val);
        const float b = sigmoid_dev(beta);

        float ss = 0.0f;
        for (int c = tid; c < d; c += blockDim.x) {
            float pred = 0.0f;
            for (int i = 0; i < d; ++i) {
                const float s_dec = S[static_cast<size_t>(i) * d + c] * decay;
                S[static_cast<size_t>(i) * d + c] = s_dec;
                pred += s_dec * smem_k[i];
            }
            const float v_c = row[static_cast<size_t>(2 * kd) + static_cast<size_t>(j) * d + c];
            const float u = b * (v_c - pred);
            float o_c = 0.0f;
            for (int i = 0; i < d; ++i) {
                const float s_new = S[static_cast<size_t>(i) * d + c] + smem_k[i] * u;
                S[static_cast<size_t>(i) * d + c] = s_new;
                o_c += s_new * smem_q[i];
            }
            smem_o[c] = o_c;
            ss += o_c * o_c;
        }

        const float total_ss = block_reduce_sum<256>(ss, smem_red);
        const float inv_rms = rsqrtf(total_ss / static_cast<float>(d) + eps);
        for (int c = tid; c < d; c += blockDim.x) {
            const float z_c = row[static_cast<size_t>(qkv_dim) + static_cast<size_t>(j) * d + c];
            const float gate = gdn_sigmoid_gate ? sigmoid_dev(z_c) : silu_dev(z_c);
            out_4096[static_cast<size_t>(t) * vd + static_cast<size_t>(j) * d + c] =
                smem_o[c] * inv_rms * ssm_norm[c] * gate;
        }
        __syncthreads();
    }
}

} // namespace detail_gdn

void gdn_conv1d_silu(
    float* qkv, const float* w_conv, float* conv_state,
    int n, int qkv_dim, int stride, int K, cudaStream_t s) {
    if (n <= 0 || qkv_dim <= 0 || K <= 0) {
        return;
    }
    const int grid = (qkv_dim + 255) / 256;
    detail_gdn::gdn_conv1d_silu_kernel<<<static_cast<unsigned>(grid), 256, 0, s>>>(
        qkv, w_conv, conv_state, n, qkv_dim, stride, K);
}

void gdn_l2_norm_qk(
    float* qkv, int n, int kh, int d, int stride, float eps, cudaStream_t s) {
    if (n <= 0 || kh <= 0 || d <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(2 * kh), static_cast<unsigned>(n));
    detail_gdn::gdn_l2_norm_qk_kernel<<<grid, 128, 0, s>>>(qkv, kh, d, stride, eps);
}

void gdn_recurrence_and_norm(
    const float* qkv_z, const float* ba,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* state_S, float* out_4096,
    int n, int kh, int vh, int d, int qkv_stride,
    float eps, bool gdn_sigmoid_gate, cudaStream_t s) {
    if (n <= 0 || kh <= 0 || vh <= 0 || d <= 0) {
        return;
    }
    if (d == 128) {
        detail_gdn::gdn_recurrence_d128_kernel<<<static_cast<unsigned>(vh), 512, 0, s>>>(
            qkv_z, ba, ssm_a, ssm_dt, ssm_norm, state_S, out_4096,
            n, kh, vh, qkv_stride, eps, gdn_sigmoid_gate);
    } else {
        detail_gdn::gdn_recurrence_generic_kernel<<<static_cast<unsigned>(vh), 256, 0, s>>>(
            qkv_z, ba, ssm_a, ssm_dt, ssm_norm, state_S, out_4096,
            n, kh, vh, d, qkv_stride, eps, gdn_sigmoid_gate);
    }
}

} // namespace q4::cuda
