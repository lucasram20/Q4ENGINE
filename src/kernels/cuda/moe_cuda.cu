#include "kernels/cuda/moe_cuda.cuh"

#include "kernels/cuda/quant_cuda.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace q4::cuda {
namespace moe_detail {

constexpr int kRouterHiddenDim = 2048;
constexpr int kRouterBlockThreads = 256;
constexpr int kRouterWarps = kRouterBlockThreads / 32;
constexpr int kMaxGemvBatchTokens = 64;

__device__ __forceinline__ float silu_dev(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    if (x > 88.0f) {
        return 1.0f;
    }
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, offset));
    }
    return v;
}

__global__ void moe_router_top8_kernel(const float* __restrict__ d_h,
                                       const float* __restrict__ d_gate_inp_f32,
                                       uint16_t* __restrict__ d_ids,
                                       float* __restrict__ d_weights,
                                       int n_experts,
                                       int top_k) {
    extern __shared__ float smem[];
    float* s_h = smem;
    float* s_logits = smem + kRouterHiddenDim;

    __shared__ float s_warp_reduce[kRouterWarps];
    __shared__ float s_max_logit;
    __shared__ float s_sum_exp;

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* h_tok = d_h + static_cast<size_t>(tok) * kRouterHiddenDim;
    for (int i = tid; i < kRouterHiddenDim; i += kRouterBlockThreads) {
        s_h[i] = h_tok[i];
    }
    __syncthreads();

    // 1. Compute raw router logits: dot(d_gate_inp_f32[e, :], h_tok[:]).
    for (int e = warp_id; e < n_experts; e += kRouterWarps) {
        const float* row = d_gate_inp_f32 + static_cast<size_t>(e) * kRouterHiddenDim;
        float sum = 0.0f;
        for (int k = lane; k < kRouterHiddenDim; k += 32) {
            sum = fmaf(row[k], s_h[k], sum);
        }
        sum = warp_reduce_sum(sum);
        if (lane == 0) {
            s_logits[e] = sum;
        }
    }
    __syncthreads();

    // 2. Numerically stable full softmax over all n_experts.
    float local_max = -FLT_MAX;
    for (int e = tid; e < n_experts; e += kRouterBlockThreads) {
        local_max = fmaxf(local_max, s_logits[e]);
    }
    local_max = warp_reduce_max(local_max);
    if (lane == 0) {
        s_warp_reduce[warp_id] = local_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < kRouterWarps) ? s_warp_reduce[lane] : -FLT_MAX;
        m = warp_reduce_max(m);
        if (lane == 0) {
            s_max_logit = m;
        }
    }
    __syncthreads();

    const float max_l = s_max_logit;
    float local_sum = 0.0f;
    for (int e = tid; e < n_experts; e += kRouterBlockThreads) {
        const float p = expf(s_logits[e] - max_l);
        s_logits[e] = p;
        local_sum += p;
    }
    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) {
        s_warp_reduce[warp_id] = local_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float s = (lane < kRouterWarps) ? s_warp_reduce[lane] : 0.0f;
        s = warp_reduce_sum(s);
        if (lane == 0) {
            s_sum_exp = s;
        }
    }
    __syncthreads();

    const float inv_sum = (s_sum_exp > 0.0f) ? (1.0f / s_sum_exp) : (1.0f / static_cast<float>(n_experts));
    for (int e = tid; e < n_experts; e += kRouterBlockThreads) {
        s_logits[e] *= inv_sum;
    }
    __syncthreads();

    // 3. Select top_k experts with deterministic lowest-id tie-break and renormalize weights.
    if (warp_id == 0) {
        uint16_t* ids_tok = d_ids + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
        float* w_tok = d_weights + static_cast<size_t>(tok) * static_cast<size_t>(top_k);
        const int eff_k = (top_k < n_experts) ? top_k : n_experts;

        float top_sum = 0.0f;
        for (int k = 0; k < eff_k; ++k) {
            float best_v = -1.0f;
            int best_id = 0x7FFFFFFF;
            for (int e = lane; e < n_experts; e += 32) {
                const float v = s_logits[e];
                if (v > best_v || (v == best_v && e < best_id)) {
                    best_v = v;
                    best_id = e;
                }
            }
            for (int offset = 16; offset > 0; offset >>= 1) {
                const float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, offset);
                const int oid = __shfl_down_sync(0xFFFFFFFFu, best_id, offset);
                if (ov > best_v || (ov == best_v && oid < best_id)) {
                    best_v = ov;
                    best_id = oid;
                }
            }
            if (lane == 0) {
                ids_tok[k] = static_cast<uint16_t>(best_id);
                w_tok[k] = best_v;
                top_sum += best_v;
                s_logits[best_id] = -2.0f;
            }
            __syncwarp();
        }

        if (lane == 0) {
            if (top_sum > 0.0f) {
                const float renorm = 1.0f / top_sum;
                for (int k = 0; k < eff_k; ++k) {
                    w_tok[k] *= renorm;
                }
            } else if (eff_k > 0) {
                const float uniform = 1.0f / static_cast<float>(eff_k);
                for (int k = 0; k < eff_k; ++k) {
                    w_tok[k] = uniform;
                }
            }
            for (int k = eff_k; k < top_k; ++k) {
                ids_tok[k] = 0;
                w_tok[k] = 0.0f;
            }
        }
    }
}

__global__ void swiglu_inplace_kernel(float* __restrict__ gate_io,
                                      const float* __restrict__ up_in,
                                      int n) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        gate_io[idx] = silu_dev(gate_io[idx]) * up_in[idx];
    }
}

__global__ void shexp_sigmoid_scale_kernel(const float* __restrict__ d_h,
                                           const float* __restrict__ d_gate_inp_shexp,
                                           float* __restrict__ d_out,
                                           int D) {
    __shared__ float s_warp[8];
    __shared__ float s_gate;

    const int tok = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    const float* h_tok = d_h + static_cast<size_t>(tok) * static_cast<size_t>(D);
    float* out_tok = d_out + static_cast<size_t>(tok) * static_cast<size_t>(D);

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) {
        sum = fmaf(d_gate_inp_shexp[i], h_tok[i], sum);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) {
        s_warp[warp_id] = sum;
    }
    __syncthreads();

    if (warp_id == 0) {
        float total = (lane < 8) ? s_warp[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            s_gate = sigmoid_dev(total);
        }
    }
    __syncthreads();

    const float g = s_gate;
    for (int i = tid; i < D; i += 256) {
        out_tok[i] *= g;
    }
}

__global__ void vec_add_f32_kernel(float* __restrict__ d_dst,
                                   const float* __restrict__ d_src,
                                   int n) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < n) {
        d_dst[idx] += d_src[idx];
    }
}

} // namespace moe_detail

void moe_router_top8(const float* d_h,
                     const float* d_gate_inp_f32,
                     uint16_t* d_ids,
                     float* d_weights,
                     int n_tokens,
                     int n_experts,
                     int top_k,
                     cudaStream_t s) {
    if (n_tokens <= 0 || n_experts <= 0 || top_k <= 0 ||
        d_h == nullptr || d_gate_inp_f32 == nullptr ||
        d_ids == nullptr || d_weights == nullptr) {
        return;
    }
    const size_t smem_bytes =
        static_cast<size_t>(moe_detail::kRouterHiddenDim + n_experts) * sizeof(float);
    moe_detail::moe_router_top8_kernel<<<static_cast<unsigned int>(n_tokens),
                                         static_cast<unsigned int>(moe_detail::kRouterBlockThreads),
                                         smem_bytes,
                                         s>>>(
        d_h, d_gate_inp_f32, d_ids, d_weights, n_experts, top_k);
}

void moe_shared_expert(const float* d_h,
                       const float* d_gate_inp_shexp,
                       GGMLType t_gate,
                       const void* d_gate,
                       GGMLType t_up,
                       const void* d_up,
                       GGMLType t_down,
                       const void* d_down,
                       float* d_out,
                       float* d_scratch_ff,
                       int n_tokens,
                       int D,
                       int ff_sh,
                       cudaStream_t s) {
    if (n_tokens <= 0 || D <= 0 || ff_sh <= 0 ||
        d_h == nullptr || d_gate_inp_shexp == nullptr ||
        d_gate == nullptr || d_up == nullptr || d_down == nullptr ||
        d_out == nullptr || d_scratch_ff == nullptr) {
        return;
    }

    for (int t0 = 0; t0 < n_tokens; t0 += moe_detail::kMaxGemvBatchTokens) {
        const int nt = std::min(moe_detail::kMaxGemvBatchTokens, n_tokens - t0);
        const size_t chunk_ff = static_cast<size_t>(nt) * static_cast<size_t>(ff_sh);
        float* d_gate_buf = d_scratch_ff;
        float* d_up_buf = d_scratch_ff + chunk_ff;
        const float* d_h_chunk = d_h + static_cast<size_t>(t0) * static_cast<size_t>(D);
        float* d_out_chunk = d_out + static_cast<size_t>(t0) * static_cast<size_t>(D);

        gemv(t_gate, d_gate, ff_sh, D, d_h_chunk, d_gate_buf, nt, s);
        gemv(t_up, d_up, ff_sh, D, d_h_chunk, d_up_buf, nt, s);

        const int total_ff = nt * ff_sh;
        const unsigned int grid_ff = static_cast<unsigned int>((total_ff + 255) / 256);
        moe_detail::swiglu_inplace_kernel<<<grid_ff, 256u, 0, s>>>(d_gate_buf, d_up_buf, total_ff);

        gemv(t_down, d_down, D, ff_sh, d_gate_buf, d_out_chunk, nt, s);
        moe_detail::shexp_sigmoid_scale_kernel<<<static_cast<unsigned int>(nt), 256u, 0, s>>>(
            d_h_chunk, d_gate_inp_shexp, d_out_chunk, D);
    }
}

void moe_shared_expert(const float* d_h,
                       const float* d_gate_inp_shexp,
                       GGMLType t_sh,
                       const void* d_gate,
                       const void* d_up,
                       const void* d_down,
                       float* d_out,
                       float* d_scratch_ff,
                       int n_tokens,
                       int D,
                       int ff_sh,
                       cudaStream_t s) {
    moe_shared_expert(d_h, d_gate_inp_shexp,
                      t_sh, d_gate,
                      t_sh, d_up,
                      t_sh, d_down,
                      d_out, d_scratch_ff,
                      n_tokens, D, ff_sh, s);
}

void moe_vram_experts_add(const float* d_h,
                          const ExpertView* h_views,
                          const float* h_weights,
                          int count,
                          float* d_out,
                          float* d_scratch_ff,
                          int D,
                          int ff_exp,
                          cudaStream_t s) {
    if (count <= 0 || D <= 0 || ff_exp <= 0 ||
        d_h == nullptr || h_views == nullptr || h_weights == nullptr ||
        d_out == nullptr || d_scratch_ff == nullptr) {
        return;
    }

    float* d_gate_buf = d_scratch_ff;
    float* d_up_buf = d_scratch_ff + static_cast<size_t>(ff_exp);
    const unsigned int grid_ff = static_cast<unsigned int>((ff_exp + 255) / 256);

    for (int i = 0; i < count; ++i) {
        const ExpertView& ev = h_views[i];
        const float w = h_weights[i];
        if (ev.gate == nullptr || ev.up == nullptr || ev.down == nullptr || w == 0.0f) {
            continue;
        }
        gemv(ev.t_gate, ev.gate, ff_exp, D, d_h, d_gate_buf, 1, s);
        gemv(ev.t_up, ev.up, ff_exp, D, d_h, d_up_buf, 1, s);
        moe_detail::swiglu_inplace_kernel<<<grid_ff, 256u, 0, s>>>(d_gate_buf, d_up_buf, ff_exp);
        gemv_add(ev.t_down, ev.down, D, ff_exp, d_gate_buf, d_out, w, 1, s);
    }
}

void vec_add_f32(float* d_dst, const float* d_src, int n, cudaStream_t s) {
    if (n <= 0 || d_dst == nullptr || d_src == nullptr) {
        return;
    }
    const unsigned int grid = static_cast<unsigned int>((n + 255) / 256);
    moe_detail::vec_add_f32_kernel<<<grid, 256u, 0, s>>>(d_dst, d_src, n);
}

} // namespace q4::cuda
