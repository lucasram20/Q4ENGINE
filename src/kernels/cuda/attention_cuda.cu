#include "kernels/cuda/attention_cuda.cuh"

#include <cuda_fp16.h>

#include <cstddef>
#include <cstdint>

namespace q4::cuda {
namespace detail_attn {

__device__ __forceinline__ float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_all(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xFFFFFFFFu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_all(float val) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xFFFFFFFFu, val, offset);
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

template <int kThreads>
__device__ __forceinline__ int block_reduce_sum_int(int val, int* smem) {
    constexpr int kWarps = kThreads / 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    int sum = (tid < kWarps) ? smem[tid] : 0;
    if (wid == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if (tid == 0) {
            smem[0] = sum;
        }
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void apply_neox_rope_smem(
    float* vec, int n_rot, int pos, float rope_base) {
    const int half = n_rot >> 1;
    const int tid = threadIdx.x;
    for (int r = tid; r < half; r += blockDim.x) {
        const double inv_freq = pow(
            static_cast<double>(rope_base),
            -2.0 * static_cast<double>(r) / static_cast<double>(n_rot));
        const double ang = static_cast<double>(pos) * inv_freq;
        double sn_d = 0.0;
        double cs_d = 0.0;
        sincos(ang, &sn_d, &cs_d);
        const float cs = static_cast<float>(cs_d);
        const float sn = static_cast<float>(sn_d);
        const float x0 = vec[r];
        const float x1 = vec[r + half];
        vec[r] = x0 * cs - x1 * sn;
        vec[r + half] = x0 * sn + x1 * cs;
    }
}

__device__ __forceinline__ void quantize_q8_block_warp(
    float val, int b, int lane, size_t q_base, size_t s_base,
    int8_t* __restrict__ q_out, float* __restrict__ scale_out) {
    const float amax = warp_reduce_max_all(fabsf(val));
    const float scale = amax / 127.0f;
    if (lane == 0) {
        scale_out[s_base + b] = scale;
    }
    const float inv = (scale > 0.0f) ? (127.0f / amax) : 0.0f;
    int qv = __float2int_rn(val * inv);
    qv = max(-127, min(127, qv));
    q_out[q_base + static_cast<size_t>(b) * 32 + lane] = static_cast<int8_t>(qv);
}

__global__ void qk_norm_rope_kv_quant_pos_kernel(
    float* __restrict__ q_gated,
    float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    int8_t* __restrict__ kv_q8_k,
    float* __restrict__ kv_scale_k,
    int8_t* __restrict__ kv_q8_v,
    float* __restrict__ kv_scale_v,
    int pos0, int n_head, int n_kv, int head_dim, int n_rot,
    float rope_base, float eps) {
    const int g = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int pos = pos0 + t;

    const bool is_q = (g < n_head);
    const int h = is_q ? g : (g - n_head);
    float* target = is_q
        ? (q_gated + (static_cast<size_t>(t) * n_head + h) * 2 * head_dim)
        : (k + (static_cast<size_t>(t) * n_kv + h) * head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    __shared__ float smem_vec[512];
    __shared__ float smem_red[8];

    float ss = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        const float val = target[i];
        if (i < 512) {
            smem_vec[i] = val;
        }
        ss += val * val;
    }

    const float total_ss = block_reduce_sum<256>(ss, smem_red);
    const float inv = rsqrtf(total_ss / static_cast<float>(head_dim) + eps);

    if (head_dim <= 512) {
        for (int i = tid; i < head_dim; i += blockDim.x) {
            smem_vec[i] = smem_vec[i] * inv * nw[i];
        }
        __syncthreads();
        apply_neox_rope_smem(smem_vec, n_rot, pos, rope_base);
        __syncthreads();
        for (int i = tid; i < head_dim; i += blockDim.x) {
            target[i] = smem_vec[i];
        }
    } else {
        for (int i = tid; i < head_dim; i += blockDim.x) {
            target[i] = target[i] * inv * nw[i];
        }
        __syncthreads();
        apply_neox_rope_smem(target, n_rot, pos, rope_base);
        __syncthreads();
    }

    if (!is_q) {
        const int nb_head = head_dim / 32;
        const size_t q_base = (static_cast<size_t>(pos) * n_kv + h) * head_dim;
        const size_t s_base = (static_cast<size_t>(pos) * n_kv + h) * nb_head;
        const float* v_src = v + (static_cast<size_t>(t) * n_kv + h) * head_dim;
        for (int b = wid; b < nb_head; b += 8) {
            const float k_val = (head_dim <= 512) ? smem_vec[b * 32 + lane] : target[b * 32 + lane];
            const float v_val = v_src[b * 32 + lane];
            quantize_q8_block_warp(k_val, b, lane, q_base, s_base, kv_q8_k, kv_scale_k);
            quantize_q8_block_warp(v_val, b, lane, q_base, s_base, kv_q8_v, kv_scale_v);
        }
    }
}

__global__ void qsa_store_raw_k_kernel(
    const float* __restrict__ ixk,
    uint16_t* __restrict__ ix_raw_k,
    int n, int pos0, int idx_dim) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t total = static_cast<size_t>(n) * idx_dim;
    if (gid >= total) {
        return;
    }
    const size_t t = gid / idx_dim;
    const size_t i = gid % idx_dim;
    const __half h = __float2half_rn(ixk[gid]);
    ix_raw_k[(static_cast<size_t>(pos0) + t) * idx_dim + i] = __half_as_ushort(h);
}

__global__ void qsa_pool_blocks_kernel(
    const uint16_t* __restrict__ ix_raw_k,
    const float* __restrict__ k_norm,
    float* __restrict__ ix_pool_k,
    int b_start, int idx_dim, int kpool, int n_rot, float rope_base, float eps) {
    const int b = b_start + blockIdx.x;
    const int tid = threadIdx.x;
    const float inv_kp = 1.0f / static_cast<float>(kpool);

    __shared__ float smem_k[512];
    __shared__ float smem_red[4];

    float ss = 0.0f;
    for (int i = tid; i < idx_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < kpool; ++j) {
            const uint16_t raw = ix_raw_k[(static_cast<size_t>(b) * kpool + j) * idx_dim + i];
            acc += __half2float(__ushort_as_half(raw));
        }
        acc *= inv_kp;
        smem_k[i] = acc;
        ss += acc * acc;
    }

    const float total_ss = block_reduce_sum<128>(ss, smem_red);
    const float inv = rsqrtf(total_ss / static_cast<float>(idx_dim) + eps);
    for (int i = tid; i < idx_dim; i += blockDim.x) {
        smem_k[i] = smem_k[i] * inv * k_norm[i];
    }
    __syncthreads();

    apply_neox_rope_smem(smem_k, n_rot, b * kpool, rope_base);
    __syncthreads();

    float* dst = ix_pool_k + static_cast<size_t>(b) * idx_dim;
    for (int i = tid; i < idx_dim; i += blockDim.x) {
        dst[i] = smem_k[i];
    }
}

__device__ __forceinline__ float qsa_score_block(
    const float* smem_q, const float* __restrict__ kb,
    int idx_heads, int idx_dim, float inv_sqrt_d) {
    float s = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = smem_q + static_cast<size_t>(h) * idx_dim;
        float dot = 0.0f;
        for (int i = 0; i < idx_dim; ++i) {
            dot += qh[i] * kb[i];
        }
        if (dot > 0.0f) {
            s += dot;
        }
    }
    return s * inv_sqrt_d;
}

__global__ void qsa_select_kernel(
    const float* __restrict__ ixq,
    const float* __restrict__ q_norm,
    const float* __restrict__ ix_pool_k,
    int32_t* __restrict__ out_sel_pos,
    int32_t* __restrict__ out_sel_cnt,
    int pos0, int idx_heads, int idx_dim, int kpool, int topk,
    int n_rot, float rope_base, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int p = pos0 + t;
    const int nv = (p + 1) / kpool;
    const int ntail = (p + 1) % kpool;
    const int nsel = topk / kpool;
    const int out_stride = topk + kpool;

    if (nv <= nsel) {
        if (tid == 0) {
            out_sel_cnt[t] = 0;
        }
        return;
    }

    __shared__ float smem_q[1024];
    __shared__ float smem_sc[8192];
    __shared__ float smem_red[8];
    __shared__ int smem_ired[8];
    __shared__ int smem_written;

    for (int h = 0; h < idx_heads; ++h) {
        const float* q_src = ixq + (static_cast<size_t>(t) * idx_heads + h) * idx_dim;
        float* q_dst = smem_q + static_cast<size_t>(h) * idx_dim;
        float ss = 0.0f;
        for (int i = tid; i < idx_dim; i += blockDim.x) {
            const float val = q_src[i];
            q_dst[i] = val;
            ss += val * val;
        }
        const float total_ss = block_reduce_sum<256>(ss, smem_red);
        const float inv = rsqrtf(total_ss / static_cast<float>(idx_dim) + eps);
        for (int i = tid; i < idx_dim; i += blockDim.x) {
            q_dst[i] = q_dst[i] * inv * q_norm[i];
        }
        __syncthreads();
        apply_neox_rope_smem(q_dst, n_rot, p, rope_base);
        __syncthreads();
    }

    const float inv_sqrt_d = rsqrtf(static_cast<float>(idx_dim));
    const bool cached_scores = (nv <= 8192);

    if (cached_scores) {
        for (int b = tid; b < nv; b += blockDim.x) {
            smem_sc[b] = qsa_score_block(
                smem_q, ix_pool_k + static_cast<size_t>(b) * idx_dim,
                idx_heads, idx_dim, inv_sqrt_d);
        }
        __syncthreads();
    }

    // Exact top-k threshold via 31-step binary search on IEEE-754 non-negative float bits
    uint32_t lo = 0u;
    uint32_t hi = 0x7F7FFFFFu;
    for (int step = 0; step < 31; ++step) {
        const uint32_t mid = lo + ((hi - lo + 1u) >> 1);
        int local_cnt = 0;
        for (int b = tid; b < nv; b += blockDim.x) {
            const float sc = cached_scores
                ? smem_sc[b]
                : qsa_score_block(smem_q, ix_pool_k + static_cast<size_t>(b) * idx_dim,
                                  idx_heads, idx_dim, inv_sqrt_d);
            if (__float_as_uint(sc) >= mid) {
                ++local_cnt;
            }
        }
        const int total_cnt = block_reduce_sum_int<256>(local_cnt, smem_ired);
        if (total_cnt >= nsel) {
            lo = mid;
        } else {
            hi = mid - 1u;
        }
    }
    const uint32_t thr_bits = lo;

    if (tid == 0) {
        smem_written = 0;
    }
    __syncthreads();

    const size_t pos_off = static_cast<size_t>(t) * out_stride;

    // Pass 1: emit all strictly above threshold (guaranteed < nsel)
    for (int b = tid; b < nv; b += blockDim.x) {
        const float sc = cached_scores
            ? smem_sc[b]
            : qsa_score_block(smem_q, ix_pool_k + static_cast<size_t>(b) * idx_dim,
                              idx_heads, idx_dim, inv_sqrt_d);
        if (__float_as_uint(sc) > thr_bits) {
            const int slot = atomicAdd(&smem_written, 1);
            for (int j = 0; j < kpool; ++j) {
                out_sel_pos[pos_off + static_cast<size_t>(slot) * kpool + j] = b * kpool + j;
            }
        }
    }
    __syncthreads();

    // Pass 2: fill remaining slots with ties == thr_bits deterministically via warp ballot
    int cur_written = smem_written;
    if (cur_written < nsel && tid < 32) {
        for (int b0 = 0; b0 < nv && cur_written < nsel; b0 += 32) {
            const int b = b0 + tid;
            bool is_tie = false;
            if (b < nv) {
                const float sc = cached_scores
                    ? smem_sc[b]
                    : qsa_score_block(smem_q, ix_pool_k + static_cast<size_t>(b) * idx_dim,
                                      idx_heads, idx_dim, inv_sqrt_d);
                is_tie = (__float_as_uint(sc) == thr_bits);
            }
            const unsigned mask = __ballot_sync(0xFFFFFFFFu, is_tie);
            if (mask != 0u) {
                const int rank = __popc(mask & ((1u << tid) - 1u));
                if (is_tie && (cur_written + rank) < nsel) {
                    const int slot = cur_written + rank;
                    for (int j = 0; j < kpool; ++j) {
                        out_sel_pos[pos_off + static_cast<size_t>(slot) * kpool + j] = b * kpool + j;
                    }
                }
                cur_written += min(nsel - cur_written, __popc(mask));
            }
        }
    }
    __syncthreads();

    // Append incomplete tail positions
    for (int k = tid; k < ntail; k += blockDim.x) {
        out_sel_pos[pos_off + static_cast<size_t>(nsel) * kpool + k] = nv * kpool + k;
    }
    if (tid == 0) {
        out_sel_cnt[t] = nsel * kpool + ntail;
    }
}

__global__ void gqa_sparse_attention_gated_kernel(
    const float* __restrict__ q_gated,
    const int8_t* __restrict__ kv_q8_k,
    const float* __restrict__ kv_scale_k,
    const int8_t* __restrict__ kv_q8_v,
    const float* __restrict__ kv_scale_v,
    const int32_t* __restrict__ sel_pos,
    const int32_t* __restrict__ sel_cnt,
    float* __restrict__ out_4096,
    int pos0, int n_head, int n_kv, int head_dim, int qsa_max_sel) {
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int kh = h / (n_head / n_kv);

    const int cnt = (sel_cnt != nullptr && sel_pos != nullptr) ? sel_cnt[t] : 0;
    const bool sparse = (cnt > 0);
    const int n_pos = sparse ? cnt : (pos0 + t + 1);
    const int nb_head = head_dim / 32;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    const float* q = q_gated + (static_cast<size_t>(t) * n_head + h) * 2 * head_dim;
    const float* gate = q + head_dim;

    __shared__ float smem_q[512];
    __shared__ int smem_j[32];
    __shared__ float smem_sc[32];
    __shared__ float smem_p[32];
    __shared__ float smem_m;
    __shared__ float smem_l;
    __shared__ float smem_corr;

    if (tid < head_dim && tid < 512) {
        smem_q[tid] = q[tid];
    }
    if (head_dim > 256 && (tid + 256) < head_dim && (tid + 256) < 512) {
        smem_q[tid + 256] = q[tid + 256];
    }
    if (tid == 0) {
        smem_m = -1e30f;
        smem_l = 0.0f;
        smem_corr = 0.0f;
    }
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int base = 0; base < n_pos; base += 32) {
        const int cnt_tile = min(32, n_pos - base);
        if (tid < cnt_tile) {
            smem_j[tid] = sparse
                ? sel_pos[static_cast<size_t>(t) * qsa_max_sel + base + tid]
                : (base + tid);
        }
        __syncthreads();

        for (int pass = 0; pass < 4; ++pass) {
            const int u = pass * 8 + wid;
            if (u < cnt_tile) {
                const int j = smem_j[u];
                const int8_t* kq_ptr = kv_q8_k + (static_cast<size_t>(j) * n_kv + kh) * head_dim;
                const float* ks_ptr = kv_scale_k + (static_cast<size_t>(j) * n_kv + kh) * nb_head;
                float partial = 0.0f;
                for (int b = 0; b < nb_head; ++b) {
                    const int idx = b * 32 + lane;
                    const float qv = (head_dim <= 512) ? smem_q[idx] : q[idx];
                    partial += (static_cast<float>(kq_ptr[idx]) * ks_ptr[b]) * qv;
                }
                partial = warp_reduce_sum(partial);
                if (lane == 0) {
                    smem_sc[u] = partial * scale;
                }
            }
        }
        __syncthreads();

        if (wid == 0) {
            const float sc = (lane < cnt_tile) ? smem_sc[lane] : -1e30f;
            const float m_tile = warp_reduce_max_all(sc);
            const float m_old = smem_m;
            const float m_new = (base == 0) ? m_tile : fmaxf(m_old, m_tile);
            const float p = (lane < cnt_tile) ? expf(sc - m_new) : 0.0f;
            const float sum_tile = warp_reduce_sum_all(p);
            smem_p[lane] = p;
            if (lane == 0) {
                const float corr = (base == 0) ? 0.0f : expf(m_old - m_new);
                smem_corr = corr;
                smem_m = m_new;
                smem_l = smem_l * corr + sum_tile;
            }
        }
        __syncthreads();

        const float corr = smem_corr;
        acc0 *= corr;
        acc1 *= corr;

        for (int u = 0; u < cnt_tile; ++u) {
            const float p_u = smem_p[u];
            const int j = smem_j[u];
            const int8_t* vq_ptr = kv_q8_v + (static_cast<size_t>(j) * n_kv + kh) * head_dim;
            const float* vs_ptr = kv_scale_v + (static_cast<size_t>(j) * n_kv + kh) * nb_head;
            if (tid < head_dim) {
                acc0 += p_u * (static_cast<float>(vq_ptr[tid]) * vs_ptr[tid >> 5]);
            }
            if (head_dim > 256 && (tid + 256) < head_dim) {
                const int i1 = tid + 256;
                acc1 += p_u * (static_cast<float>(vq_ptr[i1]) * vs_ptr[i1 >> 5]);
            }
        }
        __syncthreads();
    }

    const float inv_l = (smem_l > 0.0f) ? (1.0f / smem_l) : 0.0f;
    float* dst = out_4096 + (static_cast<size_t>(t) * n_head + h) * head_dim;
    if (tid < head_dim) {
        const float sig = 1.0f / (1.0f + expf(-gate[tid]));
        dst[tid] = acc0 * inv_l * sig;
    }
    if (head_dim > 256 && (tid + 256) < head_dim) {
        const int i1 = tid + 256;
        const float sig = 1.0f / (1.0f + expf(-gate[i1]));
        dst[i1] = acc1 * inv_l * sig;
    }
}

} // namespace detail_attn

void qk_norm_rope_kv_quant(
    float* q_gated, float* k, const float* v,
    const float* q_norm, const float* k_norm,
    int8_t* kv_q8_k, float* kv_scale_k,
    int8_t* kv_q8_v, float* kv_scale_v,
    int n, int pos0, int n_head, int n_kv, int head_dim, int n_rot,
    float rope_base, float eps, cudaStream_t s) {
    if (n <= 0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(n_head + n_kv), static_cast<unsigned>(n));
    detail_attn::qk_norm_rope_kv_quant_pos_kernel<<<grid, 256, 0, s>>>(
        q_gated, k, v, q_norm, k_norm,
        kv_q8_k, kv_scale_k, kv_q8_v, kv_scale_v,
        pos0, n_head, n_kv, head_dim, n_rot, rope_base, eps);
}

void qsa_indexer_select(
    const float* ixq, const float* ixk,
    const float* q_norm, const float* k_norm,
    uint16_t* ix_raw_k, float* ix_pool_k,
    int32_t* out_sel_pos, int32_t* out_sel_cnt,
    int n, int pos0, int n_ctx, int idx_heads, int idx_dim,
    int kpool, int topk, int n_rot, float rope_base, float eps,
    cudaStream_t s) {
    (void)n_ctx;
    if (n <= 0 || idx_heads <= 0 || idx_dim <= 0 || kpool <= 0 || topk <= 0) {
        return;
    }

    const size_t total_raw = static_cast<size_t>(n) * idx_dim;
    const unsigned raw_grid = static_cast<unsigned>((total_raw + 255) / 256);
    detail_attn::qsa_store_raw_k_kernel<<<raw_grid, 256, 0, s>>>(ixk, ix_raw_k, n, pos0, idx_dim);

    const int b_start = pos0 / kpool;
    const int b_end = (pos0 + n) / kpool;
    const int n_new_blocks = b_end - b_start;
    if (n_new_blocks > 0) {
        detail_attn::qsa_pool_blocks_kernel<<<static_cast<unsigned>(n_new_blocks), 128, 0, s>>>(
            ix_raw_k, k_norm, ix_pool_k, b_start, idx_dim, kpool, n_rot, rope_base, eps);
    }

    detail_attn::qsa_select_kernel<<<static_cast<unsigned>(n), 256, 0, s>>>(
        ixq, q_norm, ix_pool_k, out_sel_pos, out_sel_cnt,
        pos0, idx_heads, idx_dim, kpool, topk, n_rot, rope_base, eps);
}

void gqa_sparse_attention_gated(
    const float* q_gated,
    const int8_t* kv_q8_k, const float* kv_scale_k,
    const int8_t* kv_q8_v, const float* kv_scale_v,
    const int32_t* sel_pos, const int32_t* sel_cnt,
    float* out_4096,
    int n, int pos0, int n_head, int n_kv, int head_dim, int qsa_max_sel,
    cudaStream_t s) {
    if (n <= 0 || n_head <= 0 || n_kv <= 0 || head_dim <= 0) {
        return;
    }
    const dim3 grid(static_cast<unsigned>(n_head), static_cast<unsigned>(n));
    detail_attn::gqa_sparse_attention_gated_kernel<<<grid, 256, 0, s>>>(
        q_gated, kv_q8_k, kv_scale_k, kv_q8_v, kv_scale_v,
        sel_pos, sel_cnt, out_4096, pos0, n_head, n_kv, head_dim, qsa_max_sel);
}

} // namespace q4::cuda
