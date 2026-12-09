#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace q4::cuda {

/// Per-head RMSNorm on Q and K, partial NeoX RoPE on [0..n_rot) with pairs (i, i + n_rot/2),
/// and Q8_0 quantization (32-element blocks, scale = max_abs_32 / 127.0f) of rotated K and raw V
/// into the locked Q8_0 KV cache layout:
///   kv_q8_k/v:    [max_ctx, n_kv, head_dim] int8_t
///   kv_scale_k/v: [max_ctx, n_kv, head_dim / 32] float
/// q_gated: [n, n_head * 2 * head_dim] with per-head interleaved [Q_h(head_dim), gate_h(head_dim)].
/// Q_h is normed and RoPEd in-place; gate_h is left unmodified.
/// k, v: [n, n_kv * head_dim] (k is normed and RoPEd in-place).
void qk_norm_rope_kv_quant(
    float* q_gated, float* k, const float* v,
    const float* q_norm, const float* k_norm,
    int8_t* kv_q8_k, float* kv_scale_k,
    int8_t* kv_q8_v, float* kv_scale_v,
    int n, int pos0, int n_head, int n_kv, int head_dim, int n_rot,
    float rope_base, float eps, cudaStream_t s);

/// QSA sparse indexer:
/// 1. Stores raw ixk [n, idx_dim] as IEEE-754 FP16 into ix_raw_k[pos0..pos0+n-1].
/// 2. Pools newly completed kpool-sized blocks b in [pos0/kpool .. (pos0+n)/kpool) by averaging
///    FP16 raw keys, applying RMSNorm(k_norm), and applying partial NeoX RoPE at pos = b * kpool
///    into ix_pool_k [max_ctx/kpool + 1, idx_dim].
/// 3. For each token t at p = pos0 + t:
///    - Sets out_sel_cnt[t] = 0 (dense) when (p + 1) / kpool <= topk / kpool.
///    - Otherwise scores complete blocks via sum_h relu(q_h . k_b) / sqrt(idx_dim) (where q_h is
///      RMSNorm(q_norm) + partial NeoX RoPE at pos p), selects top (topk / kpool) blocks + incomplete
///      tail positions, and writes positions into out_sel_pos[t * (topk + kpool) + ...] and count
///      into out_sel_cnt[t].
void qsa_indexer_select(
    const float* ixq, const float* ixk,
    const float* q_norm, const float* k_norm,
    uint16_t* ix_raw_k, float* ix_pool_k,
    int32_t* out_sel_pos, int32_t* out_sel_cnt,
    int n, int pos0, int n_ctx, int idx_heads, int idx_dim,
    int kpool, int topk, int n_rot, float rope_base, float eps,
    cudaStream_t s);

/// Online-softmax GQA attention directly over Q8_0 KV cache + sigmoid(gate_h) output gating.
/// q_gated: [n, n_head * 2 * head_dim] (per-head [Q_h(head_dim), gate_h(head_dim)]).
/// sel_pos: [n, qsa_max_sel] (may be nullptr if sel_cnt is nullptr or all 0).
/// sel_cnt: [n] (0 or nullptr -> dense causal over [0 .. pos0 + t]; >0 -> sparse over sel_pos[t, 0..cnt)).
/// out_4096: [n, n_head * head_dim].
void gqa_sparse_attention_gated(
    const float* q_gated,
    const int8_t* kv_q8_k, const float* kv_scale_k,
    const int8_t* kv_q8_v, const float* kv_scale_v,
    const int32_t* sel_pos, const int32_t* sel_cnt,
    float* out_4096,
    int n, int pos0, int n_head, int n_kv, int head_dim, int qsa_max_sel,
    cudaStream_t s);

} // namespace q4::cuda
