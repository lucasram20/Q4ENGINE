#pragma once

#include <cuda_runtime.h>

namespace q4::cuda {

/// Causal depthwise conv1d + SiLU in-place on the first qkv_dim channels of qkv [n, stride].
/// w_conv: [qkv_dim, K] (row-major, k = K-1 multiplies current token).
/// conv_state: [(K-1), qkv_dim] (oldest first, updated in-place with pre-conv inputs).
void gdn_conv1d_silu(
    float* qkv, const float* w_conv, float* conv_state,
    int n, int qkv_dim, int stride, int K, cudaStream_t s);

/// L2-normalizes each Q head [0..kh) and K head [kh..2*kh) of size d in qkv [n, stride]
/// in-place via rsqrt(sum(x^2) + eps), and multiplies Q heads by 1 / sqrt(d).
void gdn_l2_norm_qk(
    float* qkv, int n, int kh, int d, int stride, float eps, cudaStream_t s);

/// Gated DeltaNet recurrence + per-head RMSNorm * output gate.
/// qkv_z: [n, qkv_stride] layout [Q(kh*d) | K(kh*d) | V(vh*d) | Z(vh*d)]
///        (Q and K must already be normalized/scaled by gdn_l2_norm_qk).
/// ba: [n, 2*vh] layout [beta(vh) | alpha(vh)] matching blk.*.ssm_beta_alpha.weight.
/// ssm_a: [vh] (-exp(A_log)), ssm_dt: [vh], ssm_norm: [d].
/// state_S: [vh, d, d] (S[j, i, c] = key row i, value col c; updated in-place).
/// out_4096: [n, vh*d].
/// gdn_sigmoid_gate: true for Qwen4 (sigmoid(Z)), false for silu(Z).
void gdn_recurrence_and_norm(
    const float* qkv_z, const float* ba,
    const float* ssm_a, const float* ssm_dt, const float* ssm_norm,
    float* state_S, float* out_4096,
    int n, int kh, int vh, int d, int qkv_stride,
    float eps, bool gdn_sigmoid_gate, cudaStream_t s);

} // namespace q4::cuda
