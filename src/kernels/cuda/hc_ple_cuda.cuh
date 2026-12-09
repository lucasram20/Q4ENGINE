#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace q4::cuda {

/// Computes per-stream RMSNorm: xn[t, s, i] = rmsnorm(res[t, s, :], eps) * w[s, i].
/// res: [n, hc, D], w: [hc, D], xn: [n, hc, D].
void hc_rmsnorm_streams(
    const float* res, const float* w, float* xn,
    int n, int hc, int D, float eps, cudaStream_t s);

/// Scales lo_inj [n, dw] in-place by 1/hc, applies SiLU to the first hc_lr elements
/// per token, and (when inj != nullptr and dw >= hc_lr + hc) writes the remaining hc
/// raw injection logits divided by hc into inj [n, hc].
void hc_silu_split_inject(
    float* lo_inj, float* inj,
    int n, int hc, int hc_lr, int dw, cudaStream_t s);

/// Computes h[t, i] = (1/hc) * sum_{s=0..hc-1} (xn[t, s, i] * sigmoid(gate[t, s, i])).
/// xn: [n, hc, D], gate: [n, hc, D], h: [n, D].
void hc_gated_mean(
    const float* xn, const float* gate, float* h,
    int n, int hc, int D, cudaStream_t s);

/// Adds gated block output into all residual streams in-place:
/// res[t, s, i] += 2 * sigmoid(inj[t, s]) * out[t, i].
/// res: [n, hc, D], out: [n, D], inj: [n, hc].
void hc_combine_add(
    float* res, const float* out, const float* inj,
    int n, int hc, int D, cudaStream_t s);

/// Applies Qwen4 PLE signed-sqrt sigmoid gate + dilated causal depthwise conv1d (K, dil)
/// with SiLU activation and residual update: res += gated + silu(conv_out).
/// res: [n, hc, D] (in-place), key: [n, hc, D], v: [n, D],
/// norm_k/norm_q/norm_c: [hc, D], conv_bf16: [hc*D, K] (BF16),
/// conv_hist: [(K-1)*dil, hc*D] (oldest first, updated in-place).
void ple_gate_and_conv(
    float* res, const float* key, const float* v,
    const float* norm_k, const float* norm_q, const float* norm_c,
    const uint16_t* conv_bf16, float* conv_hist,
    int n, int hc, int D, int K, int dil, float eps, cudaStream_t s);

} // namespace q4::cuda
