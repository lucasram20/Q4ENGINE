#pragma once

#include "core/types.h"
#include "memory/expert_cache.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace q4 {

struct RoutingResult {
    uint16_t expert_ids[8] = {};
    float weights[8] = {};
};

namespace cuda {

/// Computes full softmax over n_experts logits (h @ gate_inp_f32^T, D = 2048),
/// selects top_k experts, and renormalizes weights so sum(weights) == 1.0f.
void moe_router_top8(const float* d_h,
                     const float* d_gate_inp_f32,
                     uint16_t* d_ids,
                     float* d_weights,
                     int n_tokens,
                     int n_experts,
                     int top_k,
                     cudaStream_t s);

/// Computes shared expert output with independent quantization types for gate, up, and down:
/// d_out = sigmoid(dot(d_gate_inp_shexp, h)) * (d_down @ (silu(d_gate @ h) * (d_up @ h))).
/// Writes result into d_out; d_scratch_ff must hold at least 2 * min(n_tokens, 64) * ff_sh floats.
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
                       cudaStream_t s);

/// Single-type shared expert overload forwarding to the 3-type moe_shared_expert overload.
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
                       cudaStream_t s);

/// Runs count Tier-1 VRAM-resident routed experts for a single token and accumulates
/// weighted outputs into d_out[D]. d_scratch_ff must hold at least 2 * ff_exp floats.
void moe_vram_experts_add(const float* d_h,
                          const ExpertView* h_views,
                          const float* h_weights,
                          int count,
                          float* d_out,
                          float* d_scratch_ff,
                          int D,
                          int ff_exp,
                          cudaStream_t s);

/// Elementwise in-place addition: d_dst[i] += d_src[i] for i in [0, n).
void vec_add_f32(float* d_dst, const float* d_src, int n, cudaStream_t s);

} // namespace cuda
} // namespace q4
