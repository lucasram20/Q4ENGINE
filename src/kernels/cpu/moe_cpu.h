#pragma once

#include "core/profiler.h"
#include "core/status.h"
#include "core/thread_pool.h"
#include "memory/expert_cache.h"

#include <cstdint>

namespace q4::cpu {

inline constexpr uint16_t kSkipExpertId = 0xFFFFu;

/// Fetches miss_count Tier-2/Tier-3 routed experts for a single token from ExpertCache,
/// computes weighted SwiGLU expert outputs via gemv_dual_f32 + gemv_f32 across pool,
/// accumulates into h_out_accum[D], and releases cache pins via RAII guard even on error.
Status moe_run_cpu_experts(uint16_t layer,
                           const float* h_in,
                           const uint16_t* miss_ids,
                           const float* miss_weights,
                           int miss_count,
                           ExpertCache& cache,
                           ThreadPool& pool,
                           Profiler* prof,
                           float* h_out_accum,
                           int D,
                           int ff_exp);

/// Batched prefill helper: groups active experts across n_tokens in <=32-token chunks
/// so each unique expert in a chunk is fetched once from ExpertCache, then computes and
/// accumulates weighted outputs into h_out_accum[n_tokens * D].
/// Slots with miss_ids[t * stride_k + k] == kSkipExpertId are skipped.
Status moe_run_cpu_experts_batch(uint16_t layer,
                                 const float* h_in,
                                 const uint16_t* miss_ids,
                                 const float* miss_weights,
                                 int n_tokens,
                                 int stride_k,
                                 ExpertCache& cache,
                                 ThreadPool& pool,
                                 Profiler* prof,
                                 float* h_out_accum,
                                 int D,
                                 int ff_exp);

} // namespace q4::cpu
