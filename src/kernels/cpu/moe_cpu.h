#pragma once

#include "core/profiler.h"
#include "core/status.h"
#include "core/thread_pool.h"
#include "memory/expert_cache.h"

#include <cstdint>

namespace q4::cpu {

inline constexpr uint16_t kSkipExpertId = 0xFFFFu;

/// Fetches miss_count Tier-2/Tier-3 routed experts for a single token from ExpertCache
/// (issuing async OS prefetch when in mmap mode), computes weighted SwiGLU expert outputs
/// across pool using a two-barrier multi-expert schedule (gate+up then fused down+accum),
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
                           int ff_exp,
                           bool use_vnni = false);

/// Batched prefill/verify helper: groups active experts across n_tokens in <=32-token chunks
/// so each unique expert in a chunk is prefetched and fetched once from ExpertCache.
/// Experts hit by M >= 2 tokens run through batched dual/down GEMM;
/// singleton experts (M == 1) share a two-barrier multi-expert pass across the wave.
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
                                 int ff_exp,
                                 bool use_vnni = false);

} // namespace q4::cpu
