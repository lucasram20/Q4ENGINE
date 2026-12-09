#pragma once

#include "core/status.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"

#include <cstddef>
#include <string>

namespace q4 {

struct MemoryPlan {
    size_t vram_total_bytes = 0;
    size_t vram_free_bytes = 0;
    size_t vram_fixed_bytes = 0;
    size_t vram_hot_expert_bytes = 0;
    size_t ram_total_bytes = 0;
    size_t ram_avail_bytes = 0;
    size_t ram_arena_bytes = 0;
    size_t trunk_expert_slot_bytes = 0;
    size_t mtp_expert_slot_bytes = 0;
    size_t vram_hot_expert_slots = 0;
    size_t ram_trunk_expert_slots = 0;
    size_t ram_mtp_expert_slots = 0;
    bool lm_head_on_gpu = true;
    bool mtp_dense_on_gpu = true;
    int effective_ctx = 16384;
    std::string summary;
};

struct RamPoolSplit {
    size_t trunk_slots = 0;
    size_t mtp_slots = 0;
    size_t total_bytes = 0;
};

/// Splits a Tier-2 RAM Arena byte budget between a dedicated MTP pool (blk.n_layers)
/// and trunk expert slots (blk.0..n_layers-1) using each pool's 4KB-aligned slot size.
RamPoolSplit compute_ram_pool_split(size_t ram_budget_bytes,
                                    size_t trunk_slot_bytes,
                                    size_t mtp_slot_bytes,
                                    bool has_mtp,
                                    size_t min_mtp_batch = 8);

/// Probes live GPU VRAM (cudaMemGetInfo) and system RAM (GlobalMemoryStatusEx)
/// and computes a safe 3-tier memory budget with graceful degradation under tight VRAM.
Status plan_memory_budgets(const GGUFReader& r,
                           const Qwen4Config& cfg,
                           int req_ctx,
                           size_t req_ram_mb,
                           size_t req_vram_reserve_mb,
                           bool allow_mtp,
                           MemoryPlan& out,
                           bool force_lm_head_cpu = false);

/// Pure deterministic planner using caller-supplied VRAM/RAM probe values.
Status plan_memory_budgets_for_probe(const GGUFReader& r,
                                     const Qwen4Config& cfg,
                                     size_t vram_total,
                                     size_t vram_free,
                                     size_t ram_total,
                                     size_t ram_avail,
                                     int req_ctx,
                                     size_t req_ram_mb,
                                     size_t req_vram_reserve_mb,
                                     bool allow_mtp,
                                     MemoryPlan& out,
                                     bool force_lm_head_cpu = false);

} // namespace q4
