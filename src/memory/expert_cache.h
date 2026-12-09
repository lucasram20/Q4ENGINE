#pragma once

#include "core/profiler.h"
#include "core/status.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "memory/nvme_store.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace q4 {

struct ExpertKey {
    uint16_t layer = 0;
    uint16_t expert_id = 0;
};

struct ExpertView {
    const void* gate = nullptr;
    const void* up = nullptr;
    const void* down = nullptr;
    GGMLType t_gate = GGMLType::F32;
    GGMLType t_up = GGMLType::F32;
    GGMLType t_down = GGMLType::F32;
    int tier = 0;
};

/// Three-tier routed MoE expert residency manager (Tier-1 VRAM -> Tier-2 RAM Arena -> Tier-3 NVMe).
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ExpertCache(ExpertCache&&) = delete;
    ExpertCache& operator=(ExpertCache&&) = delete;

    /// Allocates one 4KB-aligned Tier-2 RAM Arena slab and (if vram_cache_bytes > 0) one Tier-1 VRAM slab,
    /// and precomputes exact GGUF file offsets for every (layer, expert_id) across blk.0..39 and optional blk.40.
    Status init(const GGUFReader& r,
                const Qwen4Config& cfg,
                const NvmeStore* store,
                size_t vram_cache_bytes,
                size_t ram_arena_bytes);

    void shutdown();

    /// O(1) Tier-1 VRAM lookup; bumps expert hit frequency when resident and ready.
    bool get_vram_expert(uint16_t layer, uint16_t eid, ExpertView& out);

    /// Pins count slots in the Tier-2 RAM Arena, batches all Tier-3 NVMe misses into a single
    /// NvmeStore::read_batch call, promotes via LFU/LRU eviction, and records Tier-2 vs Tier-3 hits in prof.
    Status fetch_ram_batch(uint16_t layer,
                           const uint16_t* eids,
                           int count,
                           ExpertView* out_views,
                           Profiler* prof = nullptr);

    /// Unpins count slots previously pinned by fetch_ram_batch.
    void release_ram_batch(uint16_t layer, const uint16_t* eids, int count);

    /// Asynchronously promotes up to max_promotions hottest Tier-2 experts into Tier-1 VRAM slots.
    void maybe_promote_to_vram(cudaStream_t async_stream, int max_promotions = 4);

    size_t ram_arena_bytes() const { return ram_arena_bytes_; }
    size_t vram_cache_bytes() const { return vram_cache_bytes_; }
    size_t max_expert_bytes() const { return max_expert_bytes_; }
    size_t ram_slot_count() const { return ram_slots_.size(); }
    size_t vram_slot_count() const { return vram_slots_.size(); }

private:
    struct ExpertMeta {
        uint64_t gate_offset = 0;
        uint64_t up_offset = 0;
        uint64_t down_offset = 0;
        size_t gate_bytes = 0;
        size_t up_bytes = 0;
        size_t down_bytes = 0;
        size_t up_slot_off = 0;
        size_t down_slot_off = 0;
        size_t slot_used_bytes = 0;
        GGMLType t_gate = GGMLType::F32;
        GGMLType t_up = GGMLType::F32;
        GGMLType t_down = GGMLType::F32;

        int32_t ram_slot = -1;
        int32_t vram_slot = -1;
        uint32_t hit_count = 0;
        uint64_t last_tick = 0;
    };

    struct RamSlot {
        int32_t expert_idx = -1;
        uint16_t pin_count = 0;
        bool valid = false;
        bool loading = false;
    };

    struct VramSlot {
        int32_t expert_idx = -1;
        bool valid = false;
        bool copy_pending = false;
        cudaEvent_t ready_event = nullptr;
    };

    void advance_tick_locked(ExpertMeta& meta);
    int32_t select_ram_victim_locked() const;
    int32_t select_vram_victim_locked(uint32_t cand_hits, bool& is_empty) const;
    ExpertView make_host_view(const ExpertMeta& meta, const uint8_t* slot_base, int tier) const;
    ExpertView make_device_view(const ExpertMeta& meta, const uint8_t* slot_base) const;

    const NvmeStore* store_ = nullptr;
    uint16_t num_layers_ = 0;
    uint16_t n_expert_ = 0;

    size_t max_expert_bytes_ = 0;
    size_t ram_arena_bytes_ = 0;
    size_t vram_cache_bytes_ = 0;

    uint8_t* ram_slab_ = nullptr;
    uint8_t* vram_slab_ = nullptr;

    std::vector<ExpertMeta> experts_;
    std::vector<RamSlot> ram_slots_;
    std::vector<VramSlot> vram_slots_;

    uint64_t global_tick_ = 0;
    std::mutex mu_;
    std::condition_variable cv_load_;
};

} // namespace q4
