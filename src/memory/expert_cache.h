#pragma once

#include "core/profiler.h"
#include "core/status.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "memory/nvme_store.h"

#include <cuda_runtime.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace q4 {

enum class ExpertIoMode {
    Direct = 0,
    Mmap = 1,
};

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

/// Three-tier routed MoE expert residency manager (Tier-1 VRAM -> Tier-2 RAM / Mmap -> Tier-3 NVMe).
class ExpertCache {
public:
    ExpertCache() = default;
    ~ExpertCache();

    ExpertCache(const ExpertCache&) = delete;
    ExpertCache& operator=(const ExpertCache&) = delete;
    ExpertCache(ExpertCache&&) = delete;
    ExpertCache& operator=(ExpertCache&&) = delete;

    /// Initializes Tier-1 VRAM slab (trunk experts only at trunk_slot_bytes) and either
    /// split Tier-2 Direct RAM slabs (trunk + MTP pools) or a strict non-PLE read-only file mapping.
    Status init(const GGUFReader& r,
                const Qwen4Config& cfg,
                const NvmeStore* store,
                size_t vram_cache_bytes,
                size_t ram_arena_bytes,
                bool use_mmap_experts = false,
                const std::wstring& gguf_path = L"");

    /// Overload accepting explicit ExpertIoMode (Direct or Mmap).
    Status init(const GGUFReader& r,
                const Qwen4Config& cfg,
                const NvmeStore* store,
                size_t vram_cache_bytes,
                size_t ram_arena_bytes,
                ExpertIoMode io_mode,
                const std::wstring& gguf_path = L"");

    void shutdown();

    /// O(1) Tier-1 VRAM lookup (trunk layers only); bumps expert hit frequency when resident and ready.
    bool get_vram_expert(uint16_t layer, uint16_t eid, ExpertView& out);

    /// Issues asynchronous Win32 PrefetchVirtualMemory on expert slices when in Mmap mode.
    /// Safe lock-free no-op in Direct mode or on out-of-range/sentinel IDs.
    void prefetch_experts(uint16_t layer, const uint16_t* eids, int count) const;

    /// In Direct mode: pins Tier-2 RAM slots, batches Tier-3 NVMe misses via NvmeStore::read_batch,
    /// and evicts via bounded sampled LFU/LRU. In Mmap mode: returns zero-copy pointers directly
    /// into the non-PLE mapped view, updates hit counters, and records Tier-2 hits in prof.
    Status fetch_ram_batch(uint16_t layer,
                           const uint16_t* eids,
                           int count,
                           ExpertView* out_views,
                           Profiler* prof = nullptr);

    /// Unpins count slots previously pinned by fetch_ram_batch (no-op in Mmap mode).
    void release_ram_batch(uint16_t layer, const uint16_t* eids, int count);

    /// Asynchronously promotes up to max_promotions hottest Tier-2 trunk experts into Tier-1 VRAM slots.
    /// When eager_fill is true, prioritizes filling empty VRAM slots up to max_promotions per call.
    void maybe_promote_to_vram(cudaStream_t async_stream,
                               int max_promotions = 16,
                               bool eager_fill = false);

    size_t ram_arena_bytes() const { return ram_arena_bytes_; }
    size_t vram_cache_bytes() const { return vram_cache_bytes_; }
    size_t max_expert_bytes() const { return max_expert_bytes_; }
    size_t trunk_slot_bytes() const { return trunk_slot_bytes_; }
    size_t mtp_slot_bytes() const { return mtp_slot_bytes_; }

    size_t ram_slot_count() const {
        return (io_mode_ == ExpertIoMode::Mmap) ? experts_.size() : ram_slots_.size();
    }
    size_t trunk_ram_slot_count() const {
        return (io_mode_ == ExpertIoMode::Mmap)
                   ? (static_cast<size_t>(n_trunk_layers_) * static_cast<size_t>(n_expert_))
                   : trunk_ram_slots_n_;
    }
    size_t mtp_ram_slot_count() const {
        return (io_mode_ == ExpertIoMode::Mmap)
                   ? (has_mtp_ ? static_cast<size_t>(n_expert_) : 0ULL)
                   : mtp_ram_slots_n_;
    }
    size_t vram_slot_count() const { return vram_slots_.size(); }
    size_t vram_resident_count() const {
        return vram_occupied_count_.load(std::memory_order_acquire);
    }
    bool has_empty_vram_slots() const {
        return !vram_slots_.empty() && vram_resident_count() < vram_slots_.size();
    }

    ExpertIoMode io_mode() const { return io_mode_; }
    bool is_mmap_mode() const { return io_mode_ == ExpertIoMode::Mmap; }
    uint64_t mmap_file_start() const { return map_start_; }
    uint64_t mmap_file_end() const { return map_end_; }
    size_t mmap_view_bytes() const { return map_view_bytes_; }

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

    struct PromoteCandidate {
        int32_t expert_idx = -1;
        int32_t ram_slot = -1;
        uint32_t hits = 0;
        uint64_t tick = 0;
    };

    void advance_tick_locked(ExpertMeta& meta);
    int32_t select_ram_victim_locked(bool is_mtp);
    int32_t select_vram_victim_locked(uint32_t cand_hits, bool& is_empty) const;
    uint8_t* ram_slot_ptr(int32_t slot) const;
    ExpertView make_host_view(const ExpertMeta& meta, const uint8_t* slot_base, int tier) const;
    ExpertView make_mmap_view(const ExpertMeta& meta) const;
    ExpertView make_device_view(const ExpertMeta& meta, const uint8_t* slot_base) const;
    Status fetch_ram_batch_direct(uint16_t layer,
                                  const uint16_t* eids,
                                  int count,
                                  ExpertView* out_views,
                                  Profiler* prof);
    void rollback_ram_pins_locked(bool is_mtp,
                                  const int32_t* newly_loaded,
                                  int newly_count,
                                  const int32_t* hit_pinned,
                                  int hit_pinned_count);

    const NvmeStore* store_ = nullptr;
    ExpertIoMode io_mode_ = ExpertIoMode::Direct;
    uint16_t num_layers_ = 0;
    uint16_t n_trunk_layers_ = 0;
    uint16_t n_expert_ = 0;
    bool has_mtp_ = false;

    size_t trunk_slot_bytes_ = 0;
    size_t mtp_slot_bytes_ = 0;
    size_t max_expert_bytes_ = 0;
    size_t ram_arena_bytes_ = 0;
    size_t vram_cache_bytes_ = 0;

    size_t trunk_ram_slots_n_ = 0;
    size_t mtp_ram_slots_n_ = 0;
    size_t trunk_ram_empty_count_ = 0;
    size_t mtp_ram_empty_count_ = 0;
    size_t trunk_clock_hand_ = 0;
    size_t mtp_clock_hand_ = 0;

    uint8_t* ram_slab_ = nullptr;
    uint8_t* vram_slab_ = nullptr;

    void* mmap_file_ = nullptr;
    void* mmap_mapping_ = nullptr;
    const uint8_t* mapped_view_ = nullptr;
    uint64_t map_start_ = 0;
    uint64_t map_end_ = 0;
    size_t map_view_bytes_ = 0;

    std::vector<ExpertMeta> experts_;
    std::vector<RamSlot> ram_slots_;
    std::vector<VramSlot> vram_slots_;
    std::vector<PromoteCandidate> promote_cands_;
    std::atomic<size_t> vram_occupied_count_{0};

    uint64_t global_tick_ = 0;
    std::mutex mu_;
    std::condition_variable cv_load_;
};

} // namespace q4
