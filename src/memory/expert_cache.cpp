#include "memory/expert_cache.h"

#include <malloc.h>

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

namespace q4 {
namespace {

constexpr uint64_t kAgeMask = 0x3FFFULL; // Halve hit counts every 16384 accesses.

size_t align_up_sz(size_t val, size_t align) {
    return (val + align - 1ULL) / align * align;
}

} // namespace

ExpertCache::~ExpertCache() {
    shutdown();
}

void ExpertCache::shutdown() {
    std::lock_guard<std::mutex> lock(mu_);
    for (VramSlot& vs : vram_slots_) {
        if (vs.ready_event != nullptr) {
            cudaEventDestroy(vs.ready_event);
            vs.ready_event = nullptr;
        }
    }
    vram_slots_.clear();
    ram_slots_.clear();
    experts_.clear();

    if (vram_slab_ != nullptr) {
        cudaFree(vram_slab_);
        vram_slab_ = nullptr;
    }
    if (ram_slab_ != nullptr) {
        _aligned_free(ram_slab_);
        ram_slab_ = nullptr;
    }

    store_ = nullptr;
    num_layers_ = 0;
    n_expert_ = 0;
    max_expert_bytes_ = 0;
    ram_arena_bytes_ = 0;
    vram_cache_bytes_ = 0;
    global_tick_ = 0;
}

Status ExpertCache::init(const GGUFReader& r,
                         const Qwen4Config& cfg,
                         const NvmeStore* store,
                         size_t vram_cache_bytes,
                         size_t ram_arena_bytes) {
    shutdown();

    if (store == nullptr || !store->is_open()) {
        return Status::error("ExpertCache::init requires an open NvmeStore");
    }
    if (cfg.n_layers <= 0 || cfg.n_expert <= 0 || cfg.dim <= 0 || cfg.ff_exp <= 0) {
        return Status::error("ExpertCache::init received invalid Qwen4Config");
    }
    const int total_layers = cfg.n_layers + (cfg.has_mtp ? 1 : 0);
    if (total_layers > (std::numeric_limits<uint16_t>::max)() ||
        cfg.n_expert > (std::numeric_limits<uint16_t>::max)()) {
        return Status::error("Layer or expert count exceeds uint16_t");
    }

    store_ = store;
    num_layers_ = static_cast<uint16_t>(total_layers);
    n_expert_ = static_cast<uint16_t>(cfg.n_expert);

    experts_.resize(static_cast<size_t>(num_layers_) * static_cast<size_t>(n_expert_));
    size_t max_raw_slot = 0;

    for (uint16_t l = 0; l < num_layers_; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        const TensorDesc* tg = r.find_tensor(p + "ffn_gate_exps.weight");
        const TensorDesc* tu = r.find_tensor(p + "ffn_up_exps.weight");
        const TensorDesc* td = r.find_tensor(p + "ffn_down_exps.weight");
        if (tg == nullptr || tu == nullptr || td == nullptr) {
            shutdown();
            return Status::error("Missing routed expert tensor in layer " + std::to_string(l));
        }

        const size_t gate_bytes =
            row_bytes(tg->type, cfg.dim) * static_cast<size_t>(cfg.ff_exp);
        const size_t up_bytes =
            row_bytes(tu->type, cfg.dim) * static_cast<size_t>(cfg.ff_exp);
        const size_t down_bytes =
            row_bytes(td->type, cfg.ff_exp) * static_cast<size_t>(cfg.dim);

        if (gate_bytes == 0 || up_bytes == 0 || down_bytes == 0 ||
            static_cast<uint64_t>(gate_bytes) * n_expert_ != tg->n_bytes ||
            static_cast<uint64_t>(up_bytes) * n_expert_ != tu->n_bytes ||
            static_cast<uint64_t>(down_bytes) * n_expert_ != td->n_bytes) {
            shutdown();
            return Status::error("Unexpected expert tensor byte geometry in layer " + std::to_string(l));
        }

        const size_t up_slot_off = align_up_sz(gate_bytes, 256ULL);
        const size_t down_slot_off = align_up_sz(up_slot_off + up_bytes, 256ULL);
        const size_t slot_used = down_slot_off + down_bytes;
        max_raw_slot = std::max(max_raw_slot, slot_used);

        for (uint16_t e = 0; e < n_expert_; ++e) {
            ExpertMeta& m = experts_[static_cast<size_t>(l) * n_expert_ + e];
            m.gate_offset = tg->file_offset + static_cast<uint64_t>(e) * gate_bytes;
            m.up_offset   = tu->file_offset + static_cast<uint64_t>(e) * up_bytes;
            m.down_offset = td->file_offset + static_cast<uint64_t>(e) * down_bytes;
            m.gate_bytes = gate_bytes;
            m.up_bytes = up_bytes;
            m.down_bytes = down_bytes;
            m.up_slot_off = up_slot_off;
            m.down_slot_off = down_slot_off;
            m.slot_used_bytes = slot_used;
            m.t_gate = tg->type;
            m.t_up = tu->type;
            m.t_down = td->type;
        }
    }

    max_expert_bytes_ = align_up_sz(max_raw_slot, 4096ULL);
    if (max_expert_bytes_ == 0) {
        shutdown();
        return Status::error("Computed zero max_expert_bytes");
    }

    const size_t ram_slots_n = ram_arena_bytes / max_expert_bytes_;
    if (ram_slots_n == 0) {
        shutdown();
        return Status::error("ram_arena_bytes is smaller than max_expert_bytes");
    }
    ram_arena_bytes_ = ram_slots_n * max_expert_bytes_;
    ram_slab_ = static_cast<uint8_t*>(_aligned_malloc(ram_arena_bytes_, 4096ULL));
    if (ram_slab_ == nullptr) {
        shutdown();
        return Status::error("Failed to allocate 4KB-aligned Tier-2 RAM Arena slab");
    }
    ram_slots_.resize(ram_slots_n);

    const size_t vram_slots_n = vram_cache_bytes / max_expert_bytes_;
    vram_cache_bytes_ = vram_slots_n * max_expert_bytes_;
    if (vram_cache_bytes_ > 0) {
        const cudaError_t cerr = cudaMalloc(reinterpret_cast<void**>(&vram_slab_), vram_cache_bytes_);
        if (cerr != cudaSuccess) {
            const std::string msg = std::string("cudaMalloc failed for Tier-1 VRAM slab: ") +
                                    cudaGetErrorString(cerr);
            shutdown();
            return Status::error(msg);
        }
        vram_slots_.resize(vram_slots_n);
        for (VramSlot& vs : vram_slots_) {
            const cudaError_t ev_err =
                cudaEventCreateWithFlags(&vs.ready_event, cudaEventDisableTiming);
            if (ev_err != cudaSuccess) {
                const std::string msg = std::string("cudaEventCreateWithFlags failed: ") +
                                        cudaGetErrorString(ev_err);
                shutdown();
                return Status::error(msg);
            }
        }
    }

    return Status::ok();
}

void ExpertCache::advance_tick_locked(ExpertMeta& meta) {
    ++global_tick_;
    if ((global_tick_ & kAgeMask) == 0ULL) {
        for (ExpertMeta& em : experts_) {
            em.hit_count >>= 1;
        }
    }
    if (meta.hit_count < (std::numeric_limits<uint32_t>::max)()) {
        ++meta.hit_count;
    }
    meta.last_tick = global_tick_;
}

int32_t ExpertCache::select_ram_victim_locked() const {
    for (size_t i = 0; i < ram_slots_.size(); ++i) {
        if (!ram_slots_[i].valid && !ram_slots_[i].loading && ram_slots_[i].pin_count == 0) {
            return static_cast<int32_t>(i);
        }
    }

    int32_t best_slot = -1;
    uint32_t best_hits = (std::numeric_limits<uint32_t>::max)();
    uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();

    for (size_t i = 0; i < ram_slots_.size(); ++i) {
        const RamSlot& rs = ram_slots_[i];
        if (rs.pin_count > 0 || rs.loading) {
            continue;
        }
        const ExpertMeta& em = experts_[static_cast<size_t>(rs.expert_idx)];
        if (em.hit_count < best_hits || (em.hit_count == best_hits && em.last_tick < best_tick)) {
            best_hits = em.hit_count;
            best_tick = em.last_tick;
            best_slot = static_cast<int32_t>(i);
        }
    }
    return best_slot;
}

int32_t ExpertCache::select_vram_victim_locked(uint32_t cand_hits, bool& is_empty) const {
    for (size_t i = 0; i < vram_slots_.size(); ++i) {
        if (!vram_slots_[i].valid && !vram_slots_[i].copy_pending) {
            is_empty = true;
            return static_cast<int32_t>(i);
        }
    }

    is_empty = false;
    int32_t best_slot = -1;
    uint32_t best_hits = (std::numeric_limits<uint32_t>::max)();
    uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();

    for (size_t i = 0; i < vram_slots_.size(); ++i) {
        const VramSlot& vs = vram_slots_[i];
        if (vs.copy_pending) {
            continue;
        }
        const ExpertMeta& em = experts_[static_cast<size_t>(vs.expert_idx)];
        if (em.hit_count < best_hits || (em.hit_count == best_hits && em.last_tick < best_tick)) {
            best_hits = em.hit_count;
            best_tick = em.last_tick;
            best_slot = static_cast<int32_t>(i);
        }
    }

    if (best_slot < 0) {
        return -1;
    }
    // Only evict an occupied VRAM slot if candidate is strictly hotter.
    if (cand_hits <= best_hits) {
        return -1;
    }
    return best_slot;
}

ExpertView ExpertCache::make_host_view(const ExpertMeta& meta, const uint8_t* slot_base, int tier) const {
    ExpertView v;
    v.gate = slot_base;
    v.up = slot_base + meta.up_slot_off;
    v.down = slot_base + meta.down_slot_off;
    v.t_gate = meta.t_gate;
    v.t_up = meta.t_up;
    v.t_down = meta.t_down;
    v.tier = tier;
    return v;
}

ExpertView ExpertCache::make_device_view(const ExpertMeta& meta, const uint8_t* slot_base) const {
    ExpertView v;
    v.gate = slot_base;
    v.up = slot_base + meta.up_slot_off;
    v.down = slot_base + meta.down_slot_off;
    v.t_gate = meta.t_gate;
    v.t_up = meta.t_up;
    v.t_down = meta.t_down;
    v.tier = 1;
    return v;
}

bool ExpertCache::get_vram_expert(uint16_t layer, uint16_t eid, ExpertView& out) {
    if (vram_slab_ == nullptr || layer >= num_layers_ || eid >= n_expert_) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mu_);
    ExpertMeta& meta = experts_[static_cast<size_t>(layer) * n_expert_ + eid];
    if (meta.vram_slot < 0) {
        return false;
    }

    VramSlot& vs = vram_slots_[static_cast<size_t>(meta.vram_slot)];
    if (!vs.valid) {
        return false;
    }
    if (vs.copy_pending) {
        const cudaError_t q = cudaEventQuery(vs.ready_event);
        if (q == cudaSuccess) {
            vs.copy_pending = false;
        } else {
            return false;
        }
    }

    advance_tick_locked(meta);
    const uint8_t* base = vram_slab_ + static_cast<size_t>(meta.vram_slot) * max_expert_bytes_;
    out = make_device_view(meta, base);
    return true;
}

Status ExpertCache::fetch_ram_batch(uint16_t layer,
                                    const uint16_t* eids,
                                    int count,
                                    ExpertView* out_views,
                                    Profiler* prof) {
    if (count == 0) {
        return Status::ok();
    }
    if (count < 0 || eids == nullptr || out_views == nullptr) {
        return Status::error("ExpertCache::fetch_ram_batch invalid arguments");
    }
    if (store_ == nullptr || ram_slab_ == nullptr) {
        return Status::error("ExpertCache not initialized");
    }
    if (layer >= num_layers_) {
        return Status::error("ExpertCache::fetch_ram_batch invalid layer");
    }
    for (int i = 0; i < count; ++i) {
        if (eids[i] >= n_expert_) {
            return Status::error("ExpertCache::fetch_ram_batch invalid expert id");
        }
    }

    std::vector<int32_t> item_slot(static_cast<size_t>(count), -1);
    std::vector<bool> item_was_hit(static_cast<size_t>(count), false);
    std::vector<int32_t> newly_loaded_slots;
    std::vector<int32_t> hit_pinned_slots;
    std::vector<IoRequest> io_reqs;

    {
        std::unique_lock<std::mutex> lock(mu_);

        // Wait until no requested expert is currently mid-load by another thread,
        // before acquiring any pins (eliminates cross-thread pin deadlock).
        cv_load_.wait(lock, [&]() {
            for (int i = 0; i < count; ++i) {
                const size_t idx = static_cast<size_t>(layer) * n_expert_ + eids[i];
                const int32_t rs = experts_[idx].ram_slot;
                if (rs >= 0 && ram_slots_[static_cast<size_t>(rs)].loading) {
                    return false;
                }
            }
            return true;
        });

        // Pass 1: Pin all existing Tier-2 RAM hits BEFORE evicting anything for misses.
        for (int i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(layer) * n_expert_ + eids[i];
            const int32_t rs = experts_[idx].ram_slot;
            if (rs >= 0 && ram_slots_[static_cast<size_t>(rs)].valid) {
                ++ram_slots_[static_cast<size_t>(rs)].pin_count;
                hit_pinned_slots.push_back(rs);
                item_slot[static_cast<size_t>(i)] = rs;
                item_was_hit[static_cast<size_t>(i)] = true;
            }
        }

        // Pass 2: Reserve slots and build a single batched IoRequest list for unique misses.
        for (int i = 0; i < count; ++i) {
            if (item_slot[static_cast<size_t>(i)] >= 0) {
                continue;
            }
            const size_t idx = static_cast<size_t>(layer) * n_expert_ + eids[i];
            ExpertMeta& meta = experts_[idx];

            // Handle duplicate missed eid within the same batch without issuing duplicate I/O.
            if (meta.ram_slot >= 0 && ram_slots_[static_cast<size_t>(meta.ram_slot)].loading) {
                const int32_t rs = meta.ram_slot;
                ++ram_slots_[static_cast<size_t>(rs)].pin_count;
                item_slot[static_cast<size_t>(i)] = rs;
                item_was_hit[static_cast<size_t>(i)] = false;
                continue;
            }

            const int32_t victim = select_ram_victim_locked();
            if (victim < 0) {
                // Roll back all reservations and hit pins from this call cleanly.
                for (int32_t s : newly_loaded_slots) {
                    RamSlot& rs = ram_slots_[static_cast<size_t>(s)];
                    if (rs.expert_idx >= 0) {
                        experts_[static_cast<size_t>(rs.expert_idx)].ram_slot = -1;
                    }
                    rs.expert_idx = -1;
                    rs.pin_count = 0;
                    rs.valid = false;
                    rs.loading = false;
                }
                for (int32_t s : hit_pinned_slots) {
                    if (ram_slots_[static_cast<size_t>(s)].pin_count > 0) {
                        --ram_slots_[static_cast<size_t>(s)].pin_count;
                    }
                }
                cv_load_.notify_all();
                return Status::error("No unpinned Tier-2 RAM Arena slots available for eviction");
            }

            RamSlot& slot = ram_slots_[static_cast<size_t>(victim)];
            if (slot.valid && slot.expert_idx >= 0) {
                experts_[static_cast<size_t>(slot.expert_idx)].ram_slot = -1;
            }
            slot.expert_idx = static_cast<int32_t>(idx);
            slot.pin_count = 1;
            slot.valid = true;
            slot.loading = true;
            meta.ram_slot = victim;

            newly_loaded_slots.push_back(victim);
            item_slot[static_cast<size_t>(i)] = victim;
            item_was_hit[static_cast<size_t>(i)] = false;

            uint8_t* dst_base = ram_slab_ + static_cast<size_t>(victim) * max_expert_bytes_;
            io_reqs.push_back({meta.gate_offset, meta.gate_bytes, dst_base});
            io_reqs.push_back({meta.up_offset, meta.up_bytes, dst_base + meta.up_slot_off});
            io_reqs.push_back({meta.down_offset, meta.down_bytes, dst_base + meta.down_slot_off});
        }
    }

    // Issue all Tier-3 NVMe slice reads in one concurrent NvmeStore::read_batch call outside mu_.
    Status io_st = Status::ok();
    if (!io_reqs.empty()) {
        io_st = store_->read_batch(io_reqs);
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!io_st.is_ok()) {
            for (int32_t s : newly_loaded_slots) {
                RamSlot& rs = ram_slots_[static_cast<size_t>(s)];
                if (rs.expert_idx >= 0) {
                    experts_[static_cast<size_t>(rs.expert_idx)].ram_slot = -1;
                }
                rs.expert_idx = -1;
                rs.pin_count = 0;
                rs.valid = false;
                rs.loading = false;
            }
            for (int32_t s : hit_pinned_slots) {
                if (ram_slots_[static_cast<size_t>(s)].pin_count > 0) {
                    --ram_slots_[static_cast<size_t>(s)].pin_count;
                }
            }
            cv_load_.notify_all();
            return io_st;
        }

        for (int32_t s : newly_loaded_slots) {
            ram_slots_[static_cast<size_t>(s)].loading = false;
        }

        for (int i = 0; i < count; ++i) {
            const size_t idx = static_cast<size_t>(layer) * n_expert_ + eids[i];
            ExpertMeta& meta = experts_[idx];
            advance_tick_locked(meta);

            const int tier = item_was_hit[static_cast<size_t>(i)] ? 2 : 3;
            const int32_t rs = item_slot[static_cast<size_t>(i)];
            const uint8_t* base = ram_slab_ + static_cast<size_t>(rs) * max_expert_bytes_;
            out_views[i] = make_host_view(meta, base, tier);
            if (prof != nullptr) {
                prof->record_expert_access(tier);
            }
        }
    }

    cv_load_.notify_all();
    return Status::ok();
}

void ExpertCache::release_ram_batch(uint16_t layer, const uint16_t* eids, int count) {
    if (count <= 0 || eids == nullptr || layer >= num_layers_) {
        return;
    }

    std::lock_guard<std::mutex> lock(mu_);
    for (int i = 0; i < count; ++i) {
        if (eids[i] >= n_expert_) {
            continue;
        }
        const size_t idx = static_cast<size_t>(layer) * n_expert_ + eids[i];
        const int32_t rs = experts_[idx].ram_slot;
        if (rs >= 0 && ram_slots_[static_cast<size_t>(rs)].pin_count > 0) {
            --ram_slots_[static_cast<size_t>(rs)].pin_count;
        }
    }
}

void ExpertCache::maybe_promote_to_vram(cudaStream_t async_stream, int max_promotions) {
    if (vram_slab_ == nullptr || ram_slab_ == nullptr || vram_slots_.empty() || max_promotions <= 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(mu_);

    // Clear completion status on any previously pending async promotions.
    for (VramSlot& vs : vram_slots_) {
        if (vs.copy_pending) {
            if (cudaEventQuery(vs.ready_event) == cudaSuccess) {
                vs.copy_pending = false;
            }
        }
    }

    struct Candidate {
        int32_t expert_idx = -1;
        int32_t ram_slot = -1;
        uint32_t hits = 0;
        uint64_t tick = 0;
    };

    std::vector<Candidate> cands;
    cands.reserve(ram_slots_.size());
    for (size_t i = 0; i < ram_slots_.size(); ++i) {
        const RamSlot& rs = ram_slots_[i];
        if (!rs.valid || rs.loading || rs.expert_idx < 0) {
            continue;
        }
        const ExpertMeta& em = experts_[static_cast<size_t>(rs.expert_idx)];
        if (em.vram_slot >= 0) {
            continue;
        }
        cands.push_back({rs.expert_idx, static_cast<int32_t>(i), em.hit_count, em.last_tick});
    }

    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
        if (a.hits != b.hits) return a.hits > b.hits;
        return a.tick > b.tick;
    });

    int promoted = 0;
    for (const Candidate& c : cands) {
        if (promoted >= max_promotions) {
            break;
        }

        bool is_empty = false;
        const int32_t dst_slot = select_vram_victim_locked(c.hits, is_empty);
        if (dst_slot < 0) {
            break;
        }

        VramSlot& vs = vram_slots_[static_cast<size_t>(dst_slot)];
        ExpertMeta& new_meta = experts_[static_cast<size_t>(c.expert_idx)];
        const uint8_t* src_ptr = ram_slab_ + static_cast<size_t>(c.ram_slot) * max_expert_bytes_;
        uint8_t* dst_ptr = vram_slab_ + static_cast<size_t>(dst_slot) * max_expert_bytes_;

        const cudaError_t cerr = cudaMemcpyAsync(
            dst_ptr, src_ptr, new_meta.slot_used_bytes, cudaMemcpyHostToDevice, async_stream);
        if (cerr != cudaSuccess) {
            break;
        }
        const cudaError_t rerr = cudaEventRecord(vs.ready_event, async_stream);
        if (rerr != cudaSuccess) {
            break;
        }

        if (!is_empty && vs.valid && vs.expert_idx >= 0) {
            experts_[static_cast<size_t>(vs.expert_idx)].vram_slot = -1;
        }

        vs.expert_idx = c.expert_idx;
        vs.valid = true;
        vs.copy_pending = true;
        new_meta.vram_slot = dst_slot;
        ++promoted;
    }
}

} // namespace q4
