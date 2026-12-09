#include "memory/expert_cache.h"

#include "memory/vram_budget.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <malloc.h>

#include <algorithm>
#include <array>
#include <limits>
#include <string>
#include <vector>

namespace q4 {
namespace {

constexpr uint64_t kAgeMask = 0x3FFFULL; // Halve hit counts every 16384 accesses.
constexpr size_t kExactRamScanLimit = 128ULL;
constexpr size_t kSampleRamSlots = 64ULL;
constexpr int kStackBatchCap = 256;
constexpr size_t kPrefetchBatchExperts = 128ULL;

struct Win32MemRangeEntry {
    void* VirtualAddress;
    size_t NumberOfBytes;
};

using PrefetchVirtualMemoryFn = BOOL(WINAPI*)(HANDLE, ULONG_PTR, Win32MemRangeEntry*, ULONG);

PrefetchVirtualMemoryFn resolve_prefetch_virtual_memory() {
    static const PrefetchVirtualMemoryFn fn = []() -> PrefetchVirtualMemoryFn {
        HMODULE k32 = GetModuleHandleW(L"kernel32.dll");
        if (k32 == nullptr) {
            return nullptr;
        }
        return reinterpret_cast<PrefetchVirtualMemoryFn>(
            GetProcAddress(k32, "PrefetchVirtualMemory"));
    }();
    return fn;
}

size_t align_up_sz(size_t val, size_t align) {
    return (val + align - 1ULL) / align * align;
}

std::string format_win32_error(const char* op, DWORD err) {
    return std::string(op) + " failed (Win32 error " + std::to_string(err) + ")";
}

} // namespace

ExpertCache::~ExpertCache() {
    shutdown();
}

void ExpertCache::shutdown() {
    std::lock_guard<std::mutex> lock(mu_);
    for (VramSlot& vs : vram_slots_) {
        if (vs.ready_event != nullptr) {
            if (vs.copy_pending) {
                (void)cudaEventSynchronize(vs.ready_event);
            }
            cudaEventDestroy(vs.ready_event);
            vs.ready_event = nullptr;
        }
    }
    vram_slots_.clear();
    ram_slots_.clear();
    experts_.clear();
    promote_cands_.clear();

    if (vram_slab_ != nullptr) {
        cudaFree(vram_slab_);
        vram_slab_ = nullptr;
    }
    if (ram_slab_ != nullptr) {
        _aligned_free(ram_slab_);
        ram_slab_ = nullptr;
    }
    if (mapped_view_ != nullptr) {
        UnmapViewOfFile(mapped_view_);
        mapped_view_ = nullptr;
    }
    if (mmap_mapping_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mmap_mapping_));
        mmap_mapping_ = nullptr;
    }
    if (mmap_file_ != nullptr) {
        CloseHandle(static_cast<HANDLE>(mmap_file_));
        mmap_file_ = nullptr;
    }

    store_ = nullptr;
    io_mode_ = ExpertIoMode::Direct;
    num_layers_ = 0;
    n_trunk_layers_ = 0;
    n_expert_ = 0;
    has_mtp_ = false;
    trunk_slot_bytes_ = 0;
    mtp_slot_bytes_ = 0;
    max_expert_bytes_ = 0;
    ram_arena_bytes_ = 0;
    vram_cache_bytes_ = 0;
    trunk_ram_slots_n_ = 0;
    mtp_ram_slots_n_ = 0;
    trunk_ram_empty_count_ = 0;
    mtp_ram_empty_count_ = 0;
    trunk_clock_hand_ = 0;
    mtp_clock_hand_ = 0;
    map_start_ = 0;
    map_end_ = 0;
    map_view_bytes_ = 0;
    vram_occupied_count_.store(0, std::memory_order_release);
    global_tick_ = 0;
}

Status ExpertCache::init(const GGUFReader& r,
                         const Qwen4Config& cfg,
                         const NvmeStore* store,
                         size_t vram_cache_bytes,
                         size_t ram_arena_bytes,
                         bool use_mmap_experts,
                         const std::wstring& gguf_path) {
    return init(r, cfg, store, vram_cache_bytes, ram_arena_bytes,
                use_mmap_experts ? ExpertIoMode::Mmap : ExpertIoMode::Direct,
                gguf_path);
}

Status ExpertCache::init(const GGUFReader& r,
                         const Qwen4Config& cfg,
                         const NvmeStore* store,
                         size_t vram_cache_bytes,
                         size_t ram_arena_bytes,
                         ExpertIoMode io_mode,
                         const std::wstring& gguf_path) {
    shutdown();

    if (io_mode == ExpertIoMode::Direct) {
        if (store == nullptr || !store->is_open()) {
            return Status::error("ExpertCache::init requires an open NvmeStore in Direct mode");
        }
    } else {
        if (gguf_path.empty()) {
            return Status::error("ExpertCache::init requires non-empty gguf_path in Mmap mode");
        }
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
    io_mode_ = io_mode;
    num_layers_ = static_cast<uint16_t>(total_layers);
    n_trunk_layers_ = static_cast<uint16_t>(cfg.n_layers);
    n_expert_ = static_cast<uint16_t>(cfg.n_expert);
    has_mtp_ = cfg.has_mtp;

    experts_.resize(static_cast<size_t>(num_layers_) * static_cast<size_t>(n_expert_));
    size_t max_trunk_raw_slot = 0;
    size_t max_mtp_raw_slot = 0;
    uint64_t min_expert_offset = (std::numeric_limits<uint64_t>::max)();
    uint64_t max_expert_end = 0;
    const uint64_t gguf_size = r.file_size();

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

        if (gguf_size > 0 &&
            (tg->file_offset + tg->n_bytes > gguf_size ||
             tu->file_offset + tu->n_bytes > gguf_size ||
             td->file_offset + td->n_bytes > gguf_size)) {
            shutdown();
            return Status::error("Expert tensor offset exceeds GGUF file size in layer " + std::to_string(l));
        }

        min_expert_offset = std::min(min_expert_offset,
                                     std::min(tg->file_offset, std::min(tu->file_offset, td->file_offset)));
        max_expert_end = std::max(max_expert_end,
                                  std::max(tg->file_offset + tg->n_bytes,
                                           std::max(tu->file_offset + tu->n_bytes,
                                                    td->file_offset + td->n_bytes)));

        const size_t up_slot_off = align_up_sz(gate_bytes, 256ULL);
        const size_t down_slot_off = align_up_sz(up_slot_off + up_bytes, 256ULL);
        const size_t slot_used = down_slot_off + down_bytes;
        if (l < n_trunk_layers_) {
            max_trunk_raw_slot = std::max(max_trunk_raw_slot, slot_used);
        } else {
            max_mtp_raw_slot = std::max(max_mtp_raw_slot, slot_used);
        }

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

    trunk_slot_bytes_ = align_up_sz(max_trunk_raw_slot, 4096ULL);
    mtp_slot_bytes_ = (has_mtp_ && max_mtp_raw_slot > 0) ? align_up_sz(max_mtp_raw_slot, 4096ULL) : 0ULL;
    max_expert_bytes_ = std::max(trunk_slot_bytes_, mtp_slot_bytes_);
    if (trunk_slot_bytes_ == 0 || max_expert_bytes_ == 0) {
        shutdown();
        return Status::error("Computed zero trunk_slot_bytes");
    }

    if (io_mode_ == ExpertIoMode::Mmap) {
        SYSTEM_INFO si{};
        GetSystemInfo(&si);
        const uint64_t gran =
            (si.dwAllocationGranularity > 0) ? static_cast<uint64_t>(si.dwAllocationGranularity) : 65536ULL;
        const uint64_t m_start = (min_expert_offset / gran) * gran;
        const uint64_t m_end = max_expert_end;
        if (m_end <= m_start) {
            shutdown();
            return Status::error("ExpertCache::init(mmap): invalid expert offset range");
        }
        const uint64_t span = m_end - m_start;
        if (span > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
            shutdown();
            return Status::error("ExpertCache::init(mmap): mapped view exceeds address space");
        }

        // Hard guardrail: per_layer_token_embd.weight (11.52 GB PLE table) must NEVER overlap mapped range.
        const TensorDesc* ple_t = r.find_tensor("per_layer_token_embd.weight");
        if (ple_t != nullptr && ple_t->n_bytes > 0) {
            const uint64_t ple_start = ple_t->file_offset;
            const uint64_t ple_end = ple_t->file_offset + ple_t->n_bytes;
            if (m_start < ple_end && m_end > ple_start) {
                shutdown();
                return Status::error(
                    "ExpertCache::init(mmap): mapped range overlaps per_layer_token_embd.weight (PLE)");
            }
        }

        HANDLE h_file = CreateFileW(
            gguf_path.c_str(),
            GENERIC_READ,
            FILE_SHARE_READ,
            nullptr,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS,
            nullptr);
        if (h_file == INVALID_HANDLE_VALUE) {
            const DWORD err = GetLastError();
            shutdown();
            return Status::error(format_win32_error("CreateFileW(mmap)", err));
        }
        mmap_file_ = static_cast<void*>(h_file);

        LARGE_INTEGER fsz{};
        if (!GetFileSizeEx(h_file, &fsz) || fsz.QuadPart < 0 ||
            static_cast<uint64_t>(fsz.QuadPart) < m_end) {
            shutdown();
            return Status::error("ExpertCache::init(mmap): file smaller than max_expert_end");
        }

        HANDLE h_map = CreateFileMappingW(h_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (h_map == nullptr) {
            const DWORD err = GetLastError();
            shutdown();
            return Status::error(format_win32_error("CreateFileMappingW", err));
        }
        mmap_mapping_ = static_cast<void*>(h_map);

        const size_t view_bytes = static_cast<size_t>(span);
        void* view = MapViewOfFile(
            h_map,
            FILE_MAP_READ,
            static_cast<DWORD>(m_start >> 32),
            static_cast<DWORD>(m_start & 0xFFFFFFFFULL),
            view_bytes);
        if (view == nullptr) {
            const DWORD err = GetLastError();
            shutdown();
            return Status::error(format_win32_error("MapViewOfFile", err));
        }

        mapped_view_ = static_cast<const uint8_t*>(view);
        map_start_ = m_start;
        map_end_ = m_end;
        map_view_bytes_ = view_bytes;
        ram_arena_bytes_ = 0;
    } else {
        const size_t min_mtp_batch =
            static_cast<size_t>(std::max(1, std::min(cfg.n_expert_used, cfg.n_expert)));
        const RamPoolSplit split = compute_ram_pool_split(
            ram_arena_bytes, trunk_slot_bytes_, mtp_slot_bytes_, has_mtp_, min_mtp_batch);
        if (split.total_bytes == 0 || split.trunk_slots == 0) {
            shutdown();
            return Status::error("ram_arena_bytes is smaller than trunk_slot_bytes");
        }

        ram_arena_bytes_ = split.total_bytes;
        trunk_ram_slots_n_ = split.trunk_slots;
        mtp_ram_slots_n_ = split.mtp_slots;
        trunk_ram_empty_count_ = trunk_ram_slots_n_;
        mtp_ram_empty_count_ = mtp_ram_slots_n_;

        ram_slab_ = static_cast<uint8_t*>(_aligned_malloc(ram_arena_bytes_, 4096ULL));
        if (ram_slab_ == nullptr) {
            shutdown();
            return Status::error("Failed to allocate 4KB-aligned Tier-2 RAM Arena slab");
        }
        ram_slots_.resize(trunk_ram_slots_n_ + mtp_ram_slots_n_);
    }

    // Tier-1 VRAM slab holds ONLY trunk experts (blk.0..n_layers-1) sized at trunk_slot_bytes_.
    const size_t vram_slots_n = vram_cache_bytes / trunk_slot_bytes_;
    vram_cache_bytes_ = vram_slots_n * trunk_slot_bytes_;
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

uint8_t* ExpertCache::ram_slot_ptr(int32_t slot) const {
    const size_t s = static_cast<size_t>(slot);
    if (s < trunk_ram_slots_n_) {
        return ram_slab_ + s * trunk_slot_bytes_;
    }
    const size_t mtp_idx = s - trunk_ram_slots_n_;
    return ram_slab_ + trunk_ram_slots_n_ * trunk_slot_bytes_ + mtp_idx * mtp_slot_bytes_;
}

int32_t ExpertCache::select_ram_victim_locked(bool is_mtp) {
    const size_t pool_begin = is_mtp ? trunk_ram_slots_n_ : 0ULL;
    const size_t pool_size = is_mtp ? mtp_ram_slots_n_ : trunk_ram_slots_n_;
    if (pool_size == 0) {
        return -1;
    }

    size_t& empty_count = is_mtp ? mtp_ram_empty_count_ : trunk_ram_empty_count_;
    size_t& hand = is_mtp ? mtp_clock_hand_ : trunk_clock_hand_;
    if (hand >= pool_size) {
        hand = 0;
    }

    if (empty_count > 0) {
        for (size_t step = 0; step < pool_size; ++step) {
            const size_t local = (hand + step) % pool_size;
            const size_t s = pool_begin + local;
            const RamSlot& rs = ram_slots_[s];
            if (!rs.valid && !rs.loading && rs.pin_count == 0) {
                hand = (local + 1ULL) % pool_size;
                return static_cast<int32_t>(s);
            }
        }
    }

    int32_t best_slot = -1;
    uint32_t best_hits = (std::numeric_limits<uint32_t>::max)();
    uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();

    if (pool_size <= kExactRamScanLimit) {
        for (size_t local = 0; local < pool_size; ++local) {
            const size_t s = pool_begin + local;
            const RamSlot& rs = ram_slots_[s];
            if (rs.pin_count > 0 || rs.loading) {
                continue;
            }
            const ExpertMeta& em = experts_[static_cast<size_t>(rs.expert_idx)];
            if (em.hit_count < best_hits || (em.hit_count == best_hits && em.last_tick < best_tick)) {
                best_hits = em.hit_count;
                best_tick = em.last_tick;
                best_slot = static_cast<int32_t>(s);
            }
        }
        return best_slot;
    }

    // Fast bounded clock-hand 64-slot sampled LFU/LRU eviction for large pools (> 128 slots).
    const size_t sample_target = std::min(kSampleRamSlots, pool_size);
    size_t unpinned_seen = 0;
    size_t inspected = 0;
    for (; inspected < pool_size; ++inspected) {
        const size_t local = (hand + inspected) % pool_size;
        const size_t s = pool_begin + local;
        const RamSlot& rs = ram_slots_[s];
        if (rs.pin_count > 0 || rs.loading) {
            continue;
        }
        const ExpertMeta& em = experts_[static_cast<size_t>(rs.expert_idx)];
        if (em.hit_count < best_hits || (em.hit_count == best_hits && em.last_tick < best_tick)) {
            best_hits = em.hit_count;
            best_tick = em.last_tick;
            best_slot = static_cast<int32_t>(s);
        }
        ++unpinned_seen;
        if (inspected + 1ULL >= sample_target && unpinned_seen > 0) {
            ++inspected;
            break;
        }
    }
    hand = (hand + std::max<size_t>(1ULL, inspected)) % pool_size;
    return best_slot;
}

int32_t ExpertCache::select_vram_victim_locked(uint32_t cand_hits, bool& is_empty) const {
    if (vram_occupied_count_.load(std::memory_order_relaxed) < vram_slots_.size()) {
        for (size_t i = 0; i < vram_slots_.size(); ++i) {
            if (!vram_slots_[i].valid && !vram_slots_[i].copy_pending) {
                is_empty = true;
                return static_cast<int32_t>(i);
            }
        }
    }

    is_empty = false;
    int32_t best_slot = -1;
    uint32_t best_hits = (std::numeric_limits<uint32_t>::max)();
    uint64_t best_tick = (std::numeric_limits<uint64_t>::max)();

    for (size_t i = 0; i < vram_slots_.size(); ++i) {
        const VramSlot& vs = vram_slots_[i];
        if (vs.copy_pending || !vs.valid || vs.expert_idx < 0) {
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

ExpertView ExpertCache::make_mmap_view(const ExpertMeta& meta) const {
    ExpertView v;
    v.gate = mapped_view_ + static_cast<size_t>(meta.gate_offset - map_start_);
    v.up = mapped_view_ + static_cast<size_t>(meta.up_offset - map_start_);
    v.down = mapped_view_ + static_cast<size_t>(meta.down_offset - map_start_);
    v.t_gate = meta.t_gate;
    v.t_up = meta.t_up;
    v.t_down = meta.t_down;
    v.tier = 2;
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
    // Tier-1 VRAM slab strictly caches trunk layers (blk.0..n_layers-1), never blk.40 MTP.
    if (vram_slab_ == nullptr || layer >= n_trunk_layers_ || eid >= n_expert_) {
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
    const uint8_t* base = vram_slab_ + static_cast<size_t>(meta.vram_slot) * trunk_slot_bytes_;
    out = make_device_view(meta, base);
    return true;
}

void ExpertCache::prefetch_experts(uint16_t layer, const uint16_t* eids, int count) const {
    if (io_mode_ != ExpertIoMode::Mmap || mapped_view_ == nullptr ||
        count <= 0 || eids == nullptr || layer >= num_layers_) {
        return;
    }
    const PrefetchVirtualMemoryFn prefetch_fn = resolve_prefetch_virtual_memory();
    if (prefetch_fn == nullptr) {
        return;
    }

    std::array<Win32MemRangeEntry, kPrefetchBatchExperts * 3ULL> ranges{};
    size_t n_ranges = 0;
    const size_t layer_base = static_cast<size_t>(layer) * n_expert_;
    const HANDLE proc = GetCurrentProcess();

    for (int i = 0; i < count; ++i) {
        const uint16_t eid = eids[i];
        if (eid >= n_expert_) {
            continue;
        }
        const ExpertMeta& m = experts_[layer_base + eid];
        ranges[n_ranges++] = {
            const_cast<uint8_t*>(mapped_view_ + static_cast<size_t>(m.gate_offset - map_start_)),
            m.gate_bytes
        };
        ranges[n_ranges++] = {
            const_cast<uint8_t*>(mapped_view_ + static_cast<size_t>(m.up_offset - map_start_)),
            m.up_bytes
        };
        ranges[n_ranges++] = {
            const_cast<uint8_t*>(mapped_view_ + static_cast<size_t>(m.down_offset - map_start_)),
            m.down_bytes
        };

        if (n_ranges == ranges.size()) {
            prefetch_fn(proc, static_cast<ULONG_PTR>(n_ranges), ranges.data(), 0);
            n_ranges = 0;
        }
    }
    if (n_ranges > 0) {
        prefetch_fn(proc, static_cast<ULONG_PTR>(n_ranges), ranges.data(), 0);
    }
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
    if (layer >= num_layers_) {
        return Status::error("ExpertCache::fetch_ram_batch invalid layer");
    }
    for (int i = 0; i < count; ++i) {
        if (eids[i] >= n_expert_) {
            return Status::error("ExpertCache::fetch_ram_batch invalid expert id");
        }
    }

    if (io_mode_ == ExpertIoMode::Mmap) {
        if (mapped_view_ == nullptr) {
            return Status::error("ExpertCache not initialized");
        }
        const size_t layer_base = static_cast<size_t>(layer) * n_expert_;
        {
            std::lock_guard<std::mutex> lock(mu_);
            for (int i = 0; i < count; ++i) {
                ExpertMeta& meta = experts_[layer_base + eids[i]];
                advance_tick_locked(meta);
                out_views[i] = make_mmap_view(meta);
            }
        }
        if (prof != nullptr) {
            for (int i = 0; i < count; ++i) {
                prof->record_expert_access(2);
            }
        }
        return Status::ok();
    }

    return fetch_ram_batch_direct(layer, eids, count, out_views, prof);
}

void ExpertCache::rollback_ram_pins_locked(bool is_mtp,
                                             const int32_t* newly_loaded,
                                             int newly_count,
                                             const int32_t* hit_pinned,
                                             int hit_pinned_count) {
    size_t& empty_count = is_mtp ? mtp_ram_empty_count_ : trunk_ram_empty_count_;
    for (int j = 0; j < newly_count; ++j) {
        RamSlot& rs = ram_slots_[static_cast<size_t>(newly_loaded[j])];
        if (rs.expert_idx >= 0) {
            experts_[static_cast<size_t>(rs.expert_idx)].ram_slot = -1;
        }
        rs.expert_idx = -1;
        rs.pin_count = 0;
        rs.valid = false;
        rs.loading = false;
        ++empty_count;
    }
    for (int j = 0; j < hit_pinned_count; ++j) {
        RamSlot& rs = ram_slots_[static_cast<size_t>(hit_pinned[j])];
        if (rs.pin_count > 0) {
            --rs.pin_count;
        }
    }
}

Status ExpertCache::fetch_ram_batch_direct(uint16_t layer,
                                           const uint16_t* eids,
                                           int count,
                                           ExpertView* out_views,
                                           Profiler* prof) {
    if (store_ == nullptr || ram_slab_ == nullptr) {
        return Status::error("ExpertCache not initialized");
    }

    const bool is_mtp = (layer >= n_trunk_layers_);
    const size_t layer_base = static_cast<size_t>(layer) * n_expert_;

    std::array<int32_t, kStackBatchCap> stack_item_slot{};
    std::array<uint8_t, kStackBatchCap> stack_was_hit{};
    std::array<int32_t, kStackBatchCap> stack_newly{};
    std::array<int32_t, kStackBatchCap> stack_hit_pinned{};

    std::vector<int32_t> heap_item_slot;
    std::vector<uint8_t> heap_was_hit;
    std::vector<int32_t> heap_newly;
    std::vector<int32_t> heap_hit_pinned;

    int32_t* item_slot = stack_item_slot.data();
    uint8_t* item_was_hit = stack_was_hit.data();
    int32_t* newly_loaded_slots = stack_newly.data();
    int32_t* hit_pinned_slots = stack_hit_pinned.data();

    if (count > kStackBatchCap) {
        heap_item_slot.resize(static_cast<size_t>(count));
        heap_was_hit.resize(static_cast<size_t>(count));
        heap_newly.resize(static_cast<size_t>(count));
        heap_hit_pinned.resize(static_cast<size_t>(count));
        item_slot = heap_item_slot.data();
        item_was_hit = heap_was_hit.data();
        newly_loaded_slots = heap_newly.data();
        hit_pinned_slots = heap_hit_pinned.data();
    }

    int newly_count = 0;
    int hit_pinned_count = 0;
    thread_local std::vector<IoRequest> tl_io_reqs;
    tl_io_reqs.clear();

    {
        std::unique_lock<std::mutex> lock(mu_);

        auto any_loading = [&]() -> bool {
            for (int i = 0; i < count; ++i) {
                const int32_t rs = experts_[layer_base + eids[i]].ram_slot;
                if (rs >= 0 && ram_slots_[static_cast<size_t>(rs)].loading) {
                    return true;
                }
            }
            return false;
        };
        if (any_loading()) {
            cv_load_.wait(lock, [&]() { return !any_loading(); });
        }

        // Pass 1: Pin all existing Tier-2 RAM hits BEFORE evicting anything for misses.
        int miss_count = 0;
        for (int i = 0; i < count; ++i) {
            const int32_t rs = experts_[layer_base + eids[i]].ram_slot;
            if (rs >= 0 && ram_slots_[static_cast<size_t>(rs)].valid) {
                ++ram_slots_[static_cast<size_t>(rs)].pin_count;
                hit_pinned_slots[hit_pinned_count++] = rs;
                item_slot[i] = rs;
                item_was_hit[i] = 1;
            } else {
                item_slot[i] = -1;
                item_was_hit[i] = 0;
                ++miss_count;
            }
        }

        // Zero-overhead fast path when 100% of requested experts are Tier-2 RAM hits.
        if (miss_count == 0) {
            for (int i = 0; i < count; ++i) {
                ExpertMeta& meta = experts_[layer_base + eids[i]];
                advance_tick_locked(meta);
                out_views[i] = make_host_view(meta, ram_slot_ptr(item_slot[i]), 2);
            }
            lock.unlock();
            if (prof != nullptr) {
                for (int i = 0; i < count; ++i) {
                    prof->record_expert_access(2);
                }
            }
            return Status::ok();
        }

        // Pass 2: Reserve slots and build one batched IoRequest list for unique misses.
        for (int i = 0; i < count; ++i) {
            if (item_slot[i] >= 0) {
                continue;
            }
            const size_t idx = layer_base + eids[i];
            ExpertMeta& meta = experts_[idx];

            // Handle duplicate missed eid within the same batch without issuing duplicate I/O.
            if (meta.ram_slot >= 0 && ram_slots_[static_cast<size_t>(meta.ram_slot)].loading) {
                const int32_t rs = meta.ram_slot;
                ++ram_slots_[static_cast<size_t>(rs)].pin_count;
                item_slot[i] = rs;
                item_was_hit[i] = 0;
                continue;
            }

            const int32_t victim = select_ram_victim_locked(is_mtp);
            if (victim < 0) {
                rollback_ram_pins_locked(is_mtp,
                                         newly_loaded_slots, newly_count,
                                         hit_pinned_slots, hit_pinned_count);
                cv_load_.notify_all();
                return Status::error("No unpinned Tier-2 RAM Arena slots available for eviction");
            }

            RamSlot& slot = ram_slots_[static_cast<size_t>(victim)];
            if (!slot.valid) {
                size_t& empty_count = is_mtp ? mtp_ram_empty_count_ : trunk_ram_empty_count_;
                if (empty_count > 0) {
                    --empty_count;
                }
            } else if (slot.expert_idx >= 0) {
                experts_[static_cast<size_t>(slot.expert_idx)].ram_slot = -1;
            }
            slot.expert_idx = static_cast<int32_t>(idx);
            slot.pin_count = 1;
            slot.valid = true;
            slot.loading = true;
            meta.ram_slot = victim;

            newly_loaded_slots[newly_count++] = victim;
            item_slot[i] = victim;
            item_was_hit[i] = 0;

            uint8_t* dst_base = ram_slot_ptr(victim);
            tl_io_reqs.push_back({meta.gate_offset, meta.gate_bytes, dst_base});
            tl_io_reqs.push_back({meta.up_offset, meta.up_bytes, dst_base + meta.up_slot_off});
            tl_io_reqs.push_back({meta.down_offset, meta.down_bytes, dst_base + meta.down_slot_off});
        }
    }

    // Issue all Tier-3 NVMe slice reads in one concurrent NvmeStore::read_batch call outside mu_.
    Status io_st = Status::ok();
    if (!tl_io_reqs.empty()) {
        io_st = store_->read_batch(tl_io_reqs);
    }

    {
        std::lock_guard<std::mutex> lock(mu_);
        if (!io_st.is_ok()) {
            rollback_ram_pins_locked(is_mtp,
                                     newly_loaded_slots, newly_count,
                                     hit_pinned_slots, hit_pinned_count);
            cv_load_.notify_all();
            return io_st;
        }

        for (int j = 0; j < newly_count; ++j) {
            ram_slots_[static_cast<size_t>(newly_loaded_slots[j])].loading = false;
        }

        for (int i = 0; i < count; ++i) {
            ExpertMeta& meta = experts_[layer_base + eids[i]];
            advance_tick_locked(meta);

            const int tier = (item_was_hit[i] != 0) ? 2 : 3;
            out_views[i] = make_host_view(meta, ram_slot_ptr(item_slot[i]), tier);
            if (prof != nullptr) {
                prof->record_expert_access(tier);
            }
        }
    }

    cv_load_.notify_all();
    return Status::ok();
}

void ExpertCache::release_ram_batch(uint16_t layer, const uint16_t* eids, int count) {
    if (io_mode_ == ExpertIoMode::Mmap || count <= 0 || eids == nullptr || layer >= num_layers_) {
        return;
    }

    std::lock_guard<std::mutex> lock(mu_);
    const size_t layer_base = static_cast<size_t>(layer) * n_expert_;
    for (int i = 0; i < count; ++i) {
        if (eids[i] >= n_expert_) {
            continue;
        }
        const int32_t rs = experts_[layer_base + eids[i]].ram_slot;
        if (rs >= 0 && ram_slots_[static_cast<size_t>(rs)].pin_count > 0) {
            --ram_slots_[static_cast<size_t>(rs)].pin_count;
        }
    }
}

void ExpertCache::maybe_promote_to_vram(cudaStream_t async_stream,
                                        int max_promotions,
                                        bool eager_fill) {
    if (vram_slab_ == nullptr || vram_slots_.empty() || max_promotions <= 0) {
        return;
    }
    if (io_mode_ == ExpertIoMode::Direct && ram_slab_ == nullptr) {
        return;
    }
    if (io_mode_ == ExpertIoMode::Mmap && mapped_view_ == nullptr) {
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

    const size_t trunk_expert_count =
        static_cast<size_t>(n_trunk_layers_) * static_cast<size_t>(n_expert_);
    promote_cands_.clear();

    if (io_mode_ == ExpertIoMode::Mmap) {
        for (size_t idx = 0; idx < trunk_expert_count; ++idx) {
            const ExpertMeta& em = experts_[idx];
            if (em.hit_count == 0 || em.vram_slot >= 0) {
                continue;
            }
            promote_cands_.push_back({static_cast<int32_t>(idx), -1, em.hit_count, em.last_tick});
        }
    } else {
        for (size_t i = 0; i < trunk_ram_slots_n_; ++i) {
            const RamSlot& rs = ram_slots_[i];
            if (!rs.valid || rs.loading || rs.expert_idx < 0 ||
                static_cast<size_t>(rs.expert_idx) >= trunk_expert_count) {
                continue;
            }
            const ExpertMeta& em = experts_[static_cast<size_t>(rs.expert_idx)];
            if (em.vram_slot >= 0) {
                continue;
            }
            promote_cands_.push_back(
                {rs.expert_idx, static_cast<int32_t>(i), em.hit_count, em.last_tick});
        }
    }

    if (promote_cands_.empty()) {
        return;
    }

    const size_t top_k = std::min(promote_cands_.size(), static_cast<size_t>(max_promotions));
    std::partial_sort(
        promote_cands_.begin(),
        promote_cands_.begin() + static_cast<std::ptrdiff_t>(top_k),
        promote_cands_.end(),
        [](const PromoteCandidate& a, const PromoteCandidate& b) {
            if (a.hits != b.hits) return a.hits > b.hits;
            return a.tick > b.tick;
        });

    int promoted = 0;
    for (size_t ci = 0; ci < top_k; ++ci) {
        const PromoteCandidate& c = promote_cands_[ci];
        if (promoted >= max_promotions) {
            break;
        }

        bool is_empty = false;
        const int32_t dst_slot = select_vram_victim_locked(c.hits, is_empty);
        if (dst_slot < 0) {
            break;
        }
        (void)eager_fill;

        VramSlot& vs = vram_slots_[static_cast<size_t>(dst_slot)];
        ExpertMeta& new_meta = experts_[static_cast<size_t>(c.expert_idx)];
        uint8_t* dst_ptr = vram_slab_ + static_cast<size_t>(dst_slot) * trunk_slot_bytes_;

        cudaError_t cerr = cudaSuccess;
        if (io_mode_ == ExpertIoMode::Mmap) {
            const uint8_t* g_src = mapped_view_ + static_cast<size_t>(new_meta.gate_offset - map_start_);
            const uint8_t* u_src = mapped_view_ + static_cast<size_t>(new_meta.up_offset - map_start_);
            const uint8_t* d_src = mapped_view_ + static_cast<size_t>(new_meta.down_offset - map_start_);
            cerr = cudaMemcpyAsync(dst_ptr, g_src, new_meta.gate_bytes,
                                   cudaMemcpyHostToDevice, async_stream);
            if (cerr == cudaSuccess) {
                cerr = cudaMemcpyAsync(dst_ptr + new_meta.up_slot_off, u_src, new_meta.up_bytes,
                                       cudaMemcpyHostToDevice, async_stream);
            }
            if (cerr == cudaSuccess) {
                cerr = cudaMemcpyAsync(dst_ptr + new_meta.down_slot_off, d_src, new_meta.down_bytes,
                                       cudaMemcpyHostToDevice, async_stream);
            }
        } else {
            const uint8_t* src_ptr = ram_slot_ptr(c.ram_slot);
            cerr = cudaMemcpyAsync(dst_ptr, src_ptr, new_meta.slot_used_bytes,
                                   cudaMemcpyHostToDevice, async_stream);
        }
        if (cerr != cudaSuccess) {
            break;
        }
        const cudaError_t rerr = cudaEventRecord(vs.ready_event, async_stream);
        if (rerr != cudaSuccess) {
            break;
        }

        if (is_empty) {
            vram_occupied_count_.fetch_add(1, std::memory_order_relaxed);
        } else if (vs.valid && vs.expert_idx >= 0) {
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
