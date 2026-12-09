#include "memory/ple_cache.h"

#include "core/types.h"
#include "kernels/cpu/quant_cpu.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

namespace q4 {
namespace {

uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

} // namespace

Status PleCache::init(const NvmeStore* store, const Qwen4Config& cfg, uint64_t ple_file_offset, size_t cache_mb) {
    std::lock_guard<std::mutex> lock(mu_);
    initialized_ = false;
    std::vector<uint8_t>().swap(data_);
    std::vector<SlotMeta>().swap(meta_);
    std::vector<int32_t>().swap(buckets_);
    capacity_ = 0;
    used_ = 0;
    bucket_mask_ = 0;
    head_ = -1;
    tail_ = -1;
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);

    if (store == nullptr || !store->is_open()) {
        return Status::error("PleCache::init: NvmeStore is null or not open");
    }
    if (cfg.ple_ngram != 3 || cfg.ple_per_gram != 8) {
        return Status::error("PleCache::init: unsupported PLE ngram geometry (expected ngram=3, heads_per_ngram=8)");
    }
    if (cfg.ple_dim <= 0 || (cfg.ple_dim % 32) != 0) {
        return Status::error("PleCache::init: ple_dim must be a positive multiple of 32");
    }

    const size_t rb = row_bytes(GGMLType::Q4_0, cfg.ple_dim);
    if (rb == 0) {
        return Status::error("PleCache::init: invalid Q4_0 row_bytes");
    }

    uint64_t max_row_end = 0;
    for (size_t h = 0; h < 16; ++h) {
        if (cfg.ple_voc[h] == 0) {
            return Status::error("PleCache::init: zero ple_voc entry");
        }
        if (cfg.ple_off[h] > (std::numeric_limits<uint64_t>::max)() - cfg.ple_voc[h]) {
            return Status::error("PleCache::init: ple_off + ple_voc overflow");
        }
        max_row_end = std::max(max_row_end, cfg.ple_off[h] + cfg.ple_voc[h]);
    }
    if (max_row_end > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)())) {
        return Status::error("PleCache::init: PLE table rows exceed uint32_t");
    }
    if (cfg.ple_total_rows > 0 && max_row_end > cfg.ple_total_rows) {
        return Status::error("PleCache::init: ple_total_rows smaller than head bounds");
    }

    const uint64_t effective_rows = std::max(cfg.ple_total_rows, max_row_end);
    if (ple_file_offset > store->file_size()) {
        return Status::error("PleCache::init: ple_file_offset exceeds file_size");
    }
    const uint64_t avail_bytes = store->file_size() - ple_file_offset;
    if (effective_rows > avail_bytes / static_cast<uint64_t>(rb)) {
        return Status::error("PleCache::init: PLE table exceeds backing file_size");
    }

    if (cache_mb > (std::numeric_limits<size_t>::max)() / (1024ULL * 1024ULL)) {
        return Status::error("PleCache::init: cache_mb overflow");
    }
    const size_t cache_bytes = cache_mb * 1024ULL * 1024ULL;
    if (cache_bytes >= 4096ULL) {
        const size_t approx_per_slot = rb + sizeof(SlotMeta) + 2ULL * sizeof(int32_t);
        const size_t est_slots = cache_bytes / approx_per_slot;
        if (est_slots > 0) {
            size_t bcount = 1;
            while (bcount < est_slots * 2 && (bcount * 2 * sizeof(int32_t)) <= cache_bytes / 4) {
                bcount <<= 1;
            }
            const size_t bucket_bytes = bcount * sizeof(int32_t);
            const size_t rem_bytes = cache_bytes - bucket_bytes;
            const size_t cap = rem_bytes / (rb + sizeof(SlotMeta));
            if (cap > 0 && cap <= static_cast<size_t>((std::numeric_limits<int32_t>::max)())) {
                capacity_ = cap;
                bucket_mask_ = static_cast<uint32_t>(bcount - 1);
                data_.resize(capacity_ * rb);
                meta_.resize(capacity_);
                buckets_.assign(bcount, -1);
            }
        }
    }

    store_ = store;
    cfg_ = cfg;
    ple_file_offset_ = ple_file_offset;
    row_bytes_ = rb;
    initialized_ = true;
    return Status::ok();
}

void PleCache::compute_rows(int32_t tok, const int32_t prev[2], uint32_t out_rows[16]) const {
    int64_t w[3] = {static_cast<int64_t>(tok), 0, 0};
    bool cut = false;
    for (int s = 1; s < 3; ++s) {
        const int32_t p = (cut || prev == nullptr) ? -1 : prev[s - 1];
        cut = cut || p < 0 || p == cfg_.ple_eos;
        w[s] = cut ? static_cast<int64_t>(cfg_.ple_eos) : static_cast<int64_t>(p);
    }
    for (int ng = 2; ng <= 3; ++ng) {
        uint64_t mixed = static_cast<uint64_t>(w[0]) * cfg_.ple_mult[0];
        for (int j = 1; j < ng; ++j) {
            mixed ^= static_cast<uint64_t>(w[j]) * cfg_.ple_mult[j];
        }
        for (int g = 0; g < 8; ++g) {
            const int h = (ng - 2) * 8 + g;
            out_rows[h] = static_cast<uint32_t>(cfg_.ple_off[h] + (mixed % cfg_.ple_voc[h]));
        }
    }
}

Status PleCache::gather_tokens(const int32_t* toks, int n, int32_t prev_state[2], float* out_pe) {
    std::lock_guard<std::mutex> lock(mu_);
    if (!initialized_) {
        return Status::error("PleCache::gather_tokens: not initialized");
    }
    if (n == 0) {
        return Status::ok();
    }
    if (n < 0 || toks == nullptr || prev_state == nullptr || out_pe == nullptr) {
        return Status::error("PleCache::gather_tokens: invalid arguments");
    }

    const size_t n_sz = static_cast<size_t>(n);
    std::vector<uint32_t> all_rows(n_sz * 16ULL);
    int32_t cur_prev[2] = {prev_state[0], prev_state[1]};
    for (size_t t = 0; t < n_sz; ++t) {
        const int32_t id = (toks[t] >= 0) ? toks[t] : cfg_.ple_img;
        compute_rows(id, cur_prev, &all_rows[t * 16ULL]);
        cur_prev[1] = cur_prev[0];
        cur_prev[0] = id;
    }

    struct PendingDequant {
        size_t out_elem_offset;
        size_t miss_idx;
    };

    std::vector<uint32_t> miss_rows;
    std::unordered_map<uint32_t, size_t> miss_map;
    std::vector<PendingDequant> pending;
    miss_rows.reserve(std::min<size_t>(n_sz * 16ULL, 1024ULL));
    pending.reserve(n_sz * 16ULL);

    const size_t total_lookups = n_sz * 16ULL;
    const size_t pd = static_cast<size_t>(cfg_.ple_dim);

    for (size_t i = 0; i < total_lookups; ++i) {
        const uint32_t row_id = all_rows[i];
        const size_t out_offset = i * pd;
        const int32_t slot = find_slot(row_id);
        if (slot >= 0) {
            touch_lru(slot);
            hits_.fetch_add(1, std::memory_order_relaxed);
            cpu::dequant_row(GGMLType::Q4_0,
                             data_.data() + static_cast<size_t>(slot) * row_bytes_,
                             out_pe + out_offset,
                             cfg_.ple_dim);
        } else {
            auto it = miss_map.find(row_id);
            if (it != miss_map.end()) {
                hits_.fetch_add(1, std::memory_order_relaxed);
                pending.push_back({out_offset, it->second});
            } else {
                const size_t miss_idx = miss_rows.size();
                miss_rows.push_back(row_id);
                miss_map.emplace(row_id, miss_idx);
                misses_.fetch_add(1, std::memory_order_relaxed);
                pending.push_back({out_offset, miss_idx});
            }
        }
    }

    if (!miss_rows.empty()) {
        std::vector<uint8_t> miss_buf(miss_rows.size() * row_bytes_);
        std::vector<IoRequest> reqs(miss_rows.size());
        for (size_t k = 0; k < miss_rows.size(); ++k) {
            reqs[k].offset = ple_file_offset_ + static_cast<uint64_t>(miss_rows[k]) * static_cast<uint64_t>(row_bytes_);
            reqs[k].size = row_bytes_;
            reqs[k].dst = miss_buf.data() + k * row_bytes_;
        }
        Status st = store_->read_batch(reqs);
        if (!st.is_ok()) {
            return st;
        }

        for (const PendingDequant& p : pending) {
            cpu::dequant_row(GGMLType::Q4_0,
                             miss_buf.data() + p.miss_idx * row_bytes_,
                             out_pe + p.out_elem_offset,
                             cfg_.ple_dim);
        }

        if (capacity_ > 0) {
            const size_t start_k = (miss_rows.size() > capacity_) ? (miss_rows.size() - capacity_) : 0;
            for (size_t k = start_k; k < miss_rows.size(); ++k) {
                insert_row(miss_rows[k], miss_buf.data() + k * row_bytes_);
            }
        }
    }

    prev_state[0] = cur_prev[0];
    prev_state[1] = cur_prev[1];
    return Status::ok();
}

void PleCache::clear_stats() {
    hits_.store(0, std::memory_order_relaxed);
    misses_.store(0, std::memory_order_relaxed);
}

size_t PleCache::cache_bytes_used() const {
    std::lock_guard<std::mutex> lock(mu_);
    return data_.capacity() + meta_.capacity() * sizeof(SlotMeta) + buckets_.capacity() * sizeof(int32_t);
}

size_t PleCache::cache_size_slots() const {
    std::lock_guard<std::mutex> lock(mu_);
    return used_;
}

size_t PleCache::cache_capacity_slots() const {
    std::lock_guard<std::mutex> lock(mu_);
    return capacity_;
}

int32_t PleCache::find_slot(uint32_t row_id) const {
    if (capacity_ == 0 || buckets_.empty()) {
        return -1;
    }
    const uint32_t b = hash_u32(row_id) & bucket_mask_;
    int32_t idx = buckets_[b];
    while (idx >= 0) {
        if (meta_[static_cast<size_t>(idx)].key == row_id) {
            return idx;
        }
        idx = meta_[static_cast<size_t>(idx)].hash_next;
    }
    return -1;
}

void PleCache::detach_lru(int32_t idx) {
    SlotMeta& m = meta_[static_cast<size_t>(idx)];
    if (m.lru_prev >= 0) {
        meta_[static_cast<size_t>(m.lru_prev)].lru_next = m.lru_next;
    } else {
        head_ = m.lru_next;
    }
    if (m.lru_next >= 0) {
        meta_[static_cast<size_t>(m.lru_next)].lru_prev = m.lru_prev;
    } else {
        tail_ = m.lru_prev;
    }
    m.lru_prev = -1;
    m.lru_next = -1;
}

void PleCache::push_front_lru(int32_t idx) {
    SlotMeta& m = meta_[static_cast<size_t>(idx)];
    m.lru_prev = -1;
    m.lru_next = head_;
    if (head_ >= 0) {
        meta_[static_cast<size_t>(head_)].lru_prev = idx;
    }
    head_ = idx;
    if (tail_ < 0) {
        tail_ = idx;
    }
}

void PleCache::touch_lru(int32_t idx) {
    if (idx == head_) {
        return;
    }
    detach_lru(idx);
    push_front_lru(idx);
}

void PleCache::insert_row(uint32_t row_id, const uint8_t* row_data) {
    if (capacity_ == 0) {
        return;
    }
    const int32_t existing = find_slot(row_id);
    if (existing >= 0) {
        std::memcpy(data_.data() + static_cast<size_t>(existing) * row_bytes_, row_data, row_bytes_);
        touch_lru(existing);
        return;
    }

    int32_t idx = -1;
    if (used_ < capacity_) {
        idx = static_cast<int32_t>(used_++);
    } else {
        idx = tail_;
        detach_lru(idx);
        const uint32_t old_b = hash_u32(meta_[static_cast<size_t>(idx)].key) & bucket_mask_;
        int32_t* cur = &buckets_[old_b];
        while (*cur >= 0 && *cur != idx) {
            cur = &meta_[static_cast<size_t>(*cur)].hash_next;
        }
        if (*cur == idx) {
            *cur = meta_[static_cast<size_t>(idx)].hash_next;
        }
    }

    const uint32_t b = hash_u32(row_id) & bucket_mask_;
    meta_[static_cast<size_t>(idx)].key = row_id;
    meta_[static_cast<size_t>(idx)].hash_next = buckets_[b];
    buckets_[b] = idx;
    push_front_lru(idx);
    std::memcpy(data_.data() + static_cast<size_t>(idx) * row_bytes_, row_data, row_bytes_);
}

} // namespace q4
