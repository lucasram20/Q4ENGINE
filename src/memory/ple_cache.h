#pragma once

#include "core/status.h"
#include "gguf/qwen4_config.h"
#include "memory/nvme_store.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace q4 {

/// Direct NVMe PLE n-gram table reader with bounded sharded/flat LRU cache.
/// Never loads or maps the 11.52 GB per_layer_token_embd.weight into RAM.
class PleCache {
public:
    PleCache() = default;

    Status init(const NvmeStore* store, const Qwen4Config& cfg, uint64_t ple_file_offset, size_t cache_mb = 64);

    /// Computes the 16 row indices in per_layer_token_embd.weight for tok given prev[0]=tok_{t-1}, prev[1]=tok_{t-2}.
    void compute_rows(int32_t tok, const int32_t prev[2], uint32_t out_rows[16]) const;

    /// Gathers and dequantizes [n, 16 * ple_dim] FP32 PLE embeddings into out_pe,
    /// deduplicating and batching all missed rows into one NvmeStore::read_batch call,
    /// and advancing prev_state[2] across the n tokens.
    Status gather_tokens(const int32_t* toks, int n, int32_t prev_state[2], float* out_pe);

    uint64_t cache_hits() const { return hits_.load(std::memory_order_relaxed); }
    uint64_t cache_misses() const { return misses_.load(std::memory_order_relaxed); }
    void clear_stats();

    size_t cache_bytes_used() const;
    size_t cache_size_slots() const;
    size_t cache_capacity_slots() const;

private:
    struct SlotMeta {
        uint32_t key = 0;
        int32_t lru_prev = -1;
        int32_t lru_next = -1;
        int32_t hash_next = -1;
    };

    int32_t find_slot(uint32_t row_id) const;
    void detach_lru(int32_t idx);
    void push_front_lru(int32_t idx);
    void touch_lru(int32_t idx);
    void insert_row(uint32_t row_id, const uint8_t* row_data);

    const NvmeStore* store_ = nullptr;
    Qwen4Config cfg_{};
    uint64_t ple_file_offset_ = 0;
    size_t row_bytes_ = 0;
    bool initialized_ = false;

    mutable std::mutex mu_;
    std::vector<uint8_t> data_;
    std::vector<SlotMeta> meta_;
    std::vector<int32_t> buckets_;
    size_t capacity_ = 0;
    size_t used_ = 0;
    uint32_t bucket_mask_ = 0;
    int32_t head_ = -1;
    int32_t tail_ = -1;

    std::atomic<uint64_t> hits_{0};
    std::atomic<uint64_t> misses_{0};
};

} // namespace q4
