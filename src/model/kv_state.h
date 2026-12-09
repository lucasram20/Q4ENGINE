#pragma once

#include "core/status.h"
#include "gguf/qwen4_config.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace q4 {

/// Unified GPU state manager for Q8_0 KV cache, QSA sparse indexer keys,
/// Gated DeltaNet recurrent/conv states, PLE conv history, and MTP rollback checkpoints.
class KvState {
public:
    KvState() = default;
    ~KvState();

    KvState(const KvState&) = delete;
    KvState& operator=(const KvState&) = delete;
    KvState(KvState&&) = delete;
    KvState& operator=(KvState&&) = delete;

    /// Allocates GPU KV/indexer/recurrent buffers and selects GPU vs <=64 MiB pinned host checkpointing.
    Status allocate(const Qwen4Config& cfg,
                    int max_ctx,
                    bool alloc_mtp_kv,
                    bool force_host_checkpoint = false);

    /// Frees all GPU and pinned host buffers and resets metadata.
    void release();

    /// Zeroes active GPU state buffers and resets host scalar cursors.
    Status reset(cudaStream_t s = nullptr);

    /// Snapshots mutable recurrent state (DeltaNet S/conv, PLE conv, and host cursors).
    Status save_checkpoint(cudaStream_t s = nullptr);

    /// Restores the last saved recurrent state snapshot for MTP draft rejection rollback.
    Status restore_checkpoint(cudaStream_t s = nullptr);

    // Typed attention KV & QSA indexer accessors.
    // Valid attn_idx: [0, n_attn_trunk() - 1], plus attn_idx == n_attn_trunk() when has_mtp_kv().
    int8_t* kv_q8_k(int attn_idx);
    float* kv_scale_k(int attn_idx);
    int8_t* kv_q8_v(int attn_idx);
    float* kv_scale_v(int attn_idx);
    uint16_t* ix_raw_k(int attn_idx);
    float* ix_pool_k(int attn_idx);

    const int8_t* kv_q8_k(int attn_idx) const;
    const float* kv_scale_k(int attn_idx) const;
    const int8_t* kv_q8_v(int attn_idx) const;
    const float* kv_scale_v(int attn_idx) const;
    const uint16_t* ix_raw_k(int attn_idx) const;
    const float* ix_pool_k(int attn_idx) const;

    // Convenience MTP KV accessors (equivalent to attn_idx == n_attn_trunk()).
    int8_t* mtp_kv_q8_k();
    float* mtp_kv_scale_k();
    int8_t* mtp_kv_q8_v();
    float* mtp_kv_scale_v();
    uint16_t* mtp_ix_raw_k();
    float* mtp_ix_pool_k();

    // Typed DeltaNet & PLE recurrent state accessors.
    float* delta_state(int delta_idx);
    float* delta_conv(int delta_idx);
    const float* delta_state(int delta_idx) const;
    const float* delta_conv(int delta_idx) const;

    float* ple_conv();
    const float* ple_conv() const;

    // Capacity & allocation telemetry.
    int max_ctx() const { return max_ctx_; }
    int n_attn_trunk() const { return n_attn_trunk_; }
    int n_attn_layers() const { return n_attn_total_; }
    int n_delta_layers() const { return n_delta_trunk_; }
    bool has_mtp_kv() const { return has_mtp_kv_; }
    size_t gpu_bytes_allocated() const { return gpu_bytes_allocated_; }
    size_t host_pinned_bytes_allocated() const { return host_pinned_bytes_allocated_; }
    size_t recurrent_bytes() const { return recurrent_bytes_; }
    bool uses_gpu_checkpoint() const { return gpu_checkpoint_; }
    bool is_allocated() const { return allocated_; }

    size_t kv_q8_layer_elems() const { return kv_q8_layer_elems_; }
    size_t kv_scale_layer_elems() const { return kv_scale_layer_elems_; }
    size_t ix_raw_layer_elems() const { return ix_raw_layer_elems_; }
    size_t ix_pool_layer_elems() const { return ix_pool_layer_elems_; }
    size_t delta_state_layer_elems() const { return delta_state_layer_elems_; }
    size_t delta_conv_layer_elems() const { return delta_conv_layer_elems_; }
    size_t ple_conv_elems() const { return ple_conv_elems_; }

    // Mutable host scalar cursor state (snapshotted & restored across checkpoints).
    int pos = 0;
    int32_t ple_prev[2] = {-1, -1};
    int mtp_pos = 0;
    std::vector<int> ix_valid_blocks;

private:
    bool valid_attn_idx(int attn_idx) const {
        return allocated_ && attn_idx >= 0 && attn_idx < n_attn_total_;
    }
    bool valid_delta_idx(int delta_idx) const {
        return allocated_ && delta_idx >= 0 && delta_idx < n_delta_trunk_;
    }

    bool allocated_ = false;
    int max_ctx_ = 0;
    int n_attn_trunk_ = 0;
    int n_attn_total_ = 0;
    int n_delta_trunk_ = 0;
    bool has_mtp_kv_ = false;
    bool gpu_checkpoint_ = false;
    bool has_checkpoint_ = false;

    size_t kv_q8_layer_elems_ = 0;
    size_t kv_scale_layer_elems_ = 0;
    size_t ix_raw_layer_elems_ = 0;
    size_t ix_pool_layer_elems_ = 0;
    size_t delta_state_layer_elems_ = 0;
    size_t delta_conv_layer_elems_ = 0;
    size_t ple_conv_elems_ = 0;

    void* d_kv_arena_ = nullptr;
    size_t kv_arena_bytes_ = 0;

    void* d_recurrent_arena_ = nullptr;
    size_t recurrent_bytes_ = 0;

    void* d_checkpoint_ = nullptr;
    void* h_checkpoint_ = nullptr;
    std::vector<uint8_t> h_pageable_checkpoint_;

    size_t gpu_bytes_allocated_ = 0;
    size_t host_pinned_bytes_allocated_ = 0;

    std::vector<int8_t*> kv_q8_k_ptrs_;
    std::vector<float*> kv_scale_k_ptrs_;
    std::vector<int8_t*> kv_q8_v_ptrs_;
    std::vector<float*> kv_scale_v_ptrs_;
    std::vector<uint16_t*> ix_raw_k_ptrs_;
    std::vector<float*> ix_pool_k_ptrs_;

    std::vector<float*> delta_state_ptrs_;
    std::vector<float*> delta_conv_ptrs_;
    float* ple_conv_ptr_ = nullptr;

    // Saved host scalar cursor snapshot.
    int ckpt_pos_ = 0;
    int32_t ckpt_ple_prev_[2] = {-1, -1};
    int ckpt_mtp_pos_ = 0;
    std::vector<int> ckpt_ix_valid_blocks_;
};

} // namespace q4
