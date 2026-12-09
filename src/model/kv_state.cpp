#include "model/kv_state.h"
#include "kernels/cuda/cuda_utils.cuh"

#include <algorithm>
#include <cstring>
#include <limits>

namespace q4 {
namespace {

constexpr size_t kAlignBytes = 256ULL;
constexpr size_t kMiB = 1024ULL * 1024ULL;
constexpr size_t kWddmReserveBytes = 256ULL * kMiB;
constexpr size_t kMinGpuCheckpointHeadroom = 128ULL * kMiB;
constexpr size_t kMaxPinnedCheckpointBytes = 64ULL * kMiB;

bool checked_mul(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > (std::numeric_limits<size_t>::max)() / a) {
        return false;
    }
    out = a * b;
    return true;
}

bool checked_add(size_t a, size_t b, size_t& out) {
    if (b > (std::numeric_limits<size_t>::max)() - a) {
        return false;
    }
    out = a + b;
    return true;
}

bool checked_align_up(size_t val, size_t align, size_t& out) {
    if (val > (std::numeric_limits<size_t>::max)() - (align - 1ULL)) {
        return false;
    }
    out = ((val + align - 1ULL) / align) * align;
    return true;
}

Status validate_config_and_ctx(const Qwen4Config& cfg, int max_ctx) {
    if (max_ctx <= 0) {
        return Status::error("KvState::allocate: max_ctx must be positive");
    }
    if (cfg.n_layers <= 0 || cfg.n_layers > 40) {
        return Status::error("KvState::allocate: n_layers must be in [1, 40]");
    }
    if (cfg.n_kv_head <= 0 || cfg.head_dim <= 0 || (cfg.head_dim % 32) != 0) {
        return Status::error("KvState::allocate: invalid n_kv_head or Q8_0 head_dim");
    }
    if (cfg.idx_dim <= 0 || cfg.qsa_kpool <= 0) {
        return Status::error("KvState::allocate: invalid QSA indexer configuration");
    }
    if (cfg.ssm_vh <= 0 || cfg.ssm_kh <= 0 || cfg.ssm_d <= 0 || cfg.ssm_conv_k < 1) {
        return Status::error("KvState::allocate: invalid DeltaNet configuration");
    }
    if (cfg.ple_conv_k < 1 || cfg.ple_ngram < 1 || cfg.hc <= 0 || cfg.dim <= 0) {
        return Status::error("KvState::allocate: invalid PLE / HC configuration");
    }
    return Status::ok();
}

template <typename T>
bool append_layer_array(size_t n_layers,
                        size_t layer_elems,
                        size_t& cursor,
                        std::vector<size_t>& offsets_out) {
    offsets_out.assign(n_layers, 0);
    if (n_layers == 0 || layer_elems == 0) {
        return true;
    }
    size_t raw_bytes = 0;
    size_t aligned_bytes = 0;
    if (!checked_mul(layer_elems, sizeof(T), raw_bytes) ||
        !checked_align_up(raw_bytes, kAlignBytes, aligned_bytes)) {
        return false;
    }
    for (size_t i = 0; i < n_layers; ++i) {
        offsets_out[i] = cursor;
        if (!checked_add(cursor, aligned_bytes, cursor)) {
            return false;
        }
    }
    return true;
}

template <typename T>
void bind_layer_ptrs(void* base,
                     size_t layer_elems,
                     const std::vector<size_t>& offsets,
                     std::vector<T*>& out) {
    out.resize(offsets.size());
    auto* base_bytes = static_cast<uint8_t*>(base);
    for (size_t i = 0; i < offsets.size(); ++i) {
        out[i] = (base != nullptr && layer_elems > 0)
                     ? reinterpret_cast<T*>(base_bytes + offsets[i])
                     : nullptr;
    }
}

} // namespace

KvState::~KvState() {
    release();
}

void KvState::release() {
    if (d_checkpoint_ != nullptr) {
        (void)cudaFree(d_checkpoint_);
        d_checkpoint_ = nullptr;
    }
    if (d_recurrent_arena_ != nullptr) {
        (void)cudaFree(d_recurrent_arena_);
        d_recurrent_arena_ = nullptr;
    }
    if (d_kv_arena_ != nullptr) {
        (void)cudaFree(d_kv_arena_);
        d_kv_arena_ = nullptr;
    }
    if (h_checkpoint_ != nullptr) {
        (void)cudaFreeHost(h_checkpoint_);
        h_checkpoint_ = nullptr;
    }
    h_pageable_checkpoint_.clear();
    h_pageable_checkpoint_.shrink_to_fit();

    kv_q8_k_ptrs_.clear();
    kv_scale_k_ptrs_.clear();
    kv_q8_v_ptrs_.clear();
    kv_scale_v_ptrs_.clear();
    ix_raw_k_ptrs_.clear();
    ix_pool_k_ptrs_.clear();
    delta_state_ptrs_.clear();
    delta_conv_ptrs_.clear();
    ple_conv_ptr_ = nullptr;

    ix_valid_blocks.clear();
    ckpt_ix_valid_blocks_.clear();

    allocated_ = false;
    max_ctx_ = 0;
    n_attn_trunk_ = 0;
    n_attn_total_ = 0;
    n_delta_trunk_ = 0;
    has_mtp_kv_ = false;
    gpu_checkpoint_ = false;
    has_checkpoint_ = false;

    kv_q8_layer_elems_ = 0;
    kv_scale_layer_elems_ = 0;
    ix_raw_layer_elems_ = 0;
    ix_pool_layer_elems_ = 0;
    delta_state_layer_elems_ = 0;
    delta_conv_layer_elems_ = 0;
    ple_conv_elems_ = 0;

    kv_arena_bytes_ = 0;
    recurrent_bytes_ = 0;
    gpu_bytes_allocated_ = 0;
    host_pinned_bytes_allocated_ = 0;

    pos = 0;
    ple_prev[0] = -1;
    ple_prev[1] = -1;
    mtp_pos = 0;
    ckpt_pos_ = 0;
    ckpt_ple_prev_[0] = -1;
    ckpt_ple_prev_[1] = -1;
    ckpt_mtp_pos_ = 0;
}

Status KvState::allocate(const Qwen4Config& cfg,
                         int max_ctx,
                         bool alloc_mtp_kv,
                         bool force_host_checkpoint) {
    release();

    Status st = validate_config_and_ctx(cfg, max_ctx);
    if (!st.is_ok()) {
        return st;
    }

    int n_attn_trunk = 0;
    int n_delta_trunk = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        if (cfg.is_recurrent[l]) {
            ++n_delta_trunk;
        } else {
            ++n_attn_trunk;
        }
    }
    const bool with_mtp = alloc_mtp_kv && cfg.has_mtp;
    const int n_attn_total = n_attn_trunk + (with_mtp ? 1 : 0);
    if (n_attn_total == 0 && n_delta_trunk == 0) {
        return Status::error("KvState::allocate: model has zero attention and DeltaNet layers");
    }

    const size_t ctx_u = static_cast<size_t>(max_ctx);
    const size_t n_kv_u = static_cast<size_t>(cfg.n_kv_head);
    const size_t hd_u = static_cast<size_t>(cfg.head_dim);
    const size_t n_blocks_u = hd_u / 32ULL;
    const size_t idx_dim_u = static_cast<size_t>(cfg.idx_dim);
    const size_t kpool_slots_u = static_cast<size_t>(max_ctx / cfg.qsa_kpool + 1);

    size_t kv_q8_elems = 0;
    size_t kv_scale_elems = 0;
    size_t ix_raw_elems = 0;
    size_t ix_pool_elems = 0;
    if (!checked_mul(ctx_u, n_kv_u, kv_q8_elems) ||
        !checked_mul(kv_q8_elems, hd_u, kv_q8_elems) ||
        !checked_mul(ctx_u, n_kv_u, kv_scale_elems) ||
        !checked_mul(kv_scale_elems, n_blocks_u, kv_scale_elems) ||
        !checked_mul(ctx_u, idx_dim_u, ix_raw_elems) ||
        !checked_mul(kpool_slots_u, idx_dim_u, ix_pool_elems)) {
        return Status::error("KvState::allocate: KV/indexer size overflow");
    }

    size_t ds_elems = 0;
    size_t dc_qkv_dim = 0;
    size_t dc_elems = 0;
    size_t ple_elems = 0;
    {
        const size_t vh_u = static_cast<size_t>(cfg.ssm_vh);
        const size_t kh_u = static_cast<size_t>(cfg.ssm_kh);
        const size_t d_u = static_cast<size_t>(cfg.ssm_d);
        size_t qk_dim = 0;
        size_t v_dim = 0;
        if (!checked_mul(vh_u, d_u, ds_elems) ||
            !checked_mul(ds_elems, d_u, ds_elems) ||
            !checked_mul(2ULL, kh_u, qk_dim) ||
            !checked_mul(qk_dim, d_u, qk_dim) ||
            !checked_mul(vh_u, d_u, v_dim) ||
            !checked_add(qk_dim, v_dim, dc_qkv_dim) ||
            !checked_mul(static_cast<size_t>(cfg.ssm_conv_k - 1), dc_qkv_dim, dc_elems)) {
            return Status::error("KvState::allocate: DeltaNet state size overflow");
        }

        size_t hc_dim = 0;
        if (!checked_mul(static_cast<size_t>(cfg.hc), static_cast<size_t>(cfg.dim), hc_dim) ||
            !checked_mul(static_cast<size_t>(cfg.ple_conv_k - 1), static_cast<size_t>(cfg.ple_ngram), ple_elems) ||
            !checked_mul(ple_elems, hc_dim, ple_elems)) {
            return Status::error("KvState::allocate: PLE conv size overflow");
        }
    }

    // Plan KV/indexer GPU arena layout.
    size_t kv_arena_bytes = 0;
    std::vector<size_t> off_q8_k, off_q8_v, off_sc_k, off_sc_v, off_ix_raw, off_ix_pool;
    const size_t attn_cnt = static_cast<size_t>(n_attn_total);
    if (!append_layer_array<int8_t>(attn_cnt, kv_q8_elems, kv_arena_bytes, off_q8_k) ||
        !append_layer_array<int8_t>(attn_cnt, kv_q8_elems, kv_arena_bytes, off_q8_v) ||
        !append_layer_array<float>(attn_cnt, kv_scale_elems, kv_arena_bytes, off_sc_k) ||
        !append_layer_array<float>(attn_cnt, kv_scale_elems, kv_arena_bytes, off_sc_v) ||
        !append_layer_array<uint16_t>(attn_cnt, ix_raw_elems, kv_arena_bytes, off_ix_raw) ||
        !append_layer_array<float>(attn_cnt, ix_pool_elems, kv_arena_bytes, off_ix_pool)) {
        return Status::error("KvState::allocate: KV arena byte size overflow");
    }

    // Plan contiguous mutable recurrent GPU arena layout (snapshot/rollback region).
    size_t rec_bytes = 0;
    std::vector<size_t> off_ds, off_dc, off_ple;
    const size_t delta_cnt = static_cast<size_t>(n_delta_trunk);
    if (!append_layer_array<float>(delta_cnt, ds_elems, rec_bytes, off_ds) ||
        !append_layer_array<float>(delta_cnt, dc_elems, rec_bytes, off_dc) ||
        !append_layer_array<float>(ple_elems > 0 ? 1ULL : 0ULL, ple_elems, rec_bytes, off_ple)) {
        return Status::error("KvState::allocate: recurrent arena byte size overflow");
    }

    max_ctx_ = max_ctx;
    n_attn_trunk_ = n_attn_trunk;
    n_attn_total_ = n_attn_total;
    n_delta_trunk_ = n_delta_trunk;
    has_mtp_kv_ = with_mtp;
    kv_q8_layer_elems_ = kv_q8_elems;
    kv_scale_layer_elems_ = kv_scale_elems;
    ix_raw_layer_elems_ = ix_raw_elems;
    ix_pool_layer_elems_ = ix_pool_elems;
    delta_state_layer_elems_ = n_delta_trunk > 0 ? ds_elems : 0ULL;
    delta_conv_layer_elems_ = n_delta_trunk > 0 ? dc_elems : 0ULL;
    ple_conv_elems_ = ple_elems;
    kv_arena_bytes_ = kv_arena_bytes;
    recurrent_bytes_ = rec_bytes;

    auto fail_cleanup = [this](Status err) -> Status {
        release();
        return err;
    };

    if (kv_arena_bytes_ > 0) {
        const cudaError_t err = cudaMalloc(&d_kv_arena_, kv_arena_bytes_);
        if (err != cudaSuccess) {
            return fail_cleanup(Status::error(
                std::string("KvState::allocate: cudaMalloc(kv_arena) failed: ") + cudaGetErrorString(err)));
        }
        const cudaError_t zerr = cudaMemset(d_kv_arena_, 0, kv_arena_bytes_);
        if (zerr != cudaSuccess) {
            return fail_cleanup(Status::error(
                std::string("KvState::allocate: cudaMemset(kv_arena) failed: ") + cudaGetErrorString(zerr)));
        }
    }

    if (recurrent_bytes_ > 0) {
        const cudaError_t err = cudaMalloc(&d_recurrent_arena_, recurrent_bytes_);
        if (err != cudaSuccess) {
            return fail_cleanup(Status::error(
                std::string("KvState::allocate: cudaMalloc(recurrent_arena) failed: ") + cudaGetErrorString(err)));
        }
        const cudaError_t zerr = cudaMemset(d_recurrent_arena_, 0, recurrent_bytes_);
        if (zerr != cudaSuccess) {
            return fail_cleanup(Status::error(
                std::string("KvState::allocate: cudaMemset(recurrent_arena) failed: ") + cudaGetErrorString(zerr)));
        }
    }

    bind_layer_ptrs(d_kv_arena_, kv_q8_layer_elems_, off_q8_k, kv_q8_k_ptrs_);
    bind_layer_ptrs(d_kv_arena_, kv_q8_layer_elems_, off_q8_v, kv_q8_v_ptrs_);
    bind_layer_ptrs(d_kv_arena_, kv_scale_layer_elems_, off_sc_k, kv_scale_k_ptrs_);
    bind_layer_ptrs(d_kv_arena_, kv_scale_layer_elems_, off_sc_v, kv_scale_v_ptrs_);
    bind_layer_ptrs(d_kv_arena_, ix_raw_layer_elems_, off_ix_raw, ix_raw_k_ptrs_);
    bind_layer_ptrs(d_kv_arena_, ix_pool_layer_elems_, off_ix_pool, ix_pool_k_ptrs_);
    bind_layer_ptrs(d_recurrent_arena_, delta_state_layer_elems_, off_ds, delta_state_ptrs_);
    bind_layer_ptrs(d_recurrent_arena_, delta_conv_layer_elems_, off_dc, delta_conv_ptrs_);
    ple_conv_ptr_ = (d_recurrent_arena_ != nullptr && ple_conv_elems_ > 0 && !off_ple.empty())
                        ? reinterpret_cast<float*>(static_cast<uint8_t*>(d_recurrent_arena_) + off_ple[0])
                        : nullptr;

    // Automatic checkpoint placement: GPU only when post-alloc free VRAM >= 128 MiB + WDDM reserve.
    if (recurrent_bytes_ > 0) {
        bool use_gpu = false;
        if (!force_host_checkpoint) {
            size_t free_vram = 0;
            size_t total_vram = 0;
            if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess &&
                free_vram >= kMinGpuCheckpointHeadroom + kWddmReserveBytes &&
                free_vram - kWddmReserveBytes >= recurrent_bytes_) {
                if (cudaMalloc(&d_checkpoint_, recurrent_bytes_) == cudaSuccess) {
                    use_gpu = true;
                } else {
                    (void)cudaGetLastError();
                    d_checkpoint_ = nullptr;
                }
            }
        }
        gpu_checkpoint_ = use_gpu;

        if (!gpu_checkpoint_) {
            if (recurrent_bytes_ <= kMaxPinnedCheckpointBytes) {
                const cudaError_t herr = cudaHostAlloc(&h_checkpoint_, recurrent_bytes_, cudaHostAllocDefault);
                if (herr != cudaSuccess) {
                    return fail_cleanup(Status::error(
                        std::string("KvState::allocate: cudaHostAlloc(checkpoint) failed: ") +
                        cudaGetErrorString(herr)));
                }
                host_pinned_bytes_allocated_ = recurrent_bytes_;
            } else {
                h_pageable_checkpoint_.resize(recurrent_bytes_);
                const cudaError_t herr =
                    cudaHostAlloc(&h_checkpoint_, kMaxPinnedCheckpointBytes, cudaHostAllocDefault);
                if (herr != cudaSuccess) {
                    return fail_cleanup(Status::error(
                        std::string("KvState::allocate: cudaHostAlloc(staging) failed: ") +
                        cudaGetErrorString(herr)));
                }
                host_pinned_bytes_allocated_ = kMaxPinnedCheckpointBytes;
            }
        }
    }

    gpu_bytes_allocated_ = kv_arena_bytes_ + recurrent_bytes_ + (gpu_checkpoint_ ? recurrent_bytes_ : 0ULL);

    ix_valid_blocks.assign(static_cast<size_t>(n_attn_total_), 0);
    ckpt_ix_valid_blocks_.assign(static_cast<size_t>(n_attn_total_), 0);
    pos = 0;
    ple_prev[0] = -1;
    ple_prev[1] = -1;
    mtp_pos = 0;
    has_checkpoint_ = false;
    allocated_ = true;

    return Status::ok();
}

Status KvState::reset(cudaStream_t s) {
    if (!allocated_) {
        return Status::error("KvState::reset: state not allocated");
    }
    if (kv_arena_bytes_ > 0) {
        Q4_CUDA_CHECK(cudaMemsetAsync(d_kv_arena_, 0, kv_arena_bytes_, s));
    }
    if (recurrent_bytes_ > 0) {
        Q4_CUDA_CHECK(cudaMemsetAsync(d_recurrent_arena_, 0, recurrent_bytes_, s));
    }
    pos = 0;
    ple_prev[0] = -1;
    ple_prev[1] = -1;
    mtp_pos = 0;
    std::fill(ix_valid_blocks.begin(), ix_valid_blocks.end(), 0);
    return Status::ok();
}

Status KvState::save_checkpoint(cudaStream_t s) {
    if (!allocated_) {
        return Status::error("KvState::save_checkpoint: state not allocated");
    }

    if (recurrent_bytes_ > 0) {
        if (gpu_checkpoint_) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                d_checkpoint_, d_recurrent_arena_, recurrent_bytes_, cudaMemcpyDeviceToDevice, s));
        } else if (h_pageable_checkpoint_.empty()) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                h_checkpoint_, d_recurrent_arena_, recurrent_bytes_, cudaMemcpyDeviceToHost, s));
        } else {
            const auto* src = static_cast<const uint8_t*>(d_recurrent_arena_);
            for (size_t off = 0; off < recurrent_bytes_; off += kMaxPinnedCheckpointBytes) {
                const size_t chunk = (std::min)(kMaxPinnedCheckpointBytes, recurrent_bytes_ - off);
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    h_checkpoint_, src + off, chunk, cudaMemcpyDeviceToHost, s));
                Q4_CUDA_CHECK(cudaStreamSynchronize(s));
                std::memcpy(h_pageable_checkpoint_.data() + off, h_checkpoint_, chunk);
            }
        }
    }

    ckpt_pos_ = pos;
    ckpt_ple_prev_[0] = ple_prev[0];
    ckpt_ple_prev_[1] = ple_prev[1];
    ckpt_mtp_pos_ = mtp_pos;
    ckpt_ix_valid_blocks_ = ix_valid_blocks;
    has_checkpoint_ = true;
    return Status::ok();
}

Status KvState::restore_checkpoint(cudaStream_t s) {
    if (!allocated_) {
        return Status::error("KvState::restore_checkpoint: state not allocated");
    }
    if (!has_checkpoint_) {
        return Status::error("KvState::restore_checkpoint: no checkpoint saved");
    }

    if (recurrent_bytes_ > 0) {
        if (gpu_checkpoint_) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                d_recurrent_arena_, d_checkpoint_, recurrent_bytes_, cudaMemcpyDeviceToDevice, s));
        } else if (h_pageable_checkpoint_.empty()) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                d_recurrent_arena_, h_checkpoint_, recurrent_bytes_, cudaMemcpyHostToDevice, s));
        } else {
            auto* dst = static_cast<uint8_t*>(d_recurrent_arena_);
            for (size_t off = 0; off < recurrent_bytes_; off += kMaxPinnedCheckpointBytes) {
                const size_t chunk = (std::min)(kMaxPinnedCheckpointBytes, recurrent_bytes_ - off);
                std::memcpy(h_checkpoint_, h_pageable_checkpoint_.data() + off, chunk);
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    dst + off, h_checkpoint_, chunk, cudaMemcpyHostToDevice, s));
                Q4_CUDA_CHECK(cudaStreamSynchronize(s));
            }
        }
    }

    pos = ckpt_pos_;
    ple_prev[0] = ckpt_ple_prev_[0];
    ple_prev[1] = ckpt_ple_prev_[1];
    mtp_pos = ckpt_mtp_pos_;
    ix_valid_blocks = ckpt_ix_valid_blocks_;
    return Status::ok();
}

int8_t* KvState::kv_q8_k(int attn_idx) {
    return valid_attn_idx(attn_idx) ? kv_q8_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
float* KvState::kv_scale_k(int attn_idx) {
    return valid_attn_idx(attn_idx) ? kv_scale_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
int8_t* KvState::kv_q8_v(int attn_idx) {
    return valid_attn_idx(attn_idx) ? kv_q8_v_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
float* KvState::kv_scale_v(int attn_idx) {
    return valid_attn_idx(attn_idx) ? kv_scale_v_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
uint16_t* KvState::ix_raw_k(int attn_idx) {
    return valid_attn_idx(attn_idx) ? ix_raw_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
float* KvState::ix_pool_k(int attn_idx) {
    return valid_attn_idx(attn_idx) ? ix_pool_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}

const int8_t* KvState::kv_q8_k(int attn_idx) const {
    return valid_attn_idx(attn_idx) ? kv_q8_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
const float* KvState::kv_scale_k(int attn_idx) const {
    return valid_attn_idx(attn_idx) ? kv_scale_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
const int8_t* KvState::kv_q8_v(int attn_idx) const {
    return valid_attn_idx(attn_idx) ? kv_q8_v_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
const float* KvState::kv_scale_v(int attn_idx) const {
    return valid_attn_idx(attn_idx) ? kv_scale_v_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
const uint16_t* KvState::ix_raw_k(int attn_idx) const {
    return valid_attn_idx(attn_idx) ? ix_raw_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}
const float* KvState::ix_pool_k(int attn_idx) const {
    return valid_attn_idx(attn_idx) ? ix_pool_k_ptrs_[static_cast<size_t>(attn_idx)] : nullptr;
}

int8_t* KvState::mtp_kv_q8_k() {
    return has_mtp_kv_ ? kv_q8_k(n_attn_trunk_) : nullptr;
}
float* KvState::mtp_kv_scale_k() {
    return has_mtp_kv_ ? kv_scale_k(n_attn_trunk_) : nullptr;
}
int8_t* KvState::mtp_kv_q8_v() {
    return has_mtp_kv_ ? kv_q8_v(n_attn_trunk_) : nullptr;
}
float* KvState::mtp_kv_scale_v() {
    return has_mtp_kv_ ? kv_scale_v(n_attn_trunk_) : nullptr;
}
uint16_t* KvState::mtp_ix_raw_k() {
    return has_mtp_kv_ ? ix_raw_k(n_attn_trunk_) : nullptr;
}
float* KvState::mtp_ix_pool_k() {
    return has_mtp_kv_ ? ix_pool_k(n_attn_trunk_) : nullptr;
}

float* KvState::delta_state(int delta_idx) {
    return valid_delta_idx(delta_idx) ? delta_state_ptrs_[static_cast<size_t>(delta_idx)] : nullptr;
}
float* KvState::delta_conv(int delta_idx) {
    return valid_delta_idx(delta_idx) ? delta_conv_ptrs_[static_cast<size_t>(delta_idx)] : nullptr;
}
const float* KvState::delta_state(int delta_idx) const {
    return valid_delta_idx(delta_idx) ? delta_state_ptrs_[static_cast<size_t>(delta_idx)] : nullptr;
}
const float* KvState::delta_conv(int delta_idx) const {
    return valid_delta_idx(delta_idx) ? delta_conv_ptrs_[static_cast<size_t>(delta_idx)] : nullptr;
}

float* KvState::ple_conv() {
    return allocated_ ? ple_conv_ptr_ : nullptr;
}
const float* KvState::ple_conv() const {
    return allocated_ ? ple_conv_ptr_ : nullptr;
}

} // namespace q4
