#include "model/mtp_drafter.h"

#include "core/profiler.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "kernels/cpu/moe_cpu.h"
#include "kernels/cuda/attention_cuda.cuh"
#include "kernels/cuda/cuda_utils.cuh"
#include "kernels/cuda/hc_ple_cuda.cuh"
#include "kernels/cuda/moe_cuda.cuh"
#include "kernels/cuda/quant_cuda.cuh"
#include "memory/expert_cache.h"
#include "memory/nvme_store.h"
#include "memory/vram_budget.h"
#include "model/kv_state.h"
#include "model/qwen4_graph.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <vector>

namespace q4 {
namespace {

constexpr size_t kAlignBytes = 256ULL;
constexpr size_t kMailboxMinBytes = 64ULL * 1024ULL;

size_t align_up_sz(size_t val, size_t align) {
    return (val + align - 1ULL) / align * align;
}

template <typename T>
void bind_weight_ptr(void* base, size_t offset, const T*& out) {
    out = reinterpret_cast<const T*>(static_cast<const uint8_t*>(base) + offset);
}

template <typename T>
T* carve_scratch(uint8_t* base, size_t count, size_t& cursor) {
    T* ptr = (base != nullptr && count > 0)
                 ? reinterpret_cast<T*>(base + cursor)
                 : nullptr;
    cursor += align_up_sz(count * sizeof(T), kAlignBytes);
    return ptr;
}

struct TensorLoadSpec {
    std::string name;
    const void** out_void_ptr = nullptr;
    const float** out_f32_ptr = nullptr;
    GGMLType* out_type = nullptr;
    bool convert_to_f32 = false;
    const TensorDesc* desc = nullptr;
    size_t vram_offset = 0;
    size_t vram_bytes = 0;
};

Status convert_tensor_to_f32(const TensorDesc& desc,
                             const uint8_t* src,
                             std::vector<float>& dst) {
    size_t elem_count = 1;
    for (uint32_t d = 0; d < desc.n_dims; ++d) {
        elem_count *= static_cast<size_t>(desc.dims[d]);
    }
    dst.resize(elem_count);
    if (desc.type == GGMLType::F32) {
        std::memcpy(dst.data(), src, elem_count * sizeof(float));
        return Status::ok();
    }
    if (desc.type == GGMLType::F16) {
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < elem_count; ++i) {
            dst[i] = fp16_to_fp32(h[i]);
        }
        return Status::ok();
    }
    if (desc.type == GGMLType::BF16) {
        const auto* h = reinterpret_cast<const uint16_t*>(src);
        for (size_t i = 0; i < elem_count; ++i) {
            dst[i] = bf16_to_fp32(h[i]);
        }
        return Status::ok();
    }
    return Status::error("MtpDrafter: unsupported F32 conversion type for tensor " + desc.name);
}

void run_shared_expert(const float* d_h,
                       const float* d_gate_inp_shexp,
                       GGMLType t_sh,
                       const void* d_gate,
                       const void* d_up,
                       const void* d_down,
                       float* d_out,
                       float* d_scratch_ff,
                       int D,
                       int ff_sh,
                       cudaStream_t s) {
    cuda::moe_shared_expert(d_h, d_gate_inp_shexp, t_sh,
                            d_gate, d_up, d_down, d_out, d_scratch_ff,
                            1, D, ff_sh, s);
}

int32_t sample_residual_token(Sampler& sampler,
                              const std::vector<float>& p_target,
                              const std::vector<float>& q_draft) {
    const size_t n = p_target.size();
    std::vector<float> residual(n, 0.0f);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float diff = p_target[i] - q_draft[i];
        if (diff > 0.0f) {
            residual[i] = diff;
            sum += static_cast<double>(diff);
        }
    }
    if (sum <= 0.0) {
        return sampler.sample_from_probs(p_target);
    }
    return sampler.sample_from_probs(residual);
}

} // namespace

MtpDrafter::~MtpDrafter() {
    unload();
}

void MtpDrafter::unload() {
    if (d_scratch_ != nullptr) {
        (void)cudaFree(d_scratch_);
        d_scratch_ = nullptr;
    }
    if (d_weights_ != nullptr) {
        (void)cudaFree(d_weights_);
        d_weights_ = nullptr;
    }
    if (h_fallback_mailbox_ != nullptr) {
        (void)cudaFreeHost(h_fallback_mailbox_);
        h_fallback_mailbox_ = nullptr;
    }

    w_ = Blk40Weights{};
    d_emb_ = nullptr;
    d_enorm_ = nullptr;
    d_h_in_ = nullptr;
    d_hnorm_ = nullptr;
    d_eh_in_ = nullptr;
    d_res_hc_ = nullptr;
    d_step_hidden_ = nullptr;
    d_xn_ = nullptr;
    d_lo_inj_ = nullptr;
    d_inj_raw_ = nullptr;
    d_inj_ = nullptr;
    d_gate_ = nullptr;
    d_h_ = nullptr;
    d_q_gated_ = nullptr;
    d_k_ = nullptr;
    d_v_ = nullptr;
    d_ix_q_ = nullptr;
    d_ix_k_ = nullptr;
    d_sel_pos_ = nullptr;
    d_sel_cnt_ = nullptr;
    d_attn_out_ = nullptr;
    d_block_out_ = nullptr;
    d_moe_out_ = nullptr;
    d_cpu_moe_out_ = nullptr;
    d_scratch_ff_ = nullptr;
    d_ids_ = nullptr;
    d_weights_top_ = nullptr;

    router_pack_ids_off_ = 0;
    router_pack_h_off_ = 0;
    mailbox_cpu_out_off_ = 0;

    vram_views_.clear();
    vram_weights_.clear();
    miss_ids_.clear();
    miss_weights_.clear();
    host_emb_.clear();
    draft_logits_.clear();
    verify_logits_.clear();
    verify_hidden_.clear();
    readvance_logits_.clear();
    readvance_hidden_.clear();

    vram_bytes_ = 0;
    ready_ = false;
}

Status MtpDrafter::load(Qwen4Model& model) {
    unload();

    const Qwen4Config& cfg = model.config();
    const MemoryPlan& plan = model.memory_plan();
    if (!cfg.has_mtp || !plan.mtp_dense_on_gpu || !model.kv_state().has_mtp_kv()) {
        ready_ = false;
        return Status::ok();
    }
    if (!model.store().is_open()) {
        return Status::error("MtpDrafter::load: model NvmeStore is not open");
    }

    mtp_layer_idx_ = cfg.n_layers;
    const std::string p = "blk." + std::to_string(mtp_layer_idx_) + ".";
    const GGUFReader& r = model.gguf();

    std::vector<TensorLoadSpec> specs;
    specs.reserve(32);
    Status spec_st = Status::ok();

    auto add_tensor = [&](const std::string& name,
                          const void** void_out,
                          const float** f32_out,
                          GGMLType* type_out,
                          bool convert_f32) {
        if (!spec_st.is_ok()) {
            return;
        }
        const TensorDesc* t = r.find_tensor(name);
        if (t == nullptr) {
            spec_st = Status::error("MtpDrafter::load: missing tensor " + name);
            return;
        }
        specs.push_back({name, void_out, f32_out, type_out, convert_f32, t, 0, 0});
    };

    auto add_hc_mix = [&](const std::string& base_name,
                          bool expect_inject,
                          HcMixWeights& hw) {
        if (!spec_st.is_ok()) {
            return;
        }
        auto require_desc = [&](const std::string& name) -> const TensorDesc* {
            const TensorDesc* t = r.find_tensor(name);
            if (t == nullptr) {
                spec_st = Status::error("MtpDrafter::load: missing tensor " + name);
            }
            return t;
        };
        const TensorDesc* t_norm = require_desc(p + base_name + "_norm.weight");
        const TensorDesc* t_up = require_desc(p + base_name + "_up.weight");
        if (!spec_st.is_ok()) {
            return;
        }
        specs.push_back({t_norm->name, nullptr, &hw.norm, nullptr, true, t_norm, 0, 0});
        specs.push_back({t_up->name, &hw.up, nullptr, &hw.t_up, false, t_up, 0, 0});
        hw.has_inject = expect_inject;

        if (expect_inject) {
            const TensorDesc* t_di = r.find_tensor(p + base_name + "_down_inject.weight");
            if (t_di != nullptr) {
                specs.push_back({t_di->name, &hw.down_inject, nullptr, &hw.t_down_inject, false, t_di, 0, 0});
            } else {
                const TensorDesc* t_d = require_desc(p + base_name + "_down.weight");
                const TensorDesc* t_i = require_desc(p + base_name + "_inject.weight");
                if (!spec_st.is_ok()) {
                    return;
                }
                specs.push_back({t_d->name, &hw.down, nullptr, &hw.t_down, false, t_d, 0, 0});
                specs.push_back({t_i->name, &hw.inject, nullptr, &hw.t_inject, false, t_i, 0, 0});
            }
        } else {
            const TensorDesc* t_d = require_desc(p + base_name + "_down.weight");
            if (!spec_st.is_ok()) {
                return;
            }
            specs.push_back({t_d->name, &hw.down, nullptr, &hw.t_down, false, t_d, 0, 0});
        }
    };

    add_tensor(p + "nextn.enorm.weight", nullptr, &w_.nextn_enorm, nullptr, true);
    add_tensor(p + "nextn.hnorm.weight", nullptr, &w_.nextn_hnorm, nullptr, true);
    add_tensor(p + "nextn.eh_proj.weight", &w_.nextn_eh_proj, nullptr, &w_.t_eh_proj, false);
    add_hc_mix("nextn.hc_head", false, w_.hc_head);

    add_hc_mix("hc_attn", true, w_.hc_attn);
    add_tensor(p + "attn_q.weight", &w_.attn_q, nullptr, &w_.t_attn_q, false);
    add_tensor(p + "attn_k.weight", &w_.attn_k, nullptr, &w_.t_attn_k, false);
    add_tensor(p + "attn_v.weight", &w_.attn_v, nullptr, &w_.t_attn_v, false);
    add_tensor(p + "attn_output.weight", &w_.attn_output, nullptr, &w_.t_attn_output, false);
    add_tensor(p + "attn_q_norm.weight", nullptr, &w_.attn_q_norm, nullptr, true);
    add_tensor(p + "attn_k_norm.weight", nullptr, &w_.attn_k_norm, nullptr, true);

    add_tensor(p + "indexer.q_proj.weight", &w_.ix_q_proj, nullptr, &w_.t_ix_q_proj, false);
    add_tensor(p + "indexer.k_proj.weight", &w_.ix_k_proj, nullptr, &w_.t_ix_k_proj, false);
    add_tensor(p + "indexer.q_norm.weight", nullptr, &w_.ix_q_norm, nullptr, true);
    add_tensor(p + "indexer.k_norm.weight", nullptr, &w_.ix_k_norm, nullptr, true);

    add_hc_mix("hc_ffn", true, w_.hc_ffn);
    add_tensor(p + "ffn_gate_inp.weight", nullptr, &w_.ffn_gate_inp, nullptr, true);
    add_tensor(p + "ffn_gate_inp_shexp.weight", nullptr, &w_.ffn_gate_inp_shexp, nullptr, true);
    add_tensor(p + "ffn_gate_shexp.weight", &w_.ffn_gate_shexp, nullptr, &w_.t_gate_shexp, false);
    add_tensor(p + "ffn_up_shexp.weight", &w_.ffn_up_shexp, nullptr, &w_.t_up_shexp, false);
    add_tensor(p + "ffn_down_shexp.weight", &w_.ffn_down_shexp, nullptr, &w_.t_down_shexp, false);

    if (!spec_st.is_ok()) {
        unload();
        return spec_st;
    }
    if (w_.t_gate_shexp != w_.t_up_shexp || w_.t_up_shexp != w_.t_down_shexp) {
        unload();
        return Status::error("MtpDrafter::load: heterogeneous shared expert quant types are unsupported");
    }

    size_t total_weight_bytes = 0;
    size_t max_raw_bytes = 0;
    for (TensorLoadSpec& sp : specs) {
        sp.vram_offset = total_weight_bytes;
        if (sp.convert_to_f32) {
            size_t elems = 1;
            for (uint32_t d = 0; d < sp.desc->n_dims; ++d) {
                elems *= static_cast<size_t>(sp.desc->dims[d]);
            }
            sp.vram_bytes = elems * sizeof(float);
        } else {
            sp.vram_bytes = static_cast<size_t>(sp.desc->n_bytes);
        }
        max_raw_bytes = (std::max)(max_raw_bytes, static_cast<size_t>(sp.desc->n_bytes));
        total_weight_bytes += align_up_sz(sp.vram_bytes, kAlignBytes);
    }

    const cudaError_t w_err = cudaMalloc(&d_weights_, total_weight_bytes);
    if (w_err != cudaSuccess) {
        unload();
        return Status::error(std::string("MtpDrafter::load: cudaMalloc weights failed: ") +
                             cudaGetErrorString(w_err));
    }

    std::vector<uint8_t> raw_staging(max_raw_bytes);
    std::vector<float> f32_staging;

    for (const TensorLoadSpec& sp : specs) {
        const size_t raw_bytes = static_cast<size_t>(sp.desc->n_bytes);
        Status rst = model.store().read_sync(sp.desc->file_offset, raw_bytes, raw_staging.data());
        if (!rst.is_ok()) {
            unload();
            return rst;
        }
        const void* src_ptr = raw_staging.data();
        if (sp.convert_to_f32) {
            Status cst = convert_tensor_to_f32(*sp.desc, raw_staging.data(), f32_staging);
            if (!cst.is_ok()) {
                unload();
                return cst;
            }
            src_ptr = f32_staging.data();
        }
        const cudaError_t cpy_err = cudaMemcpy(
            static_cast<uint8_t*>(d_weights_) + sp.vram_offset,
            src_ptr,
            sp.vram_bytes,
            cudaMemcpyHostToDevice);
        if (cpy_err != cudaSuccess) {
            unload();
            return Status::error(std::string("MtpDrafter::load: cudaMemcpy failed for ") +
                                 sp.name + ": " + cudaGetErrorString(cpy_err));
        }

        if (sp.out_void_ptr != nullptr) {
            bind_weight_ptr(d_weights_, sp.vram_offset, *sp.out_void_ptr);
        }
        if (sp.out_f32_ptr != nullptr) {
            bind_weight_ptr(d_weights_, sp.vram_offset, *sp.out_f32_ptr);
        }
        if (sp.out_type != nullptr) {
            *sp.out_type = sp.desc->type;
        }
    }

    // Carve single contiguous GPU scratch buffer for blk.40 execution.
    const size_t D = static_cast<size_t>(cfg.dim);
    const size_t hc = static_cast<size_t>(cfg.hc);
    const size_t hc_dim = hc * D;
    const size_t hc_lr = static_cast<size_t>(cfg.hc_lr);
    const size_t q_gated_dim = static_cast<size_t>(cfg.n_head) * 2ULL * static_cast<size_t>(cfg.head_dim);
    const size_t kv_dim = static_cast<size_t>(cfg.n_kv_head) * static_cast<size_t>(cfg.head_dim);
    const size_t attn_out_dim = static_cast<size_t>(cfg.n_head) * static_cast<size_t>(cfg.head_dim);
    const size_t ix_q_dim = static_cast<size_t>(cfg.idx_heads) * static_cast<size_t>(cfg.idx_dim);
    const size_t ix_k_dim = static_cast<size_t>(cfg.idx_dim);
    const size_t qsa_sel_stride = static_cast<size_t>(cfg.qsa_topk + cfg.qsa_kpool);
    const size_t ff_max = static_cast<size_t>((std::max)(cfg.ff_exp, cfg.ff_shexp));
    const size_t top_k_u = static_cast<size_t>(cfg.n_expert_used);

    const size_t pack_w_bytes = align_up_sz(top_k_u * sizeof(float), kAlignBytes);
    const size_t pack_ids_bytes = align_up_sz(top_k_u * sizeof(uint16_t), kAlignBytes);
    router_pack_ids_off_ = pack_w_bytes;
    router_pack_h_off_ = pack_w_bytes + pack_ids_bytes;
    mailbox_cpu_out_off_ = router_pack_h_off_ + align_up_sz(D * sizeof(float), kAlignBytes);

    auto layout_scratch = [&](uint8_t* base) -> size_t {
        size_t cur = 0;
        d_emb_ = carve_scratch<float>(base, D, cur);
        d_enorm_ = carve_scratch<float>(base, D, cur);
        d_h_in_ = carve_scratch<float>(base, hc_dim, cur);
        d_hnorm_ = carve_scratch<float>(base, hc_dim, cur);
        d_eh_in_ = carve_scratch<float>(base, hc * 2ULL * D, cur);
        d_res_hc_ = carve_scratch<float>(base, hc_dim, cur);
        d_step_hidden_ = carve_scratch<float>(base, hc_dim, cur);
        d_xn_ = carve_scratch<float>(base, hc_dim, cur);
        d_lo_inj_ = carve_scratch<float>(base, hc_lr + hc, cur);
        d_inj_raw_ = carve_scratch<float>(base, hc, cur);
        d_inj_ = carve_scratch<float>(base, hc, cur);
        d_gate_ = carve_scratch<float>(base, hc_dim, cur);
        // Contiguous router D2H pack: [d_weights_top_ | d_ids_ | d_h_].
        d_weights_top_ = carve_scratch<float>(base, top_k_u, cur);
        d_ids_ = carve_scratch<uint16_t>(base, top_k_u, cur);
        d_h_ = carve_scratch<float>(base, D, cur);
        d_q_gated_ = carve_scratch<float>(base, q_gated_dim, cur);
        d_k_ = carve_scratch<float>(base, kv_dim, cur);
        d_v_ = carve_scratch<float>(base, kv_dim, cur);
        d_ix_q_ = carve_scratch<float>(base, ix_q_dim, cur);
        d_ix_k_ = carve_scratch<float>(base, ix_k_dim, cur);
        d_sel_pos_ = carve_scratch<int32_t>(base, qsa_sel_stride, cur);
        d_sel_cnt_ = carve_scratch<int32_t>(base, 1, cur);
        d_attn_out_ = carve_scratch<float>(base, attn_out_dim, cur);
        d_block_out_ = carve_scratch<float>(base, D, cur);
        d_moe_out_ = carve_scratch<float>(base, D, cur);
        d_cpu_moe_out_ = carve_scratch<float>(base, D, cur);
        d_scratch_ff_ = carve_scratch<float>(base, 2ULL * ff_max, cur);
        return cur;
    };

    const size_t total_scratch_bytes = layout_scratch(nullptr);
    const cudaError_t s_err = cudaMalloc(&d_scratch_, total_scratch_bytes);
    if (s_err != cudaSuccess) {
        unload();
        return Status::error(std::string("MtpDrafter::load: cudaMalloc scratch failed: ") +
                             cudaGetErrorString(s_err));
    }
    const cudaError_t z_err = cudaMemset(d_scratch_, 0, total_scratch_bytes);
    if (z_err != cudaSuccess) {
        unload();
        return Status::error(std::string("MtpDrafter::load: cudaMemset scratch failed: ") +
                             cudaGetErrorString(z_err));
    }
    (void)layout_scratch(static_cast<uint8_t*>(d_scratch_));

    if (model.cuda_ctx().pinned_mailbox == nullptr ||
        model.cuda_ctx().pinned_mailbox_bytes < kMailboxMinBytes) {
        const cudaError_t m_err = cudaHostAlloc(&h_fallback_mailbox_, kMailboxMinBytes, cudaHostAllocDefault);
        if (m_err != cudaSuccess) {
            unload();
            return Status::error(std::string("MtpDrafter::load: cudaHostAlloc mailbox failed: ") +
                                 cudaGetErrorString(m_err));
        }
    }

    vram_views_.reserve(top_k_u);
    vram_weights_.reserve(top_k_u);
    miss_ids_.reserve(top_k_u);
    miss_weights_.reserve(top_k_u);
    host_emb_.resize(D);
    draft_logits_.resize(static_cast<size_t>(cfg.vocab_size));
    verify_logits_.resize(3ULL * static_cast<size_t>(cfg.vocab_size));
    verify_hidden_.resize(3ULL * hc_dim);
    readvance_logits_.resize(2ULL * static_cast<size_t>(cfg.vocab_size));
    readvance_hidden_.resize(2ULL * hc_dim);

    vram_bytes_ = total_weight_bytes + total_scratch_bytes;
    stats_ = MtpStats{};
    ready_ = true;
    return Status::ok();
}

Status MtpDrafter::run_hc_mix(const HcMixWeights& w,
                              const float* d_res_in,
                              float* d_h_out,
                              float* d_inj_out,
                              int hc,
                              int D,
                              int hc_lr,
                              float eps,
                              cudaStream_t s) {
    const int hc_dim = hc * D;
    cuda::hc_rmsnorm_streams(d_res_in, w.norm, d_xn_, 1, hc, D, eps, s);

    if (w.has_inject) {
        if (w.down_inject != nullptr) {
            const int dw = hc_lr + hc;
            cuda::gemv(w.t_down_inject, w.down_inject, dw, hc_dim, d_xn_, d_lo_inj_, 1, s);
            cuda::hc_silu_split_inject(d_lo_inj_, d_inj_out, 1, hc, hc_lr, dw, s);
        } else {
            cuda::gemv(w.t_down, w.down, hc_lr, hc_dim, d_xn_, d_lo_inj_, 1, s);
            cuda::hc_silu_split_inject(d_lo_inj_, nullptr, 1, hc, hc_lr, hc_lr, s);
            cuda::gemv(w.t_inject, w.inject, hc, hc_dim, d_xn_, d_inj_raw_, 1, s);
            cuda::hc_silu_split_inject(d_inj_raw_, d_inj_out, 1, hc, 0, hc, s);
        }
    } else {
        cuda::gemv(w.t_down, w.down, hc_lr, hc_dim, d_xn_, d_lo_inj_, 1, s);
        cuda::hc_silu_split_inject(d_lo_inj_, nullptr, 1, hc, hc_lr, hc_lr, s);
    }

    cuda::gemv(w.t_up, w.up, hc_dim, hc_lr, d_lo_inj_, d_gate_, 1, s);
    cuda::hc_gated_mean(d_xn_, d_gate_, d_h_out, 1, hc, D, s);
    return Status::ok();
}

Status MtpDrafter::run_blk40_token(Qwen4Model& model,
                                   int32_t token,
                                   const float* h_host_8192,
                                   const float* d_hidden_8192,
                                   int mtp_pos,
                                   bool kv_only,
                                   float* out_logits_host,
                                   cudaStream_t s) {
    const Qwen4Config& cfg = model.config();
    KvState& kv = model.kv_state();
    const int D = cfg.dim;
    const int hc = cfg.hc;
    const int hc_dim = hc * D;
    const int hc_lr = cfg.hc_lr;
    const float eps = cfg.eps;

    if (mtp_pos < 0 || mtp_pos >= kv.max_ctx()) {
        return Status::error("MtpDrafter: mtp_pos out of KvState bounds");
    }

    // 1. Token embedding + pre-projection RMSNorms + [e_norm | h_norm[sh]] -> eh_proj
    Status st = model.lookup_token_embedding(token, host_emb_.data());
    if (!st.is_ok()) {
        return st;
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_emb_, host_emb_.data(),
                                  static_cast<size_t>(D) * sizeof(float),
                                  cudaMemcpyHostToDevice, s));

    const float* d_h_src = d_hidden_8192;
    if (d_h_src == nullptr) {
        if (h_host_8192 == nullptr) {
            return Status::error("MtpDrafter: null hidden input");
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_h_in_, h_host_8192,
                                      static_cast<size_t>(hc_dim) * sizeof(float),
                                      cudaMemcpyHostToDevice, s));
        d_h_src = d_h_in_;
    }

    cuda::hc_rmsnorm_streams(d_emb_, w_.nextn_enorm, d_enorm_, 1, 1, D, eps, s);
    cuda::hc_rmsnorm_streams(d_h_src, w_.nextn_hnorm, d_hnorm_, 1, 1, hc_dim, eps, s);

    for (int sh = 0; sh < hc; ++sh) {
        float* row_dst = d_eh_in_ + static_cast<size_t>(sh) * static_cast<size_t>(2 * D);
        Q4_CUDA_CHECK(cudaMemcpyAsync(row_dst, d_enorm_,
                                      static_cast<size_t>(D) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s));
        Q4_CUDA_CHECK(cudaMemcpyAsync(row_dst + D, d_hnorm_ + static_cast<size_t>(sh) * static_cast<size_t>(D),
                                      static_cast<size_t>(D) * sizeof(float),
                                      cudaMemcpyDeviceToDevice, s));
    }
    cuda::gemv(w_.t_eh_proj, w_.nextn_eh_proj, D, 2 * D, d_eh_in_, d_res_hc_, hc, s);

    // 2. Pre-attention HC mixer
    st = run_hc_mix(w_.hc_attn, d_res_hc_, d_h_, d_inj_, hc, D, hc_lr, eps, s);
    if (!st.is_ok()) {
        return st;
    }

    // 3. Sparse Attention + QSA Indexer
    const int q_gated_dim = cfg.n_head * 2 * cfg.head_dim;
    const int kv_dim = cfg.n_kv_head * cfg.head_dim;
    if (!kv_only) {
        cuda::gemv(w_.t_attn_q, w_.attn_q, q_gated_dim, D, d_h_, d_q_gated_, 1, s);
    }
    cuda::gemv(w_.t_attn_k, w_.attn_k, kv_dim, D, d_h_, d_k_, 1, s);
    cuda::gemv(w_.t_attn_v, w_.attn_v, kv_dim, D, d_h_, d_v_, 1, s);

    cuda::qk_norm_rope_kv_quant(
        d_q_gated_, d_k_, d_v_, w_.attn_q_norm, w_.attn_k_norm,
        kv.mtp_kv_q8_k(), kv.mtp_kv_scale_k(),
        kv.mtp_kv_q8_v(), kv.mtp_kv_scale_v(),
        1, mtp_pos, cfg.n_head, cfg.n_kv_head, cfg.head_dim, cfg.n_rot,
        cfg.rope_theta, eps, s);

    if (!kv_only) {
        cuda::gemv(w_.t_ix_q_proj, w_.ix_q_proj, cfg.idx_heads * cfg.idx_dim, D, d_h_, d_ix_q_, 1, s);
    }
    cuda::gemv(w_.t_ix_k_proj, w_.ix_k_proj, cfg.idx_dim, D, d_h_, d_ix_k_, 1, s);
    cuda::qsa_indexer_select(
        d_ix_q_, d_ix_k_, w_.ix_q_norm, w_.ix_k_norm,
        kv.mtp_ix_raw_k(), kv.mtp_ix_pool_k(),
        d_sel_pos_, d_sel_cnt_,
        1, mtp_pos, kv.max_ctx(), cfg.idx_heads, cfg.idx_dim,
        cfg.qsa_kpool, cfg.qsa_topk, cfg.n_rot, cfg.rope_theta, eps, s);

    if (kv_only) {
        return Status::ok();
    }

    const int attn_out_dim = cfg.n_head * cfg.head_dim;
    cuda::gqa_sparse_attention_gated(
        d_q_gated_,
        kv.mtp_kv_q8_k(), kv.mtp_kv_scale_k(),
        kv.mtp_kv_q8_v(), kv.mtp_kv_scale_v(),
        d_sel_pos_, d_sel_cnt_,
        d_attn_out_,
        1, mtp_pos, cfg.n_head, cfg.n_kv_head, cfg.head_dim,
        cfg.qsa_topk + cfg.qsa_kpool, s);
    cuda::gemv(w_.t_attn_output, w_.attn_output, D, attn_out_dim, d_attn_out_, d_block_out_, 1, s);
    cuda::hc_combine_add(d_res_hc_, d_block_out_, d_inj_, 1, hc, D, s);

    // 4. Pre-FFN HC mixer
    st = run_hc_mix(w_.hc_ffn, d_res_hc_, d_h_, d_inj_, hc, D, hc_lr, eps, s);
    if (!st.is_ok()) {
        return st;
    }

    // 5. Concurrent 3-tier MoE on layer = cfg.n_layers (40)
    const int top_k = cfg.n_expert_used;
    cuda::moe_router_top8(d_h_, w_.ffn_gate_inp, d_ids_, d_weights_top_, 1, cfg.n_expert, top_k, s);

    uint8_t* mailbox_base = (h_fallback_mailbox_ != nullptr)
                                ? static_cast<uint8_t*>(h_fallback_mailbox_)
                                : static_cast<uint8_t*>(model.cuda_ctx().pinned_mailbox);
    auto* h_weights = reinterpret_cast<float*>(mailbox_base);
    auto* h_ids = reinterpret_cast<uint16_t*>(mailbox_base + router_pack_ids_off_);
    auto* h_in = reinterpret_cast<float*>(mailbox_base + router_pack_h_off_);
    auto* h_cpu_out = reinterpret_cast<float*>(mailbox_base + mailbox_cpu_out_off_);

    const size_t d2h_bytes = router_pack_h_off_ + static_cast<size_t>(D) * sizeof(float);
    Q4_CUDA_CHECK(cudaMemcpyAsync(mailbox_base, d_weights_top_, d2h_bytes,
                                  cudaMemcpyDeviceToHost, s));
    if (model.cuda_ctx().router_done_event != nullptr) {
        Q4_CUDA_CHECK(cudaEventRecord(model.cuda_ctx().router_done_event, s));
    }

    // Launch GPU shared expert immediately so it overlaps CPU MoE dispatch.
    run_shared_expert(
        d_h_, w_.ffn_gate_inp_shexp,
        w_.t_gate_shexp, w_.ffn_gate_shexp, w_.ffn_up_shexp, w_.ffn_down_shexp,
        d_moe_out_, d_scratch_ff_, D, cfg.ff_shexp, s);

    if (model.cuda_ctx().router_done_event != nullptr) {
        Q4_CUDA_CHECK(cudaEventSynchronize(model.cuda_ctx().router_done_event));
    } else {
        Q4_CUDA_CHECK(cudaStreamSynchronize(s));
    }

    vram_views_.clear();
    vram_weights_.clear();
    miss_ids_.clear();
    miss_weights_.clear();

    ExpertCache& ec = model.expert_cache();
    const uint16_t layer_id = static_cast<uint16_t>(mtp_layer_idx_);
    for (int i = 0; i < top_k; ++i) {
        ExpertView ev;
        if (ec.get_vram_expert(layer_id, h_ids[i], ev)) {
            model.profiler().record_expert_access(1);
            vram_views_.push_back(ev);
            vram_weights_.push_back(h_weights[i]);
        } else {
            miss_ids_.push_back(h_ids[i]);
            miss_weights_.push_back(h_weights[i]);
        }
    }

    if (!vram_views_.empty()) {
        cuda::moe_vram_experts_add(
            d_h_, vram_views_.data(), vram_weights_.data(),
            static_cast<int>(vram_views_.size()),
            d_moe_out_, d_scratch_ff_, D, cfg.ff_exp, s);
    }

    if (!miss_ids_.empty()) {
        st = cpu::moe_run_cpu_experts(
            layer_id, h_in, miss_ids_.data(), miss_weights_.data(),
            static_cast<int>(miss_ids_.size()),
            ec, model.thread_pool(), &model.profiler(),
            h_cpu_out, D, cfg.ff_exp, model.use_cpu_vnni());
        if (!st.is_ok()) {
            return st;
        }
        Q4_CUDA_CHECK(cudaMemcpyAsync(d_cpu_moe_out_, h_cpu_out,
                                      static_cast<size_t>(D) * sizeof(float),
                                      cudaMemcpyHostToDevice, s));
        cuda::vec_add_f32(d_moe_out_, d_cpu_moe_out_, D, s);
    }

    cuda::hc_combine_add(d_res_hc_, d_moe_out_, d_inj_, 1, hc, D, s);

    // Preserve post-blk.40 residual for chained step 2 drafting.
    Q4_CUDA_CHECK(cudaMemcpyAsync(d_step_hidden_, d_res_hc_,
                                  static_cast<size_t>(hc_dim) * sizeof(float),
                                  cudaMemcpyDeviceToDevice, s));

    // 6. Post-blk.40 HC head collapse + shared LM head projection
    st = run_hc_mix(w_.hc_head, d_res_hc_, d_h_, nullptr, hc, D, hc_lr, eps, s);
    if (!st.is_ok()) {
        return st;
    }

    if (out_logits_host != nullptr) {
        st = model.compute_lm_head(d_h_, out_logits_host, s);
        if (!st.is_ok()) {
            return st;
        }
        Q4_CUDA_CHECK(cudaStreamSynchronize(s));
    }
    return Status::ok();
}

Status MtpDrafter::draft_and_verify_step(Qwen4Model& model,
                                         Sampler& sampler,
                                         const SamplingParams& params,
                                         const std::vector<int32_t>& recent_tokens,
                                         int32_t last_token,
                                         const float* last_hidden_8192,
                                         int max_draft,
                                         std::vector<int32_t>& out_accepted_tokens,
                                         float* out_next_hidden_8192,
                                         float* out_next_logits) {
    out_accepted_tokens.clear();
    if (!ready_) {
        return Status::error("MtpDrafter::draft_and_verify_step: drafter is not ready");
    }
    if (last_hidden_8192 == nullptr || out_next_hidden_8192 == nullptr || out_next_logits == nullptr) {
        return Status::error("MtpDrafter::draft_and_verify_step: null input/output pointer");
    }

    const Qwen4Config& cfg = model.config();
    KvState& kv = model.kv_state();
    const int vocab_size = cfg.vocab_size;
    const size_t hc_dim = static_cast<size_t>(cfg.hc) * static_cast<size_t>(cfg.dim);
    cudaStream_t s = model.cuda_ctx().compute_stream;

    const int rem_trunk = kv.max_ctx() - kv.pos;
    if (rem_trunk < 1) {
        return Status::error("MtpDrafter::draft_and_verify_step: context length exceeded");
    }
    const int rem_mtp = kv.max_ctx() - kv.mtp_pos;
    const int clamped_req = std::clamp(max_draft, 0, 2);
    const int max_possible = (std::min)(rem_trunk - 1, rem_mtp - 1);
    const int k = (std::min)(clamped_req, (std::max)(0, max_possible));

    const bool use_penalties =
        ((params.repeat_penalty > 0.0f && params.repeat_penalty != 1.0f) ||
         params.presence_penalty != 0.0f);
    std::vector<int32_t> cur_recent;
    if (use_penalties) {
        cur_recent = recent_tokens;
        cur_recent.push_back(last_token);
    }

    if (k <= 0) {
        Status st = model.forward(&last_token, 1, out_next_logits, out_next_hidden_8192);
        if (!st.is_ok()) {
            return st;
        }
        const int32_t tok = sampler.sample(out_next_logits, vocab_size, cur_recent, params);
        out_accepted_tokens.push_back(tok);
        stats_.verify_steps += 1;
        return Status::ok();
    }

    const int saved_mtp_pos = kv.mtp_pos;
    Status st = kv.save_checkpoint(s);
    if (!st.is_ok()) {
        return st;
    }

    // 1. Draft k candidate tokens using blk.40
    const auto t_draft_start = std::chrono::steady_clock::now();
    const bool greedy = (params.temp <= 0.0f || params.top_k == 1);

    int32_t drafts[2] = {-1, -1};
    std::vector<float> draft_probs[2];
    std::vector<int32_t> draft_recent = cur_recent;

    for (int step = 0; step < k; ++step) {
        const int32_t tok_in = (step == 0) ? last_token : drafts[0];
        const float* h_host = (step == 0) ? last_hidden_8192 : nullptr;
        const float* h_dev = (step == 0) ? nullptr : d_step_hidden_;

        st = run_blk40_token(model, tok_in, h_host, h_dev, saved_mtp_pos + step,
                             false, draft_logits_.data(), s);
        if (!st.is_ok()) {
            return st;
        }
        if (greedy) {
            drafts[step] = sampler.sample(draft_logits_.data(), vocab_size, draft_recent, params);
        } else {
            draft_probs[step] = sampler.compute_probs(draft_logits_.data(), vocab_size, draft_recent, params);
            drafts[step] = sampler.sample_from_probs(draft_probs[step]);
        }
        if (use_penalties) {
            draft_recent.push_back(drafts[step]);
        }
    }
    const auto t_draft_end = std::chrono::steady_clock::now();
    const double draft_ms = std::chrono::duration<double, std::milli>(t_draft_end - t_draft_start).count();
    model.profiler().record_stage(Stage::MTP_DRAFT, draft_ms);

    // 2. Single batched target verification forward pass on [last_token, d_1, ..., d_k]
    int32_t verify_tokens[3] = {last_token, drafts[0], drafts[1]};
    st = model.forward_multi(verify_tokens, 1 + k, verify_logits_.data(), verify_hidden_.data());
    if (!st.is_ok()) {
        return st;
    }

    // 3. Exact greedy or lossless Leviathan stochastic rejection
    int n_accepted = 0;
    int32_t bonus_token = -1;
    std::vector<int32_t> verify_recent = cur_recent;

    for (int i = 0; i < k; ++i) {
        const float* target_logits_i = verify_logits_.data() + static_cast<size_t>(i) * static_cast<size_t>(vocab_size);
        const int32_t d = drafts[i];

        if (greedy) {
            const int32_t target_tok = sampler.sample(target_logits_i, vocab_size, verify_recent, params);
            if (target_tok == d) {
                out_accepted_tokens.push_back(d);
                if (use_penalties) {
                    verify_recent.push_back(d);
                }
                ++n_accepted;
            } else {
                bonus_token = target_tok;
                break;
            }
        } else {
            std::vector<float> p_target = sampler.compute_probs(target_logits_i, vocab_size, verify_recent, params);
            const float p_d = (d >= 0 && d < vocab_size) ? p_target[static_cast<size_t>(d)] : 0.0f;
            const float q_d = (d >= 0 && d < vocab_size) ? draft_probs[i][static_cast<size_t>(d)] : 0.0f;
            const float u = sampler.next_uniform();

            if (q_d > 0.0f && (p_d >= q_d || u * q_d < p_d)) {
                out_accepted_tokens.push_back(d);
                if (use_penalties) {
                    verify_recent.push_back(d);
                }
                ++n_accepted;
            } else {
                bonus_token = sample_residual_token(sampler, p_target, draft_probs[i]);
                break;
            }
        }
    }

    if (n_accepted == k) {
        const float* bonus_logits = verify_logits_.data() + static_cast<size_t>(k) * static_cast<size_t>(vocab_size);
        bonus_token = sampler.sample(bonus_logits, vocab_size, verify_recent, params);
    }

    // 4. Restore KvState and cleanly re-advance accepted prefix if any draft was rejected
    if (n_accepted < k) {
        st = kv.restore_checkpoint(s);
        if (!st.is_ok()) {
            return st;
        }
        Q4_CUDA_CHECK(cudaStreamSynchronize(s));

        const int accepted_len = 1 + n_accepted;
        if (accepted_len == 1) {
            st = model.forward(&last_token, 1, out_next_logits, out_next_hidden_8192);
            if (!st.is_ok()) {
                return st;
            }
            if (greedy) {
                bonus_token = sampler.sample(out_next_logits, vocab_size, cur_recent, params);
            }
        } else {
            st = model.forward_multi(verify_tokens, accepted_len, readvance_logits_.data(), readvance_hidden_.data());
            if (!st.is_ok()) {
                return st;
            }
            const size_t last_idx = static_cast<size_t>(accepted_len - 1);
            std::memcpy(out_next_logits,
                        readvance_logits_.data() + last_idx * static_cast<size_t>(vocab_size),
                        static_cast<size_t>(vocab_size) * sizeof(float));
            std::memcpy(out_next_hidden_8192,
                        readvance_hidden_.data() + last_idx * hc_dim,
                        hc_dim * sizeof(float));
            if (greedy) {
                bonus_token = sampler.sample(out_next_logits, vocab_size, verify_recent, params);
            }
        }
    } else {
        const size_t last_idx = static_cast<size_t>(k);
        std::memcpy(out_next_logits,
                    verify_logits_.data() + last_idx * static_cast<size_t>(vocab_size),
                    static_cast<size_t>(vocab_size) * sizeof(float));
        std::memcpy(out_next_hidden_8192,
                    verify_hidden_.data() + last_idx * hc_dim,
                    hc_dim * sizeof(float));
    }

    out_accepted_tokens.push_back(bonus_token);

    // 5. Catch up blk.40 KV slots for accepted drafts with true trunk hidden states
    for (int j = 0; j < n_accepted; ++j) {
        const float* trunk_h_j = verify_hidden_.data() + static_cast<size_t>(j) * hc_dim;
        st = run_blk40_token(model, drafts[j], trunk_h_j, nullptr,
                             saved_mtp_pos + 1 + j, true, nullptr, s);
        if (!st.is_ok()) {
            return st;
        }
    }
    if (n_accepted > 0) {
        Q4_CUDA_CHECK(cudaStreamSynchronize(s));
    }
    kv.mtp_pos = saved_mtp_pos + 1 + n_accepted;

    stats_.draft_tokens += static_cast<uint64_t>(k);
    stats_.accepted_tokens += static_cast<uint64_t>(n_accepted);
    stats_.verify_steps += 1;

    return Status::ok();
}

} // namespace q4
