#pragma once

#include "core/status.h"
#include "core/types.h"
#include "memory/expert_cache.h"
#include "model/sampler.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace q4 {

class Qwen4Model;

struct MtpStats {
    uint64_t draft_tokens = 0;
    uint64_t accepted_tokens = 0;
    uint64_t verify_steps = 0;

    double acceptance_rate() const {
        return draft_tokens > 0
            ? static_cast<double>(accepted_tokens) / static_cast<double>(draft_tokens)
            : 0.0;
    }
};

/// Embedded blk.40 Multi-Token Prediction (MTP) speculative decoder.
/// Loads ONLY blk.40 dense + nextn.* tensors (~55 MB) onto GPU while sharing
/// routed Q8_0 experts in ExpertCache layer 40 and KV state in KvState.
class MtpDrafter {
public:
    MtpDrafter() = default;
    ~MtpDrafter();

    MtpDrafter(const MtpDrafter&) = delete;
    MtpDrafter& operator=(const MtpDrafter&) = delete;
    MtpDrafter(MtpDrafter&&) = delete;
    MtpDrafter& operator=(MtpDrafter&&) = delete;

    /// Uploads blk.40 dense + nextn.* weights to VRAM if plan.mtp_dense_on_gpu && cfg.has_mtp.
    /// Otherwise cleanly leaves is_ready() == false without error.
    Status load(Qwen4Model& model);

    /// Frees all GPU weights, scratch buffers, and temporary host state.
    void unload();

    bool is_ready() const { return ready_; }

    /// Drafts k = clamp(max_draft, 1, 2) tokens via blk.40, verifies [last_token, d_1..d_k]
    /// in one batched forward_multi call, performs exact greedy or lossless Leviathan rejection,
    /// restores KvState + re-advances cleanly when any draft is rejected, and returns
    /// [accepted_drafts..., bonus_token] along with next trunk hidden state [8192] & logits.
    Status draft_and_verify_step(Qwen4Model& model,
                                 Sampler& sampler,
                                 const SamplingParams& params,
                                 const std::vector<int32_t>& recent_tokens,
                                 int32_t last_token,
                                 const float* last_hidden_8192,
                                 int max_draft,
                                 std::vector<int32_t>& out_accepted_tokens,
                                 float* out_next_hidden_8192,
                                 float* out_next_logits);

    const MtpStats& stats() const { return stats_; }
    void reset_stats() { stats_ = MtpStats{}; }

    size_t vram_bytes_allocated() const { return vram_bytes_; }

private:
    struct HcMixWeights {
        const float* norm = nullptr;
        const void* down_inject = nullptr;
        GGMLType t_down_inject = GGMLType::Q8_0;
        const void* down = nullptr;
        GGMLType t_down = GGMLType::Q8_0;
        const void* inject = nullptr;
        GGMLType t_inject = GGMLType::Q8_0;
        const void* up = nullptr;
        GGMLType t_up = GGMLType::Q8_0;
        bool has_inject = false;
    };

    struct Blk40Weights {
        const float* nextn_enorm = nullptr;
        const float* nextn_hnorm = nullptr;
        const void* nextn_eh_proj = nullptr;
        GGMLType t_eh_proj = GGMLType::Q8_0;
        HcMixWeights hc_head;

        HcMixWeights hc_attn;
        const void* attn_q = nullptr;
        GGMLType t_attn_q = GGMLType::Q8_0;
        const void* attn_k = nullptr;
        GGMLType t_attn_k = GGMLType::Q8_0;
        const void* attn_v = nullptr;
        GGMLType t_attn_v = GGMLType::Q8_0;
        const void* attn_output = nullptr;
        GGMLType t_attn_output = GGMLType::Q8_0;
        const float* attn_q_norm = nullptr;
        const float* attn_k_norm = nullptr;

        const void* ix_q_proj = nullptr;
        GGMLType t_ix_q_proj = GGMLType::BF16;
        const void* ix_k_proj = nullptr;
        GGMLType t_ix_k_proj = GGMLType::BF16;
        const float* ix_q_norm = nullptr;
        const float* ix_k_norm = nullptr;

        HcMixWeights hc_ffn;
        const float* ffn_gate_inp = nullptr;
        const float* ffn_gate_inp_shexp = nullptr;
        const void* ffn_gate_shexp = nullptr;
        GGMLType t_gate_shexp = GGMLType::Q8_0;
        const void* ffn_up_shexp = nullptr;
        GGMLType t_up_shexp = GGMLType::Q8_0;
        const void* ffn_down_shexp = nullptr;
        GGMLType t_down_shexp = GGMLType::Q8_0;
    };

    Status run_hc_mix(const HcMixWeights& w,
                      const float* d_res_in,
                      float* d_h_out,
                      float* d_inj_out,
                      int hc,
                      int D,
                      int hc_lr,
                      float eps,
                      cudaStream_t s);

    Status run_blk40_token(Qwen4Model& model,
                           int32_t token,
                           const float* h_host_8192,
                           const float* d_hidden_8192,
                           int mtp_pos,
                           bool kv_only,
                           float* out_logits_host,
                           cudaStream_t s);

    bool ready_ = false;
    int mtp_layer_idx_ = 40;
    size_t vram_bytes_ = 0;

    void* d_weights_ = nullptr;
    void* d_scratch_ = nullptr;
    void* h_fallback_mailbox_ = nullptr;

    Blk40Weights w_{};

    // Device scratch slices carved from d_scratch_.
    float* d_emb_ = nullptr;
    float* d_enorm_ = nullptr;
    float* d_h_in_ = nullptr;
    float* d_hnorm_ = nullptr;
    float* d_eh_in_ = nullptr;
    float* d_res_hc_ = nullptr;
    float* d_step_hidden_ = nullptr;
    float* d_xn_ = nullptr;
    float* d_lo_inj_ = nullptr;
    float* d_inj_raw_ = nullptr;
    float* d_inj_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_h_ = nullptr;
    float* d_q_gated_ = nullptr;
    float* d_k_ = nullptr;
    float* d_v_ = nullptr;
    float* d_ix_q_ = nullptr;
    float* d_ix_k_ = nullptr;
    int32_t* d_sel_pos_ = nullptr;
    int32_t* d_sel_cnt_ = nullptr;
    float* d_attn_out_ = nullptr;
    float* d_block_out_ = nullptr;
    float* d_moe_out_ = nullptr;
    float* d_cpu_moe_out_ = nullptr;
    float* d_scratch_ff_ = nullptr;
    uint16_t* d_ids_ = nullptr;
    float* d_weights_top_ = nullptr;

    size_t router_pack_ids_off_ = 0;
    size_t router_pack_h_off_ = 0;
    size_t mailbox_cpu_out_off_ = 0;

    // Reusable host buffers to eliminate per-step heap allocations.
    std::vector<ExpertView> vram_views_;
    std::vector<float> vram_weights_;
    std::vector<uint16_t> miss_ids_;
    std::vector<float> miss_weights_;
    std::vector<float> host_emb_;
    std::vector<float> draft_logits_;
    std::vector<float> verify_logits_;
    std::vector<float> verify_hidden_;
    std::vector<float> readvance_logits_;
    std::vector<float> readvance_hidden_;

    MtpStats stats_{};
};

} // namespace q4
