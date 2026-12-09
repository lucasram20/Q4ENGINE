#pragma once

#include "core/profiler.h"
#include "core/status.h"
#include "core/thread_pool.h"
#include "core/types.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include "gguf/tokenizer.h"
#include "kernels/cuda/cuda_utils.cuh"
#include "memory/expert_cache.h"
#include "memory/nvme_store.h"
#include "memory/ple_cache.h"
#include "memory/vram_budget.h"
#include "model/kv_state.h"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace q4 {

/// 40-Layer Qwen4 (qwen4exp) trunk graph executor supporting chunked prefill,
/// single-token decode, multi-token MTP verification, async PLE NVMe overlap,
/// and concurrent 3-tier GPU/CPU MoE execution.
class Qwen4Model {
public:
    Qwen4Model() = default;
    ~Qwen4Model();

    Qwen4Model(const Qwen4Model&) = delete;
    Qwen4Model& operator=(const Qwen4Model&) = delete;
    Qwen4Model(Qwen4Model&&) = delete;
    Qwen4Model& operator=(Qwen4Model&&) = delete;

    /// Opens GGUF & NvmeStore, computes MemoryPlan, streams dense weights to VRAM
    /// through a single <=32 MiB staging buffer, and initializes PleCache, ExpertCache, KvState, and Tokenizer.
    Status load(const std::wstring& gguf_path,
                int max_ctx = 16384,
                size_t ram_budget_mb = 0,
                size_t vram_reserve_mb = 256,
                bool enable_mtp = true,
                int threads = 8,
                bool use_mmap_experts = true,
                bool force_lm_head_cpu = false,
                bool use_cpu_vnni = false);

    /// Releases all GPU/CPU resources and closes backing stores.
    void unload();

    /// Resets KV cache, DeltaNet/Conv/PLE recurrent states, and sequence cursors to pos=0.
    Status reset();

    bool is_loaded() const { return loaded_; }

    /// Runs trunk forward pass over n_tokens (chunked in chunks of 32 when n_tokens > 1).
    /// out_logits_last: optional [vocab_size] FP32 logits for the last token.
    /// out_hidden_last: optional [hc * dim = 8192] raw 4-stream residual for the last token (for MTP).
    Status forward(const int32_t* tokens,
                   int n_tokens,
                   float* out_logits_last,
                   float* out_hidden_last = nullptr);

    /// Runs trunk forward pass over n_tokens (typically <= 8 for MTP verification),
    /// returning logits [n_tokens, vocab_size] and optional raw 4-stream residual [n_tokens, 8192]
    /// for EVERY token in the batch.
    Status forward_multi(const int32_t* tokens,
                         int n_tokens,
                         float* out_all_logits,
                         float* out_all_hidden = nullptr);

    /// Looks up and dequantizes one token embedding row [dim = 2048] from token_embd.weight.
    Status lookup_token_embedding(int32_t token_id, float* out_emb_2048) const;

    /// Computes out_logits_host [vocab_size] from device vector d_h_2048 [dim = 2048]
    /// using GPU output.weight or streamed CPU AVX-512 slabs when lm_head_on_gpu == false.
    Status compute_lm_head(const float* d_h_2048, float* out_logits_host, cudaStream_t s) const;

    // Accessors for MtpDrafter (Task 13) and CLI/HTTP server (Task 14).
    const GGUFReader& gguf() const { return gguf_; }
    const NvmeStore& store() const { return store_; }
    const Qwen4Config& config() const { return cfg_; }
    const Tokenizer& tokenizer() const { return tokenizer_; }
    const MemoryPlan& memory_plan() const { return plan_; }
    KvState& kv_state() { return kv_state_; }
    const KvState& kv_state() const { return kv_state_; }
    ExpertCache& expert_cache() { return expert_cache_; }
    ThreadPool& thread_pool() { return *pool_; }
    Profiler& profiler() { return profiler_; }
    cuda::CudaContext& cuda_ctx() { return cuda_ctx_; }
    const std::wstring& model_path() const { return model_path_; }
    bool use_cpu_vnni() const { return use_cpu_vnni_; }

private:
    struct LayerGpuWeights {
        bool is_recurrent = false;
        int seq_idx = -1;

        // Pre-attention & pre-FFN Hyper-Connections.
        const float* hc_attn_norm = nullptr;
        const void* hc_attn_down_inject = nullptr;
        const void* hc_attn_up = nullptr;
        GGMLType t_hc_attn_di = GGMLType::Q8_0;
        GGMLType t_hc_attn_up = GGMLType::Q8_0;

        const float* hc_ffn_norm = nullptr;
        const void* hc_ffn_down_inject = nullptr;
        const void* hc_ffn_up = nullptr;
        GGMLType t_hc_ffn_di = GGMLType::Q8_0;
        GGMLType t_hc_ffn_up = GGMLType::Q8_0;

        // PLE (only populated on cfg_.ple_layer).
        const void* ple_key = nullptr;
        const void* ple_value = nullptr;
        GGMLType t_ple_key = GGMLType::Q8_0;
        GGMLType t_ple_value = GGMLType::Q8_0;
        const float* ple_norm_key = nullptr;
        const float* ple_norm_query = nullptr;
        const float* ple_norm_conv = nullptr;
        const uint16_t* ple_conv_bf16 = nullptr;

        // Gated DeltaNet weights.
        const void* attn_qkv_gate = nullptr;
        const void* ssm_beta_alpha = nullptr;
        const float* ssm_conv = nullptr;
        const float* ssm_a = nullptr;
        const float* ssm_dt = nullptr;
        const float* ssm_norm = nullptr;
        const void* ssm_out = nullptr;
        GGMLType t_attn_qkv_gate = GGMLType::Q8_0;
        GGMLType t_ssm_beta_alpha = GGMLType::Q8_0;
        GGMLType t_ssm_out = GGMLType::Q8_0;

        // Sparse Full Attention + QSA Indexer weights.
        const void* attn_q = nullptr;
        const void* attn_k = nullptr;
        const void* attn_v = nullptr;
        const void* attn_output = nullptr;
        const float* attn_q_norm = nullptr;
        const float* attn_k_norm = nullptr;
        const void* ix_q_proj = nullptr;
        const void* ix_k_proj = nullptr;
        const float* ix_q_norm = nullptr;
        const float* ix_k_norm = nullptr;
        GGMLType t_attn_q = GGMLType::Q8_0;
        GGMLType t_attn_k = GGMLType::Q8_0;
        GGMLType t_attn_v = GGMLType::Q8_0;
        GGMLType t_attn_output = GGMLType::Q8_0;
        GGMLType t_ix_q_proj = GGMLType::BF16;
        GGMLType t_ix_k_proj = GGMLType::BF16;

        // MoE Router & Shared Expert.
        const float* ffn_gate_inp = nullptr;
        const float* ffn_gate_inp_shexp = nullptr;
        const void* ffn_gate_shexp = nullptr;
        const void* ffn_up_shexp = nullptr;
        const void* ffn_down_shexp = nullptr;
        GGMLType t_sh_gate = GGMLType::Q8_0;
        GGMLType t_sh_up = GGMLType::Q8_0;
        GGMLType t_sh_down = GGMLType::Q8_0;
    };

    struct ScratchBuffers {
        float* res = nullptr;
        float* xn = nullptr;
        float* gate = nullptr;       // Also aliases ple_k
        float* lo_inj = nullptr;
        float* lo_packed = nullptr;
        float* inj = nullptr;
        float* h = nullptr;
        float* block_out = nullptr;  // Shared by attn_out, ffn_out, ple_v
        float* pe = nullptr;
        uint8_t* seq_work = nullptr; // Union of GDN and Attention intermediates
        uint16_t* exp_ids = nullptr;
        float* exp_weights = nullptr;
        float* moe_scratch = nullptr;
        float* cpu_accum = nullptr;
        float* logits = nullptr;     // [8 * vocab_size] if lm_head_on_gpu
    };

    Status run_chunk(const int32_t* chunk_tokens,
                     int n,
                     bool want_logits,
                     bool want_hidden,
                     bool all_tokens,
                     float* out_logits,
                     float* out_hidden);

    Status run_hc_mix(const float* d_res_in,
                      int n,
                      const float* d_norm,
                      GGMLType t_di,
                      const void* d_di,
                      GGMLType t_up,
                      const void* d_up,
                      int dw,
                      float* d_h_out,
                      float* d_inj_out,
                      cudaStream_t s);

    Status lookup_token_embeddings_batch(const int32_t* tokens, int n, float* out_emb) const;

    Status compute_lm_head_batch(const float* d_h_batch,
                                 int n,
                                 float* out_logits_host,
                                 cudaStream_t s) const;

    void start_ple_worker();
    void stop_ple_worker();
    void enqueue_ple_job(const int32_t* toks, int n);
    Status wait_ple_job();

    bool loaded_ = false;
    std::wstring model_path_;
    GGUFReader gguf_;
    NvmeStore store_;
    Qwen4Config cfg_{};
    Tokenizer tokenizer_;
    MemoryPlan plan_{};

    std::unique_ptr<ThreadPool> pool_;
    Profiler profiler_;
    cuda::CudaContext cuda_ctx_;
    PleCache ple_cache_;
    ExpertCache expert_cache_;
    KvState kv_state_;

    // Dense GPU weights (one contiguous arena for blk.0..39 + output_hc_*, plus optional output.weight).
    void* d_dense_arena_ = nullptr;
    size_t dense_arena_bytes_ = 0;
    void* d_output_weight_ = nullptr;
    size_t output_weight_bytes_ = 0;
    void* d_scratch_arena_ = nullptr;
    size_t scratch_arena_bytes_ = 0;

    std::vector<LayerGpuWeights> layers_;
    ScratchBuffers scratch_{};

    const float* d_out_hc_norm_ = nullptr;
    const void* d_out_hc_down_ = nullptr;
    const void* d_out_hc_up_ = nullptr;
    GGMLType t_out_hc_down_ = GGMLType::Q8_0;
    GGMLType t_out_hc_up_ = GGMLType::Q8_0;

    GGMLType t_output_ = GGMLType::Q8_0;
    uint64_t output_weight_offset_ = 0;
    size_t output_row_bytes_ = 0;

    GGMLType t_tok_embd_ = GGMLType::Q8_0;
    uint64_t tok_embd_offset_ = 0;
    size_t tok_embd_row_bytes_ = 0;

    // Small bounded LRU cache of raw quantized token_embd rows (~8.5 MiB for 4096 tokens).
    mutable std::mutex emb_cache_mu_;
    mutable std::list<int32_t> emb_lru_;
    mutable std::unordered_map<int32_t, std::pair<std::list<int32_t>::iterator, std::vector<uint8_t>>> emb_map_;
    static constexpr size_t kMaxEmbCacheRows = 4096;

    // Host scratch buffers reused across calls.
    std::vector<uint8_t> h_output_weight_;
    mutable std::vector<float> h_lm_head_in_;
    std::vector<float> h_tok_emb_;
    std::vector<float> h_pe_;
    std::vector<uint16_t> h_miss_ids_;
    std::vector<float> h_miss_weights_;
    std::vector<ExpertView> vram_views_;
    std::vector<float> vram_weights_;
    std::vector<uint16_t> decode_miss_ids_;
    std::vector<float> decode_miss_weights_;
    mutable std::mutex lm_head_mu_;

    // Fused router D2H packing offsets inside scratch arena and pinned mailbox.
    size_t router_pack_ids_off_ = 0;
    size_t router_pack_h_off_ = 0;
    size_t mailbox_slot_d2h_bytes_ = 0;
    size_t mailbox_slot_stride_ = 0;

    // Persistent background PLE prefetch worker overlapped with blk.0.
    std::thread ple_worker_;
    std::mutex ple_mu_;
    std::condition_variable ple_cv_;
    bool ple_stop_ = false;
    bool ple_job_pending_ = false;
    bool ple_job_done_ = false;
    const int32_t* ple_job_toks_ = nullptr;
    int ple_job_n_ = 0;
    Status ple_job_status_ = Status::ok();

    uint64_t token_counter_ = 0;
    bool use_cpu_vnni_ = false;
};

} // namespace q4
