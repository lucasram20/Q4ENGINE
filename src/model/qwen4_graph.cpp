#include "model/qwen4_graph.h"

#include "kernels/cpu/moe_cpu.h"
#include "kernels/cpu/quant_cpu.h"
#include "kernels/cuda/attention_cuda.cuh"
#include "kernels/cuda/deltanet_cuda.cuh"
#include "kernels/cuda/hc_ple_cuda.cuh"
#include "kernels/cuda/moe_cuda.cuh"
#include "kernels/cuda/quant_cuda.cuh"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <utility>

namespace q4 {
namespace {

constexpr int kChunkSize = 32;
constexpr int kLmHeadMultiTile = 8;
constexpr size_t kGpuAlign = 256ULL;
constexpr size_t kMiB = 1024ULL * 1024ULL;
constexpr size_t kMaxDenseStagingBytes = 16ULL * kMiB;

size_t align_up(size_t val, size_t align) {
    return ((val + align - 1ULL) / align) * align;
}

double elapsed_ms(std::chrono::steady_clock::time_point t0) {
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

uint16_t fp32_to_bf16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

struct DenseUploadEntry {
    const TensorDesc* tensor = nullptr;
    size_t gpu_offset = 0;
    size_t gpu_bytes = 0;
    bool convert_to_f32 = false;
    bool convert_to_bf16 = false;
    const void** dst_ptr = nullptr;
    GGMLType* dst_type = nullptr;
};

size_t compute_kv_state_est_bytes(const Qwen4Config& cfg, int max_ctx, bool alloc_mtp_kv) {
    size_t n_attn = 0;
    size_t n_delta = 0;
    for (int l = 0; l < cfg.n_layers; ++l) {
        if (cfg.is_recurrent[l]) {
            ++n_delta;
        } else {
            ++n_attn;
        }
    }
    const size_t attn_total = n_attn + ((alloc_mtp_kv && cfg.has_mtp) ? 1ULL : 0ULL);
    const size_t ctx_u = static_cast<size_t>(std::max(1, max_ctx));
    const size_t kv_q8 = align_up(ctx_u * static_cast<size_t>(cfg.n_kv_head) * static_cast<size_t>(cfg.head_dim), kGpuAlign);
    const size_t kv_sc = align_up(ctx_u * static_cast<size_t>(cfg.n_kv_head) * static_cast<size_t>(cfg.head_dim / 32) * sizeof(float), kGpuAlign);
    const size_t ix_raw = align_up(ctx_u * static_cast<size_t>(cfg.idx_dim) * sizeof(uint16_t), kGpuAlign);
    const size_t ix_pool = align_up(static_cast<size_t>(max_ctx / cfg.qsa_kpool + 1) * static_cast<size_t>(cfg.idx_dim) * sizeof(float), kGpuAlign);
    const size_t kv_bytes = attn_total * (2ULL * kv_q8 + 2ULL * kv_sc + ix_raw + ix_pool);

    const size_t ds = align_up(static_cast<size_t>(cfg.ssm_vh) * static_cast<size_t>(cfg.ssm_d) * static_cast<size_t>(cfg.ssm_d) * sizeof(float), kGpuAlign);
    const size_t qkv_dim = 2ULL * static_cast<size_t>(cfg.ssm_kh) * static_cast<size_t>(cfg.ssm_d) + static_cast<size_t>(cfg.ssm_inner);
    const size_t dc = align_up(static_cast<size_t>(std::max(0, cfg.ssm_conv_k - 1)) * qkv_dim * sizeof(float), kGpuAlign);
    const size_t ple_c = align_up(static_cast<size_t>(std::max(0, cfg.ple_conv_k - 1)) * static_cast<size_t>(cfg.ple_ngram) *
                                  static_cast<size_t>(cfg.hc) * static_cast<size_t>(cfg.dim) * sizeof(float), kGpuAlign);
    return kv_bytes + n_delta * (ds + dc) + ple_c;
}

size_t compute_mtp_dense_bytes(const GGUFReader& r, const Qwen4Config& cfg) {
    if (!cfg.has_mtp) {
        return 0;
    }
    const std::string mtp_prefix = "blk." + std::to_string(cfg.n_layers) + ".";
    size_t total = 0;
    for (const TensorDesc& t : r.tensors()) {
        if (t.name.compare(0, mtp_prefix.size(), mtp_prefix) == 0 &&
            t.name.find("_exps.weight") == std::string::npos) {
            total += align_up(static_cast<size_t>(t.n_bytes), kGpuAlign);
        }
    }
    return total;
}

class PleJobGuard {
public:
    explicit PleJobGuard(std::function<void()> fn) : fn_(std::move(fn)) {}
    ~PleJobGuard() {
        if (active_ && fn_) {
            fn_();
        }
    }
    void dismiss() { active_ = false; }
    PleJobGuard(const PleJobGuard&) = delete;
    PleJobGuard& operator=(const PleJobGuard&) = delete;
private:
    std::function<void()> fn_;
    bool active_ = true;
};

} // namespace

Qwen4Model::~Qwen4Model() {
    unload();
}

void Qwen4Model::start_ple_worker() {
    stop_ple_worker();
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_stop_ = false;
        ple_job_pending_ = false;
        ple_job_done_ = false;
        ple_job_toks_ = nullptr;
        ple_job_n_ = 0;
        ple_job_status_ = Status::ok();
    }
    ple_worker_ = std::thread([this]() {
        for (;;) {
            const int32_t* toks = nullptr;
            int n = 0;
            {
                std::unique_lock<std::mutex> lk(ple_mu_);
                ple_cv_.wait(lk, [this]() { return ple_stop_ || ple_job_pending_; });
                if (ple_stop_) {
                    return;
                }
                toks = ple_job_toks_;
                n = ple_job_n_;
                ple_job_pending_ = false;
            }

            Status st = ple_cache_.gather_tokens(toks, n, kv_state_.ple_prev, h_pe_.data());

            {
                std::lock_guard<std::mutex> lk(ple_mu_);
                ple_job_status_ = std::move(st);
                ple_job_done_ = true;
            }
            ple_cv_.notify_all();
        }
    });
}

void Qwen4Model::stop_ple_worker() {
    if (ple_worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(ple_mu_);
            ple_stop_ = true;
            ple_job_pending_ = false;
        }
        ple_cv_.notify_all();
        ple_worker_.join();
    }
}

void Qwen4Model::enqueue_ple_job(const int32_t* toks, int n) {
    {
        std::lock_guard<std::mutex> lk(ple_mu_);
        ple_job_toks_ = toks;
        ple_job_n_ = n;
        ple_job_done_ = false;
        ple_job_pending_ = true;
    }
    ple_cv_.notify_one();
}

Status Qwen4Model::wait_ple_job() {
    std::unique_lock<std::mutex> lk(ple_mu_);
    ple_cv_.wait(lk, [this]() { return ple_job_done_ || ple_stop_; });
    return ple_job_status_;
}

void Qwen4Model::unload() {
    stop_ple_worker();
    loaded_ = false;

    if (cuda_ctx_.compute_stream != nullptr) {
        (void)cudaStreamSynchronize(cuda_ctx_.compute_stream);
    }
    if (cuda_ctx_.copy_stream != nullptr) {
        (void)cudaStreamSynchronize(cuda_ctx_.copy_stream);
    }

    kv_state_.release();
    expert_cache_.shutdown();

    if (d_scratch_arena_ != nullptr) {
        (void)cudaFree(d_scratch_arena_);
        d_scratch_arena_ = nullptr;
    }
    scratch_arena_bytes_ = 0;
    scratch_ = ScratchBuffers{};

    if (d_output_weight_ != nullptr) {
        (void)cudaFree(d_output_weight_);
        d_output_weight_ = nullptr;
    }
    output_weight_bytes_ = 0;

    if (d_dense_arena_ != nullptr) {
        (void)cudaFree(d_dense_arena_);
        d_dense_arena_ = nullptr;
    }
    dense_arena_bytes_ = 0;

    layers_.clear();
    d_out_hc_norm_ = nullptr;
    d_out_hc_down_ = nullptr;
    d_out_hc_up_ = nullptr;

    cuda_ctx_.destroy();
    pool_.reset();

    {
        std::lock_guard<std::mutex> lk(emb_cache_mu_);
        emb_lru_.clear();
        emb_map_.clear();
    }
    h_output_weight_.clear();
    h_output_weight_.shrink_to_fit();
    h_lm_head_in_.clear();
    h_lm_head_in_.shrink_to_fit();
    h_tok_emb_.clear();
    h_tok_emb_.shrink_to_fit();
    h_pe_.clear();
    h_pe_.shrink_to_fit();
    h_miss_ids_.clear();
    h_miss_weights_.clear();
    vram_views_.clear();
    vram_weights_.clear();
    decode_miss_ids_.clear();
    decode_miss_weights_.clear();
    router_pack_ids_off_ = 0;
    router_pack_h_off_ = 0;
    mailbox_slot_d2h_bytes_ = 0;
    mailbox_slot_stride_ = 0;

    store_.close();
    gguf_ = GGUFReader{};
    tokenizer_ = Tokenizer{};
    cfg_ = Qwen4Config{};
    plan_ = MemoryPlan{};
    model_path_.clear();
    token_counter_ = 0;
    use_cpu_vnni_ = false;
    profiler_.reset();
}

Status Qwen4Model::load(const std::wstring& gguf_path,
                        int max_ctx,
                        size_t ram_budget_mb,
                        size_t vram_reserve_mb,
                        bool enable_mtp,
                        int threads,
                        bool use_mmap_experts,
                        bool force_lm_head_cpu,
                        bool use_cpu_vnni) {
    unload();
    use_cpu_vnni_ = use_cpu_vnni;

    auto fail = [this](Status st) -> Status {
        unload();
        return st;
    };

    if (threads < 1) {
        threads = 1;
    }
    model_path_ = gguf_path;

    Status st = gguf_.open(gguf_path);
    if (!st.is_ok()) {
        return fail(st);
    }
    if (!(st = parse_qwen4_config(gguf_, cfg_)).is_ok()) {
        return fail(st);
    }
    if (!(st = tokenizer_.load(gguf_)).is_ok()) {
        return fail(st);
    }
    if (!(st = store_.open(gguf_path, /*unbuffered=*/true)).is_ok()) {
        return fail(st);
    }

    if (!(st = plan_memory_budgets(gguf_, cfg_, max_ctx, ram_budget_mb, vram_reserve_mb,
                                   enable_mtp, plan_, force_lm_head_cpu)).is_ok()) {
        return fail(st);
    }

    pool_ = std::make_unique<ThreadPool>(threads);
    if (!(st = cuda_ctx_.init(16ULL * kMiB)).is_ok()) {
        return fail(st);
    }
    if (!(st = cuda::init_device_tables()).is_ok()) {
        return fail(st);
    }

    // Token embedding metadata (read lazily via NvmeStore + small LRU).
    const TensorDesc* tok_emb_t = gguf_.find_tensor("token_embd.weight");
    if (tok_emb_t == nullptr) {
        return fail(Status::error("Missing token_embd.weight"));
    }
    t_tok_embd_ = tok_emb_t->type;
    tok_embd_offset_ = tok_emb_t->file_offset;
    tok_embd_row_bytes_ = row_bytes(t_tok_embd_, cfg_.dim);
    if (tok_embd_row_bytes_ == 0) {
        return fail(Status::error("Unsupported quant type for token_embd.weight"));
    }

    const TensorDesc* out_t = gguf_.find_tensor("output.weight");
    if (out_t == nullptr) {
        out_t = tok_emb_t;
    }
    t_output_ = out_t->type;
    output_weight_offset_ = out_t->file_offset;
    output_row_bytes_ = row_bytes(t_output_, cfg_.dim);
    if (output_row_bytes_ == 0) {
        return fail(Status::error("Unsupported quant type for output.weight"));
    }

    // Plan contiguous dense trunk GPU arena (blk.0..n_layers-1 non-expert + output_hc_*).
    layers_.assign(static_cast<size_t>(cfg_.n_layers), LayerGpuWeights{});
    std::vector<DenseUploadEntry> uploads;
    uploads.reserve(static_cast<size_t>(cfg_.n_layers) * 20ULL + 8ULL);
    size_t arena_cursor = 0;

    auto schedule_tensor = [&](const std::string& name,
                               const void** dst_void,
                               const float** dst_f32,
                               const uint16_t** dst_u16,
                               GGMLType* dst_type,
                               bool expect_f32,
                               bool expect_bf16) -> Status {
        const TensorDesc* td = gguf_.find_tensor(name);
        if (td == nullptr) {
            return Status::error("Missing dense tensor: " + name);
        }
        if (td->n_bytes == 0 || td->file_offset + td->n_bytes > store_.file_size()) {
            return Status::error("Out-of-bounds tensor: " + name);
        }
        const uint64_t elem_cnt = td->dims[0] * td->dims[1] * td->dims[2] * td->dims[3];
        DenseUploadEntry e;
        e.tensor = td;
        e.gpu_offset = arena_cursor;

        if (expect_f32 && td->type != GGMLType::F32) {
            if (td->type != GGMLType::F16 && td->type != GGMLType::BF16) {
                return Status::error("Expected F32/F16/BF16 for tensor: " + name);
            }
            e.convert_to_f32 = true;
            e.gpu_bytes = static_cast<size_t>(elem_cnt) * sizeof(float);
        } else if (expect_bf16 && td->type != GGMLType::BF16) {
            if (td->type != GGMLType::F32) {
                return Status::error("Expected BF16 or F32 for tensor: " + name);
            }
            e.convert_to_bf16 = true;
            e.gpu_bytes = static_cast<size_t>(elem_cnt) * sizeof(uint16_t);
        } else {
            e.gpu_bytes = static_cast<size_t>(td->n_bytes);
        }

        if (dst_void != nullptr) {
            e.dst_ptr = dst_void;
        } else if (dst_f32 != nullptr) {
            e.dst_ptr = reinterpret_cast<const void**>(dst_f32);
        } else if (dst_u16 != nullptr) {
            e.dst_ptr = reinterpret_cast<const void**>(dst_u16);
        }
        e.dst_type = dst_type;

        arena_cursor += align_up(e.gpu_bytes, kGpuAlign);
        uploads.push_back(e);
        return Status::ok();
    };

    int next_delta_idx = 0;
    int next_attn_idx = 0;
    for (int l = 0; l < cfg_.n_layers; ++l) {
        LayerGpuWeights& lw = layers_[static_cast<size_t>(l)];
        lw.is_recurrent = cfg_.is_recurrent[l];
        lw.seq_idx = lw.is_recurrent ? next_delta_idx++ : next_attn_idx++;
        const std::string p = "blk." + std::to_string(l) + ".";

        if (!(st = schedule_tensor(p + "hc_attn_norm.weight", nullptr, &lw.hc_attn_norm, nullptr, nullptr, true, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "hc_attn_down_inject.weight", &lw.hc_attn_down_inject, nullptr, nullptr, &lw.t_hc_attn_di, false, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "hc_attn_up.weight", &lw.hc_attn_up, nullptr, nullptr, &lw.t_hc_attn_up, false, false)).is_ok()) return fail(st);

        if (!(st = schedule_tensor(p + "hc_ffn_norm.weight", nullptr, &lw.hc_ffn_norm, nullptr, nullptr, true, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "hc_ffn_down_inject.weight", &lw.hc_ffn_down_inject, nullptr, nullptr, &lw.t_hc_ffn_di, false, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "hc_ffn_up.weight", &lw.hc_ffn_up, nullptr, nullptr, &lw.t_hc_ffn_up, false, false)).is_ok()) return fail(st);

        if (l == cfg_.ple_layer) {
            if (!(st = schedule_tensor(p + "ple_key.weight", &lw.ple_key, nullptr, nullptr, &lw.t_ple_key, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ple_value.weight", &lw.ple_value, nullptr, nullptr, &lw.t_ple_value, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ple_norm_key.weight", nullptr, &lw.ple_norm_key, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ple_norm_query.weight", nullptr, &lw.ple_norm_query, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ple_norm_conv.weight", nullptr, &lw.ple_norm_conv, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ple_conv1d.weight", nullptr, nullptr, &lw.ple_conv_bf16, nullptr, false, true)).is_ok()) return fail(st);
        }

        if (lw.is_recurrent) {
            if (!(st = schedule_tensor(p + "attn_qkv_gate.weight", &lw.attn_qkv_gate, nullptr, nullptr, &lw.t_attn_qkv_gate, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ssm_beta_alpha.weight", &lw.ssm_beta_alpha, nullptr, nullptr, &lw.t_ssm_beta_alpha, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ssm_conv1d.weight", nullptr, &lw.ssm_conv, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ssm_a", nullptr, &lw.ssm_a, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ssm_dt.bias", nullptr, &lw.ssm_dt, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ssm_norm.weight", nullptr, &lw.ssm_norm, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "ssm_out.weight", &lw.ssm_out, nullptr, nullptr, &lw.t_ssm_out, false, false)).is_ok()) return fail(st);
        } else {
            if (!(st = schedule_tensor(p + "attn_q.weight", &lw.attn_q, nullptr, nullptr, &lw.t_attn_q, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "attn_k.weight", &lw.attn_k, nullptr, nullptr, &lw.t_attn_k, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "attn_v.weight", &lw.attn_v, nullptr, nullptr, &lw.t_attn_v, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "attn_output.weight", &lw.attn_output, nullptr, nullptr, &lw.t_attn_output, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "attn_q_norm.weight", nullptr, &lw.attn_q_norm, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "attn_k_norm.weight", nullptr, &lw.attn_k_norm, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "indexer.q_proj.weight", &lw.ix_q_proj, nullptr, nullptr, &lw.t_ix_q_proj, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "indexer.k_proj.weight", &lw.ix_k_proj, nullptr, nullptr, &lw.t_ix_k_proj, false, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "indexer.q_norm.weight", nullptr, &lw.ix_q_norm, nullptr, nullptr, true, false)).is_ok()) return fail(st);
            if (!(st = schedule_tensor(p + "indexer.k_norm.weight", nullptr, &lw.ix_k_norm, nullptr, nullptr, true, false)).is_ok()) return fail(st);
        }

        if (!(st = schedule_tensor(p + "ffn_gate_inp.weight", nullptr, &lw.ffn_gate_inp, nullptr, nullptr, true, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "ffn_gate_inp_shexp.weight", nullptr, &lw.ffn_gate_inp_shexp, nullptr, nullptr, true, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "ffn_gate_shexp.weight", &lw.ffn_gate_shexp, nullptr, nullptr, &lw.t_sh_gate, false, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "ffn_up_shexp.weight", &lw.ffn_up_shexp, nullptr, nullptr, &lw.t_sh_up, false, false)).is_ok()) return fail(st);
        if (!(st = schedule_tensor(p + "ffn_down_shexp.weight", &lw.ffn_down_shexp, nullptr, nullptr, &lw.t_sh_down, false, false)).is_ok()) return fail(st);
    }

    if (!(st = schedule_tensor("output_hc_norm.weight", nullptr, &d_out_hc_norm_, nullptr, nullptr, true, false)).is_ok()) return fail(st);
    if (!(st = schedule_tensor("output_hc_down.weight", &d_out_hc_down_, nullptr, nullptr, &t_out_hc_down_, false, false)).is_ok()) return fail(st);
    if (!(st = schedule_tensor("output_hc_up.weight", &d_out_hc_up_, nullptr, nullptr, &t_out_hc_up_, false, false)).is_ok()) return fail(st);

    dense_arena_bytes_ = arena_cursor;
    if (cudaMalloc(&d_dense_arena_, dense_arena_bytes_) != cudaSuccess) {
        return fail(Status::error("cudaMalloc failed for d_dense_arena_ (" +
                                  std::to_string(dense_arena_bytes_ / kMiB) + " MiB)"));
    }

    auto* arena_base = static_cast<uint8_t*>(d_dense_arena_);
    for (const DenseUploadEntry& e : uploads) {
        if (e.dst_ptr != nullptr) {
            *e.dst_ptr = arena_base + e.gpu_offset;
        }
        if (e.dst_type != nullptr) {
            *e.dst_type = e.tensor->type;
        }
    }

    output_weight_bytes_ = static_cast<size_t>(out_t->n_bytes);
    if (plan_.lm_head_on_gpu) {
        if (cudaMalloc(&d_output_weight_, output_weight_bytes_) != cudaSuccess) {
            return fail(Status::error("cudaMalloc failed for d_output_weight_"));
        }
    } else {
        h_output_weight_.resize(output_weight_bytes_);
        st = store_.read_sync(out_t->file_offset, output_weight_bytes_, h_output_weight_.data());
        if (!st.is_ok()) {
            return fail(st);
        }
        h_lm_head_in_.assign(static_cast<size_t>(kChunkSize) * static_cast<size_t>(cfg_.dim), 0.0f);
    }

    // Stream all dense weights from NvmeStore through ONE reusable <=32 MiB staging buffer (16 MiB).
    {
        const size_t staging_cap = std::min(kMaxDenseStagingBytes, cuda_ctx_.pinned_mailbox_bytes);
        if (staging_cap == 0 || cuda_ctx_.pinned_mailbox == nullptr) {
            return fail(Status::error("Invalid CudaContext staging mailbox"));
        }
        auto* staging = static_cast<uint8_t*>(cuda_ctx_.pinned_mailbox);
        std::vector<uint8_t> conv_tmp;

        auto stream_bytes_to_gpu = [&](uint64_t file_off, size_t total_bytes, uint8_t* gpu_dst) -> Status {
            size_t done = 0;
            while (done < total_bytes) {
                const size_t chunk = std::min(staging_cap, total_bytes - done);
                Status rst = store_.read_sync(file_off + done, chunk, staging);
                if (!rst.is_ok()) {
                    return rst;
                }
                Q4_CUDA_CHECK(cudaMemcpy(gpu_dst + done, staging, chunk, cudaMemcpyHostToDevice));
                done += chunk;
            }
            return Status::ok();
        };

        for (const DenseUploadEntry& e : uploads) {
            uint8_t* gpu_dst = arena_base + e.gpu_offset;
            const size_t raw_bytes = static_cast<size_t>(e.tensor->n_bytes);
            if (!e.convert_to_f32 && !e.convert_to_bf16) {
                st = stream_bytes_to_gpu(e.tensor->file_offset, raw_bytes, gpu_dst);
                if (!st.is_ok()) {
                    return fail(st);
                }
            } else {
                conv_tmp.resize(raw_bytes);
                st = store_.read_sync(e.tensor->file_offset, raw_bytes, conv_tmp.data());
                if (!st.is_ok()) {
                    return fail(st);
                }
                const size_t n_elems = static_cast<size_t>(e.tensor->dims[0] * e.tensor->dims[1] *
                                                           e.tensor->dims[2] * e.tensor->dims[3]);
                if (e.convert_to_f32) {
                    if (e.gpu_bytes > staging_cap) {
                        return fail(Status::error("Converted F32 tensor exceeds staging buffer"));
                    }
                    const auto* src16 = reinterpret_cast<const uint16_t*>(conv_tmp.data());
                    auto* dst32 = reinterpret_cast<float*>(staging);
                    for (size_t i = 0; i < n_elems; ++i) {
                        dst32[i] = (e.tensor->type == GGMLType::BF16)
                                       ? bf16_to_fp32(src16[i])
                                       : fp16_to_fp32(src16[i]);
                    }
                    Q4_CUDA_CHECK(cudaMemcpy(gpu_dst, staging, e.gpu_bytes, cudaMemcpyHostToDevice));
                } else {
                    if (e.gpu_bytes > staging_cap) {
                        return fail(Status::error("Converted BF16 tensor exceeds staging buffer"));
                    }
                    const auto* src32 = reinterpret_cast<const float*>(conv_tmp.data());
                    auto* dst16 = reinterpret_cast<uint16_t*>(staging);
                    for (size_t i = 0; i < n_elems; ++i) {
                        dst16[i] = fp32_to_bf16_bits(src32[i]);
                    }
                    Q4_CUDA_CHECK(cudaMemcpy(gpu_dst, staging, e.gpu_bytes, cudaMemcpyHostToDevice));
                }
            }
        }

        if (plan_.lm_head_on_gpu) {
            st = stream_bytes_to_gpu(out_t->file_offset,
                                     static_cast<size_t>(out_t->n_bytes),
                                     static_cast<uint8_t*>(d_output_weight_));
            if (!st.is_ok()) {
                return fail(st);
            }
        }
    }

    // Allocate compact GPU activation scratch arena (<= 16 MiB).
    {
        const size_t D = static_cast<size_t>(cfg_.dim);
        const size_t hc = static_cast<size_t>(cfg_.hc);
        const size_t HD = hc * D;
        const size_t hc_lr = static_cast<size_t>(cfg_.hc_lr);
        const size_t cs = static_cast<size_t>(kChunkSize);
        const size_t ple_E = 16ULL * static_cast<size_t>(cfg_.ple_dim);

        const size_t qkv_z_dim =
            2ULL * static_cast<size_t>(cfg_.ssm_kh) * static_cast<size_t>(cfg_.ssm_d) +
            2ULL * static_cast<size_t>(cfg_.ssm_inner);
        const size_t gdn_bytes =
            align_up(cs * qkv_z_dim * sizeof(float), kGpuAlign) +
            align_up(cs * 2ULL * static_cast<size_t>(cfg_.ssm_vh) * sizeof(float), kGpuAlign) +
            align_up(cs * static_cast<size_t>(cfg_.ssm_inner) * sizeof(float), kGpuAlign);

        const size_t q_out = static_cast<size_t>(cfg_.n_head) * static_cast<size_t>(cfg_.head_dim);
        const size_t kv_out = static_cast<size_t>(cfg_.n_kv_head) * static_cast<size_t>(cfg_.head_dim);
        const size_t qsa_max_sel = static_cast<size_t>(cfg_.qsa_topk + cfg_.qsa_kpool);
        const size_t attn_bytes =
            align_up(cs * 2ULL * q_out * sizeof(float), kGpuAlign) +
            align_up(cs * kv_out * sizeof(float), kGpuAlign) +
            align_up(cs * kv_out * sizeof(float), kGpuAlign) +
            align_up(cs * static_cast<size_t>(cfg_.idx_heads) * static_cast<size_t>(cfg_.idx_dim) * sizeof(float), kGpuAlign) +
            align_up(cs * static_cast<size_t>(cfg_.idx_dim) * sizeof(float), kGpuAlign) +
            align_up(cs * qsa_max_sel * sizeof(int32_t), kGpuAlign) +
            align_up(cs * sizeof(int32_t), kGpuAlign) +
            align_up(cs * q_out * sizeof(float), kGpuAlign);

        const size_t seq_work_bytes = std::max(gdn_bytes, attn_bytes);
        const size_t ff_max = static_cast<size_t>(std::max(cfg_.ff_exp, cfg_.ff_shexp));
        const size_t K = static_cast<size_t>(cfg_.n_expert_used);

        // Pack (exp_weights, exp_ids, h) contiguously so router D2H is ONE cudaMemcpyAsync.
        const size_t pack_w_bytes = align_up(cs * K * sizeof(float), kGpuAlign);
        const size_t pack_ids_bytes = align_up(cs * K * sizeof(uint16_t), kGpuAlign);
        router_pack_ids_off_ = pack_w_bytes;
        router_pack_h_off_ = pack_w_bytes + pack_ids_bytes;

        size_t off = 0;
        const size_t off_res = off; off += align_up(cs * HD * sizeof(float), kGpuAlign);
        const size_t off_xn = off; off += align_up(cs * HD * sizeof(float), kGpuAlign);
        const size_t off_gate = off; off += align_up(cs * HD * sizeof(float), kGpuAlign);
        const size_t off_lo_inj = off; off += align_up(cs * (hc_lr + hc) * sizeof(float), kGpuAlign);
        const size_t off_lo_packed = off; off += align_up(cs * hc_lr * sizeof(float), kGpuAlign);
        const size_t off_inj = off; off += align_up(cs * hc * sizeof(float), kGpuAlign);
        const size_t off_router_pack = off;
        const size_t off_exp_weights = off_router_pack;
        const size_t off_exp_ids = off_router_pack + router_pack_ids_off_;
        const size_t off_h = off_router_pack + router_pack_h_off_;
        off += router_pack_h_off_ + align_up(cs * D * sizeof(float), kGpuAlign);
        const size_t off_block_out = off; off += align_up(cs * D * sizeof(float), kGpuAlign);
        const size_t off_pe = off; off += align_up(cs * ple_E * sizeof(float), kGpuAlign);
        const size_t off_seq_work = off; off += align_up(seq_work_bytes, kGpuAlign);
        const size_t off_moe_scratch = off; off += align_up(2ULL * cs * ff_max * sizeof(float), kGpuAlign);
        const size_t off_cpu_accum = off; off += align_up(cs * D * sizeof(float), kGpuAlign);
        size_t off_logits = 0;
        if (plan_.lm_head_on_gpu) {
            off_logits = off;
            off += align_up(static_cast<size_t>(kLmHeadMultiTile) * static_cast<size_t>(cfg_.vocab_size) * sizeof(float), kGpuAlign);
        }

        scratch_arena_bytes_ = off;
        if (cudaMalloc(&d_scratch_arena_, scratch_arena_bytes_) != cudaSuccess) {
            return fail(Status::error("cudaMalloc failed for d_scratch_arena_"));
        }
        Q4_CUDA_CHECK(cudaMemset(d_scratch_arena_, 0, scratch_arena_bytes_));
        auto* sb = static_cast<uint8_t*>(d_scratch_arena_);
        scratch_.res = reinterpret_cast<float*>(sb + off_res);
        scratch_.xn = reinterpret_cast<float*>(sb + off_xn);
        scratch_.gate = reinterpret_cast<float*>(sb + off_gate);
        scratch_.lo_inj = reinterpret_cast<float*>(sb + off_lo_inj);
        scratch_.lo_packed = reinterpret_cast<float*>(sb + off_lo_packed);
        scratch_.inj = reinterpret_cast<float*>(sb + off_inj);
        scratch_.h = reinterpret_cast<float*>(sb + off_h);
        scratch_.block_out = reinterpret_cast<float*>(sb + off_block_out);
        scratch_.pe = reinterpret_cast<float*>(sb + off_pe);
        scratch_.seq_work = sb + off_seq_work;
        scratch_.exp_ids = reinterpret_cast<uint16_t*>(sb + off_exp_ids);
        scratch_.exp_weights = reinterpret_cast<float*>(sb + off_exp_weights);
        scratch_.moe_scratch = reinterpret_cast<float*>(sb + off_moe_scratch);
        scratch_.cpu_accum = reinterpret_cast<float*>(sb + off_cpu_accum);
        scratch_.logits = plan_.lm_head_on_gpu ? reinterpret_cast<float*>(sb + off_logits) : nullptr;

        mailbox_slot_d2h_bytes_ = align_up(router_pack_h_off_ + cs * D * sizeof(float), 64ULL);
        mailbox_slot_stride_ = mailbox_slot_d2h_bytes_ + align_up(cs * D * sizeof(float), 64ULL);
        if (2ULL * mailbox_slot_stride_ > cuda_ctx_.pinned_mailbox_bytes) {
            return fail(Status::error("Pinned mailbox too small for double-buffered router pack"));
        }
    }

    // Clamp Tier-1 hot-expert VRAM against actual free VRAM remaining after dense+scratch,
    // preserving KvState, blk.40 MTP dense (if enabled), and the WDDM reserve.
    size_t hot_vram_bytes = plan_.vram_hot_expert_bytes;
    {
        size_t free_now = 0;
        size_t total_now = 0;
        if (cudaMemGetInfo(&free_now, &total_now) == cudaSuccess) {
            // Preserve >= 576 MiB WDDM headroom so GPU hot-expert promotion never induces PCIe paging.
            const size_t reserve_bytes = std::max<size_t>(vram_reserve_mb, 576ULL) * kMiB;
            const size_t kv_est = compute_kv_state_est_bytes(cfg_, plan_.effective_ctx, plan_.mtp_dense_on_gpu);
            const size_t mtp_est = plan_.mtp_dense_on_gpu ? compute_mtp_dense_bytes(gguf_, cfg_) : 0ULL;
            const size_t safety = 8ULL * kMiB;
            const size_t must_keep = reserve_bytes + kv_est + mtp_est + safety;
            const size_t max_hot = (free_now > must_keep) ? (free_now - must_keep) : 0ULL;
            hot_vram_bytes = std::min(hot_vram_bytes, max_hot);
        }
    }

    if (!(st = expert_cache_.init(gguf_, cfg_, &store_, hot_vram_bytes, plan_.ram_arena_bytes,
                                  use_mmap_experts, gguf_path)).is_ok()) {
        return fail(st);
    }
    const size_t actual_vram_bytes = expert_cache_.vram_cache_bytes();
    const size_t actual_vram_slots =
        (expert_cache_.trunk_slot_bytes() > 0) ? (actual_vram_bytes / expert_cache_.trunk_slot_bytes()) : 0ULL;
    if (actual_vram_bytes != plan_.vram_hot_expert_bytes) {
        plan_.vram_hot_expert_bytes = actual_vram_bytes;
        plan_.vram_hot_expert_slots = actual_vram_slots;
        const size_t pos = plan_.summary.find("hot_experts=");
        const size_t end_pos = (pos != std::string::npos) ? plan_.summary.find(", RAM arena=", pos) : std::string::npos;
        if (pos != std::string::npos && end_pos != std::string::npos) {
            char hot_buf[128];
            std::snprintf(hot_buf, sizeof(hot_buf),
                          "hot_experts=%.1f MiB (%zu trunk slots @ %.2f MiB)",
                          static_cast<double>(actual_vram_bytes) / static_cast<double>(kMiB),
                          actual_vram_slots,
                          static_cast<double>(expert_cache_.trunk_slot_bytes()) / static_cast<double>(kMiB));
            plan_.summary.replace(pos, end_pos - pos, hot_buf);
        }
    }

    // Keep checkpoint in <=64 MiB pinned host memory so MtpDrafter's ~52.5 MiB VRAM budget is never squeezed.
    if (!(st = kv_state_.allocate(cfg_, plan_.effective_ctx, plan_.mtp_dense_on_gpu, /*force_host_checkpoint=*/true)).is_ok()) {
        return fail(st);
    }

    const TensorDesc* ple_t = gguf_.find_tensor("per_layer_token_embd.weight");
    if (ple_t == nullptr) {
        return fail(Status::error("Missing per_layer_token_embd.weight"));
    }
    if (!(st = ple_cache_.init(&store_, cfg_, ple_t->file_offset, /*cache_mb=*/64)).is_ok()) {
        return fail(st);
    }

    h_tok_emb_.assign(static_cast<size_t>(kChunkSize) * static_cast<size_t>(cfg_.dim), 0.0f);
    h_pe_.assign(static_cast<size_t>(kChunkSize) * 16ULL * static_cast<size_t>(cfg_.ple_dim), 0.0f);
    h_miss_ids_.assign(static_cast<size_t>(kChunkSize) * static_cast<size_t>(cfg_.n_expert_used), 0);
    h_miss_weights_.assign(static_cast<size_t>(kChunkSize) * static_cast<size_t>(cfg_.n_expert_used), 0.0f);
    vram_views_.reserve(static_cast<size_t>(cfg_.n_expert_used));
    vram_weights_.reserve(static_cast<size_t>(cfg_.n_expert_used));
    decode_miss_ids_.reserve(static_cast<size_t>(cfg_.n_expert_used));
    decode_miss_weights_.reserve(static_cast<size_t>(cfg_.n_expert_used));

    start_ple_worker();
    profiler_.reset();
    token_counter_ = 0;
    loaded_ = true;
    return Status::ok();
}

Status Qwen4Model::reset() {
    if (!loaded_) {
        return Status::error("Qwen4Model::reset: model not loaded");
    }
    Status st = kv_state_.reset(cuda_ctx_.compute_stream);
    if (!st.is_ok()) {
        return st;
    }
    Q4_CUDA_CHECK(cudaStreamSynchronize(cuda_ctx_.compute_stream));
    return Status::ok();
}

Status Qwen4Model::lookup_token_embedding(int32_t token_id, float* out_emb_2048) const {
    if (!loaded_) {
        return Status::error("Qwen4Model::lookup_token_embedding: model not loaded");
    }
    if (out_emb_2048 == nullptr || token_id < 0 || token_id >= cfg_.vocab_size) {
        return Status::error("Qwen4Model::lookup_token_embedding: invalid token_id or output pointer");
    }
    return lookup_token_embeddings_batch(&token_id, 1, out_emb_2048);
}

Status Qwen4Model::lookup_token_embeddings_batch(const int32_t* tokens, int n, float* out_emb) const {
    if (n <= 0) {
        return Status::ok();
    }
    if (tokens == nullptr || out_emb == nullptr) {
        return Status::error("lookup_token_embeddings_batch: null argument");
    }
    for (int t = 0; t < n; ++t) {
        if (tokens[t] < 0 || tokens[t] >= cfg_.vocab_size) {
            return Status::error("Token id out of vocabulary range: " + std::to_string(tokens[t]));
        }
    }

    if (n == 1) {
        const int32_t tid = tokens[0];
        {
            std::lock_guard<std::mutex> lk(emb_cache_mu_);
            auto it = emb_map_.find(tid);
            if (it != emb_map_.end()) {
                emb_lru_.splice(emb_lru_.begin(), emb_lru_, it->second.first);
                cpu::dequant_row(t_tok_embd_, it->second.second.data(), out_emb, cfg_.dim);
                return Status::ok();
            }
        }
        std::vector<uint8_t> row_raw(tok_embd_row_bytes_);
        Status st = store_.read_sync(
            tok_embd_offset_ + static_cast<uint64_t>(tid) * static_cast<uint64_t>(tok_embd_row_bytes_),
            tok_embd_row_bytes_, row_raw.data());
        if (!st.is_ok()) {
            return st;
        }
        cpu::dequant_row(t_tok_embd_, row_raw.data(), out_emb, cfg_.dim);
        {
            std::lock_guard<std::mutex> lk(emb_cache_mu_);
            if (emb_map_.find(tid) == emb_map_.end()) {
                if (emb_map_.size() >= kMaxEmbCacheRows && !emb_lru_.empty()) {
                    const int32_t evict_id = emb_lru_.back();
                    emb_lru_.pop_back();
                    emb_map_.erase(evict_id);
                }
                emb_lru_.push_front(tid);
                emb_map_.emplace(tid, std::make_pair(emb_lru_.begin(), std::move(row_raw)));
            }
        }
        return Status::ok();
    }

    const size_t dim_u = static_cast<size_t>(cfg_.dim);
    std::vector<int32_t> miss_toks;
    std::unordered_map<int32_t, size_t> miss_idx_map;
    std::vector<int> token_miss_pos(static_cast<size_t>(n), -1);

    {
        std::lock_guard<std::mutex> lk(emb_cache_mu_);
        for (int t = 0; t < n; ++t) {
            const int32_t tid = tokens[t];
            auto it = emb_map_.find(tid);
            if (it != emb_map_.end()) {
                emb_lru_.splice(emb_lru_.begin(), emb_lru_, it->second.first);
                cpu::dequant_row(t_tok_embd_, it->second.second.data(),
                                 out_emb + static_cast<size_t>(t) * dim_u, cfg_.dim);
            } else {
                auto mit = miss_idx_map.find(tid);
                if (mit != miss_idx_map.end()) {
                    token_miss_pos[static_cast<size_t>(t)] = static_cast<int>(mit->second);
                } else {
                    const size_t idx = miss_toks.size();
                    miss_toks.push_back(tid);
                    miss_idx_map.emplace(tid, idx);
                    token_miss_pos[static_cast<size_t>(t)] = static_cast<int>(idx);
                }
            }
        }
    }

    if (miss_toks.empty()) {
        return Status::ok();
    }

    std::vector<uint8_t> raw_misses(miss_toks.size() * tok_embd_row_bytes_);
    std::vector<IoRequest> reqs(miss_toks.size());
    for (size_t i = 0; i < miss_toks.size(); ++i) {
        reqs[i].offset = tok_embd_offset_ + static_cast<uint64_t>(miss_toks[i]) * static_cast<uint64_t>(tok_embd_row_bytes_);
        reqs[i].size = tok_embd_row_bytes_;
        reqs[i].dst = raw_misses.data() + i * tok_embd_row_bytes_;
    }

    Status st = store_.read_batch(reqs);
    if (!st.is_ok()) {
        return st;
    }

    for (int t = 0; t < n; ++t) {
        const int mp = token_miss_pos[static_cast<size_t>(t)];
        if (mp >= 0) {
            cpu::dequant_row(t_tok_embd_,
                             raw_misses.data() + static_cast<size_t>(mp) * tok_embd_row_bytes_,
                             out_emb + static_cast<size_t>(t) * dim_u,
                             cfg_.dim);
        }
    }

    {
        std::lock_guard<std::mutex> lk(emb_cache_mu_);
        for (size_t i = 0; i < miss_toks.size(); ++i) {
            const int32_t tid = miss_toks[i];
            if (emb_map_.find(tid) != emb_map_.end()) {
                continue;
            }
            if (emb_map_.size() >= kMaxEmbCacheRows && !emb_lru_.empty()) {
                const int32_t evict_id = emb_lru_.back();
                emb_lru_.pop_back();
                emb_map_.erase(evict_id);
            }
            emb_lru_.push_front(tid);
            std::vector<uint8_t> row_copy(
                raw_misses.data() + i * tok_embd_row_bytes_,
                raw_misses.data() + (i + 1) * tok_embd_row_bytes_);
            emb_map_.emplace(tid, std::make_pair(emb_lru_.begin(), std::move(row_copy)));
        }
    }

    return Status::ok();
}

Status Qwen4Model::compute_lm_head(const float* d_h_2048, float* out_logits_host, cudaStream_t s) const {
    return compute_lm_head_batch(d_h_2048, 1, out_logits_host, s);
}

Status Qwen4Model::compute_lm_head_batch(const float* d_h_batch,
                                         int n,
                                         float* out_logits_host,
                                         cudaStream_t s) const {
    if (!loaded_) {
        return Status::error("Qwen4Model::compute_lm_head: model not loaded");
    }
    if (n <= 0) {
        return Status::ok();
    }
    if (d_h_batch == nullptr || out_logits_host == nullptr) {
        return Status::error("Qwen4Model::compute_lm_head: null input or output pointer");
    }

    std::lock_guard<std::mutex> lk(lm_head_mu_);
    const int D = cfg_.dim;
    const int V = cfg_.vocab_size;

    if (plan_.lm_head_on_gpu && d_output_weight_ != nullptr && scratch_.logits != nullptr) {
        for (int t0 = 0; t0 < n; t0 += kLmHeadMultiTile) {
            const int nt = std::min(kLmHeadMultiTile, n - t0);
            cuda::gemv(t_output_, d_output_weight_, V, D,
                       d_h_batch + static_cast<size_t>(t0) * static_cast<size_t>(D),
                       scratch_.logits, nt, s);
            const size_t copy_bytes = static_cast<size_t>(nt) * static_cast<size_t>(V) * sizeof(float);
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                out_logits_host + static_cast<size_t>(t0) * static_cast<size_t>(V),
                scratch_.logits,
                copy_bytes,
                cudaMemcpyDeviceToHost,
                s));
            Q4_CUDA_CHECK(cudaStreamSynchronize(s));
        }
        return Status::ok();
    }

    // Fast VNNI CPU fallback when output.weight is resident on CPU (--lm-head-cpu or tight VRAM).
    const size_t in_needed = static_cast<size_t>(n) * static_cast<size_t>(D);
    if (h_lm_head_in_.size() < in_needed) {
        h_lm_head_in_.resize(in_needed);
    }
    Q4_CUDA_CHECK(cudaMemcpyAsync(h_lm_head_in_.data(), d_h_batch,
                                  in_needed * sizeof(float), cudaMemcpyDeviceToHost, s));
    Q4_CUDA_CHECK(cudaStreamSynchronize(s));

    if (!h_output_weight_.empty()) {
        if (n == 1) {
            cpu::gemv_f32(t_output_, h_output_weight_.data(), V, D,
                          h_lm_head_in_.data(), out_logits_host, pool_.get());
        } else {
            cpu::gemm_f32(t_output_, h_output_weight_.data(), V, D,
                          h_lm_head_in_.data(), n, out_logits_host, pool_.get());
        }
        return Status::ok();
    }

    constexpr int kSlabRows = 4096;
    const int max_slab_rows = std::min(kSlabRows, V);
    std::vector<uint8_t> slab(static_cast<size_t>(max_slab_rows) * output_row_bytes_);
    std::vector<float> slab_out(static_cast<size_t>(n) * static_cast<size_t>(max_slab_rows));

    for (int r0 = 0; r0 < V; r0 += kSlabRows) {
        const int rows_now = std::min(kSlabRows, V - r0);
        const size_t read_bytes = static_cast<size_t>(rows_now) * output_row_bytes_;
        Status rst = store_.read_sync(
            output_weight_offset_ + static_cast<uint64_t>(r0) * static_cast<uint64_t>(output_row_bytes_),
            read_bytes,
            slab.data());
        if (!rst.is_ok()) {
            return rst;
        }
        if (n == 1) {
            cpu::gemv_f32(t_output_, slab.data(), rows_now, D,
                          h_lm_head_in_.data(), slab_out.data(), pool_.get());
            std::memcpy(out_logits_host + r0,
                        slab_out.data(),
                        static_cast<size_t>(rows_now) * sizeof(float));
        } else {
            cpu::gemm_f32(t_output_, slab.data(), rows_now, D,
                          h_lm_head_in_.data(), n, slab_out.data(), pool_.get());
            for (int t = 0; t < n; ++t) {
                std::memcpy(out_logits_host + static_cast<size_t>(t) * static_cast<size_t>(V) + r0,
                            slab_out.data() + static_cast<size_t>(t) * static_cast<size_t>(rows_now),
                            static_cast<size_t>(rows_now) * sizeof(float));
            }
        }
    }
    return Status::ok();
}

Status Qwen4Model::run_hc_mix(const float* d_res_in,
                              int n,
                              const float* d_norm,
                              GGMLType t_di,
                              const void* d_di,
                              GGMLType t_up,
                              const void* d_up,
                              int dw,
                              float* d_h_out,
                              float* d_inj_out,
                              cudaStream_t s) {
    const int D = cfg_.dim;
    const int hc = cfg_.hc;
    const int HD = hc * D;
    const int hc_lr = cfg_.hc_lr;

    cuda::hc_rmsnorm_streams(d_res_in, d_norm, scratch_.xn, n, hc, D, cfg_.eps, s);
    cuda::gemv(t_di, d_di, dw, HD, scratch_.xn, scratch_.lo_inj, n, s);
    cuda::hc_silu_split_inject(scratch_.lo_inj, d_inj_out, n, hc, hc_lr, dw, s);

    const float* d_lo_in = scratch_.lo_inj;
    if (n > 1 && dw != hc_lr) {
        Q4_CUDA_CHECK(cudaMemcpy2DAsync(
            scratch_.lo_packed,
            static_cast<size_t>(hc_lr) * sizeof(float),
            scratch_.lo_inj,
            static_cast<size_t>(dw) * sizeof(float),
            static_cast<size_t>(hc_lr) * sizeof(float),
            static_cast<size_t>(n),
            cudaMemcpyDeviceToDevice,
            s));
        d_lo_in = scratch_.lo_packed;
    }

    cuda::gemv(t_up, d_up, HD, hc_lr, d_lo_in, scratch_.gate, n, s);
    cuda::hc_gated_mean(scratch_.xn, scratch_.gate, d_h_out, n, hc, D, s);
    return Status::ok();
}

Status Qwen4Model::run_chunk(const int32_t* chunk_tokens,
                             int n,
                             bool want_logits,
                             bool want_hidden,
                             bool all_tokens,
                             float* out_logits,
                             float* out_hidden) {
    cudaStream_t s = cuda_ctx_.compute_stream;
    const int D = cfg_.dim;
    const int hc = cfg_.hc;
    const int HD = hc * D;
    const int hc_lr = cfg_.hc_lr;
    const int K = cfg_.n_expert_used;
    const int pos0 = kv_state_.pos;

    Status st = lookup_token_embeddings_batch(chunk_tokens, n, h_tok_emb_.data());
    if (!st.is_ok()) {
        return st;
    }

    Q4_CUDA_CHECK(cudaMemcpyAsync(
        scratch_.h, h_tok_emb_.data(),
        static_cast<size_t>(n) * static_cast<size_t>(D) * sizeof(float),
        cudaMemcpyHostToDevice, s));

    for (int sh = 0; sh < hc; ++sh) {
        Q4_CUDA_CHECK(cudaMemcpy2DAsync(
            scratch_.res + static_cast<size_t>(sh) * static_cast<size_t>(D),
            static_cast<size_t>(HD) * sizeof(float),
            scratch_.h,
            static_cast<size_t>(D) * sizeof(float),
            static_cast<size_t>(D) * sizeof(float),
            static_cast<size_t>(n),
            cudaMemcpyDeviceToDevice,
            s));
    }

    // Kick off async PLE NVMe gather while blk.0 runs (or synchronously if ple_layer == 0).
    bool ple_pending_async = false;
    PleJobGuard ple_guard([this, &ple_pending_async]() {
        if (ple_pending_async) {
            (void)wait_ple_job();
            ple_pending_async = false;
        }
    });

    if (cfg_.ple_layer > 0) {
        enqueue_ple_job(chunk_tokens, n);
        ple_pending_async = true;
    } else {
        const auto t_ple = std::chrono::steady_clock::now();
        st = ple_cache_.gather_tokens(chunk_tokens, n, kv_state_.ple_prev, h_pe_.data());
        profiler_.record_stage(Stage::PLE, elapsed_ms(t_ple));
        if (!st.is_ok()) {
            return st;
        }
    }

    // Sub-layout inside scratch_.seq_work.
    const size_t cs = static_cast<size_t>(kChunkSize);
    const size_t qkv_dim =
        2ULL * static_cast<size_t>(cfg_.ssm_kh) * static_cast<size_t>(cfg_.ssm_d) +
        static_cast<size_t>(cfg_.ssm_inner);
    const size_t qkv_stride = qkv_dim + static_cast<size_t>(cfg_.ssm_inner);
    auto* d_qkv_z = reinterpret_cast<float*>(scratch_.seq_work);
    auto* d_ba = reinterpret_cast<float*>(scratch_.seq_work + align_up(cs * qkv_stride * sizeof(float), kGpuAlign));
    auto* d_gdn_out = reinterpret_cast<float*>(
        reinterpret_cast<uint8_t*>(d_ba) +
        align_up(cs * 2ULL * static_cast<size_t>(cfg_.ssm_vh) * sizeof(float), kGpuAlign));

    const size_t q_out = static_cast<size_t>(cfg_.n_head) * static_cast<size_t>(cfg_.head_dim);
    const size_t kv_out = static_cast<size_t>(cfg_.n_kv_head) * static_cast<size_t>(cfg_.head_dim);
    const size_t qsa_max_sel = static_cast<size_t>(cfg_.qsa_topk + cfg_.qsa_kpool);
    auto* d_q_gated = reinterpret_cast<float*>(scratch_.seq_work);
    auto* d_k = reinterpret_cast<float*>(scratch_.seq_work + align_up(cs * 2ULL * q_out * sizeof(float), kGpuAlign));
    auto* d_v = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_k) + align_up(cs * kv_out * sizeof(float), kGpuAlign));
    auto* d_ixq = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_v) + align_up(cs * kv_out * sizeof(float), kGpuAlign));
    auto* d_ixk = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_ixq) +
        align_up(cs * static_cast<size_t>(cfg_.idx_heads) * static_cast<size_t>(cfg_.idx_dim) * sizeof(float), kGpuAlign));
    auto* d_sel_pos = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(d_ixk) +
        align_up(cs * static_cast<size_t>(cfg_.idx_dim) * sizeof(float), kGpuAlign));
    auto* d_sel_cnt = reinterpret_cast<int32_t*>(reinterpret_cast<uint8_t*>(d_sel_pos) +
        align_up(cs * qsa_max_sel * sizeof(int32_t), kGpuAlign));
    auto* d_attn_pre_o = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_sel_cnt) +
        align_up(cs * sizeof(int32_t), kGpuAlign));

    // Double-buffered pinned mailbox slots so layer l+1 never races with layer l H2D copy.
    auto* mailbox_base = static_cast<uint8_t*>(cuda_ctx_.pinned_mailbox);

    for (int l = 0; l < cfg_.n_layers; ++l) {
        const LayerGpuWeights& lw = layers_[static_cast<size_t>(l)];

        if (l == cfg_.ple_layer) {
            const auto t_ple = std::chrono::steady_clock::now();
            if (ple_pending_async) {
                st = wait_ple_job();
                ple_pending_async = false;
                ple_guard.dismiss();
                if (!st.is_ok()) {
                    return st;
                }
            }
            const int ple_E = 16 * cfg_.ple_dim;
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                scratch_.pe, h_pe_.data(),
                static_cast<size_t>(n) * static_cast<size_t>(ple_E) * sizeof(float),
                cudaMemcpyHostToDevice, s));
            cuda::gemv(lw.t_ple_key, lw.ple_key, HD, ple_E, scratch_.pe, scratch_.gate, n, s);
            cuda::gemv(lw.t_ple_value, lw.ple_value, D, ple_E, scratch_.pe, scratch_.block_out, n, s);
            cuda::ple_gate_and_conv(
                scratch_.res, scratch_.gate, scratch_.block_out,
                lw.ple_norm_key, lw.ple_norm_query, lw.ple_norm_conv,
                lw.ple_conv_bf16, kv_state_.ple_conv(),
                n, hc, D, cfg_.ple_conv_k, cfg_.ple_ngram, cfg_.eps, s);
            profiler_.record_stage(Stage::PLE, elapsed_ms(t_ple));
        }

        // Pre-Attention HC mixer.
        if (!(st = run_hc_mix(scratch_.res, n, lw.hc_attn_norm,
                              lw.t_hc_attn_di, lw.hc_attn_down_inject,
                              lw.t_hc_attn_up, lw.hc_attn_up, hc_lr + hc,
                              scratch_.h, scratch_.inj, s)).is_ok()) {
            return st;
        }

        // Sequence mixer (GDN or Sparse Attention).
        if (lw.is_recurrent) {
            cuda::gemv(lw.t_attn_qkv_gate, lw.attn_qkv_gate,
                       static_cast<int>(qkv_stride), D, scratch_.h, d_qkv_z, n, s);
            cuda::gemv(lw.t_ssm_beta_alpha, lw.ssm_beta_alpha,
                       2 * cfg_.ssm_vh, D, scratch_.h, d_ba, n, s);
            cuda::gdn_conv1d_silu(d_qkv_z, lw.ssm_conv, kv_state_.delta_conv(lw.seq_idx),
                                  n, static_cast<int>(qkv_dim), static_cast<int>(qkv_stride), cfg_.ssm_conv_k, s);
            cuda::gdn_l2_norm_qk(d_qkv_z, n, cfg_.ssm_kh, cfg_.ssm_d, static_cast<int>(qkv_stride), cfg_.eps, s);
            cuda::gdn_recurrence_and_norm(
                d_qkv_z, d_ba, lw.ssm_a, lw.ssm_dt, lw.ssm_norm,
                kv_state_.delta_state(lw.seq_idx), d_gdn_out,
                n, cfg_.ssm_kh, cfg_.ssm_vh, cfg_.ssm_d, static_cast<int>(qkv_stride),
                cfg_.eps, /*gdn_sigmoid_gate=*/true, s);
            cuda::gemv(lw.t_ssm_out, lw.ssm_out, D, cfg_.ssm_inner, d_gdn_out, scratch_.block_out, n, s);
        } else {
            cuda::gemv(lw.t_attn_q, lw.attn_q, 2 * static_cast<int>(q_out), D, scratch_.h, d_q_gated, n, s);
            cuda::gemv(lw.t_attn_k, lw.attn_k, static_cast<int>(kv_out), D, scratch_.h, d_k, n, s);
            cuda::gemv(lw.t_attn_v, lw.attn_v, static_cast<int>(kv_out), D, scratch_.h, d_v, n, s);
            cuda::gemv(lw.t_ix_q_proj, lw.ix_q_proj, cfg_.idx_heads * cfg_.idx_dim, D, scratch_.h, d_ixq, n, s);
            cuda::gemv(lw.t_ix_k_proj, lw.ix_k_proj, cfg_.idx_dim, D, scratch_.h, d_ixk, n, s);

            cuda::qsa_indexer_select(
                d_ixq, d_ixk, lw.ix_q_norm, lw.ix_k_norm,
                kv_state_.ix_raw_k(lw.seq_idx), kv_state_.ix_pool_k(lw.seq_idx),
                d_sel_pos, d_sel_cnt,
                n, pos0, kv_state_.max_ctx(),
                cfg_.idx_heads, cfg_.idx_dim, cfg_.qsa_kpool, cfg_.qsa_topk,
                cfg_.n_rot, cfg_.rope_theta, cfg_.eps, s);

            cuda::qk_norm_rope_kv_quant(
                d_q_gated, d_k, d_v, lw.attn_q_norm, lw.attn_k_norm,
                kv_state_.kv_q8_k(lw.seq_idx), kv_state_.kv_scale_k(lw.seq_idx),
                kv_state_.kv_q8_v(lw.seq_idx), kv_state_.kv_scale_v(lw.seq_idx),
                n, pos0, cfg_.n_head, cfg_.n_kv_head, cfg_.head_dim,
                cfg_.n_rot, cfg_.rope_theta, cfg_.eps, s);

            cuda::gqa_sparse_attention_gated(
                d_q_gated,
                kv_state_.kv_q8_k(lw.seq_idx), kv_state_.kv_scale_k(lw.seq_idx),
                kv_state_.kv_q8_v(lw.seq_idx), kv_state_.kv_scale_v(lw.seq_idx),
                d_sel_pos, d_sel_cnt, d_attn_pre_o,
                n, pos0, cfg_.n_head, cfg_.n_kv_head, cfg_.head_dim,
                static_cast<int>(qsa_max_sel), s);

            cuda::gemv(lw.t_attn_output, lw.attn_output, D, static_cast<int>(q_out), d_attn_pre_o, scratch_.block_out, n, s);
        }

        cuda::hc_combine_add(scratch_.res, scratch_.block_out, scratch_.inj, n, hc, D, s);

        // Pre-FFN HC mixer.
        if (!(st = run_hc_mix(scratch_.res, n, lw.hc_ffn_norm,
                              lw.t_hc_ffn_di, lw.hc_ffn_down_inject,
                              lw.t_hc_ffn_up, lw.hc_ffn_up, hc_lr + hc,
                              scratch_.h, scratch_.inj, s)).is_ok()) {
            return st;
        }

        // Concurrent GPU/CPU 3-Tier MoE FFN.
        cuda::moe_router_top8(scratch_.h, lw.ffn_gate_inp,
                              scratch_.exp_ids, scratch_.exp_weights,
                              n, cfg_.n_expert, K, s);

        uint8_t* mbox = mailbox_base + static_cast<size_t>(l & 1) * mailbox_slot_stride_;
        auto* h_weights = reinterpret_cast<float*>(mbox);
        auto* h_ids = reinterpret_cast<uint16_t*>(mbox + router_pack_ids_off_);
        auto* h_in = reinterpret_cast<float*>(mbox + router_pack_h_off_);
        auto* h_cpu_accum = reinterpret_cast<float*>(mbox + mailbox_slot_d2h_bytes_);

        const size_t d2h_bytes =
            router_pack_h_off_ + static_cast<size_t>(n) * static_cast<size_t>(D) * sizeof(float);
        Q4_CUDA_CHECK(cudaMemcpyAsync(
            mbox, scratch_.exp_weights, d2h_bytes, cudaMemcpyDeviceToHost, s));
        Q4_CUDA_CHECK(cudaEventRecord(cuda_ctx_.router_done_event, s));

        // Immediately schedule shared expert on GPU compute_stream while router D2H completes.
        if (lw.t_sh_gate == lw.t_sh_up && lw.t_sh_up == lw.t_sh_down) {
            cuda::moe_shared_expert(
                scratch_.h, lw.ffn_gate_inp_shexp, lw.t_sh_gate,
                lw.ffn_gate_shexp, lw.ffn_up_shexp, lw.ffn_down_shexp,
                scratch_.block_out, scratch_.moe_scratch, n, D, cfg_.ff_shexp, s);
        } else {
            return Status::error("Shared expert tensors have mismatched types in layer " + std::to_string(l));
        }

        const auto t_rwait = std::chrono::steady_clock::now();
        Q4_CUDA_CHECK(cudaEventSynchronize(cuda_ctx_.router_done_event));
        profiler_.record_stage(Stage::ROUTER, elapsed_ms(t_rwait));

        const uint16_t layer_u16 = static_cast<uint16_t>(l);
        if (n == 1) {
            vram_views_.clear();
            vram_weights_.clear();
            decode_miss_ids_.clear();
            decode_miss_weights_.clear();

            for (int k = 0; k < K; ++k) {
                const uint16_t eid = h_ids[k];
                const float w = h_weights[k];
                ExpertView ev;
                if (expert_cache_.get_vram_expert(layer_u16, eid, ev)) {
                    profiler_.record_expert_access(1);
                    vram_views_.push_back(ev);
                    vram_weights_.push_back(w);
                } else {
                    decode_miss_ids_.push_back(eid);
                    decode_miss_weights_.push_back(w);
                }
            }

            if (!vram_views_.empty()) {
                cuda::moe_vram_experts_add(
                    scratch_.h, vram_views_.data(), vram_weights_.data(),
                    static_cast<int>(vram_views_.size()),
                    scratch_.block_out, scratch_.moe_scratch, D, cfg_.ff_exp, s);
            }

            if (!decode_miss_ids_.empty()) {
                const auto t_cpu = std::chrono::steady_clock::now();
                st = cpu::moe_run_cpu_experts(
                    layer_u16, h_in,
                    decode_miss_ids_.data(), decode_miss_weights_.data(),
                    static_cast<int>(decode_miss_ids_.size()),
                    expert_cache_, *pool_, &profiler_, h_cpu_accum, D, cfg_.ff_exp, use_cpu_vnni_);
                profiler_.record_stage(Stage::MOE_CPU, elapsed_ms(t_cpu));
                if (!st.is_ok()) {
                    return st;
                }
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    scratch_.cpu_accum, h_cpu_accum,
                    static_cast<size_t>(D) * sizeof(float),
                    cudaMemcpyHostToDevice, s));
                cuda::vec_add_f32(scratch_.block_out, scratch_.cpu_accum, D, s);
            }
        } else {
            bool any_cpu_miss = false;
            for (int t = 0; t < n; ++t) {
                vram_views_.clear();
                vram_weights_.clear();
                for (int k = 0; k < K; ++k) {
                    const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k);
                    const uint16_t eid = h_ids[idx];
                    const float w = h_weights[idx];
                    ExpertView ev;
                    if (expert_cache_.get_vram_expert(layer_u16, eid, ev)) {
                        profiler_.record_expert_access(1);
                        vram_views_.push_back(ev);
                        vram_weights_.push_back(w);
                        h_miss_ids_[idx] = cpu::kSkipExpertId;
                        h_miss_weights_[idx] = 0.0f;
                    } else {
                        h_miss_ids_[idx] = eid;
                        h_miss_weights_[idx] = w;
                        any_cpu_miss = true;
                    }
                }
                if (!vram_views_.empty()) {
                    cuda::moe_vram_experts_add(
                        scratch_.h + static_cast<size_t>(t) * static_cast<size_t>(D),
                        vram_views_.data(), vram_weights_.data(),
                        static_cast<int>(vram_views_.size()),
                        scratch_.block_out + static_cast<size_t>(t) * static_cast<size_t>(D),
                        scratch_.moe_scratch, D, cfg_.ff_exp, s);
                }
            }

            if (any_cpu_miss) {
                const auto t_cpu = std::chrono::steady_clock::now();
                st = cpu::moe_run_cpu_experts_batch(
                    layer_u16, h_in,
                    h_miss_ids_.data(), h_miss_weights_.data(),
                    n, K,
                    expert_cache_, *pool_, &profiler_, h_cpu_accum, D, cfg_.ff_exp, use_cpu_vnni_);
                profiler_.record_stage(Stage::MOE_CPU, elapsed_ms(t_cpu));
                if (!st.is_ok()) {
                    return st;
                }
                Q4_CUDA_CHECK(cudaMemcpyAsync(
                    scratch_.cpu_accum, h_cpu_accum,
                    static_cast<size_t>(n) * static_cast<size_t>(D) * sizeof(float),
                    cudaMemcpyHostToDevice, s));
                cuda::vec_add_f32(scratch_.block_out, scratch_.cpu_accum, n * D, s);
            }
        }

        cuda::hc_combine_add(scratch_.res, scratch_.block_out, scratch_.inj, n, hc, D, s);
    }

    kv_state_.pos += n;

    if (all_tokens) {
        if (want_hidden && out_hidden != nullptr) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                out_hidden, scratch_.res,
                static_cast<size_t>(n) * static_cast<size_t>(HD) * sizeof(float),
                cudaMemcpyDeviceToHost, s));
        }
        if (want_logits && out_logits != nullptr) {
            const auto t_lm = std::chrono::steady_clock::now();
            if (!(st = run_hc_mix(scratch_.res, n, d_out_hc_norm_,
                                  t_out_hc_down_, d_out_hc_down_,
                                  t_out_hc_up_, d_out_hc_up_, hc_lr,
                                  scratch_.h, nullptr, s)).is_ok()) {
                return st;
            }
            st = compute_lm_head_batch(scratch_.h, n, out_logits, s);
            profiler_.record_stage(Stage::LM_HEAD, elapsed_ms(t_lm));
            if (!st.is_ok()) {
                return st;
            }
        } else if (want_hidden && out_hidden != nullptr) {
            Q4_CUDA_CHECK(cudaStreamSynchronize(s));
        }
    } else {
        const float* d_res_last = scratch_.res + static_cast<size_t>(n - 1) * static_cast<size_t>(HD);
        if (want_hidden && out_hidden != nullptr) {
            Q4_CUDA_CHECK(cudaMemcpyAsync(
                out_hidden, d_res_last,
                static_cast<size_t>(HD) * sizeof(float),
                cudaMemcpyDeviceToHost, s));
        }
        if (want_logits && out_logits != nullptr) {
            const auto t_lm = std::chrono::steady_clock::now();
            if (!(st = run_hc_mix(d_res_last, 1, d_out_hc_norm_,
                                  t_out_hc_down_, d_out_hc_down_,
                                  t_out_hc_up_, d_out_hc_up_, hc_lr,
                                  scratch_.h, nullptr, s)).is_ok()) {
                return st;
            }
            st = compute_lm_head_batch(scratch_.h, 1, out_logits, s);
            profiler_.record_stage(Stage::LM_HEAD, elapsed_ms(t_lm));
            if (!st.is_ok()) {
                return st;
            }
        } else if (want_hidden && out_hidden != nullptr) {
            Q4_CUDA_CHECK(cudaStreamSynchronize(s));
        }
    }

    // Eagerly fill Tier-1 VRAM slots after every prefill chunk and decode/verify step
    // until full, then promote hottest Tier-2 experts periodically in steady state.
    token_counter_ += static_cast<uint64_t>(n);
    if (expert_cache_.vram_slot_count() > 0) {
        const bool eager = expert_cache_.has_empty_vram_slots();
        if (eager || n > 1 || (token_counter_ % 4ULL) == 0ULL) {
            // Ensure copy_stream waits until compute_stream finishes reading all Tier-1 slots in this chunk.
            Q4_CUDA_CHECK(cudaEventRecord(cuda_ctx_.router_done_event, s));
            Q4_CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_.copy_stream, cuda_ctx_.router_done_event, 0));
            expert_cache_.maybe_promote_to_vram(cuda_ctx_.copy_stream, eager ? 24 : 4, eager);
        }
    }

    return Status::ok();
}

Status Qwen4Model::forward(const int32_t* tokens,
                           int n_tokens,
                           float* out_logits_last,
                           float* out_hidden_last) {
    if (!loaded_) {
        return Status::error("Qwen4Model::forward: model not loaded");
    }
    if (n_tokens == 0) {
        return Status::ok();
    }
    if (n_tokens < 0 || tokens == nullptr) {
        return Status::error("Qwen4Model::forward: invalid tokens or n_tokens");
    }
    if (kv_state_.pos + n_tokens > kv_state_.max_ctx()) {
        return Status::error("Qwen4Model::forward: context length exceeded (" +
                             std::to_string(kv_state_.pos + n_tokens) + " > " +
                             std::to_string(kv_state_.max_ctx()) + ")");
    }

    for (int offset = 0; offset < n_tokens; offset += kChunkSize) {
        const int chunk_n = std::min(kChunkSize, n_tokens - offset);
        const bool is_last = (offset + chunk_n == n_tokens);
        Status st = run_chunk(
            tokens + offset,
            chunk_n,
            is_last && (out_logits_last != nullptr),
            is_last && (out_hidden_last != nullptr),
            /*all_tokens=*/false,
            out_logits_last,
            out_hidden_last);
        if (!st.is_ok()) {
            return st;
        }
    }
    return Status::ok();
}

Status Qwen4Model::forward_multi(const int32_t* tokens,
                                 int n_tokens,
                                 float* out_all_logits,
                                 float* out_all_hidden) {
    if (!loaded_) {
        return Status::error("Qwen4Model::forward_multi: model not loaded");
    }
    if (n_tokens == 0) {
        return Status::ok();
    }
    if (n_tokens < 0 || tokens == nullptr) {
        return Status::error("Qwen4Model::forward_multi: invalid tokens or n_tokens");
    }
    if (kv_state_.pos + n_tokens > kv_state_.max_ctx()) {
        return Status::error("Qwen4Model::forward_multi: context length exceeded");
    }

    const size_t V = static_cast<size_t>(cfg_.vocab_size);
    const size_t HD = static_cast<size_t>(cfg_.hc) * static_cast<size_t>(cfg_.dim);
    for (int offset = 0; offset < n_tokens; offset += kChunkSize) {
        const int chunk_n = std::min(kChunkSize, n_tokens - offset);
        float* logits_dst = (out_all_logits != nullptr)
                                ? (out_all_logits + static_cast<size_t>(offset) * V)
                                : nullptr;
        float* hidden_dst = (out_all_hidden != nullptr)
                                ? (out_all_hidden + static_cast<size_t>(offset) * HD)
                                : nullptr;
        Status st = run_chunk(
            tokens + offset,
            chunk_n,
            logits_dst != nullptr,
            hidden_dst != nullptr,
            /*all_tokens=*/true,
            logits_dst,
            hidden_dst);
        if (!st.is_ok()) {
            return st;
        }
    }
    return Status::ok();
}

} // namespace q4
