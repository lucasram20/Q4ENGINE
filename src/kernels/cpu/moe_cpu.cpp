#include "kernels/cpu/moe_cpu.h"

#include "kernels/cpu/quant_cpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace q4::cpu {
namespace {

class RamBatchGuard {
public:
    RamBatchGuard(ExpertCache& cache, uint16_t layer, const uint16_t* ids, int count)
        : cache_(cache), layer_(layer), ids_(ids), count_(count) {}

    ~RamBatchGuard() {
        if (active_ && ids_ != nullptr && count_ > 0) {
            cache_.release_ram_batch(layer_, ids_, count_);
        }
    }

    RamBatchGuard(const RamBatchGuard&) = delete;
    RamBatchGuard& operator=(const RamBatchGuard&) = delete;

    void arm() { active_ = true; }

private:
    ExpertCache& cache_;
    uint16_t layer_;
    const uint16_t* ids_;
    int count_;
    bool active_ = false;
};

void accumulate_weighted_f32(float* dst, const float* src, float weight, int n) {
    for (int i = 0; i < n; ++i) {
        dst[i] += weight * src[i];
    }
}

Status run_single_expert_token(const ExpertView& view,
                               const float* h_in,
                               float weight,
                               int D,
                               int ff_exp,
                               ThreadPool& pool,
                               std::vector<float>& swiglu,
                               std::vector<float>& down_out,
                               float* h_out_accum) {
    if (view.gate == nullptr || view.up == nullptr || view.down == nullptr) {
        return Status::error("MoE CPU runner encountered null expert weight pointer");
    }
    if (weight == 0.0f) {
        return Status::ok();
    }
    gemv_dual_f32(view.t_gate, view.gate, view.t_up, view.up,
                  ff_exp, D, h_in, swiglu.data(), &pool);
    gemv_f32(view.t_down, view.down, D, ff_exp, swiglu.data(), down_out.data(), &pool);
    accumulate_weighted_f32(h_out_accum, down_out.data(), weight, D);
    return Status::ok();
}

} // namespace

Status moe_run_cpu_experts(uint16_t layer,
                           const float* h_in,
                           const uint16_t* miss_ids,
                           const float* miss_weights,
                           int miss_count,
                           ExpertCache& cache,
                           ThreadPool& pool,
                           Profiler* prof,
                           float* h_out_accum,
                           int D,
                           int ff_exp) {
    if (D <= 0 || ff_exp <= 0 || h_out_accum == nullptr) {
        return Status::error("moe_run_cpu_experts: invalid dimensions or null output");
    }
    std::fill(h_out_accum, h_out_accum + static_cast<size_t>(D), 0.0f);

    if (miss_count == 0) {
        return Status::ok();
    }
    if (miss_count < 0 || h_in == nullptr || miss_ids == nullptr || miss_weights == nullptr) {
        return Status::error("moe_run_cpu_experts: invalid input arguments");
    }

    std::vector<ExpertView> views(static_cast<size_t>(miss_count));
    RamBatchGuard guard(cache, layer, miss_ids, miss_count);
    Status st = cache.fetch_ram_batch(layer, miss_ids, miss_count, views.data(), prof);
    if (!st.is_ok()) {
        return st;
    }
    guard.arm();

    std::vector<float> swiglu(static_cast<size_t>(ff_exp), 0.0f);
    std::vector<float> down_out(static_cast<size_t>(D), 0.0f);

    for (int i = 0; i < miss_count; ++i) {
        st = run_single_expert_token(views[static_cast<size_t>(i)],
                                     h_in,
                                     miss_weights[i],
                                     D,
                                     ff_exp,
                                     pool,
                                     swiglu,
                                     down_out,
                                     h_out_accum);
        if (!st.is_ok()) {
            return st;
        }
    }
    return Status::ok();
}

Status moe_run_cpu_experts_batch(uint16_t layer,
                                 const float* h_in,
                                 const uint16_t* miss_ids,
                                 const float* miss_weights,
                                 int n_tokens,
                                 int stride_k,
                                 ExpertCache& cache,
                                 ThreadPool& pool,
                                 Profiler* prof,
                                 float* h_out_accum,
                                 int D,
                                 int ff_exp) {
    if (D <= 0 || ff_exp <= 0 || n_tokens < 0 || stride_k < 0) {
        return Status::error("moe_run_cpu_experts_batch: invalid dimensions");
    }
    if (n_tokens == 0) {
        return Status::ok();
    }
    if (h_out_accum == nullptr) {
        return Status::error("moe_run_cpu_experts_batch: null h_out_accum");
    }
    std::fill(h_out_accum,
              h_out_accum + static_cast<size_t>(n_tokens) * static_cast<size_t>(D),
              0.0f);

    if (stride_k == 0) {
        return Status::ok();
    }
    if (h_in == nullptr || miss_ids == nullptr || miss_weights == nullptr) {
        return Status::error("moe_run_cpu_experts_batch: invalid input pointers");
    }

    const size_t ram_cap = cache.ram_slot_count();
    if (ram_cap == 0) {
        return Status::error("moe_run_cpu_experts_batch: ExpertCache not initialized");
    }

    struct ActiveEntry {
        uint16_t eid;
        int tok;
        float weight;
    };

    constexpr int kChunkTokens = 32;
    std::vector<ActiveEntry> entries;
    std::vector<uint16_t> unique_eids;
    std::vector<size_t> group_offsets;
    std::vector<ExpertView> views;
    std::vector<float> swiglu(static_cast<size_t>(ff_exp), 0.0f);
    std::vector<float> down_out(static_cast<size_t>(D), 0.0f);

    for (int t0 = 0; t0 < n_tokens; t0 += kChunkTokens) {
        const int t1 = std::min(t0 + kChunkTokens, n_tokens);
        entries.clear();
        for (int t = t0; t < t1; ++t) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(stride_k);
            for (int k = 0; k < stride_k; ++k) {
                const uint16_t eid = miss_ids[base + static_cast<size_t>(k)];
                const float w = miss_weights[base + static_cast<size_t>(k)];
                if (eid != kSkipExpertId && w != 0.0f) {
                    entries.push_back({eid, t, w});
                }
            }
        }
        if (entries.empty()) {
            continue;
        }

        std::sort(entries.begin(), entries.end(), [](const ActiveEntry& a, const ActiveEntry& b) {
            if (a.eid != b.eid) {
                return a.eid < b.eid;
            }
            return a.tok < b.tok;
        });

        unique_eids.clear();
        group_offsets.clear();
        for (size_t i = 0; i < entries.size();) {
            const uint16_t eid = entries[i].eid;
            unique_eids.push_back(eid);
            group_offsets.push_back(i);
            while (i < entries.size() && entries[i].eid == eid) {
                ++i;
            }
        }
        group_offsets.push_back(entries.size());

        // Normally unique_eids.size() <= ram_cap so each unique expert is fetched once per chunk.
        for (size_t w0 = 0; w0 < unique_eids.size(); w0 += ram_cap) {
            const int w_cnt = static_cast<int>(std::min(ram_cap, unique_eids.size() - w0));
            const uint16_t* wave_eids = unique_eids.data() + w0;

            views.resize(static_cast<size_t>(w_cnt));
            RamBatchGuard guard(cache, layer, wave_eids, w_cnt);
            Status st = cache.fetch_ram_batch(layer, wave_eids, w_cnt, views.data(), prof);
            if (!st.is_ok()) {
                return st;
            }
            guard.arm();

            for (int u = 0; u < w_cnt; ++u) {
                const ExpertView& view = views[static_cast<size_t>(u)];
                const size_t g_begin = group_offsets[w0 + static_cast<size_t>(u)];
                const size_t g_end = group_offsets[w0 + static_cast<size_t>(u) + 1];
                for (size_t idx = g_begin; idx < g_end; ++idx) {
                    const int tok = entries[idx].tok;
                    const float weight = entries[idx].weight;
                    const float* tok_in = h_in + static_cast<size_t>(tok) * static_cast<size_t>(D);
                    float* tok_out = h_out_accum + static_cast<size_t>(tok) * static_cast<size_t>(D);
                    st = run_single_expert_token(view,
                                                 tok_in,
                                                 weight,
                                                 D,
                                                 ff_exp,
                                                 pool,
                                                 swiglu,
                                                 down_out,
                                                 tok_out);
                    if (!st.is_ok()) {
                        return st;
                    }
                }
            }
        }
    }

    return Status::ok();
}

} // namespace q4::cpu
