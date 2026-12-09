#include "kernels/cpu/moe_cpu.h"

#include "kernels/cpu/quant_cpu.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace q4::cpu {
namespace {

constexpr int kGateUpTileRows = 64;
constexpr int kDownTileRows = 128;
constexpr int kChunkTokens = 32;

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

struct ActiveSingleExpert {
    ExpertView view;
    const float* h_in = nullptr;
    float* h_out = nullptr;
    float weight = 0.0f;
};

struct ActiveEntry {
    uint16_t eid = 0;
    int tok = 0;
    float weight = 0.0f;
};

struct MoeCpuWorkspace {
    std::vector<ExpertView> views;
    std::vector<ActiveSingleExpert> singletons;
    std::vector<float> swiglu;
    std::vector<float> worker_down;

    std::vector<ActiveEntry> entries;
    std::vector<uint16_t> unique_eids;
    std::vector<size_t> group_offsets;
    std::vector<size_t> multi_groups;
    std::vector<float> packed_in;
    std::vector<float> gemm_swiglu;
    std::vector<float> gemm_down;
};

MoeCpuWorkspace& tls_workspace() {
    thread_local MoeCpuWorkspace ws;
    return ws;
}

void accumulate_weighted_f32(float* dst, const float* src, float weight, int n) {
    for (int i = 0; i < n; ++i) {
        dst[i] += weight * src[i];
    }
}

bool validate_expert_views(const ExpertView* views, int count) {
    for (int i = 0; i < count; ++i) {
        if (views[i].gate == nullptr || views[i].up == nullptr || views[i].down == nullptr) {
            return false;
        }
    }
    return true;
}

void run_single_barrier_experts(const ActiveSingleExpert* experts,
                                int count,
                                int D,
                                int ff_exp,
                                bool use_vnni,
                                ThreadPool& pool,
                                MoeCpuWorkspace& ws) {
    if (count <= 0) {
        return;
    }

    const size_t swiglu_needed = static_cast<size_t>(count) * static_cast<size_t>(ff_exp);
    if (ws.swiglu.size() < swiglu_needed) {
        ws.swiglu.resize(swiglu_needed);
    }

    const int n_threads = std::max(1, pool.size());
    const size_t down_stride = (static_cast<size_t>(D) + 15ULL) & ~15ULL;
    const size_t down_needed = static_cast<size_t>(n_threads) * down_stride;
    if (ws.worker_down.size() < down_needed) {
        ws.worker_down.resize(down_needed);
    }

    // Barrier 1: Gate + Up SwiGLU across all (expert_i, row_tile) tasks.
    const int n_gate_tiles = (ff_exp + kGateUpTileRows - 1) / kGateUpTileRows;
    const int total_gate_tasks = count * n_gate_tiles;
    pool.parallel_for(total_gate_tasks, [&](int task_idx, int /*worker_id*/) {
        const int ei = task_idx / n_gate_tiles;
        const int tile = task_idx % n_gate_tiles;
        const int r0 = tile * kGateUpTileRows;
        const int r1 = std::min(ff_exp, r0 + kGateUpTileRows);
        const ActiveSingleExpert& ex = experts[ei];
        float* swiglu_ei = ws.swiglu.data() + static_cast<size_t>(ei) * static_cast<size_t>(ff_exp);
        if (use_vnni) {
            gemv_dual_rows_range(ex.view.t_gate, ex.view.gate,
                                 ex.view.t_up, ex.view.up,
                                 r0, r1, D, ex.h_in, swiglu_ei);
        } else {
            gemv_dual_rows_range_fp32(ex.view.t_gate, ex.view.gate,
                                      ex.view.t_up, ex.view.up,
                                      r0, r1, D, ex.h_in, swiglu_ei);
        }
    });

    // Barrier 2: Down projection over disjoint row tiles [r0, r1) of D with direct weighted accumulation.
    const int n_down_tiles = (D + kDownTileRows - 1) / kDownTileRows;
    pool.parallel_for(n_down_tiles, [&](int tile, int worker_id) {
        const int r0 = tile * kDownTileRows;
        const int r1 = std::min(D, r0 + kDownTileRows);
        const int wid = (worker_id >= 0 && worker_id < n_threads) ? worker_id : 0;
        float* down_buf = ws.worker_down.data() + static_cast<size_t>(wid) * down_stride;

        for (int ei = 0; ei < count; ++ei) {
            const ActiveSingleExpert& ex = experts[ei];
            const float* swiglu_ei =
                ws.swiglu.data() + static_cast<size_t>(ei) * static_cast<size_t>(ff_exp);
            if (use_vnni) {
                gemv_rows_range(ex.view.t_down, ex.view.down,
                                r0, r1, ff_exp, swiglu_ei, down_buf);
            } else {
                gemv_rows_range_fp32(ex.view.t_down, ex.view.down,
                                     r0, r1, ff_exp, swiglu_ei, down_buf);
            }
            const float w = ex.weight;
            float* dst = ex.h_out;
            for (int r = r0; r < r1; ++r) {
                dst[r] += w * down_buf[r];
            }
        }
    });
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
                           int ff_exp,
                           bool use_vnni) {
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

    MoeCpuWorkspace& ws = tls_workspace();
    if (ws.views.size() < static_cast<size_t>(miss_count)) {
        ws.views.resize(static_cast<size_t>(miss_count));
    }

    cache.prefetch_experts(layer, miss_ids, miss_count);

    RamBatchGuard guard(cache, layer, miss_ids, miss_count);
    Status st = cache.fetch_ram_batch(layer, miss_ids, miss_count, ws.views.data(), prof);
    if (!st.is_ok()) {
        return st;
    }
    guard.arm();

    if (!validate_expert_views(ws.views.data(), miss_count)) {
        return Status::error("MoE CPU runner encountered null expert weight pointer");
    }

    ws.singletons.clear();
    for (int i = 0; i < miss_count; ++i) {
        if (miss_weights[i] != 0.0f) {
            ws.singletons.push_back({ws.views[static_cast<size_t>(i)], h_in, h_out_accum, miss_weights[i]});
        }
    }

    run_single_barrier_experts(
        ws.singletons.data(),
        static_cast<int>(ws.singletons.size()),
        D, ff_exp, use_vnni, pool, ws);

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
                                 int ff_exp,
                                 bool use_vnni) {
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

    const bool is_mmap = cache.is_mmap_mode();
    const size_t ram_cap = is_mmap
                               ? (cache.ram_slot_count() > 0 ? (std::numeric_limits<size_t>::max)() : 0ULL)
                               : cache.trunk_ram_slot_count();
    if (ram_cap == 0) {
        return Status::error("moe_run_cpu_experts_batch: ExpertCache not initialized");
    }

    MoeCpuWorkspace& ws = tls_workspace();

    for (int t0 = 0; t0 < n_tokens; t0 += kChunkTokens) {
        const int t1 = std::min(t0 + kChunkTokens, n_tokens);
        ws.entries.clear();
        for (int t = t0; t < t1; ++t) {
            const size_t base = static_cast<size_t>(t) * static_cast<size_t>(stride_k);
            for (int k = 0; k < stride_k; ++k) {
                const uint16_t eid = miss_ids[base + static_cast<size_t>(k)];
                const float w = miss_weights[base + static_cast<size_t>(k)];
                if (eid != kSkipExpertId && w != 0.0f) {
                    ws.entries.push_back({eid, t, w});
                }
            }
        }
        if (ws.entries.empty()) {
            continue;
        }

        std::sort(ws.entries.begin(), ws.entries.end(), [](const ActiveEntry& a, const ActiveEntry& b) {
            if (a.eid != b.eid) {
                return a.eid < b.eid;
            }
            return a.tok < b.tok;
        });

        ws.unique_eids.clear();
        ws.group_offsets.clear();
        for (size_t i = 0; i < ws.entries.size();) {
            const uint16_t eid = ws.entries[i].eid;
            ws.unique_eids.push_back(eid);
            ws.group_offsets.push_back(i);
            while (i < ws.entries.size() && ws.entries[i].eid == eid) {
                ++i;
            }
        }
        ws.group_offsets.push_back(ws.entries.size());

        // Normally unique_eids.size() <= ram_cap (and always 1 wave in mmap mode).
        for (size_t w0 = 0; w0 < ws.unique_eids.size();) {
            const int w_cnt = static_cast<int>(std::min(ram_cap, ws.unique_eids.size() - w0));
            const uint16_t* wave_eids = ws.unique_eids.data() + w0;

            cache.prefetch_experts(layer, wave_eids, w_cnt);

            if (ws.views.size() < static_cast<size_t>(w_cnt)) {
                ws.views.resize(static_cast<size_t>(w_cnt));
            }
            RamBatchGuard guard(cache, layer, wave_eids, w_cnt);
            Status st = cache.fetch_ram_batch(layer, wave_eids, w_cnt, ws.views.data(), prof);
            if (!st.is_ok()) {
                return st;
            }
            guard.arm();

            if (!validate_expert_views(ws.views.data(), w_cnt)) {
                return Status::error("MoE CPU runner encountered null expert weight pointer");
            }

            ws.multi_groups.clear();
            ws.singletons.clear();
            for (int u = 0; u < w_cnt; ++u) {
                const size_t g_begin = ws.group_offsets[w0 + static_cast<size_t>(u)];
                const size_t g_end = ws.group_offsets[w0 + static_cast<size_t>(u) + 1];
                if (g_end - g_begin >= 2) {
                    ws.multi_groups.push_back(static_cast<size_t>(u));
                } else {
                    const ActiveEntry& e = ws.entries[g_begin];
                    ws.singletons.push_back({
                        ws.views[static_cast<size_t>(u)],
                        h_in + static_cast<size_t>(e.tok) * static_cast<size_t>(D),
                        h_out_accum + static_cast<size_t>(e.tok) * static_cast<size_t>(D),
                        e.weight
                    });
                }
            }

            for (size_t u : ws.multi_groups) {
                const ExpertView& view = ws.views[u];
                const size_t g_begin = ws.group_offsets[w0 + u];
                const size_t g_end = ws.group_offsets[w0 + u + 1];
                const int m_toks = static_cast<int>(g_end - g_begin);

                const size_t in_needed = static_cast<size_t>(m_toks) * static_cast<size_t>(D);
                if (ws.packed_in.size() < in_needed) {
                    ws.packed_in.resize(in_needed);
                }
                const size_t sw_needed = static_cast<size_t>(m_toks) * static_cast<size_t>(ff_exp);
                if (ws.gemm_swiglu.size() < sw_needed) {
                    ws.gemm_swiglu.resize(sw_needed);
                }
                if (ws.gemm_down.size() < in_needed) {
                    ws.gemm_down.resize(in_needed);
                }

                for (int m = 0; m < m_toks; ++m) {
                    const int tok = ws.entries[g_begin + static_cast<size_t>(m)].tok;
                    std::memcpy(
                        ws.packed_in.data() + static_cast<size_t>(m) * static_cast<size_t>(D),
                        h_in + static_cast<size_t>(tok) * static_cast<size_t>(D),
                        static_cast<size_t>(D) * sizeof(float));
                }

                if (use_vnni) {
                    gemm_dual_f32(view.t_gate, view.gate, view.t_up, view.up,
                                  ff_exp, D, ws.packed_in.data(), m_toks,
                                  ws.gemm_swiglu.data(), &pool);
                    gemm_f32(view.t_down, view.down,
                             D, ff_exp, ws.gemm_swiglu.data(), m_toks,
                             ws.gemm_down.data(), &pool);
                } else {
                    gemm_dual_f32_fp32(view.t_gate, view.gate, view.t_up, view.up,
                                       ff_exp, D, ws.packed_in.data(), m_toks,
                                       ws.gemm_swiglu.data(), &pool);
                    gemm_f32_fp32(view.t_down, view.down,
                                  D, ff_exp, ws.gemm_swiglu.data(), m_toks,
                                  ws.gemm_down.data(), &pool);
                }

                for (int m = 0; m < m_toks; ++m) {
                    const ActiveEntry& e = ws.entries[g_begin + static_cast<size_t>(m)];
                    accumulate_weighted_f32(
                        h_out_accum + static_cast<size_t>(e.tok) * static_cast<size_t>(D),
                        ws.gemm_down.data() + static_cast<size_t>(m) * static_cast<size_t>(D),
                        e.weight, D);
                }
            }

            if (!ws.singletons.empty()) {
                run_single_barrier_experts(
                    ws.singletons.data(),
                    static_cast<int>(ws.singletons.size()),
                    D, ff_exp, use_vnni, pool, ws);
            }
            w0 += static_cast<size_t>(w_cnt);
        }
    }

    return Status::ok();
}

} // namespace q4::cpu
