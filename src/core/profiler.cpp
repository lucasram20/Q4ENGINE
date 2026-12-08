#include "core/profiler.h"

#include <cmath>
#include <cstdio>

namespace q4 {
namespace {

const char* stage_name(size_t idx) noexcept {
    static constexpr const char* kNames[kNumStages] = {
        "PLE",
        "HC",
        "DELTANET",
        "ATTN",
        "ROUTER",
        "MOE_GPU",
        "MOE_CPU",
        "MOE_NVME",
        "LM_HEAD",
        "MTP_DRAFT",
    };
    return idx < kNumStages ? kNames[idx] : "UNKNOWN";
}

} // namespace

void Profiler::record_stage(Stage s, double ms) {
    const size_t idx = static_cast<size_t>(s);
    if (idx >= kNumStages) {
        return;
    }
    if (std::isfinite(ms) && ms >= 0.0) {
        stage_ms_[idx].fetch_add(ms, std::memory_order_relaxed);
    }
    stage_calls_[idx].fetch_add(1, std::memory_order_relaxed);
}

void Profiler::record_expert_access(int tier) {
    if (tier < 1 || tier > 3) {
        return;
    }
    tier_hits_[static_cast<size_t>(tier - 1)].fetch_add(1, std::memory_order_relaxed);
}

void Profiler::reset() {
    for (size_t i = 0; i < kNumStages; ++i) {
        stage_ms_[i].store(0.0, std::memory_order_relaxed);
        stage_calls_[i].store(0, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < 3; ++i) {
        tier_hits_[i].store(0, std::memory_order_relaxed);
    }
}

double Profiler::stage_ms(Stage s) const {
    const size_t idx = static_cast<size_t>(s);
    return idx < kNumStages ? stage_ms_[idx].load(std::memory_order_relaxed) : 0.0;
}

uint64_t Profiler::stage_calls(Stage s) const {
    const size_t idx = static_cast<size_t>(s);
    return idx < kNumStages ? stage_calls_[idx].load(std::memory_order_relaxed) : 0ULL;
}

uint64_t Profiler::tier_hits(int tier) const {
    if (tier < 1 || tier > 3) {
        return 0ULL;
    }
    return tier_hits_[static_cast<size_t>(tier - 1)].load(std::memory_order_relaxed);
}

std::string Profiler::format_report(int prompt_toks, double prompt_ms, int gen_toks, double gen_ms) const {
    const double prompt_tps =
        (prompt_toks > 0 && prompt_ms > 0.0) ? (static_cast<double>(prompt_toks) * 1000.0 / prompt_ms) : 0.0;
    const double gen_tps =
        (gen_toks > 0 && gen_ms > 0.0) ? (static_cast<double>(gen_toks) * 1000.0 / gen_ms) : 0.0;

    const uint64_t t1 = tier_hits_[0].load(std::memory_order_relaxed);
    const uint64_t t2 = tier_hits_[1].load(std::memory_order_relaxed);
    const uint64_t t3 = tier_hits_[2].load(std::memory_order_relaxed);
    const uint64_t total_hits = t1 + t2 + t3;

    const double pct1 = total_hits > 0 ? (100.0 * static_cast<double>(t1) / static_cast<double>(total_hits)) : 0.0;
    const double pct2 = total_hits > 0 ? (100.0 * static_cast<double>(t2) / static_cast<double>(total_hits)) : 0.0;
    const double pct3 = total_hits > 0 ? (100.0 * static_cast<double>(t3) / static_cast<double>(total_hits)) : 0.0;

    double total_stage_ms = 0.0;
    double ms_vals[kNumStages]{};
    uint64_t call_vals[kNumStages]{};
    for (size_t i = 0; i < kNumStages; ++i) {
        ms_vals[i] = stage_ms_[i].load(std::memory_order_relaxed);
        call_vals[i] = stage_calls_[i].load(std::memory_order_relaxed);
        total_stage_ms += ms_vals[i];
    }

    std::string out;
    out.reserve(1024);

    char buf[256];
    std::snprintf(buf, sizeof(buf), "=== q4engine Performance Report ===\n");
    out += buf;

    std::snprintf(buf, sizeof(buf), "Prompt:     %d tok in %.2f ms (%.2f tok/s)\n",
                  prompt_toks, prompt_ms, prompt_tps);
    out += buf;

    std::snprintf(buf, sizeof(buf), "Generation: %d tok in %.2f ms (%.2f tok/s)\n",
                  gen_toks, gen_ms, gen_tps);
    out += buf;

    std::snprintf(buf, sizeof(buf),
                  "Expert Tiers (total %llu):\n  VRAM: %.1f%% (%llu), RAM: %.1f%% (%llu), NVMe: %.1f%% (%llu)\n",
                  static_cast<unsigned long long>(total_hits),
                  pct1, static_cast<unsigned long long>(t1),
                  pct2, static_cast<unsigned long long>(t2),
                  pct3, static_cast<unsigned long long>(t3));
    out += buf;

    std::snprintf(buf, sizeof(buf), "Stages (total %.2f ms):\n", total_stage_ms);
    out += buf;

    for (size_t i = 0; i < kNumStages; ++i) {
        const double avg = call_vals[i] > 0 ? (ms_vals[i] / static_cast<double>(call_vals[i])) : 0.0;
        const double share = total_stage_ms > 0.0 ? (100.0 * ms_vals[i] / total_stage_ms) : 0.0;
        std::snprintf(buf, sizeof(buf), "  %-10s %10.2f ms (%5.1f%%, %llu calls, avg %.3f ms)\n",
                      stage_name(i), ms_vals[i], share,
                      static_cast<unsigned long long>(call_vals[i]), avg);
        out += buf;
    }

    return out;
}

} // namespace q4
