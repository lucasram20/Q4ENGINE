#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>

namespace q4 {

enum class Stage : size_t {
    PLE = 0,
    HC,
    DELTANET,
    ATTN,
    ROUTER,
    MOE_GPU,
    MOE_CPU,
    MOE_NVME,
    LM_HEAD,
    MTP_DRAFT
};

inline constexpr size_t kNumStages = 10;

class Profiler {
public:
    using Stage = q4::Stage;

    Profiler() = default;
    Profiler(const Profiler&) = delete;
    Profiler& operator=(const Profiler&) = delete;
    Profiler(Profiler&&) = delete;
    Profiler& operator=(Profiler&&) = delete;

    void record_stage(Stage s, double ms);
    void record_expert_access(int tier); // 1 = VRAM, 2 = RAM, 3 = NVMe
    void reset();

    double stage_ms(Stage s) const;
    uint64_t stage_calls(Stage s) const;
    uint64_t tier_hits(int tier) const;

    std::string format_report(int prompt_toks, double prompt_ms, int gen_toks, double gen_ms) const;

private:
    std::atomic<double> stage_ms_[kNumStages]{};
    std::atomic<uint64_t> stage_calls_[kNumStages]{};
    std::atomic<uint64_t> tier_hits_[3]{};
};

} // namespace q4
