#pragma once

#include <cstdint>

namespace q4 {

struct ThermalTelemetry {
    bool available = false;
    int start_temp_c = 0;
    int peak_temp_c = 0;
    int last_temp_c = 0;
    int last_power_mw = 0;
    uint64_t pace_events = 0;
    double total_cool_ms = 0.0;
};

/// Zero-dependency runtime NVML GPU thermal monitor and cooling pace guard.
/// Dynamically loads nvml.dll via Win32 LoadLibraryA and degrades gracefully when unavailable.
class ThermalGuard {
public:
    ThermalGuard() = default;
    ~ThermalGuard();

    ThermalGuard(const ThermalGuard&) = delete;
    ThermalGuard& operator=(const ThermalGuard&) = delete;
    ThermalGuard(ThermalGuard&&) = delete;
    ThermalGuard& operator=(ThermalGuard&&) = delete;

    /// Initializes NVML runtime handle and sets max_gpu_temp_c (0 = monitor only, no sleep pacing).
    /// Returns true if NVML thermal monitoring is available; false on GPU-less environments.
    bool init(int max_gpu_temp_c = 78);

    /// Unloads nvml.dll if loaded and resets telemetry/handle state.
    void shutdown();

    /// Samples live GPU temperature and board power draw, updating peak_temp_c.
    void sample();

    /// Samples GPU temperature and sleeps 8 ms at limit or 20 ms at >= limit + 3°C.
    void pace_if_hot();

    bool available() const { return telemetry_.available; }
    int max_gpu_temp_c() const { return max_gpu_temp_c_; }
    const ThermalTelemetry& telemetry() const { return telemetry_; }
    void reset_telemetry();

    /// Pure deterministic pacing delay curve in milliseconds (0, 8, or 20 ms).
    static int compute_pace_ms(int current_temp_c, int max_temp_c);

private:
    bool sample_internal();

    int max_gpu_temp_c_ = 78;
    ThermalTelemetry telemetry_{};
    bool has_start_temp_ = false;

    void* nvml_lib_ = nullptr;
    void* device_ = nullptr;
    bool nvml_initialized_ = false;

    using NvmlShutdownFn = int (*)();
    using NvmlGetTempFn = int (*)(void*, int, unsigned int*);
    using NvmlGetPowerFn = int (*)(void*, unsigned int*);

    NvmlShutdownFn fn_shutdown_ = nullptr;
    NvmlGetTempFn fn_get_temp_ = nullptr;
    NvmlGetPowerFn fn_get_power_ = nullptr;
};

} // namespace q4
