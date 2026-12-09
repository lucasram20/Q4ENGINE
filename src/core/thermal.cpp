#include "core/thermal.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <chrono>
#include <thread>

namespace q4 {
namespace {

constexpr int kNvmlSuccess = 0;
constexpr int kNvmlTemperatureGpu = 0;

using NvmlInitV2Fn = int (*)();
using NvmlDeviceGetHandleByIndexV2Fn = int (*)(unsigned int, void**);

HMODULE load_nvml_library() {
    HMODULE lib = ::LoadLibraryA("nvml.dll");
    if (lib == nullptr) {
        lib = ::LoadLibraryA("C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll");
    }
    return lib;
}

template <typename FnPtr>
FnPtr resolve_proc(HMODULE lib, const char* symbol) {
    return reinterpret_cast<FnPtr>(::GetProcAddress(lib, symbol));
}

} // namespace

ThermalGuard::~ThermalGuard() {
    shutdown();
}

void ThermalGuard::shutdown() {
    if (nvml_initialized_ && fn_shutdown_ != nullptr) {
        (void)fn_shutdown_();
    }
    nvml_initialized_ = false;
    device_ = nullptr;
    fn_shutdown_ = nullptr;
    fn_get_temp_ = nullptr;
    fn_get_power_ = nullptr;

    if (nvml_lib_ != nullptr) {
        ::FreeLibrary(static_cast<HMODULE>(nvml_lib_));
        nvml_lib_ = nullptr;
    }

    has_start_temp_ = false;
    telemetry_ = ThermalTelemetry{};
}

bool ThermalGuard::init(int max_gpu_temp_c) {
    shutdown();
    max_gpu_temp_c_ = (max_gpu_temp_c > 0) ? max_gpu_temp_c : 0;

    HMODULE lib = load_nvml_library();
    if (lib == nullptr) {
        return false;
    }

    auto fn_init = resolve_proc<NvmlInitV2Fn>(lib, "nvmlInit_v2");
    auto fn_shutdown = resolve_proc<NvmlShutdownFn>(lib, "nvmlShutdown");
    auto fn_get_handle = resolve_proc<NvmlDeviceGetHandleByIndexV2Fn>(lib, "nvmlDeviceGetHandleByIndex_v2");
    auto fn_get_temp = resolve_proc<NvmlGetTempFn>(lib, "nvmlDeviceGetTemperature");
    auto fn_get_power = resolve_proc<NvmlGetPowerFn>(lib, "nvmlDeviceGetPowerUsage");

    if (fn_init == nullptr || fn_shutdown == nullptr ||
        fn_get_handle == nullptr || fn_get_temp == nullptr) {
        ::FreeLibrary(lib);
        return false;
    }

    if (fn_init() != kNvmlSuccess) {
        ::FreeLibrary(lib);
        return false;
    }

    void* dev = nullptr;
    if (fn_get_handle(0u, &dev) != kNvmlSuccess || dev == nullptr) {
        (void)fn_shutdown();
        ::FreeLibrary(lib);
        return false;
    }

    nvml_lib_ = static_cast<void*>(lib);
    device_ = dev;
    nvml_initialized_ = true;
    fn_shutdown_ = fn_shutdown;
    fn_get_temp_ = fn_get_temp;
    fn_get_power_ = fn_get_power;

    if (!sample_internal()) {
        shutdown();
        return false;
    }

    telemetry_.available = true;
    return true;
}

bool ThermalGuard::sample_internal() {
    if (!nvml_initialized_ || device_ == nullptr || fn_get_temp_ == nullptr) {
        return false;
    }

    unsigned int temp_c = 0;
    if (fn_get_temp_(device_, kNvmlTemperatureGpu, &temp_c) != kNvmlSuccess) {
        return false;
    }

    const int temp_i = static_cast<int>(temp_c);
    if (!has_start_temp_) {
        telemetry_.start_temp_c = temp_i;
        telemetry_.peak_temp_c = temp_i;
        has_start_temp_ = true;
    } else if (temp_i > telemetry_.peak_temp_c) {
        telemetry_.peak_temp_c = temp_i;
    }
    telemetry_.last_temp_c = temp_i;

    if (fn_get_power_ != nullptr) {
        unsigned int power_mw = 0;
        if (fn_get_power_(device_, &power_mw) == kNvmlSuccess) {
            telemetry_.last_power_mw = static_cast<int>(power_mw);
        }
    }
    return true;
}

void ThermalGuard::sample() {
    if (!telemetry_.available) {
        return;
    }
    (void)sample_internal();
}

void ThermalGuard::pace_if_hot() {
    if (!telemetry_.available) {
        return;
    }
    if (!sample_internal()) {
        return;
    }
    const int pace_ms = compute_pace_ms(telemetry_.last_temp_c, max_gpu_temp_c_);
    if (pace_ms > 0) {
        const auto t0 = std::chrono::steady_clock::now();
        std::this_thread::sleep_for(std::chrono::milliseconds(pace_ms));
        const auto t1 = std::chrono::steady_clock::now();
        telemetry_.pace_events += 1;
        telemetry_.total_cool_ms +=
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
}

void ThermalGuard::reset_telemetry() {
    const bool avail = telemetry_.available;
    telemetry_ = ThermalTelemetry{};
    telemetry_.available = avail;
    has_start_temp_ = false;
    if (avail) {
        (void)sample_internal();
    }
}

int ThermalGuard::compute_pace_ms(int current_temp_c, int max_temp_c) {
    if (max_temp_c <= 0 || current_temp_c < max_temp_c) {
        return 0;
    }
    if ((current_temp_c - max_temp_c) >= 3) {
        return 20;
    }
    return 8;
}

} // namespace q4
