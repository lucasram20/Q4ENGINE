#pragma once

#include "core/types.h"

namespace q4 {
class ThreadPool;
} // namespace q4

namespace q4::cpu {

// Compiled with /arch:AVX512. Callers must verify cpu_has_avx512f() before calling directly.
float dot_row_avx512(GGMLType type, const void* w_row, const float* x, int cols);

void gemv_f32_avx512(GGMLType type, const void* W, int rows, int cols, const float* x, float* y,
                     ThreadPool* pool = nullptr);

void gemv_dual_f32_avx512(GGMLType t_gate, const void* W_gate,
                          GGMLType t_up, const void* W_up,
                          int rows, int cols, const float* x, float* y_swiglu,
                          ThreadPool* pool = nullptr);

} // namespace q4::cpu
