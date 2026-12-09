#pragma once

#include "core/status.h"
#include "core/types.h"

#include <cuda_runtime.h>

namespace q4::cuda {

// Idempotent upload of IQ lookup tables (kIQ4NLValues, kIQ3SGrid, kIQ2XSGrid, kIQ2SGrid,
// kIQ3XXSGrid, kSignsIQ2XS) to GPU __constant__ memory.
Status init_device_tables();

// Quantized / floating-point matrix multiplication over n_tokens:
// d_W: [rows, cols] row-major, d_x: [n_tokens, cols], d_y: [n_tokens, rows].
// Supports F32, F16, BF16, Q4_0, Q8_0, Q4_K, Q5_K, Q6_K, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS
// for decode (n=1..4) and prefill (n=5..64+).
void gemv(GGMLType type,
          const void* d_W,
          int rows,
          int cols,
          const float* d_x,
          float* d_y,
          int n_tokens,
          cudaStream_t stream);

// Accumulated variant: d_y[t, r] += scale * dot(d_W[r, :], d_x[t, :]).
void gemv_add(GGMLType type,
              const void* d_W,
              int rows,
              int cols,
              const float* d_x,
              float* d_y,
              float scale,
              int n_tokens,
              cudaStream_t stream);

} // namespace q4::cuda
