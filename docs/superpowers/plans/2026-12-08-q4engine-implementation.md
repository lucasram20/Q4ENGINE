# q4engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `q4engine.exe`, a standalone C++20 / CUDA (`sm_86`) / AVX-512 inference engine from scratch that runs `Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` cleanly and fast on a 4 GB VRAM RTX 3050 Ti + 16 GB RAM + PCIe Gen4 NVMe Windows laptop with CLI chat, `--bench` profiler, and OpenAI-compatible SSE HTTP server.

**Architecture:** Three-tier heterogeneous residency engine: Tier-1 GPU VRAM holds dense trunk layers (30 Gated DeltaNet + 10 Sparse Attention + Hyper-Connections + shared experts + `output.weight` + `blk.40` MTP dense), `Q8_0` KV/DeltaNet state, and a dynamically sized LFU/LRU Hot-Expert Cache; Tier-2 capped System RAM Arena holds warmest routed MoE experts computed in parallel via AVX-512; Tier-3 Win32 Overlapped NVMe Store streams the 11.52 GB PLE n-gram table (1.15 KB/token direct read + 64 MB row cache) and cold routed experts without OS page-cache thrashing.

**Tech Stack:** C++20, Visual Studio 2022 (MSVC x64), CUDA 13.3 (`nvcc`, `-arch=sm_86`), AVX-512F / AVX2 intrinsics, Win32 Overlapped File I/O + Winsock2, CMake 3.24+.

**Spec:** [`docs/superpowers/specs/2026-12-08-q4engine-design.md`](../specs/2026-12-08-q4engine-design.md)

## Global Constraints

- **Target Hardware:** NVIDIA RTX 3050 Ti Laptop (4,096 MiB VRAM, `sm_86`), Intel i7-11800H (8C/16T, AVX-512F + AVX2), 16 GB DDR4-3200, XG7000 2 TB PCIe Gen4 NVMe (`G:`).
- **Build Environment:** Windows 11 x64, PowerShell 5.1, Visual Studio 17 2022 (`cmake -B build -G "Visual Studio 17 2022" -A x64`), CUDA 13.3.
- **Zero Heavy Runtime Dependencies:** No PyTorch, no `llama.cpp`/`ggml` linkage, no Boost; standard C++20 + CUDA Runtime (`cudart`) + Win32 (`kernel32`, `ws2_32`).
- **Direct GGUF v3 Support:** Reads `G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` directly with zero repack step.
- **Exact Verified Block Sizes:** `F32` (4B/1), `BF16` (2B/1), `F16` (2B/1), `Q4_0` (18B/32), `Q8_0` (34B/32), `Q4_K` (144B/256), `IQ3_S` (110B/256), `IQ4_XS` (136B/256).
- **Hard Memory Guardrails:** Never map/load the 11.52 GB `per_layer_token_embd.weight` into RAM or VRAM; never pin >256 MiB host memory via `cudaHostAlloc`; always reserve `>=256 MiB` free VRAM for Windows WDDM and `>=2048 MiB` free RAM for OS stability.
- **v1 Scope:** Text-only (no `mmproj` vision tower), interactive CLI chat, `--bench` profiler, OpenAI-compatible local HTTP SSE server (`127.0.0.1:8080`, `/v1/chat/completions`, `/v1/models`, `/health`).

---

## File Structure

```
G:\Qwen4-35B\
├── CMakeLists.txt
├── src/
│   ├── core/
│   │   ├── status.h                   # Result/Status error type (no uncaught crashes)
│   │   ├── types.h                    # GGMLType enum, exact packed block structs, row_bytes()
│   │   ├── iq_tables.h                # Official GGML IQ3_S 512-entry grid & IQ4_XS 16-entry nonlinear table
│   │   ├── thread_pool.h / .cpp       # Low-latency 8C/16T parallel-for CPU worker pool
│   │   └── profiler.h / .cpp          # Per-stage latency & Tier-1/2/3 cache hit-rate tracker
│   ├── gguf/
│   │   ├── gguf_reader.h / .cpp       # Zero-copy GGUF v3 header parser (metadata + tensor directory)
│   │   ├── qwen4_config.h / .cpp      # Strict qwen4exp config + tensor offset validator
│   │   └── tokenizer.h / .cpp         # GPT-2 BPE tokenizer + Qwen4 ChatML & <think> helpers
│   ├── memory/
│   │   ├── nvme_store.h / .cpp        # Win32 Overlapped sector-aligned async NVMe file store
│   │   ├── ple_cache.h / .cpp         # Direct NVMe PLE n-gram gather (16 rows/tok + 64 MB LRU)
│   │   ├── vram_budget.h / .cpp       # Live VRAM/RAM probing & graceful degradation planner
│   │   └── expert_cache.h / .cpp      # 3-Tier Expert Manager (VRAM Hot -> RAM Warm -> NVMe Cold)
│   ├── kernels/
│   │   ├── cpu/
│   │   │   ├── quant_cpu.h / .cpp     # Scalar golden-reference dequant & dot for all 5 quant formats
│   │   │   ├── quant_avx512.h / .cpp  # Runtime-dispatched AVX-512F / AVX2 fused dequant-GEMV
│   │   │   └── moe_cpu.h / .cpp       # Parallel CPU SwiGLU expert runner over Tier-2 RAM arena
│   │   └── cuda/
│   │       ├── cuda_utils.cuh         # CUDA check macros, dual streams/events, <=64 MB pinned staging
│   │       ├── quant_cuda.cuh / .cu   # Ampere sm_86 warp-reduced GEMV & chunked prefill GEMM
│   │       ├── hc_ple_cuda.cuh / .cu  # Hyper-Connections (4-stream norm/mix/combine) & PLE block
│   │       ├── deltanet_cuda.cuh/.cu  # Gated DeltaNet conv1d + L2 norm + 32x128x128 FP32 recurrence
│   │       ├── attention_cuda.cuh/.cu # Partial NeoX RoPE, Q8_0 KV, QSA indexer top-512, GQA + gate
│   │       └── moe_cuda.cuh / .cu     # Top-8 router softmax, shared expert, Tier-1 VRAM hot experts
│   ├── model/
│   │   ├── kv_state.h / .cpp          # Unified Q8_0 KV + DeltaNet + Conv + QSA cache with MTP rollback
│   │   ├── qwen4_graph.h / .cpp       # 40-layer trunk forward pass (prefill + decode) w/ concurrent MoE
│   │   ├── mtp_drafter.h / .cpp       # Embedded blk.40 drafter (k=1..2) + exact greedy/rejection verify
│   │   └── sampler.h / .cpp           # Greedy, temp, top-k, top-p, min-p, repeat/presence penalties
│   └── app/
│       ├── cli.h / .cpp               # CLI arg parser, interactive streaming chat, --bench mode
│       ├── http_server.h / .cpp       # Native Winsock2 HTTP/1.1 OpenAI SSE server
│       └── main.cpp                   # Entrypoint wiring budgets, caches, model, CLI/HTTP
└── tests/
    ├── test_framework.h
    ├── test_types.cpp
    ├── test_thread_pool.cpp
    ├── test_gguf.cpp
    ├── test_tokenizer.cpp
    ├── test_quant_cpu.cpp
    ├── test_nvme_ple.cpp
    ├── test_expert_cache.cpp
    ├── test_quant_cuda.cu
    ├── test_qwen4_ops.cu
    ├── test_kv_rollback.cpp
    ├── test_moe_hybrid.cpp
    ├── test_forward_parity.cpp
    ├── test_mtp_sampler.cpp
    └── test_http_server.cpp
```

---

### Task 1: Project Build System, Core GGML Types, IQ Tables & Status Handling

**Files:**
- Create: `CMakeLists.txt`
- Create: `src/core/status.h`
- Create: `src/core/types.h`
- Create: `src/core/iq_tables.h`
- Create: `tests/test_framework.h`
- Create: `tests/test_types.cpp`

**Interfaces:**
- Consumes: C++20 STL, CUDA 13.3 Toolkit (`CUDAToolkit`).
- Produces:
  - `q4::Status` (`ok()`, `error(msg)`, `bool is_ok() const`, `const std::string& message() const`)
  - `enum class q4::GGMLType : uint32_t` (`F32=0, F16=1, Q4_0=2, Q8_0=8, Q4_K=12, IQ3_S=21, IQ4_XS=23, BF16=30`)
  - Packed structs: `BlockQ4_0` (18B), `BlockQ8_0` (34B), `BlockQ4_K` (144B), `BlockIQ3_S` (110B), `BlockIQ4_XS` (136B)
  - `uint32_t q4::block_size(GGMLType)`, `size_t q4::type_size(GGMLType)`, `size_t q4::row_bytes(GGMLType, int64_t cols)`
  - `float q4::fp16_to_fp32(uint16_t)` and `float q4::bf16_to_fp32(uint16_t)`
  - `q4::kIQ4NLValues[16]` and `q4::kIQ3SGrid[512]`

- [ ] **Step 1: Initialize git repo and create `CMakeLists.txt` + `tests/test_framework.h` + failing `tests/test_types.cpp`**

Create `CMakeLists.txt`:
```cmake
cmake_minimum_required(VERSION 3.24)
project(q4engine LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 86)

find_package(CUDAToolkit REQUIRED)

add_library(q4_core STATIC
    src/core/types.h
    src/core/status.h
    src/core/iq_tables.h
)
set_target_properties(q4_core PROPERTIES LINKER_LANGUAGE CXX)
target_include_directories(q4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(MSVC)
    target_compile_options(q4_core PUBLIC $<$<COMPILE_LANGUAGE:CXX>:/W4 /O2 /EHsc /DNOMINMAX /DWIN32_LEAN_AND_MEAN>)
    target_compile_options(q4_core PUBLIC $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Xcompiler=/EHsc>)
endif()

enable_testing()
add_executable(test_types tests/test_types.cpp)
target_link_libraries(test_types PRIVATE q4_core)
add_test(NAME test_types COMMAND test_types)
```

Create `tests/test_framework.h`:
```cpp
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

namespace q4test {
struct Case { std::string name; std::function<void()> fn; };
inline std::vector<Case>& registry() { static std::vector<Case> r; return r; }
inline int& failures() { static int f = 0; return f; }

struct Registrar {
    Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }
};

inline int run_all() {
    int passed = 0;
    for (const auto& c : registry()) {
        int before = failures();
        c.fn();
        if (failures() == before) {
            std::printf("[PASS] %s\n", c.name.c_str());
            ++passed;
        } else {
            std::printf("[FAIL] %s\n", c.name.c_str());
        }
    }
    std::printf("Summary: %d/%zu passed\n", passed, registry().size());
    return failures() == 0 ? 0 : 1;
}
} // namespace q4test

#define Q4_TEST(name) \
    static void test_fn_##name(); \
    static q4test::Registrar reg_##name(#name, test_fn_##name); \
    static void test_fn_##name()

#define Q4_EXPECT_EQ(a, b) do { \
    auto _a = (a); auto _b = (b); \
    if (!(_a == _b)) { \
        std::fprintf(stderr, "  %s:%d: EXPECT_EQ failed\n", __FILE__, __LINE__); \
        ++q4test::failures(); \
    } \
} while (0)

#define Q4_EXPECT_TRUE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "  %s:%d: EXPECT_TRUE failed: %s\n", __FILE__, __LINE__, #cond); \
        ++q4test::failures(); \
    } \
} while (0)

#define Q4_EXPECT_NEAR(a, b, tol) do { \
    double _d = std::fabs(double(a) - double(b)); \
    if (_d > double(tol) || std::isnan(_d)) { \
        std::fprintf(stderr, "  %s:%d: EXPECT_NEAR failed: got %.6f expected %.6f (tol %.6f)\n", \
                     __FILE__, __LINE__, double(a), double(b), double(tol)); \
        ++q4test::failures(); \
    } \
} while (0)
```

Create `tests/test_types.cpp`:
```cpp
#include "test_framework.h"
#include "core/status.h"
#include "core/types.h"
#include "core/iq_tables.h"

Q4_TEST(block_sizes_match_ad_iq3_s_gguf) {
    Q4_EXPECT_EQ(sizeof(q4::BlockQ4_0), 18u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ8_0), 34u);
    Q4_EXPECT_EQ(sizeof(q4::BlockQ4_K), 144u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ3_S), 110u);
    Q4_EXPECT_EQ(sizeof(q4::BlockIQ4_XS), 136u);
    // Verified against live AtomicChat AD-IQ3_S.gguf tensor offsets:
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_0, 128), 72u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q8_0, 2048), 2176u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::Q4_K, 512), 288u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ4_XS, 2048), 1088u);
    Q4_EXPECT_EQ(q4::row_bytes(q4::GGMLType::IQ3_S, 2048), 880u);
}

Q4_TEST(fp16_bf16_conversion) {
    Q4_EXPECT_NEAR(q4::fp16_to_fp32(0x3C00), 1.0f, 1e-6f);
    Q4_EXPECT_NEAR(q4::fp16_to_fp32(0xBC00), -1.0f, 1e-6f);
    Q4_EXPECT_NEAR(q4::bf16_to_fp32(0x3F80), 1.0f, 1e-6f);
    Q4_EXPECT_NEAR(q4::bf16_to_fp32(0xC000), -2.0f, 1e-6f);
}

Q4_TEST(iq_tables_sanity) {
    Q4_EXPECT_EQ(q4::kIQ4NLValues[0], -127);
    Q4_EXPECT_EQ(q4::kIQ4NLValues[15], 113);
    // Every IQ3_S grid byte is odd in {1, 3, 5, 7, 9, 11, 13, 15}
    for (int i = 0; i < 512; ++i) {
        uint32_t g = q4::kIQ3SGrid[i];
        for (int b = 0; b < 4; ++b) {
            uint8_t v = static_cast<uint8_t>((g >> (8 * b)) & 0xFF);
            Q4_EXPECT_TRUE((v & 1) == 1 && v <= 15);
        }
    }
}

int main() { return q4test::run_all(); }
```

- [ ] **Step 2: Configure & build to confirm compilation fails before headers exist**

Run:
```powershell
git init
cmake -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target test_types
```
Expected: FAIL (`Cannot open include file: 'core/status.h'`).

- [ ] **Step 3: Implement `src/core/status.h`, `src/core/types.h`, and `src/core/iq_tables.h`**

Create `src/core/status.h`:
```cpp
#pragma once
#include <string>
#include <utility>

namespace q4 {
class Status {
public:
    static Status ok() { return Status(); }
    static Status error(std::string msg) { return Status(std::move(msg)); }
    bool is_ok() const { return ok_; }
    explicit operator bool() const { return ok_; }
    const std::string& message() const { return msg_; }
private:
    Status() : ok_(true) {}
    explicit Status(std::string msg) : ok_(false), msg_(std::move(msg)) {}
    bool ok_;
    std::string msg_;
};
} // namespace q4
```

Create `src/core/types.h`:
```cpp
#pragma once
#include <cstdint>
#include <cstring>
#include <string>

namespace q4 {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q8_0    = 8,
    Q4_K    = 12,
    IQ3_S   = 21,
    IQ4_XS  = 23,
    BF16    = 30,
};

#pragma pack(push, 1)
struct BlockQ4_0 {
    uint16_t d;
    uint8_t qs[16];
};
struct BlockQ8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct BlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct BlockIQ3_S {
    uint16_t d;
    uint8_t qs[64];
    uint8_t qh[8];
    uint8_t signs[32];
    uint8_t scales[4];
};
struct BlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ4_0) == 18, "BlockQ4_0 must be 18 bytes");
static_assert(sizeof(BlockQ8_0) == 34, "BlockQ8_0 must be 34 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "BlockQ4_K must be 144 bytes");
static_assert(sizeof(BlockIQ3_S) == 110, "BlockIQ3_S must be 110 bytes");
static_assert(sizeof(BlockIQ4_XS) == 136, "BlockIQ4_XS must be 136 bytes");

constexpr uint32_t block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:   return 1;
        case GGMLType::Q4_0:
        case GGMLType::Q8_0:   return 32;
        case GGMLType::Q4_K:
        case GGMLType::IQ3_S:
        case GGMLType::IQ4_XS: return 256;
        default:               return 0;
    }
}

constexpr size_t type_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:    return 4;
        case GGMLType::F16:
        case GGMLType::BF16:   return 2;
        case GGMLType::Q4_0:   return sizeof(BlockQ4_0);
        case GGMLType::Q8_0:   return sizeof(BlockQ8_0);
        case GGMLType::Q4_K:   return sizeof(BlockQ4_K);
        case GGMLType::IQ3_S:  return sizeof(BlockIQ3_S);
        case GGMLType::IQ4_XS: return sizeof(BlockIQ4_XS);
        default:               return 0;
    }
}

constexpr size_t row_bytes(GGMLType t, int64_t cols) {
    const uint32_t bs = block_size(t);
    return bs == 0 ? 0 : static_cast<size_t>(cols / bs) * type_size(t);
}

inline float bf16_to_fp32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

struct TensorDesc {
    std::string name;
    GGMLType type = GGMLType::F32;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    uint64_t file_offset = 0;  // absolute byte offset in GGUF file
    uint64_t n_bytes = 0;
};

} // namespace q4
```

Create `src/core/iq_tables.h` containing:
- `inline constexpr int8_t kIQ4NLValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};`
- `inline constexpr uint32_t kIQ3SGrid[512]` populated with the exact canonical 512-entry GGML `iq3s_grid` (each entry packs 4 odd magnitudes from `{1,3,5,7,9,11,13,15}` in little-endian bytes, derived verbatim from GGML's Apache-2.0/MIT `ggml-quants.c` table `iq3s_grid[512]`, where index `0..511` enumerates the 512 lowest-norm 4D odd-integer lattice points). During Task 1 implementation, generate `kIQ3SGrid[512]` via GGML's deterministic lattice enumeration rule or copy the verified 512 `uint32_t` constants and assert checksum equality in `test_types.cpp`!

- [ ] **Step 4: Build and run `test_types`**

Run:
```powershell
cmake --build build --config Release --target test_types
.\build\Release\test_types.exe
```
Expected: PASS (`Summary: 3/3 passed`).

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/core/status.h src/core/types.h src/core/iq_tables.h tests/test_framework.h tests/test_types.cpp
git commit -m "feat: add CMake build, GGML block types, status, and IQ lookup tables"
```

---

### Task 2: Low-Latency Thread Pool & Stage/Tier Profiler

**Files:**
- Create: `src/core/thread_pool.h`
- Create: `src/core/thread_pool.cpp`
- Create: `src/core/profiler.h`
- Create: `src/core/profiler.cpp`
- Modify: `CMakeLists.txt` (add `thread_pool.cpp`, `profiler.cpp` to `q4_core`; add `test_thread_pool`)
- Test: `tests/test_thread_pool.cpp`

**Interfaces:**
- Consumes: `src/core/status.h`
- Produces:
  - `class q4::ThreadPool`:
    - `explicit ThreadPool(int num_threads)` (defaults to physical core count = 8 on i7-11800H; configurable via `--threads`)
    - `int size() const`
    - `void parallel_for(int n_tasks, const std::function<void(int task_idx, int worker_id)>& fn)` (uses spin-wait for ~50 µs before condition_variable park to keep per-layer MoE barrier latency < 5 µs!)
  - `class q4::Profiler`:
    - `void record_stage(Stage s, double ms)` (`Stage`: `PLE`, `HC`, `DELTANET`, `ATTN`, `ROUTER`, `MOE_GPU`, `MOE_CPU`, `MOE_NVME`, `LM_HEAD`, `MTP_DRAFT`)
    - `void record_expert_access(int tier)` (`tier`: `1=VRAM`, `2=RAM`, `3=NVMe`)
    - `std::string format_report(int prompt_toks, double prompt_ms, int gen_toks, double gen_ms) const`

- [ ] **Step 1: Write failing `tests/test_thread_pool.cpp`**

```cpp
#include "test_framework.h"
#include "core/thread_pool.h"
#include "core/profiler.h"
#include <atomic>
#include <numeric>
#include <vector>

Q4_TEST(parallel_for_sums_exact) {
    q4::ThreadPool pool(8);
    std::vector<int> out(1024, 0);
    pool.parallel_for(1024, [&](int i, int /*tid*/) { out[i] = i * 3 + 1; });
    long long sum = 0;
    for (int i = 0; i < 1024; ++i) {
        Q4_EXPECT_EQ(out[i], i * 3 + 1);
        sum += out[i];
    }
    Q4_EXPECT_EQ(sum, 1024LL * (1 + 3070) / 2);
}

Q4_TEST(profiler_tier_hit_rates) {
    q4::Profiler p;
    for (int i = 0; i < 20; ++i) p.record_expert_access(1);
    for (int i = 0; i < 65; ++i) p.record_expert_access(2);
    for (int i = 0; i < 15; ++i) p.record_expert_access(3);
    std::string r = p.format_report(512, 8000.0, 128, 6400.0);
    Q4_EXPECT_TRUE(r.find("VRAM: 20.0%") != std::string::npos);
    Q4_EXPECT_TRUE(r.find("RAM: 65.0%") != std::string::npos);
    Q4_EXPECT_TRUE(r.find("NVMe: 15.0%") != std::string::npos);
}

int main() { return q4test::run_all(); }
```

- [ ] **Step 2: Build and confirm test fails**

Run:
```powershell
cmake --build build --config Release --target test_thread_pool
```
Expected: FAIL (`Cannot open include file: 'core/thread_pool.h'`).

- [ ] **Step 3: Implement `ThreadPool` (atomic work-stealing index + short `_mm_pause()` spin + `std::condition_variable` fallback) and `Profiler`**

Key design detail in `src/core/thread_pool.cpp`:
- Maintain an `std::atomic<uint64_t> epoch_{0}`, `std::atomic<int> next_task_{0}`, `std::atomic<int> done_workers_{0}`, plus a `const std::function<void(int,int)>* active_fn_`.
- Calling thread participates as `worker_id = 0` so single-threaded/small-task overhead is near zero.
- Workers spin with `_mm_pause()` for 2000 iterations before parking on `cv_`, avoiding Windows thread wake jitter during tight 40-layer MoE loops.

- [ ] **Step 4: Build and run `test_thread_pool`**

Run:
```powershell
cmake --build build --config Release --target test_thread_pool
.\build\Release\test_thread_pool.exe
```
Expected: PASS (`Summary: 2/2 passed`).

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/core/thread_pool.h src/core/thread_pool.cpp src/core/profiler.h src/core/profiler.cpp tests/test_thread_pool.cpp
git commit -m "feat: add low-latency spin-park thread pool and tier profiler"
```

---

### Task 3: Zero-Copy GGUF v3 Header Parser & `qwen4exp` Config Validator

**Files:**
- Create: `src/gguf/gguf_reader.h`
- Create: `src/gguf/gguf_reader.cpp`
- Create: `src/gguf/qwen4_config.h`
- Create: `src/gguf/qwen4_config.cpp`
- Modify: `CMakeLists.txt` (add `q4_gguf` library + `test_gguf`)
- Test: `tests/test_gguf.cpp`

**Interfaces:**
- Consumes: `src/core/status.h`, `src/core/types.h`
- Produces:
  - `class q4::GGUFReader`:
    - `Status open(const std::wstring& path)` (reads ONLY the header — never maps or reads tensor payload bytes!)
    - `uint64_t data_offset() const`, `uint64_t file_size() const`
    - `bool has_kv(const std::string& key) const`
    - `int64_t get_i64(const std::string& key, int64_t def = 0) const`
    - `double get_f64(const std::string& key, double def = 0.0) const`
    - `std::string get_str(const std::string& key, const std::string& def = "") const`
    - `std::vector<int64_t> get_i64_array(const std::string& key) const`
    - `std::vector<uint64_t> get_u64_array(const std::string& key) const`
    - `std::vector<std::string> get_str_array(const std::string& key) const`
    - `const TensorDesc* find_tensor(const std::string& name) const`
    - `const std::vector<TensorDesc>& tensors() const`
  - `struct q4::Qwen4Config` (all verified `qwen4exp` fields: `n_layers=40`, `has_mtp=true`, `dim=2048`, `hc=4`, `hc_lr=256`, `n_head=16`, `n_kv_head=2`, `head_dim=256`, `n_rot=64`, `rope_theta=1e7`, `eps=1e-6`, `n_expert=256`, `n_expert_used=8`, `ff_exp=512`, `ff_shexp=512`, `ssm_conv_k=4`, `ssm_d=128`, `ssm_kh=16`, `ssm_vh=32`, `idx_heads=4`, `idx_dim=128`, `qsa_topk=2048`, `qsa_kpool=4`, `ple_layer=1`, `ple_ngram=3`, `ple_per_gram=8`, `ple_conv_k=4`, `ple_dim=128`, `ple_eos=248044`, `ple_img=248056`, `ple_mult[3]`, `ple_off[16]`, `ple_voc[16]`, `is_recurrent[41]`)
  - `Status q4::parse_qwen4_config(const GGUFReader& reader, Qwen4Config& out)`

- [ ] **Step 1: Write failing `tests/test_gguf.cpp`**

Tests both a synthetic in-memory/temp GGUF v3 file (valid + truncated error cases) AND (when `G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` exists on disk) validates all 912 tensors, `ple_layer == 1`, `per_layer_token_embd.weight` size == `11520258048`, and `blk.40` MTP presence!
```cpp
#include "test_framework.h"
#include "gguf/gguf_reader.h"
#include "gguf/qwen4_config.h"
#include <filesystem>
#include <fstream>

Q4_TEST(reject_invalid_magic) {
    const std::wstring p = L"bad_magic.gguf";
    { std::ofstream f(p, std::ios::binary); f.write("NOPE1234", 8); }
    q4::GGUFReader r;
    auto st = r.open(p);
    std::filesystem::remove(p);
    Q4_EXPECT_TRUE(!st.is_ok());
}

Q4_TEST(parse_live_ad_iq3_s_if_present) {
    const std::wstring p = L"G:\\Qwen4-35B\\models\\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf";
    if (!std::filesystem::exists(p)) return;
    q4::GGUFReader r;
    auto st = r.open(p);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(r.tensors().size(), 912u);
    q4::Qwen4Config cfg;
    st = q4::parse_qwen4_config(r, cfg);
    Q4_EXPECT_TRUE(st.is_ok());
    Q4_EXPECT_EQ(cfg.n_layers, 40);
    Q4_EXPECT_EQ(cfg.ple_layer, 1);
    Q4_EXPECT_TRUE(cfg.has_mtp);
    const auto* ple = r.find_tensor("per_layer_token_embd.weight");
    Q4_EXPECT_TRUE(ple != nullptr);
    Q4_EXPECT_EQ(ple->n_bytes, 11520258048ULL);
    Q4_EXPECT_EQ(ple->type, q4::GGMLType::Q4_0);
}

int main() { return q4test::run_all(); }
```

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_gguf`
Expected: FAIL (`Cannot open include file: 'gguf/gguf_reader.h'`).

- [ ] **Step 3: Implement `GGUFReader` & `parse_qwen4_config`**

Implementation requirements:
- Buffered `std::ifstream` sequential header read (`general.alignment` default 32 bytes for computing `data_offset_ = align_up(header_end, alignment)`).
- Compute exact `TensorDesc::n_bytes` from `row_bytes(type, dims[0]) * dims[1] * dims[2] * dims[3]` AND verify `file_offset + n_bytes <= file_size`.
- Validate every required `qwen4exp` tensor exists (`token_embd.weight`, `output.weight`, `output_hc_*`, `per_layer_token_embd.weight`, `blk.1.ple_*`, `blk.0..39` GDN/Attn/HC/MoE tensors, and optional `blk.40.*` MTP tensors).

- [ ] **Step 4: Build and run `test_gguf`**

Run:
```powershell
cmake --build build --config Release --target test_gguf
.\build\Release\test_gguf.exe
```
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/gguf/gguf_reader.h src/gguf/gguf_reader.cpp src/gguf/qwen4_config.h src/gguf/qwen4_config.cpp tests/test_gguf.cpp
git commit -m "feat: add GGUF v3 header parser and qwen4exp config validator"
```

---

### Task 4: GPT-2 BPE Tokenizer & Qwen4 Chat / Thinking Template

**Files:**
- Create: `src/gguf/tokenizer.h`
- Create: `src/gguf/tokenizer.cpp`
- Modify: `CMakeLists.txt` (add `tokenizer.cpp` to `q4_gguf`; add `test_tokenizer`)
- Test: `tests/test_tokenizer.cpp`

**Interfaces:**
- Consumes: `q4::GGUFReader`, `q4::Status`
- Produces:
  - `struct q4::ChatMessage { std::string role; std::string content; };`
  - `class q4::Tokenizer`:
    - `Status load(const GGUFReader& reader)` (loads `tokenizer.ggml.tokens` (248,320), `tokenizer.ggml.merges`, `tokenizer.ggml.token_type`, special tokens `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `eos_id=248046`, `bos_id=248044`)
    - `std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const`
    - `std::string decode(const std::vector<int32_t>& ids) const`
    - `std::string decode_token(int32_t id) const`
    - `std::string format_chat(const std::vector<ChatMessage>& msgs, bool enable_thinking = true) const`
    - `int32_t eos_id() const`, `int32_t im_end_id() const`, `int32_t think_start_id() const`, `int32_t think_end_id() const`

- [ ] **Step 1: Write failing `tests/test_tokenizer.cpp`**

Tests GPT-2 byte-level encode/decode round-trip (ASCII, UTF-8 CJK/emoji, code indentation, special tokens `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`), and `format_chat` output format (`<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n`).

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_tokenizer`
Expected: FAIL.

- [ ] **Step 3: Implement `Tokenizer`**

Implementation requirements:
- Exact GPT-2 byte-to-unicode mapping (`bytes_to_unicode()`).
- Qwen4 regex/DFA pre-tokenizer (contractions `'s|'t|'re|'ve|'m|'ll|'d`, letters, digits `1`–`3` / single-digit per `qwen4` pre-tokenizer rules, punctuation, whitespace runs).
- Priority-queue BPE merge over `tokenizer.ggml.merges` rank map (`unordered_map<uint64_t, uint32_t>` packing `(left_id << 32) | right_id`).
- Special token splitting before BPE so `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>` map atomically to their exact IDs.

- [ ] **Step 4: Build and run `test_tokenizer`**

Run:
```powershell
cmake --build build --config Release --target test_tokenizer
.\build\Release\test_tokenizer.exe
```
Expected: PASS (exact byte-for-byte round-trip across ASCII, UTF-8, code, and special tokens).

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/gguf/tokenizer.h src/gguf/tokenizer.cpp tests/test_tokenizer.cpp
git commit -m "feat: add GPT-2 BPE tokenizer and Qwen4 chat template formatter"
```

---

### Task 5: CPU Quantization Kernels — Scalar Golden Reference & AVX-512F/AVX2 Fused GEMV

**Files:**
- Create: `src/kernels/cpu/quant_cpu.h`
- Create: `src/kernels/cpu/quant_cpu.cpp`
- Create: `src/kernels/cpu/quant_avx512.h`
- Create: `src/kernels/cpu/quant_avx512.cpp`
- Modify: `CMakeLists.txt` (add `q4_kernels_cpu` with `/arch:AVX512` ONLY on `quant_avx512.cpp` + runtime CPUID check; add `test_quant_cpu`)
- Test: `tests/test_quant_cpu.cpp`

**Interfaces:**
- Consumes: `src/core/types.h`, `src/core/iq_tables.h`, `src/core/thread_pool.h`
- Produces:
  - `void q4::cpu::dequant_row(GGMLType type, const void* src, float* dst, int cols)` (exact scalar golden reference for `F32`, `BF16`, `F16`, `Q4_0`, `Q8_0`, `Q4_K`, `IQ3_S`, `IQ4_XS`)
  - `float q4::cpu::dot_row_scalar(GGMLType type, const void* w_row, const float* x, int cols)`
  - `void q4::cpu::gemv_f32(GGMLType type, const void* W, int rows, int cols, const float* x, float* y, ThreadPool* pool = nullptr)` (dispatches to AVX-512F fused dequant-dot on i7-11800H, AVX2 fallback if AVX-512 unavailable)
  - `void q4::cpu::gemv_dual_f32(GGMLType t_gate, const void* W_gate, GGMLType t_up, const void* W_up, int rows, int cols, const float* x, float* y_swiglu, ThreadPool* pool = nullptr)` (fused SwiGLU `silu(W_gate @ x) * (W_up @ x)` reading `x` once from L1!)

- [ ] **Step 1: Write failing `tests/test_quant_cpu.cpp`**

Generate deterministic pseudo-random packed blocks for every format (`Q4_0`, `Q8_0`, `Q4_K`, `IQ3_S`, `IQ4_XS`) at `cols = 2048` and `cols = 512`, and assert:
1. `dot_row_avx512` vs `dot_row_scalar` agrees within `max_abs_err < 1e-4f` (relative err `< 1e-5f`).
2. `gemv_dual_f32` matches separate scalar `silu(gate) * up` within `1e-4f`.
3. `dequant_row(Q4_0, ..., 128)` matches manual bit-unpacking bit-for-bit.

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_quant_cpu`
Expected: FAIL.

- [ ] **Step 3: Implement `quant_cpu.cpp` (scalar golden) & `quant_avx512.cpp` (AVX-512F)**

Key performance details for `quant_avx512.cpp` (hot path for Tier-2 RAM routed experts on i7-11800H!):
- Compile `quant_avx512.cpp` with MSVC flag `/arch:AVX512` (using `set_source_files_properties`).
- **4-row unrolled GEMV** (`_mm512_fmadd_ps` across 4 output rows simultaneously) so `x` stays resident in ZMM registers while streaming 4 weight rows sequentially from DDR4-3200 (~35–40 GB/s utilization!).
- Pre-quantize `x` to `Q8_0`/`Q8_K` blocks once per layer for integer dot paths (`_mm512_dpbusd_epi32` / `_mm512_maddubs_epi16`) on `Q8_0` and `Q4_K`, and fast SIMD table gather/unpack (`_mm512_permutexvar_epi8` / `_mm512_cvtepi32_ps`) for `IQ4_XS` (`kIQ4NLValues[16]`) and `IQ3_S` (`kIQ3SGrid[512]`).

- [ ] **Step 4: Build and run `test_quant_cpu`**

Run:
```powershell
cmake --build build --config Release --target test_quant_cpu
.\build\Release\test_quant_cpu.exe
```
Expected: PASS (`max_abs_err < 1e-4` across all 5 formats).

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/kernels/cpu/quant_cpu.h src/kernels/cpu/quant_cpu.cpp src/kernels/cpu/quant_avx512.h src/kernels/cpu/quant_avx512.cpp tests/test_quant_cpu.cpp
git commit -m "feat: add scalar golden and AVX-512F quantized GEMV kernels"
```

---

### Task 6: Win32 Overlapped Async NVMe Store & Direct PLE N-Gram Cache

**Files:**
- Create: `src/memory/nvme_store.h`
- Create: `src/memory/nvme_store.cpp`
- Create: `src/memory/ple_cache.h`
- Create: `src/memory/ple_cache.cpp`
- Modify: `CMakeLists.txt` (add `q4_memory` library; add `test_nvme_ple`)
- Test: `tests/test_nvme_ple.cpp`

**Interfaces:**
- Consumes: `src/core/status.h`, `src/core/types.h`, `src/gguf/qwen4_config.h`, `src/kernels/cpu/quant_cpu.h`
- Produces:
  - `struct q4::IoRequest { uint64_t offset; size_t size; void* dst; };`
  - `class q4::NvmeStore`:
    - `Status open(const std::wstring& path, bool unbuffered = true)` (opens via `CreateFileW` with `FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS | (unbuffered ? FILE_FLAG_NO_BUFFERING : 0)` + queries physical sector size, typically 4096B)
    - `Status read_sync(uint64_t offset, size_t size, void* dst) const` (handles arbitrary unaligned offsets/sizes internally using a thread-local 4 KB-aligned bounce buffer for head/tail sectors and direct DMA for aligned interior!)
    - `Status read_batch(const std::vector<IoRequest>& reqs) const` (submits all reads concurrently via `OVERLAPPED` + `WaitForMultipleObjects` so NVMe queue depth scales up to 32+!)
  - `class q4::PleCache`:
    - `Status init(const NvmeStore* store, const Qwen4Config& cfg, uint64_t ple_file_offset, size_t cache_mb = 64)`
    - `void compute_rows(int32_t tok, const int32_t prev[2], uint32_t out_rows[16]) const` (exact Qwen4 bigram/trigram XOR-hash formula verified in spec!)
    - `Status gather_tokens(const int32_t* toks, int n, int32_t prev_state[2], float* out_pe)` (outputs `[n, 2048]` FP32 by reading only cache-missed 72-byte `Q4_0` rows in one batched NVMe call + updating 64 MB sharded LRU cache; updates `prev_state` for streaming!)

- [ ] **Step 1: Write failing `tests/test_nvme_ple.cpp`**

Tests:
1. `NvmeStore` unbuffered `read_sync` & `read_batch` across unaligned offsets (`offset = 73`, `size = 72`, `offset = 4095`, `size = 500000`) match `std::ifstream` byte-for-byte.
2. `PleCache::compute_rows` matches the exact Qwen4 hash formula (`cut` at `eos_token_id = 248044`, `mixed = XOR(w[j] * ple_mult[j])`, `row[h] = ple_off[h] + mixed % ple_voc[h]`).
3. `PleCache::gather_tokens` hits LRU cache on repeated tokens (0 NVMe reads on 2nd call) and never exceeds `cache_mb` memory.

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_nvme_ple`
Expected: FAIL.

- [ ] **Step 3: Implement `NvmeStore` and `PleCache`**

Key implementation details:
- Because `FILE_FLAG_NO_BUFFERING` requires offset, length, and destination pointer aligned to `sector_size` (4096 B), each worker/batch slot uses a pre-allocated `_aligned_malloc` buffer rounded down/up to 4096 B boundaries, then `memcpy`s the exact `[offset, offset+size)` slice into `dst`.
- For `PleCache`, 16 rows × 72 bytes = 1,152 bytes per token; misses across all 16 heads (or all `n` prefill tokens) are deduplicated and submitted in a single `NvmeStore::read_batch` call, keeping all 11.52 GB permanently out of Windows page cache!

- [ ] **Step 4: Build and run `test_nvme_ple`**

Run:
```powershell
cmake --build build --config Release --target test_nvme_ple
.\build\Release\test_nvme_ple.exe
```
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/memory/nvme_store.h src/memory/nvme_store.cpp src/memory/ple_cache.h src/memory/ple_cache.cpp tests/test_nvme_ple.cpp
git commit -m "feat: add Win32 Overlapped unbuffered NVMe store and direct PLE n-gram cache"
```

---

### Task 7: Live VRAM/RAM Budget Prober & 3-Tier Expert Residency Manager

**Files:**
- Create: `src/memory/vram_budget.h`
- Create: `src/memory/vram_budget.cpp`
- Create: `src/memory/expert_cache.h`
- Create: `src/memory/expert_cache.cpp`
- Modify: `CMakeLists.txt` (add `vram_budget.cpp`, `expert_cache.cpp` to `q4_memory`; link `CUDA::cudart`; add `test_expert_cache`)
- Test: `tests/test_expert_cache.cpp`

**Interfaces:**
- Consumes: `q4::GGUFReader`, `q4::Qwen4Config`, `q4::NvmeStore`, `q4::Profiler`
- Produces:
  - `struct q4::MemoryPlan { size_t vram_free_bytes; size_t vram_hot_expert_bytes; size_t ram_arena_bytes; bool lm_head_on_gpu; bool mtp_dense_on_gpu; int effective_ctx; std::string summary; };`
  - `Status q4::plan_memory_budgets(const GGUFReader& r, const Qwen4Config& cfg, int req_ctx, size_t req_ram_mb, size_t req_vram_reserve_mb, bool allow_mtp, MemoryPlan& out)`
  - `struct q4::ExpertKey { uint16_t layer; uint16_t expert_id; };`
  - `struct q4::ExpertView { const void* gate; const void* up; const void* down; GGMLType t_gate; GGMLType t_up; GGMLType t_down; int tier; };`
  - `class q4::ExpertCache`:
    - `Status init(const GGUFReader& r, const Qwen4Config& cfg, const NvmeStore* store, size_t vram_cache_bytes, size_t ram_arena_bytes)`
    - `bool get_vram_expert(uint16_t layer, uint16_t eid, ExpertView& out)` (O(1) lookup into Tier-1 VRAM slot table)
    - `Status fetch_ram_batch(uint16_t layer, const uint16_t* eids, int count, ExpertView* out_views, Profiler* prof = nullptr)` (pins/locks `count` slots in Tier-2 RAM Arena, issues one concurrent `NvmeStore::read_batch` for all Tier-3 misses across `gate`/`up`/`down` slices, promotes into RAM Arena via LFU/LRU eviction!)
    - `void release_ram_batch(uint16_t layer, const uint16_t* eids, int count)`
    - `void maybe_promote_to_vram(cudaStream_t async_stream, int max_promotions = 4)` (off-critical-path async H2D copy of hottest Tier-2 experts into Tier-1 VRAM slots!)

- [ ] **Step 1: Write failing `tests/test_expert_cache.cpp`**

Tests:
1. `plan_memory_budgets` respects the 256 MiB WDDM reserve and gracefully degrades (shrinks hot-expert cache → disables MTP GPU → offloads LM head) when simulated free VRAM is tight.
2. `ExpertCache` with a small synthetic expert file (e.g., 2 layers × 16 experts = 32 experts, RAM Arena capped at 8 slots, VRAM cache capped at 4 slots):
   - Verifies exact byte integrity of `gate`, `up`, `down` pointers across Tier-3 NVMe → Tier-2 RAM → Tier-1 VRAM promotion.
   - Verifies pinned batch slots are never evicted mid-batch.
   - Verifies frequent experts beat one-shot cold experts under LFU/LRU scoring.
   - Verifies total allocated RAM never exceeds `ram_arena_bytes`.

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_expert_cache`
Expected: FAIL.

- [ ] **Step 3: Implement `vram_budget.cpp` and `expert_cache.cpp`**

Key engineering details:
- Each expert triple `(layer, eid)` occupies a uniform fixed slot size `max_expert_bytes` (aligned to 4 KB, ~1.55 MB in `AD-IQ3_S`) inside a single contiguous `_aligned_malloc(ram_arena_bytes, 4096)` Tier-2 slab and a single `cudaMalloc(vram_cache_bytes)` Tier-1 slab — **zero heap fragmentation, deterministic byte ceiling!**
- In GGUF, `blk.L.ffn_{gate,up,down}_exps.weight` has shape `(in, out, 256)`, so expert `eid` is at exact contiguous file offset `tensor.file_offset + eid * expert_matrix_bytes`.
- Each slot stores `{uint32_t key, uint32_t hit_count, uint64_t last_tick, uint16_t pin_count}`; eviction picks the lowest-score unpinned slot (`score = hit_count * decay + recency`).
- At startup, pre-warm Tier-2 RAM Arena sequentially up to `ram_arena_bytes` (e.g., layers 0..24) or leave lazy-filled on first prompt (configurable via `--prewarm`).

- [ ] **Step 4: Build and run `test_expert_cache`**

Run:
```powershell
cmake --build build --config Release --target test_expert_cache
.\build\Release\test_expert_cache.exe
```
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/memory/vram_budget.h src/memory/vram_budget.cpp src/memory/expert_cache.h src/memory/expert_cache.cpp tests/test_expert_cache.cpp
git commit -m "feat: add live VRAM/RAM budget prober and 3-tier LFU/LRU expert cache"
```

---

### Task 8: CUDA Utilities & Ampere `sm_86` Quantized GEMV / Chunked Prefill Kernels

**Files:**
- Create: `src/kernels/cuda/cuda_utils.cuh`
- Create: `src/kernels/cuda/quant_cuda.cuh`
- Create: `src/kernels/cuda/quant_cuda.cu`
- Modify: `CMakeLists.txt` (add `q4_kernels_cuda` CUDA library; add `test_quant_cuda`)
- Test: `tests/test_quant_cuda.cu`

**Interfaces:**
- Consumes: `src/core/types.h`, `src/core/iq_tables.h`, `src/core/status.h`
- Produces:
  - `Q4_CUDA_CHECK(expr)` returning `q4::Status::error(...)` on any CUDA failure
  - `struct q4::cuda::CudaContext` (`cudaStream_t compute_stream`, `cudaStream_t copy_stream`, `cudaEvent_t router_done_event`, `void* pinned_mailbox` <= 16 MiB)
  - `Status q4::cuda::init_device_tables()` (uploads `kIQ4NLValues[16]` and `kIQ3SGrid[512]` to `__constant__` GPU memory!)
  - `void q4::cuda::gemv(GGMLType type, const void* d_W, int rows, int cols, const float* d_x, float* d_y, int n_tokens, cudaStream_t stream)` (supports `F32`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `IQ3_S`, `IQ4_XS` for both decode `n_tokens=1` and small-batch verify/prefill `n_tokens=1..64`!)
  - `void q4::cuda::gemv_add(GGMLType type, const void* d_W, int rows, int cols, const float* d_x, float* d_y, float scale, int n_tokens, cudaStream_t stream)` (accumulates `y += scale * (W @ x)`)

- [ ] **Step 1: Write failing `tests/test_quant_cuda.cu`**

Allocates identical random quantized weight matrices (`rows = 512`, `cols = 2048` and `rows = 2048`, `cols = 512`) and FP32 input vectors (`n_tokens = 1` and `n_tokens = 8`), runs `q4::cpu::dot_row_scalar` as ground truth vs `q4::cuda::gemv` across ALL 7 formats (`F32`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `IQ3_S`, `IQ4_XS`), and asserts `max_abs_err < 1e-3f` and cosine similarity `> 0.99999`.

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_quant_cuda`
Expected: FAIL.

- [ ] **Step 3: Implement `cuda_utils.cuh`, `quant_cuda.cuh`, and `quant_cuda.cu`**

Key Ampere `sm_86` kernel design:
- **Decode path (`n_tokens == 1..4`):** One warp (32 threads) per 2 output rows (4 warps = 128 threads/block), coalesced 128-bit (`uint4`) loads of quantized blocks, `__dp4a` integer dot product against on-the-fly `Q8_1`-quantized `d_x` for `Q8_0` and `Q4_K`, and `__constant__` lookup + FMA warp shuffle reduction (`__shfl_down_sync`) for `IQ3_S` and `IQ4_XS`.
- **Prefill path (`n_tokens > 4`):** Tiled shared-memory kernel loading `W` blocks once into SMEM and dotting against a tile of `B = 8` or `16` tokens simultaneously (cuts GDDR6 weight-bandwidth pressure by 8–16× during prompt prefill!).

- [ ] **Step 4: Build and run `test_quant_cuda`**

Run:
```powershell
cmake --build build --config Release --target test_quant_cuda
.\build\Release\test_quant_cuda.exe
```
Expected: PASS across all 7 formats for both `n_tokens=1` and `n_tokens=8`.

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/kernels/cuda/cuda_utils.cuh src/kernels/cuda/quant_cuda.cuh src/kernels/cuda/quant_cuda.cu tests/test_quant_cuda.cu
git commit -m "feat: add Ampere sm_86 CUDA quantized GEMV and tiled prefill kernels"
```

---

### Task 9: CUDA Qwen4 Core Operators — Hyper-Connections, PLE, Gated DeltaNet & Sparse Attention

**Files:**
- Create: `src/kernels/cuda/hc_ple_cuda.cuh`
- Create: `src/kernels/cuda/hc_ple_cuda.cu`
- Create: `src/kernels/cuda/deltanet_cuda.cuh`
- Create: `src/kernels/cuda/deltanet_cuda.cu`
- Create: `src/kernels/cuda/attention_cuda.cuh`
- Create: `src/kernels/cuda/attention_cuda.cu`
- Modify: `CMakeLists.txt` (add new `.cu` sources to `q4_kernels_cuda`; add `test_qwen4_ops`)
- Test: `tests/test_qwen4_ops.cu`

**Interfaces:**
- Consumes: `src/kernels/cuda/cuda_utils.cuh`, `src/kernels/cuda/quant_cuda.cuh`, `src/gguf/qwen4_config.h`
- Produces:
  - **Hyper-Connections (`hc_ple_cuda.cuh`):**
    - `void hc_rmsnorm_streams(const float* res, const float* w, float* xn, int n, int hc, int D, float eps, cudaStream_t s)`
    - `void hc_silu_split_inject(float* lo_inj, float* inj, int n, int hc, int hc_lr, int dw, cudaStream_t s)` (`lo = silu(lo / hc)`, `inj = raw_inj / hc`)
    - `void hc_gated_mean(const float* xn, const float* gate, float* h, int n, int hc, int D, cudaStream_t s)` (`h[i] = mean_s(xn[s,i] * sigmoid(gate[s,i]))`)
    - `void hc_combine_add(float* res, const float* out, const float* inj, int n, int hc, int D, cudaStream_t s)` (`res[s] += 2 * sigmoid(inj[s]) * out`)
    - `void ple_gate_and_conv(float* res, const float* key, const float* v, const float* norm_k, const float* norm_q, const float* norm_c, const uint16_t* conv_bf16, float* conv_hist, int n, int hc, int D, int K, int dil, float eps, cudaStream_t s)` (exact signed-sqrt sigmoid gate + dilated causal conv1d + residual update!)
  - **Gated DeltaNet (`deltanet_cuda.cuh`):**
    - `void gdn_conv1d_silu(float* qkv, const float* w_conv, float* conv_state, int n, int qkv_dim, int stride, int K, cudaStream_t s)`
    - `void gdn_l2_norm_qk(float* qkv, int n, int kh, int d, int stride, float eps, cudaStream_t s)` (L2 norm on Q and K heads, Q also multiplied by `1 / sqrt(d)`)
    - `void gdn_recurrence_and_norm(const float* qkv_z, const float* ba, const float* ssm_a, const float* ssm_dt, const float* ssm_norm, float* state_S, float* out_4096, int n, int kh, int vh, int d, int qkv_stride, float eps, bool gdn_sigmoid_gate, cudaStream_t s)` (32 blocks = 32 value heads, each block maintains `128×128` FP32 state `S` in registers/SMEM: `S *= decay`, `u = b*(v - S^T k)`, `S += k u^T`, `o = S^T q`, RMSNorm `o` * gate(`z`)!)
  - **Sparse Full Attention (`attention_cuda.cuh`):**
    - `void qk_norm_rope_kv_quant(float* q_gated, float* k, const float* v, const float* q_norm, const float* k_norm, int8_t* kv_q8_k, float* kv_scale_k, int8_t* kv_q8_v, float* kv_scale_v, int n, int pos0, int n_head, int n_kv, int head_dim, int n_rot, float rope_base, float eps, cudaStream_t s)`
    - `void qsa_indexer_select(const float* ixq, const float* ixk, const float* q_norm, const float* k_norm, uint16_t* ix_raw_k, float* ix_pool_k, int32_t* out_sel_pos, int32_t* out_sel_cnt, int n, int pos0, int n_ctx, int idx_heads, int idx_dim, int kpool, int topk, int n_rot, float rope_base, float eps, cudaStream_t s)` (pools complete blocks of 4 keys, scores `sum_h relu(q_h · k_b)/sqrt(128)`, selects top-512 blocks + incomplete tail when `pos + 1 > 2048`, sets `sel_cnt = 0` for dense attention when `pos + 1 <= 2048`!)
    - `void gqa_sparse_attention_gated(const float* q_gated, const int8_t* kv_q8_k, const float* kv_scale_k, const int8_t* kv_q8_v, const float* kv_scale_v, const int32_t* sel_pos, const int32_t* sel_cnt, float* out_4096, int n, int pos0, int n_head, int n_kv, int head_dim, int qsa_max_sel, cudaStream_t s)` (online-softmax Flash-style GQA decoding directly from `Q8_0` KV cache + multiplying output by `sigmoid(Q_gate)`!)

- [ ] **Step 1: Write failing `tests/test_qwen4_ops.cu`**

Writes independent FP32 CPU reference implementations (20–30 lines each, taken verbatim from the verified Qwen4 equations) for:
1. Hyper-Connection `norm -> down/inject -> silu -> up -> gated_mean -> combine`
2. PLE signed-sqrt sigmoid gate + dilated `K=4, dil=3` causal conv1d over a 10-token sequence
3. Gated DeltaNet conv1d + L2 norm + 32-head `128×128` recurrence over 6 sequential tokens
4. QSA indexer block pooling + top-k block selection + GQA sparse attention with `Q8_0` KV cache and `Q_gate`
Asserts CUDA matches CPU reference within `max_abs_err < 5e-4f` (`< 2e-2f` for `Q8_0` KV quantization path, cosine sim `> 0.9999`).

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_qwen4_ops`
Expected: FAIL.

- [ ] **Step 3: Implement `hc_ple_cuda.cu`, `deltanet_cuda.cu`, and `attention_cuda.cu`**

Note on tensor layout verification during implementation: verify `ssm_beta_alpha.weight` column ordering (`[alpha(32) | beta(32)]` vs `[beta(32) | alpha(32)]`) and `attn_qkv_gate.weight` slicing (`[Q | K | V | Z]` vs interleaved) against `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF` (and `llama.cpp` `qwen4exp` graph builder) in Task 12's single-layer parity test!

- [ ] **Step 4: Build and run `test_qwen4_ops`**

Run:
```powershell
cmake --build build --config Release --target test_qwen4_ops
.\build\Release\test_qwen4_ops.exe
```
Expected: PASS across all 4 operator suites.

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/kernels/cuda/hc_ple_cuda.cuh src/kernels/cuda/hc_ple_cuda.cu src/kernels/cuda/deltanet_cuda.cuh src/kernels/cuda/deltanet_cuda.cu src/kernels/cuda/attention_cuda.cuh src/kernels/cuda/attention_cuda.cu tests/test_qwen4_ops.cu
git commit -m "feat: add CUDA kernels for Hyper-Connections, PLE, Gated DeltaNet, and QSA"
```

---

### Task 10: Unified KV / DeltaNet / Conv State Manager with MTP Snapshot & Rollback

**Files:**
- Create: `src/model/kv_state.h`
- Create: `src/model/kv_state.cpp`
- Modify: `CMakeLists.txt` (add `q4_model` library; add `test_kv_rollback`)
- Test: `tests/test_kv_rollback.cpp`

**Interfaces:**
- Consumes: `src/gguf/qwen4_config.h`, `src/kernels/cuda/cuda_utils.cuh`
- Produces:
  - `class q4::KvState`:
    - `Status allocate(const Qwen4Config& cfg, int max_ctx, bool alloc_mtp_kv)` (allocates all GPU state buffers: 10-layer `Q8_0` KV cache + 10-layer QSA indexer raw/pooled keys + 30-layer DeltaNet FP32 state `S` [60 MiB] + 30-layer conv1d history [2.9 MiB] + `blk.1` PLE conv history [0.3 MiB] + optional 1-layer `blk.40` MTP KV cache; verifies total bytes match budget!)
    - `void reset()` (zeroes states, sets `pos = 0`, `ple_prev = {-1, -1}`)
    - `Status save_checkpoint(cudaStream_t s)` and `Status restore_checkpoint(cudaStream_t s)` (snapshots only the mutable recurrent state — 60 MiB DeltaNet `S`, 3.2 MiB conv histories, `pos`, and `ple_prev` — for exact MTP rejection rollback. Uses a reusable GPU buffer when `vram_free_after_alloc >= 128 MiB`, or falls back automatically to a 64 MiB pinned host snapshot buffer via async D2H/H2D when VRAM is tight.)

- [ ] **Step 1: Write failing `tests/test_kv_rollback.cpp`**

Allocates `KvState` for `max_ctx = 4096`, mutates DeltaNet states, conv histories, PLE history, and `pos`, calls `save_checkpoint()`, advances state with 3 simulated draft tokens, calls `restore_checkpoint()`, and verifies byte-for-byte restoration of GPU DeltaNet state, conv state, `pos`, and `ple_prev`. Also asserts total GPU allocation for `max_ctx = 16384` is `<= 320 MiB`.

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_kv_rollback`
Expected: FAIL.

- [ ] **Step 3: Implement `kv_state.h` and `kv_state.cpp`**

- [ ] **Step 4: Build and run `test_kv_rollback`**

Run:
```powershell
cmake --build build --config Release --target test_kv_rollback
.\build\Release\test_kv_rollback.exe
```
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/model/kv_state.h src/model/kv_state.cpp tests/test_kv_rollback.cpp
git commit -m "feat: add unified Q8_0 KV, DeltaNet, QSA state manager with MTP rollback"
```

---

### Task 11: Concurrent GPU/CPU 3-Tier MoE Dispatcher

**Files:**
- Create: `src/kernels/cuda/moe_cuda.cuh`
- Create: `src/kernels/cuda/moe_cuda.cu`
- Create: `src/kernels/cpu/moe_cpu.h`
- Create: `src/kernels/cpu/moe_cpu.cpp`
- Modify: `CMakeLists.txt` (add `moe_cuda.cu` to `q4_kernels_cuda`, `moe_cpu.cpp` to `q4_kernels_cpu`; add `test_moe_hybrid`)
- Test: `tests/test_moe_hybrid.cpp`

**Interfaces:**
- Consumes: `q4::ExpertCache`, `q4::ThreadPool`, `q4::Profiler`, `q4::cuda::gemv`, `q4::cpu::gemv_dual_f32`, `q4::cpu::gemv_f32`
- Produces:
  - `struct q4::RoutingResult { uint16_t expert_ids[8]; float weights[8]; };`
  - `void q4::cuda::moe_router_top8(const float* d_h, const float* d_gate_inp_f32, uint16_t* d_ids, float* d_weights, int n_tokens, int n_experts, int top_k, cudaStream_t s)` (softmax over 256 experts, select top-8, renormalize weights)
  - `void q4::cuda::moe_shared_expert(const float* d_h, const float* d_gate_inp_shexp, GGMLType t_sh, const void* d_gate, const void* d_up, const void* d_down, float* d_out, int n_tokens, int D, int ff_sh, cudaStream_t s)` (`sigmoid(dot(shexp_inp, h)) * down(silu(gate(h)) * up(h))`)
  - `void q4::cuda::moe_vram_experts_add(const float* d_h, const ExpertView* h_views, const float* h_weights, int count, float* d_out, int D, int ff_exp, cudaStream_t s)` (runs Tier-1 VRAM-resident routed experts and accumulates `d_out += w * down(silu(gate(h)) * up(h))`)
  - `Status q4::cpu::moe_run_cpu_experts(uint16_t layer, const float* h_in, const uint16_t* miss_ids, const float* miss_weights, int miss_count, ExpertCache& cache, ThreadPool& pool, Profiler* prof, float* h_out_accum, int D, int ff_exp)` (fetches all Tier-2/Tier-3 missed experts via `cache.fetch_ram_batch`, executes all `miss_count` experts across the 8C/16T AVX-512 thread pool using `gemv_dual_f32` + `gemv_f32`, releases pins, returns summed `h_out_accum[2048]`)

- [ ] **Step 1: Write failing `tests/test_moe_hybrid.cpp`**

Creates a mock 1-layer MoE (16 experts, top-8, 3 experts resident in Tier-1 VRAM, 3 in Tier-2 RAM, 2 cold on NVMe disk + 1 shared expert), runs:
1. Pure scalar CPU reference over all 8 routed experts + shared expert
2. Concurrent hybrid path (GPU shared + Tier-1 VRAM experts running on `compute_stream` WHILE CPU thread pool runs Tier-2 + Tier-3 experts via `ExpertCache`, then adds CPU output to GPU accumulator)
Asserts final `[2048]` output vector matches reference within `max_abs_err < 1e-3f`.

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_moe_hybrid`
Expected: FAIL.

- [ ] **Step 3: Implement `moe_cuda.cu` and `moe_cpu.cpp`**

Key concurrency design (critical for hitting 15–25+ tok/s on RTX 3050 Ti + i7-11800H):
1. GPU computes router top-8 and immediately DMA-copies `(RoutingResult + h[2048])` (~8.1 KB) to `pinned_mailbox` followed by `cudaEventRecord(router_done_event)`.
2. GPU immediately starts computing the **Shared Expert** on `compute_stream` without waiting for CPU!
3. CPU polls `router_done_event` (finishes in ~15 µs), partitions the 8 `expert_ids` into `vram_hits` and `cpu_misses`:
   - Launches `moe_vram_experts_add` on GPU `compute_stream` for `vram_hits` (non-blocking!).
   - Simultaneously executes `moe_run_cpu_experts` on the 8C/16T AVX-512 pool for `cpu_misses`!
4. When CPU finishes, uploads `h_out_accum` (8 KB) via `cudaMemcpyAsync` and launches a tiny vector-add + `hc_combine_add` kernel on `compute_stream`.

- [ ] **Step 4: Build and run `test_moe_hybrid`**

Run:
```powershell
cmake --build build --config Release --target test_moe_hybrid
.\build\Release\test_moe_hybrid.exe
```
Expected: PASS.

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/kernels/cuda/moe_cuda.cuh src/kernels/cuda/moe_cuda.cu src/kernels/cpu/moe_cpu.h src/kernels/cpu/moe_cpu.cpp tests/test_moe_hybrid.cpp
git commit -m "feat: add concurrent GPU/CPU 3-tier MoE router and SwiGLU dispatcher"
```

---

### Task 12: 40-Layer Qwen4 Trunk Graph Executor (Prefill & Decode)

**Files:**
- Create: `src/model/qwen4_graph.h`
- Create: `src/model/qwen4_graph.cpp`
- Modify: `CMakeLists.txt` (add `qwen4_graph.cpp` to `q4_model`; add `test_forward_parity`)
- Test: `tests/test_forward_parity.cpp`

**Interfaces:**
- Consumes: `q4::GGUFReader`, `q4::Qwen4Config`, `q4::NvmeStore`, `q4::PleCache`, `q4::ExpertCache`, `q4::KvState`, `q4::MemoryPlan`, `q4::ThreadPool`, `q4::Profiler`, all `kernels/cuda/*` & `kernels/cpu/*`
- Produces:
  - `class q4::Qwen4Model`:
    - `Status load(const std::wstring& gguf_path, int max_ctx, size_t ram_budget_mb, size_t vram_reserve_mb, bool enable_mtp, int threads)` (opens GGUF + NvmeStore, computes `MemoryPlan`, uploads fixed dense weights to Tier-1 VRAM, initializes `PleCache`, `ExpertCache`, `KvState`, `Tokenizer`)
    - `Status forward(const int32_t* tokens, int n_tokens, float* out_logits_last, float* out_hidden_last = nullptr)` (runs chunked prefill in chunks of `chunk_size = 32` when `n_tokens > 1`, or fast decode path when `n_tokens == 1`; kicks off async PLE NVMe gather during `blk.0`; runs all 40 layers + `output_hc_*` + `output.weight`; optionally returns final pre-head hidden streams `[4, 2048]` for MTP!)
    - `const Tokenizer& tokenizer() const`, `const Qwen4Config& config() const`, `const MemoryPlan& memory_plan() const`, `KvState& kv_state()`, `Profiler& profiler()`

- [ ] **Step 1: Write failing `tests/test_forward_parity.cpp`**

When `G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` is present:
1. Loads the live 31.09 GB model with `max_ctx = 4096`.
2. Verifies `cudaMemGetInfo` confirms peak VRAM used `<= 3.85 GiB` (zero OOM!).
3. Runs `forward()` on `"The capital of France is"` and verifies:
   - Logits contain zero `NaN`/`Inf`.
   - Top-1 greedy token decodes to `" Paris"` (or `"Paris"`), and next 16 greedy tokens form coherent English without repetition collapse!
   - Process working set RAM (`GetProcessMemoryInfo`) stays strictly bounded below `ram_budget_mb + 2048 MiB` (proving the 11.52 GB PLE table stayed off RAM!).

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_forward_parity`
Expected: FAIL.

- [ ] **Step 3: Implement `qwen4_graph.h` and `qwen4_graph.cpp`**

Key implementation details:
- **Dense Weight Upload:** Streams each non-expert, non-PLE tensor directly from `NvmeStore` into a single 64 MiB pinned bounce buffer and uploads to contiguous GPU buffers per layer (`LayerGpuWeights`), then frees the bounce buffer (never holds a duplicate CPU copy of the 2.5 GB dense weights!).
- **Async PLE Overlap:** Before executing `blk.0`, spawns a 1-task async job on the thread pool (or overlapped read) to run `PleCache::gather_tokens` for `blk.1`; synchronizes right before entering `blk.1`, completely hiding the 1.15 KB NVMe lookup latency.
- **Chunked Prefill (`n_tokens > 1`):** Processes prompts in chunks of `32` tokens so scratch activation buffers stay under 80 MiB VRAM. Groups routed experts by `expert_id` across the 32-token chunk before calling `ExpertCache::fetch_ram_batch` — reading each active expert from RAM/NVMe **once per 32-token chunk** instead of 32 separate times (3–5× prefill speedup!).
- **Graceful LM Head Fallback:** If `MemoryPlan::lm_head_on_gpu == false` (ultra-tight VRAM), streams `output.weight` rows in 16-row slabs or computes on AVX-512 CPU.

- [ ] **Step 4: Build and run `test_forward_parity` against live `AD-IQ3_S.gguf`**

Run:
```powershell
cmake --build build --config Release --target test_forward_parity
.\build\Release\test_forward_parity.exe
```
Expected: PASS — zero NaNs, coherent `" Paris"` completion, peak VRAM `<= 3.85 GiB`, bounded RAM!

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/model/qwen4_graph.h src/model/qwen4_graph.cpp tests/test_forward_parity.cpp
git commit -m "feat: add 40-layer Qwen4 trunk executor with chunked prefill and live parity test"
```

---

### Task 13: Sampler & Embedded MTP (`blk.40`) Speculative Decoding Engine

**Files:**
- Create: `src/model/sampler.h`
- Create: `src/model/sampler.cpp`
- Create: `src/model/mtp_drafter.h`
- Create: `src/model/mtp_drafter.cpp`
- Modify: `CMakeLists.txt` (add `sampler.cpp`, `mtp_drafter.cpp` to `q4_model`; add `test_mtp_sampler`)
- Test: `tests/test_mtp_sampler.cpp`

**Interfaces:**
- Consumes: `q4::Qwen4Model`, `q4::KvState`, `q4::ExpertCache`, `q4::cuda::*`, `q4::cpu::*`
- Produces:
  - `struct q4::SamplingParams { float temp = 0.6f; int top_k = 20; float top_p = 0.95f; float min_p = 0.0f; float repeat_penalty = 1.0f; float presence_penalty = 0.0f; uint64_t seed = 42; };`
  - `class q4::Sampler`:
    - `int32_t sample(const float* logits, int vocab_size, const std::vector<int32_t>& recent_tokens, const SamplingParams& params)`
    - `int32_t argmax(const float* logits, int vocab_size)`
  - `class q4::MtpDrafter`:
    - `Status load(const GGUFReader& r, const Qwen4Config& cfg, const NvmeStore* store, bool dense_on_gpu)` (uploads ONLY `blk.40` dense + `nextn.*` ~50 MB to VRAM; `blk.40`'s `Q8_0` routed experts live in the shared `ExpertCache`!)
    - `Status draft_and_verify_step(Qwen4Model& model, Sampler& sampler, const SamplingParams& params, int32_t last_token, const float* last_hidden_streams, int max_draft, std::vector<int32_t>& out_accepted_tokens)` (drafts `k = 1..2` tokens using `blk.40`, saves `KvState` checkpoint, verifies `[last_token, d_1, ..., d_k]` in one batched `model.forward()` call, accepts longest matching prefix + bonus token, and rolls back rejected state cleanly!)

- [ ] **Step 1: Write failing `tests/test_mtp_sampler.cpp`**

Tests:
1. `Sampler` unit tests: greedy argmax, temperature=0 determinism, `top_k` truncation, `top_p` nucleus cutoff, `min_p`, and `presence_penalty` / `repeat_penalty`.
2. **Bit-Exact Greedy MTP Invariant (live model test):** Generates 32 tokens from `"Write a C++ function to reverse a string:"` with `temp = 0` twice — once with `--no-mtp` and once with `MtpDrafter (max_draft = 2)` — and asserts **32/32 generated token IDs are 100% identical** while reporting non-zero draft acceptance rate (`> 35%`)!

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_mtp_sampler`
Expected: FAIL.

- [ ] **Step 3: Implement `sampler.cpp` and `mtp_drafter.cpp`**

Exact `blk.40` MTP forward tensors & steps (verified from live `AD-IQ3_S.gguf` header):
1. Normalize candidate token embedding with `blk.40.nextn.enorm.weight` (`2048`, `F32`) and normalize the 4-stream trunk hidden state with `blk.40.nextn.hnorm.weight` (`8192`, `F32`) + `blk.40.nextn.hc_head_{norm,down,up}` (`8192 -> 256 -> 8192 -> 2048` mean) to obtain the `2048`-dim hidden summary (verify exact pre- vs post-`blk.40` placement of `hc_head_*` against upstream `qwen4exp` reference during Task 13 test!).
2. Concatenate `[e_norm (2048) | h_summary (2048)]` (`4096`) and project via `blk.40.nextn.eh_proj.weight` (`(4096, 2048)`, `Q8_0`) into `2048`, replicated across the 4 HC streams.
3. Run 1 sparse-attention + MoE layer (`blk.40.hc_attn_*`, `blk.40.attn_*`, `blk.40.indexer.*`, `blk.40.hc_ffn_*`, `blk.40.ffn_*` with `blk.40`'s `Q8_0` routed experts fetched via `ExpertCache` layer 40).
4. Collapse `blk.40` streams -> `output.weight` -> draft token `d_1` (repeat once for `d_2`).
5. Exact verification & rejection sampling: for greedy (`temp == 0`), accept `d_i` iff `argmax(target_logits[i]) == d_i`; for stochastic (`temp > 0`), lossless speculative rejection (`u < min(1, p_target(d_i) / p_draft(d_i))`) with residual resampling on first rejection.

- [ ] **Step 4: Build and run `test_mtp_sampler`**

Run:
```powershell
cmake --build build --config Release --target test_mtp_sampler
.\build\Release\test_mtp_sampler.exe
```
Expected: PASS (32/32 bit-exact greedy parity between MTP and non-MTP!).

- [ ] **Step 5: Commit**

```powershell
git add CMakeLists.txt src/model/sampler.h src/model/sampler.cpp src/model/mtp_drafter.h src/model/mtp_drafter.cpp tests/test_mtp_sampler.cpp
git commit -m "feat: add sampler and bit-exact blk.40 MTP speculative decoder"
```

---

### Task 14: CLI Interactive Chat, `--bench` Profiler & OpenAI-Compatible SSE HTTP Server

**Files:**
- Create: `src/app/cli.h`
- Create: `src/app/cli.cpp`
- Create: `src/app/http_server.h`
- Create: `src/app/http_server.cpp`
- Create: `src/app/main.cpp`
- Modify: `CMakeLists.txt` (add `q4engine` executable linking `q4_model`, `q4_memory`, `q4_gguf`, `q4_kernels_cuda`, `q4_kernels_cpu`, `q4_core`, `CUDA::cudart`, `ws2_32`, `psapi`; add `test_http_server`)
- Test: `tests/test_http_server.cpp`

**Interfaces:**
- Consumes: `q4::Qwen4Model`, `q4::MtpDrafter`, `q4::Sampler`, `q4::Tokenizer`, `q4::Profiler`
- Produces:
  - **`q4engine.exe` CLI flags:**
    - `-m, --model <path>` (default `models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf`)
    - `--ctx <int>` (default `16384`)
    - `--ram-budget <MB>` (default auto: `min(10240, free_ram - 2048)`)
    - `--vram-reserve <MB>` (default `256`)
    - `--threads <int>` (default `8`)
    - `--mtp / --no-mtp` (default `--mtp`, `--draft-k 2`)
    - `--temp`, `--top-k`, `--top-p`, `--min-p`, `--max-tokens`, `--no-thinking`
    - `-i, --interactive` (streaming REPL chat with `/clear`, `/stats`, `/quit`)
    - `--bench <prompt_len,gen_len>` (e.g., `--bench 512,128` printing prefill tok/s, decode tok/s, MTP acceptance %, Tier-1/2/3 expert hit rates, per-stage ms breakdown, peak VRAM & RAM!)
    - `--server [--host 127.0.0.1] [--port 8080]`
  - **OpenAI HTTP/1.1 Server (`src/app/http_server.cpp`, native Winsock2, zero external deps):**
    - `GET /health` -> `200 {"status":"ok","model":"qwen4-35b-a3b"}`
    - `GET /v1/models` -> OpenAI model list JSON
    - `POST /v1/chat/completions` -> supports `messages`, `temperature`, `top_p`, `max_tokens`, `stream` (`true` -> `text/event-stream` SSE chunks with `delta.reasoning_content` for `<think>...</think>` and `delta.content` for final response, ending with `data: [DONE]\n\n`; `false` -> complete JSON response with `usage` token counts!). Serializes inference cleanly via mutex while returning `503` or queuing gracefully under concurrent requests.

- [ ] **Step 1: Write failing `tests/test_http_server.cpp`**

Starts `HttpServer` on an ephemeral localhost port with a lightweight mock generation callback, sends real Winsock2 HTTP requests to:
1. `GET /health` -> asserts `200 OK`
2. `GET /v1/models` -> asserts valid JSON containing model ID
3. `POST /v1/chat/completions` with `"stream": false` -> asserts JSON parses, separates `<think>reasoning</think>answer` into `reasoning_content` + `content`
4. `POST /v1/chat/completions` with `"stream": true` -> asserts valid `data: {...}\n\n` SSE chunks ending in `data: [DONE]\n\n`
5. Malformed JSON -> asserts `400 Bad Request` without crashing server.

- [ ] **Step 2: Build and confirm failure**

Run: `cmake --build build --config Release --target test_http_server`
Expected: FAIL.

- [ ] **Step 3: Implement `cli.cpp`, `http_server.cpp`, and `main.cpp`**

- [ ] **Step 4: Build all targets, run unit test suite (`ctest`), and run live `--bench` gate**

Run:
```powershell
cmake --build build --config Release
ctest --test-dir build -C Release --output-on-failure
.\build\Release\q4engine.exe -m G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --bench 512,128
```
Expected:
- All `ctest` unit & parity tests PASS.
- `--bench 512,128` completes with zero CUDA OOMs, Peak VRAM `<= 3.85 GiB`, Peak RAM within `--ram-budget + 1.5 GiB`, Tier-1/2/3 telemetry printed cleanly, and coherent greedy output.

- [ ] **Step 5: Final Commit**

```powershell
git add CMakeLists.txt src/app/cli.h src/app/cli.cpp src/app/http_server.h src/app/http_server.cpp src/app/main.cpp tests/test_http_server.cpp
git commit -m "feat: add interactive CLI, --bench profiler, and OpenAI SSE HTTP server"
```

---

## Self-Review & End-to-End Acceptance Checklist

When execution reaches Task 14, verify every spec invariant before claiming completion:
1. **Zero OOM under WDDM:** Runs cleanly on RTX 3050 Ti 4 GB even with desktop apps running (graceful Tier-1 shrink verified).
2. **PLE Table Stays on NVMe:** Process working set stays `<= ram_budget + 1.5 GiB` while reading `per_layer_token_embd.weight` directly (`1.15 KB/token`).
3. **Numerical Parity:** Every AVX-512 and CUDA quant kernel passes scalar-golden parity; greedy MTP output is 100% bit-exact with `--no-mtp`.
4. **OpenAI Compatibility:** `curl http://127.0.0.1:8080/v1/chat/completions` streams valid SSE chunks with separated `<think>` reasoning and final answer.
