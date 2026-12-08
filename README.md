# ⚡ q4engine — Qwen4-35B-A3B 3-Tier Hybrid Inference Engine

<p align="left">
  <a href="https://github.com/lucasram20/QWEN4-35B"><img src="https://img.shields.io/badge/GitHub-lucasram20%2FQWEN4--35B-181717?style=for-the-badge&logo=github" alt="GitHub Repo"></a>
  <a href="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Qwen4--35B--A3B%20AD--IQ3__S-FFD21E?style=for-the-badge" alt="Hugging Face Model"></a>
  <img src="https://img.shields.io/badge/Milestone%201-Tasks%201--4%20Complete-2EA44F?style=for-the-badge" alt="Milestone 1 Complete">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-0969DA?style=for-the-badge&logo=apache&logoColor=white" alt="License: Apache-2.0"></a>
</p>

<p align="left">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++20">
  <img src="https://img.shields.io/badge/CUDA-13%2B%20(sm__86)-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 13+">
  <img src="https://img.shields.io/badge/CPU-AVX--512F%20%2F%20AVX2-0071C5?style=flat-square&logo=intel&logoColor=white" alt="AVX-512">
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?style=flat-square&logo=windows&logoColor=white" alt="Windows x64">
  <img src="https://img.shields.io/badge/Build-CMake%203.24%2B%20%7C%20MSVC%202022-064F8C?style=flat-square&logo=cmake&logoColor=white" alt="CMake">
</p>

**`q4engine`** is a standalone, zero-dependency C++20 / CUDA / AVX-512 inference engine built from scratch to run **Qwen4-35B-A3B** (`qwen4exp` GGUF v3, [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) `AD-IQ3_S`, 31.09 GB) on consumer **4 GB VRAM laptops** (RTX 3050 Ti / GTX 1650 class) + 16 GB DDR4 RAM + PCIe Gen4 NVMe without OOM crashes or Windows pagefile thrashing.

No PyTorch, no `llama.cpp`/`ggml` linkage, and no Boost — only standard C++20, CUDA Runtime (`cudart`), and Win32 APIs (`CreateFileW` overlapped I/O, Winsock2).

---

## 🧠 3-Tier Heterogeneous Memory Architecture

Instead of forcing 31.09 GB of weights into 4 GB VRAM or 16 GB RAM, `q4engine` places tensors across three tiers matched to their access pattern:

| Component | Quant Types | Size (`AD-IQ3_S`) | Residency Tier | Strategy |
|---|---|---:|---|---|
| **Dense Trunk** (`blk.0..39` GDN, Sparse Attn, HC, Routers, Shared Exp, `blk.1` PLE proj) | `Q8_0`, `F32`, `BF16` | **1.911 GB** | **Tier 1 · GPU VRAM** | Pinned resident in VRAM |
| **Output LM Head** (`output.weight`, `output_hc_*`) | `Q8_0`, `F32` | **0.545 GB** | **Tier 1 · GPU VRAM** | Resident (CPU fallback if VRAM &lt; 2.9 GB) |
| **Embedded MTP Dense** (`blk.40` Attn, HC, Shared Exp, `nextn.*`) | `Q8_0`, `F32`, `BF16` | **0.055 GB** | **Tier 1 · GPU VRAM** | Resident (opt-out via `--no-mtp`) |
| **KV Cache + DeltaNet State + QSA Indexer** (16K ctx) | `Q8_0`, `FP16`, `FP32` | **0.277 GB** | **Tier 1 · GPU VRAM** | Unified state + rollback snapshot |
| **GPU Scratch & Activation Buffers** | `FP32` / `FP16` | **~0.080 GB** | **Tier 1 · GPU VRAM** | Total fixed VRAM **~2.868 GB** (leaves ~0.3–0.9 GB hot cache) |
| **Token Embeddings** (`token_embd.weight`) | `Q8_0` | **0.540 GB** | **Tier 2/3 · RAM / NVMe** | Single-row direct read / small LRU |
| **Routed MoE Experts** (`blk.0..40`, 10,496 experts) | `IQ4_XS`, `IQ3_S`, `Q4_K`, `Q8_0` | **16.417 GB** | **Tier 1 + Tier 2 + Tier 3** | Concurrent CUDA hot slots + capped AVX-512 RAM Arena + async NVMe |
| **PLE N-Gram Table** (`per_layer_token_embd.weight`) | `Q4_0` | **11.520 GB** | **Tier 3 · Gen4 NVMe Only** | 16 rows × 72 B (1.15 KB/tok) direct overlapped read + 64 MB row cache |

---

## 📍 Current Status & Roadmap

> **Note:** This repository is currently at **Milestone 1** (core libraries & unit/GGUF test executables). The full inference binary (`q4engine.exe`) is scheduled in upcoming Milestones (Tasks 5–14).

### ✅ Milestone 1 — Core Foundation, GGUF Parser & Tokenizer (Complete)
- **Task 1 — Build System, GGML Types & IQ Tables** (`CMakeLists.txt`, `src/core/status.h`, `types.h`, `iq_tables.h`): Exact packed block layouts (`Q4_0` 18B, `Q8_0` 34B, `Q4_K` 144B, `IQ3_S` 110B, `IQ4_XS` 136B), FP16/BF16 conversion, and canonical `kIQ3SGrid[512]` & `kIQ4NLValues[16]` tables (`test_types`).
- **Task 2 — Low-Latency ThreadPool & Profiler** (`src/core/thread_pool.*`, `profiler.*`): Spin-then-park (`_mm_pause()` + `std::condition_variable`) CPU worker pool with calling-thread participation and atomic per-stage/per-tier profiler (`test_thread_pool`).
- **Task 3 — Zero-Copy GGUF v3 Parser & `qwen4exp` Validator** (`src/gguf/gguf_reader.*`, `qwen4_config.*`): Header-only buffered GGUF v3 parser (never maps/reads the 31 GB payload) and strict `qwen4exp` hyperparameter/tensor validator verified on all 912 tensors and 66 KVs of live `AD-IQ3_S.gguf` (`test_gguf`).
- **Task 4 — Qwen4 GPT-2 BPE Tokenizer & Chat Formatter** (`src/gguf/tokenizer.*`): Byte-level GPT-2 BPE, `qwen4` pre-tokenizer (single-digit splitting, contractions, UTF-8 runs), atomic special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`), and ChatML/thinking formatter verified against the live 248,320-token vocabulary (`test_tokenizer`).

### 🔜 Upcoming Milestones (Tasks 5–14)
- **Tasks 5–7:** Scalar golden & AVX-512F/AVX2 quantized GEMV/SwiGLU kernels, Win32 Overlapped unbuffered `NvmeStore` + `PleCache`, and live VRAM/RAM budget prober + 3-tier `ExpertCache`.
- **Tasks 8–11:** CUDA `sm_86` quantized kernels, Hyper-Connections / PLE / Gated DeltaNet / QSA Sparse Attention operators, `KvState` checkpoint/rollback, and concurrent GPU/CPU MoE dispatcher.
- **Tasks 12–14:** 40-layer trunk forward pass (`Qwen4Model`), `blk.40` MTP speculative decoder (`MtpDrafter`), interactive CLI, `--bench` profiler, and Winsock2 OpenAI-compatible SSE HTTP server (`q4engine.exe`).

📖 Full architecture and task breakdown:
- [Design Specification](docs/superpowers/specs/2026-12-08-q4engine-design.md)
- [Implementation Plan](docs/superpowers/plans/2026-12-08-q4engine-implementation.md)

---

## 🛠️ How to Build & Run on Another PC

### Prerequisites
- **OS:** Windows 10 / 11 x64
- **Compiler:** Visual Studio 2022 (MSVC C++20 toolset)
- **GPU Toolchain:** NVIDIA CUDA Toolkit 13+ (required by `CMakeLists.txt` via `find_package(CUDAToolkit)`)
- **Build Tool:** CMake 3.24+
- **Model Download (optional for live-model tests):** Hugging Face CLI (`hf`)

### 1. Clone the Repository
```powershell
git clone https://github.com/lucasram20/QWEN4-35B.git
cd QWEN4-35B
```

### 2. Download the GGUF Model (Optional for Milestone 1 Live Validation)
```powershell
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --local-dir models
```
> **Note:** Milestone 1 unit tests (`test_types`, `test_thread_pool`, `test_gguf`, `test_tokenizer`) include full synthetic test coverage and pass even without the 31.09 GB `.gguf` file present. The live-GGUF checks inside `test_gguf` and `test_tokenizer` currently probe `G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` and skip cleanly if absent.

### 3. Configure & Build (Release)
Pick the CUDA architecture matching your GPU (`75` for GTX 1650 / Turing, `86` for RTX 3050 Ti / RTX 30-series Ampere, `89` for RTX 40-series Ada):
```powershell
# Example: RTX 30-series (sm_86, default in CMakeLists.txt)
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=86

# Or for GTX 1650 (sm_75) / RTX 40-series (sm_89):
# cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=75
# cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=89

cmake --build build --config Release
```

### 4. Run the Test Suite
```powershell
ctest --test-dir build -C Release --output-on-failure
```
Or run individual test binaries directly:
```powershell
.\build\Release\test_types.exe
.\build\Release\test_thread_pool.exe
.\build\Release\test_gguf.exe
.\build\Release\test_tokenizer.exe
```

---

## 📁 Project Structure

```text
QWEN4-35B/
├── .gitignore
├── CMakeLists.txt
├── LICENSE
├── README.md
├── cmake/
│   ├── task2.cmake                  # Task 2 sources & test_thread_pool target
│   ├── task3.cmake                  # q4_gguf library & test_gguf target
│   └── task4.cmake                  # Tokenizer sources & test_tokenizer target
├── docs/
│   └── superpowers/
│       ├── specs/2026-12-08-q4engine-design.md
│       └── plans/2026-12-08-q4engine-implementation.md
├── models/
│   └── .gitkeep                     # Place downloaded *.gguf weights here (git-ignored)
├── src/
│   ├── core/
│   │   ├── status.h                 # Structured q4::Status result type
│   │   ├── types.h                  # GGMLType enum, packed quant structs, FP16/BF16 helpers
│   │   ├── iq_tables.h              # Canonical kIQ3SGrid[512] & kIQ4NLValues[16] tables
│   │   ├── thread_pool.h / .cpp     # Spin-then-park parallel_for worker pool
│   │   └── profiler.h / .cpp        # Thread-safe stage & Tier-1/2/3 hit-rate profiler
│   └── gguf/
│       ├── gguf_reader.h / .cpp     # Header-only GGUF v3 parser (KV + tensor directory)
│       ├── qwen4_config.h / .cpp    # qwen4exp config & tensor layout validator
│       └── tokenizer.h / .cpp       # GPT-2 BPE tokenizer & Qwen4 ChatML/<think> formatter
└── tests/
    ├── test_framework.h             # Zero-dependency test macro runner
    ├── test_types.cpp               # Quant block sizes, FP16/BF16, IQ grid sanity tests
    ├── test_thread_pool.cpp         # ThreadPool stress/edge cases & Profiler tests
    ├── test_gguf.cpp                # GGUF header parser & live AD-IQ3_S validation
    └── test_tokenizer.cpp           # BPE round-trip, Qwen4 rules & chat template tests
```

---

## 📄 License

- **`q4engine`:** Licensed under the [Apache License, Version 2.0](LICENSE), matching the upstream **Qwen4-35B-A3B** license. See [LICENSE](LICENSE) for full terms and conditions.
- **Third-Party Attribution (`src/core/iq_tables.h`):** The GGML quantization lookup tables (`kIQ3SGrid[512]` and `kIQ4NLValues[16]`) are sourced from GGML under the **MIT License** (`Copyright (c) 2023-2026 The ggml authors`).
