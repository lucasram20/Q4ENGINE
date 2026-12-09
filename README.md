# ⚡ q4engine — Qwen4-35B-A3B 3-Tier Hybrid Inference Engine

<p align="left">
  <a href="https://github.com/lucasram20/Q4ENGINE"><img src="https://img.shields.io/badge/GitHub-lucasram20%2FQ4ENGINE-181717?style=for-the-badge&logo=github" alt="GitHub Repo"></a>
  <a href="https://github.com/lucasram20/Q4ENGINE/actions/workflows/ci.yml"><img src="https://github.com/lucasram20/Q4ENGINE/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-Qwen4--35B--A3B%20AD--IQ3__S-FFD21E?style=for-the-badge" alt="Hugging Face Model"></a>
  <img src="https://img.shields.io/badge/v1.1-14%2F14%20ctest%20%7C%2032%2F32%20MTP%20Parity-2EA44F?style=for-the-badge" alt="v1.1 Verified">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-0969DA?style=for-the-badge&logo=apache&logoColor=white" alt="License: Apache-2.0"></a>
</p>

<p align="left">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++20">
  <img src="https://img.shields.io/badge/CUDA-13%2B%20(sm__86)-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 13+">
  <img src="https://img.shields.io/badge/CPU-AVX--512F%20%2F%20VNNI%20%2F%20AVX2-0071C5?style=flat-square&logo=intel&logoColor=white" alt="AVX-512">
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?style=flat-square&logo=windows&logoColor=white" alt="Windows x64">
  <img src="https://img.shields.io/badge/Build-CMake%203.24%2B%20%7C%20MSVC%202022-064F8C?style=flat-square&logo=cmake&logoColor=white" alt="CMake">
</p>

**`q4engine`** is a standalone, zero-dependency C++20 / CUDA / AVX-512 inference engine built from scratch to run **Qwen4-35B-A3B** (`qwen4exp` GGUF v3, [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) `AD-IQ3_S`, 31.09 GB) on consumer **4 GB VRAM laptops** (RTX 3050 Ti / GTX 1650 class) + 16 GB DDR4 RAM + PCIe Gen4 NVMe without OOM crashes or Windows pagefile thrashing.

No PyTorch, no `llama.cpp`/`ggml` linkage, and no Boost — only standard C++20, CUDA Runtime (`cudart`), and Win32 APIs (`CreateFileW` overlapped unbuffered I/O, Winsock2, PSAPI).

---

## 🧠 3-Tier Heterogeneous Memory Architecture

Instead of forcing 31.09 GB of weights into 4 GB VRAM or 16 GB RAM, `q4engine` places tensors across three tiers matched to their access pattern:

| Component | Quant Types | Size (`AD-IQ3_S`) | Residency Tier | Strategy |
|---|---|---:|---|---|
| **Dense Trunk** (`blk.0..39` GDN, Sparse Attn, HC, Routers, Shared Exp, `blk.1` PLE proj) | `Q8_0`, `F32`, `BF16` | **1.911 GB** | **Tier 1 · GPU VRAM** | Pinned resident in VRAM |
| **Output LM Head** (`output.weight`, `output_hc_*`) | `Q8_0`, `F32` | **0.545 GB** | **Tier 1 · GPU VRAM** | Resident (streamed CPU fallback if VRAM &lt; 2.9 GB) |
| **Embedded MTP Dense** (`blk.40` Attn, HC, Shared Exp, `nextn.*`) | `Q8_0`, `F32`, `BF16` | **0.055 GB** | **Tier 1 · GPU VRAM** | Resident (opt-out via `--no-mtp`) |
| **KV Cache + DeltaNet State + QSA Indexer** (16K ctx) | `Q8_0`, `FP16`, `FP32` | **0.277 GB** | **Tier 1 · GPU VRAM** | Unified state + MTP checkpoint/rollback |
| **GPU Scratch & Activation Buffers** | `FP32` / `FP16` | **~0.080 GB** | **Tier 1 · GPU VRAM** | Total fixed VRAM **~2.868 GB** (leaves ~0.3–0.9 GB hot cache) |
| **Token Embeddings** (`token_embd.weight`) | `Q8_0` | **0.540 GB** | **Tier 2/3 · RAM / NVMe** | Single-row direct read / small LRU |
| **Routed MoE Experts** (`blk.0..40`, 10,496 experts) | `IQ4_XS`, `IQ3_S`, `Q4_K`, `Q8_0` | **16.417 GB** | **Tier 1 + Tier 2 + Tier 3** | Split trunk/MTP pools, non-PLE zero-copy `mmap` + `PrefetchVirtualMemory` (or split `direct` arena), single-barrier 4×4 AVX-512F CPU MoE |
| **PLE N-Gram Table** (`per_layer_token_embd.weight`) | `Q4_0` | **11.520 GB** | **Tier 3 · Gen4 NVMe Only** | 16 rows × 72 B (1.15 KB/tok) direct overlapped read + 64 MB row cache |

---

## 📊 Live RTX 3050 Ti Benchmarks (`--bench 512,128`)

Measured directly with `q4engine.exe` on **NVIDIA GeForce RTX 3050 Ti Laptop (4,096 MiB VRAM, WDDM)** + **Intel Core i7-11800H (8C/16T AVX-512F / VNNI)** + **16 GB DDR4-3200** + **PCIe Gen4 NVMe** running `Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` (`--mtp`, `--draft-k 2`, greedy `--temp 0`, 0 CUDA OOMs, coherent output across all runs):

```powershell
.\build\Release\q4engine.exe -m G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --bench 512,128
```

### v1.0 vs v1.1 Performance Comparison (`--bench 512,128`)

| Configuration | Prefill (512 tok) | Decode (128 tok) | MTP `blk.40` | Expert Tiers (VRAM / RAM / NVMe) | `MOE_CPU` Stage | Peak VRAM (min free) | Peak RAM WS (`private`) |
|---|---|---|---|---|---|---|---|
| **v1.0 Baseline** (`direct`, `lm_head=GPU`, `ctx=16384`) | `53146.87 ms` (**9.63 tok/s**) | `32763.55 ms` (**3.91 tok/s**) | `67.6%` (`73/108`, `2.33 tok/step`) | `0.5%` / `22.3%` / `77.3%` | `73438.22 ms` | `3792.38 MiB` (`303.12 MiB`) | `2331.29 MiB` (`6034.62 MiB`) |
| **v1.1 Default** (`--expert-io mmap --ctx 16384`, `lm_head=GPU`, `cpu_moe=fp32`) | `23666.94 ms` (**21.63 tok/s**, **2.25×**) | `18542.68 ms` (**6.90 tok/s**, **1.76×**) | `69.2%` (`74/107`, `2.37 tok/step`) | `0.0%` / `100.0%` / `0.0%` | `30278.39 ms` (`7.885 ms/call`) | `4095.50 MiB` (`0.00 MiB`) | `10128.07 MiB` (`3286.78 MiB`) |
| **v1.1 `--lm-head-cpu`** (`--ctx 16384`, `252` VRAM trunk slots @ `1.62 MiB`) | `26293.68 ms` (**19.47 tok/s**) | `20204.56 ms` (**6.34 tok/s**) | `69.8%` (`74/106`, `2.37 tok/step`) | `17.4%` (`19,621`) / `82.6%` (`93,079`) / `0.0%` | `30920.93 ms` (`8.137 ms`) | `3999.25 MiB` (`96.25 MiB`) | `9951.38 MiB` (`3691.27 MiB`) |
| **v1.1 `--ctx 4096 --lm-head-cpu`** (`374` VRAM trunk slots @ `1.62 MiB`) | `26097.82 ms` (**19.62 tok/s**) | `18953.22 ms` (**6.75 tok/s**) | `69.8%` (`74/106`) | `19.0%` (`21,569`) / `81.0%` (`92,011`) / `0.0%` | `29638.54 ms` (`7.800 ms`) | `3999.25 MiB` (`96.25 MiB`) | `9983.40 MiB` (`3690.27 MiB`) |
| **v1.1 `--expert-io direct`** (`--ctx 16384`, `3809` trunk + `32` MTP split RAM slots) | `25824.42 ms` (**19.83 tok/s**, **2.06×**) | `17966.81 ms` (**7.12 tok/s**, **1.82×**) | `69.2%` (`74/107`, `2.37 tok/step`) | `0.0%` / `79.5%` (`81,648`) / `20.5%` (`21,019`) | `31502.89 ms` (`8.204 ms`) | `4095.50 MiB` (`0.00 MiB`) | `6410.59 MiB` (`9555.50 MiB`) |
| **v1.1 `--cpu-vnni`** (`mmap --ctx 16384`, experimental `Q8_K` opt-in) | `21063.12 ms` (**24.31 tok/s**, **2.52×**) | `30118.64 ms` (**4.25 tok/s**) | `43.4%` (`59/136`, `1.86 tok/step`) | — | `30598.86 ms` (`5.625 ms/call`) | `4095.50 MiB` | `9384.99 MiB` (`3285.75 MiB`) |

<details>
<summary>Detailed Stage Timings &amp; Notes (v1.1 Measured Breakdown)</summary>

- **v1.1 Default (`--expert-io mmap --ctx 16384`):** `ROUTER 8250.62 ms (2.149 ms)`, `LM_HEAD 653.77 ms (8.071 ms)`, `MTP_DRAFT 1499.03 ms (27.760 ms)`.
- **v1.1 `--lm-head-cpu` (`--ctx 16384`):** `ROUTER 8070.40 ms (2.124 ms)`, `LM_HEAD 1991.76 ms (24.897 ms)`, `MTP_DRAFT 2609.75 ms (49.241 ms)`.
- **v1.1 `--ctx 4096 --lm-head-cpu`:** `ROUTER 8146.84 ms (2.144 ms)`, `LM_HEAD 1804.29 ms (22.554 ms)`, `MTP_DRAFT 2567.26 ms (48.439 ms)`. Back-to-back warm thermal Run 2: Prefill `31169.95 ms` (`16.43 tok/s`), Decode `21988.36 ms` (`5.82 tok/s`), Tiers `19.0% VRAM / 81.0% RAM`.
- **v1.1 `--expert-io direct` (`--ctx 16384`):** `ROUTER 8416.95 ms (2.192 ms)`, `LM_HEAD 624.79 ms (7.713 ms)`, `MTP_DRAFT 1834.51 ms (33.972 ms)`. Split trunk/MTP pool allocation increases Tier-2 RAM hits from `22.3%` (v1.0) to `79.5%`.
- **Why `--cpu-vnni` is opt-in (off by default):** While `Q8_K` VNNI reaches `24.31 tok/s` prefill (`2.52×`) and accelerates `output.weight` CPU fallback (`22.55–24.90 ms/call` in `--lm-head-cpu`), `Q8_K` activation rounding lowers `blk.40` MTP acceptance from `69.2%` to `43.4%` and increases `MOE_CPU` calls (`3840 -> 5440`), making FP32 4×4 AVX-512F faster and bit-exact (`32/32` greedy parity) for decode.
- **Zero-PLE-Leak Guardrail:** `per_layer_token_embd.weight` (11.52 GB PLE table) stays strictly outside the `MapViewOfFile` range in `mmap` mode and is always read via unbuffered `FILE_FLAG_NO_BUFFERING` NVMe I/O.

</details>

---

## 📍 Implementation Status (Milestones 1–4 Complete — Tasks 1–14)

All 14 tasks across Milestones 1–4 are complete, zero-warning on MSVC `/W4` + `nvcc`, and verified with **14/14 `ctest` PASS**:

- **Milestone 1 (Tasks 1–4) — Core Foundation, GGUF Parser & Tokenizer:**
  - **Task 1:** CMake build system, `q4::Status`, GGML packed structs (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `IQ3_S`, `IQ4_XS`), `kIQ3SGrid[512]`, `kIQ4NLValues[16]` (`test_types`).
  - **Task 2:** Spin-then-park `ThreadPool` (`_mm_pause()` + `std::condition_variable`) and atomic `Profiler` (`test_thread_pool`).
  - **Task 3:** Header-only GGUF v3 reader (`GGUFReader`) and `qwen4exp` config validator across all 912 tensors (`test_gguf`).
  - **Task 4:** GPT-2 byte-level BPE `Tokenizer` + Qwen4 ChatML / `<think>` template formatter (`test_tokenizer`).
- **Milestone 2 (Tasks 5–7) — CPU Kernels, Unbuffered NVMe & 3-Tier Memory Manager:**
  - **Task 5:** Scalar golden reference + runtime CPUID-dispatched AVX-512F/AVX2 fused GEMV & SwiGLU (`quant_cpu.*`, `quant_avx512.*`, `test_quant_cpu`).
  - **Task 6:** Win32 `OVERLAPPED` `FILE_FLAG_NO_BUFFERING` `NvmeStore` and direct 72 B/row `PleCache` with 64 MB LRU (`test_nvme_ple`).
  - **Task 7:** Live `cudaMemGetInfo` / `GlobalMemoryStatusEx` graceful-degradation `MemoryPlan` and 3-tier LFU/LRU `ExpertCache` (`test_expert_cache`).
- **Milestone 3 (Tasks 8–11) — CUDA `sm_86` Operators, Unified State & Concurrent MoE:**
  - **Task 8:** `CudaContext` (`<= 64 MiB` pinned mailbox cap) + Ampere `sm_86` quantized GEMV & tiled prefill kernels (`test_quant_cuda`).
  - **Task 9:** CUDA kernels for Hyper-Connections, PLE signed-sqrt gate + dilated conv1d, Gated DeltaNet `32×128×128` recurrence, and QSA sparse attention over `Q8_0` KV (`test_qwen4_ops`).
  - **Task 10:** Unified `KvState` (`Q8_0` KV + QSA indexer + DeltaNet + conv histories) with automatic GPU/host MTP snapshot & rollback (`test_kv_rollback`).
  - **Task 11:** Concurrent GPU/CPU 3-tier MoE router, shared expert, Tier-1 VRAM runner, and batched AVX-512 CPU runner (`test_moe_hybrid`).
- **Milestone 4 (Tasks 12–14) — Full Trunk Forward, `blk.40` MTP, CLI & OpenAI HTTP/SSE Server:**
  - **Task 12:** 40-layer `Qwen4Model` trunk executor with async PLE overlap behind `blk.0`, chunked prefill (`<= 32`), and live `AD-IQ3_S.gguf` greedy coherence (`test_forward_parity`).
  - **Task 13:** `Sampler` (temp, top-k, top-p, min-p, repeat/presence penalties) and `blk.40` `MtpDrafter` passing 32/32 bit-exact greedy parity (`test_mtp_sampler`).
  - **Task 14:** `q4engine.exe` CLI, interactive streaming REPL, `--bench` profiler, and native Winsock2 OpenAI-compatible SSE server (`test_http_server`).

📖 Full architecture and task breakdown:
- [Design Specification](docs/superpowers/specs/2026-12-08-q4engine-design.md)
- [Implementation Plan](docs/superpowers/plans/2026-12-08-q4engine-implementation.md)

---

## 🛠️ How to Build & Run

### Prerequisites
- **OS:** Windows 10 / 11 x64
- **Compiler:** Visual Studio 2022 (MSVC C++20 toolset)
- **GPU Toolchain:** NVIDIA CUDA Toolkit 13+ (tested on CUDA 13.3)
- **Build Tool:** CMake 3.24+
- **Model Weights:** Hugging Face CLI (`hf`)

### 1. Clone the Repository
```powershell
git clone https://github.com/lucasram20/Q4ENGINE.git
cd Q4ENGINE
```

### 2. Download the GGUF Model
```powershell
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --local-dir models
```
> **Note:** Unit tests automatically fall back to synthetic coverage when `G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` is absent.

### 3. Configure & Build (Release)
Pick the CUDA architecture matching your GPU (`75` for GTX 1650 / Turing, `86` for RTX 3050 Ti / RTX 30-series Ampere, `89` for RTX 40-series Ada):
```powershell
# RTX 30-series (sm_86, default in CMakeLists.txt)
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=86

# GTX 1650 (sm_75) / RTX 40-series (sm_89):
# cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=75
# cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=89

cmake --build build --config Release
```

### 4. Run the Full Test Suite (14/14)
```powershell
ctest --test-dir build -C Release --output-on-failure
```

---

## 🚀 Usage (`q4engine.exe`)

### CLI Options
| Flag | Default | Description |
|---|---|---|
| `-m, --model <path>` | `models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` | Path to `qwen4exp` GGUF v3 file |
| `--ctx <int>` | `16384` | Maximum context length |
| `--ram-budget <MB>` | `0` (auto) | Tier-2 expert RAM arena cap in MiB (`0` = `min(10240, avail - 2048)`) |
| `--vram-reserve <MB>` | `256` | Free VRAM headroom reserved for Windows WDDM |
| `--threads <int>` | `8` | CPU thread pool worker count |
| `--expert-io <mmap|direct>` | `mmap` | Routed expert I/O mode (`mmap` = zero-copy non-PLE view + `PrefetchVirtualMemory`; `direct` = split Tier-2 RAM arena + NVMe; 11.52 GB PLE always direct NVMe) |
| `--lm-head-cpu` | off | Place 540 MiB `output.weight` on CPU via VNNI `Q8_K` to free VRAM for hot trunk experts |
| `--cpu-vnni` | off | Opt-in experimental VNNI `Q8_K` quantization for CPU MoE (default uses FP32 4×4 AVX-512F for `32/32` bit-exact MTP parity) |
| `--mtp` / `--no-mtp` | `--mtp` | Enable/disable `blk.40` MTP speculative decoding |
| `--draft-k <int>` | `2` | MTP speculative draft length (`1..2`) |
| `--temp <float>` | `0.6` | Sampling temperature (`0` for greedy; `--bench` defaults to `0.0` unless `--temp` is passed) |
| `--top-k <int>` | `20` | Top-k truncation (`0` disables) |
| `--top-p <float>` | `0.95` | Nucleus top-p cutoff |
| `--min-p <float>` | `0.0` | Min-p probability cutoff |
| `--repeat-penalty <float>` | `1.0` | Repetition penalty |
| `--presence-penalty <float>` | `0.0` | Presence penalty |
| `--seed <u64>` | `42` | Sampler PRNG seed |
| `--max-tokens <int>` | `1024` | Maximum tokens to generate |
| `--no-thinking` | off | Disable `<think>` reasoning block in prompt template |
| `--prompt <text>` | — | Run one-shot generation and exit |
| `-i, --interactive` | — | Interactive streaming chat REPL (`/clear`, `/stats`, `/quit`) |
| `--bench <p,g>` | — | Benchmark prefill `p` tokens and generate `g` tokens (e.g., `--bench 512,128`) |
| `--server` | — | Run native Winsock2 OpenAI-compatible HTTP/SSE server |
| `--host <ip>` | `127.0.0.1` | HTTP bind IPv4 address |
| `--port <int>` | `8080` | HTTP bind port |
| `-h, --help` | — | Show help message and exit |

### Interactive Chat & One-Shot Modes
```powershell
# Interactive streaming chat REPL (supports /clear, /stats, /quit)
.\build\Release\q4engine.exe -m models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf -i

# One-shot prompt (greedy, thinking disabled)
.\build\Release\q4engine.exe -m models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --no-thinking --temp 0 --max-tokens 256 --prompt "Write a C++ function to reverse a string."

# Benchmark profiler
.\build\Release\q4engine.exe -m models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --bench 512,128
```

### OpenAI-Compatible Local HTTP/SSE Server
Start the server:
```powershell
.\build\Release\q4engine.exe -m models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --server --host 127.0.0.1 --port 8080
```

Available endpoints:
- `GET /health` -> `200 {"status":"ok","model":"qwen4-35b-a3b"}`
- `GET /v1/models` -> `200` OpenAI models list (`"id":"qwen4-35b-a3b"`)
- `POST /v1/chat/completions` -> OpenAI chat completions JSON (`stream: false`) or `text/event-stream` SSE (`stream: true`), automatically separating `<think>...</think>` into `reasoning_content` (or `delta.reasoning_content`) and final output into `content` (or `delta.content`).

Example `curl` requests:
```bash
# Health check
curl http://127.0.0.1:8080/health

# List models
curl http://127.0.0.1:8080/v1/models

# Non-streaming chat completion (returns message.reasoning_content, message.content, and usage)
curl -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "temperature": 0.0,
    "max_tokens": 128,
    "stream": false
  }'

# Streaming SSE chat completion (streams delta.reasoning_content and delta.content, ending with data: [DONE])
curl -N -X POST http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a C++ binary search function."}],
    "temperature": 0.6,
    "top_p": 0.95,
    "max_tokens": 256,
    "stream": true
  }'
```

---

## 📁 Project Structure

```text
Q4ENGINE/
├── .github/
│   └── workflows/
│       └── ci.yml                        # Windows MSVC 2022 + CUDA sm_86 build & CPU test CI
├── .gitignore
├── CMakeLists.txt
├── LICENSE
├── README.md
├── cmake/
│   ├── task2.cmake                       # Task 2: ThreadPool & Profiler + test_thread_pool
│   ├── task3.cmake                       # Task 3: q4_gguf library + test_gguf
│   ├── task4.cmake                       # Task 4: Tokenizer + test_tokenizer
│   ├── task5.cmake                       # Task 5: q4_kernels_cpu (/arch:AVX512 scoped) + test_quant_cpu
│   ├── task6.cmake                       # Task 6: q4_memory (NvmeStore, PleCache) + test_nvme_ple
│   ├── task7.cmake                       # Task 7: vram_budget, ExpertCache + test_expert_cache
│   ├── task8.cmake                       # Task 8: q4_kernels_cuda + test_quant_cuda
│   ├── task9.cmake                       # Task 9: HC/PLE/DeltaNet/Attention CUDA ops + test_qwen4_ops
│   ├── task10.cmake                      # Task 10: q4_model (KvState) + test_kv_rollback
│   ├── task11.cmake                      # Task 11: q4_moe hybrid dispatcher + test_moe_hybrid
│   ├── task12.cmake                      # Task 12: Qwen4Model trunk graph + test_forward_parity
│   ├── task13.cmake                      # Task 13: Sampler & MtpDrafter + test_mtp_sampler
│   └── task14.cmake                      # Task 14: q4_app, q4engine.exe + test_http_server
├── docs/
│   └── superpowers/
│       ├── specs/2026-12-08-q4engine-design.md
│       └── plans/2026-12-08-q4engine-implementation.md
├── models/
│   └── .gitkeep                          # Place downloaded *.gguf weights here (git-ignored)
├── src/
│   ├── core/
│   │   ├── status.h                      # Structured q4::Status result type
│   │   ├── types.h                       # GGMLType enum, packed quant structs, FP16/BF16 helpers
│   │   ├── iq_tables.h                   # Canonical kIQ3SGrid[512] & kIQ4NLValues[16] tables
│   │   ├── thread_pool.h / .cpp          # Spin-then-park parallel_for worker pool
│   │   └── profiler.h / .cpp             # Thread-safe stage & Tier-1/2/3 hit-rate profiler
│   ├── gguf/
│   │   ├── gguf_reader.h / .cpp          # Header-only GGUF v3 parser (KV + tensor directory)
│   │   ├── qwen4_config.h / .cpp         # qwen4exp config & tensor layout validator
│   │   └── tokenizer.h / .cpp            # GPT-2 BPE tokenizer & Qwen4 ChatML/<think> formatter
│   ├── memory/
│   │   ├── nvme_store.h / .cpp           # Win32 Overlapped unbuffered async NVMe reader
│   │   ├── ple_cache.h / .cpp            # Direct NVMe PLE n-gram gather + 64 MB LRU cache
│   │   ├── vram_budget.h / .cpp          # Live VRAM/RAM prober & graceful degradation planner
│   │   └── expert_cache.h / .cpp         # 3-Tier LFU/LRU Expert Cache (VRAM / RAM / NVMe)
│   ├── kernels/
│   │   ├── cpu/
│   │   │   ├── quant_cpu.h / .cpp        # Scalar golden dequant/dot + CPUID SIMD dispatch
│   │   │   ├── quant_avx512.h / .cpp     # AVX-512F 4-row unrolled GEMV & dual SwiGLU
│   │   │   └── moe_cpu.h / .cpp          # Batched CPU routed expert runner over RAM arena
│   │   └── cuda/
│   │       ├── cuda_utils.cuh            # Q4_CUDA_CHECK & CudaContext (<= 64 MiB pinned mailbox)
│   │       ├── quant_cuda.cuh / .cu      # sm_86 quantized GEMV & tiled chunked prefill kernels
│   │       ├── hc_ple_cuda.cuh / .cu     # Hyper-Connections & PLE signed-sqrt dilated conv1d
│   │       ├── deltanet_cuda.cuh / .cu   # Gated DeltaNet conv1d, L2 norm & 32x128x128 recurrence
│   │       ├── attention_cuda.cuh / .cu  # NeoX RoPE, Q8_0 KV quant, QSA top-512 & gated GQA
│   │       └── moe_cuda.cuh / .cu        # Top-8 router softmax, shared expert & VRAM experts
│   ├── model/
│   │   ├── kv_state.h / .cpp             # Unified Q8_0 KV, DeltaNet, QSA & PLE state w/ rollback
│   │   ├── qwen4_graph.h / .cpp          # 40-layer Qwen4Model executor (chunked prefill & decode)
│   │   ├── sampler.h / .cpp              # Greedy, temp, top-k, top-p, min-p & penalty sampler
│   │   └── mtp_drafter.h / .cpp          # blk.40 MTP speculative drafter & rejection verifier
│   └── app/
│       ├── cli.h / .cpp                  # CLI parser, interactive REPL & --bench telemetry
│       ├── http_server.h / .cpp          # Native Winsock2 HTTP/1.1 OpenAI SSE server & JSON
│       └── main.cpp                      # q4engine.exe entrypoint
└── tests/
    ├── test_framework.h                  # Zero-dependency test macro runner
    ├── test_types.cpp                    # Quant block sizes, FP16/BF16 & IQ grid sanity tests
    ├── test_thread_pool.cpp              # ThreadPool stress/edge cases & Profiler tests
    ├── test_gguf.cpp                     # GGUF header parser & live AD-IQ3_S validation
    ├── test_tokenizer.cpp                # BPE round-trip, Qwen4 rules & chat template tests
    ├── test_quant_cpu.cpp                # Scalar vs AVX-512F/AVX2 parity across all 8 formats
    ├── test_nvme_ple.cpp                 # Unbuffered NVMe parity & direct PLE cache/RAM tests
    ├── test_expert_cache.cpp             # MemoryPlan degradation & 3-tier LFU/LRU integrity tests
    ├── test_quant_cuda.cu                # CPU golden vs CUDA sm_86 GEMV/prefill parity tests
    ├── test_qwen4_ops.cu                 # HC, PLE, Gated DeltaNet & QSA sparse attention parity
    ├── test_kv_rollback.cpp              # GPU/host KvState MTP checkpoint & rollback tests
    ├── test_moe_hybrid.cpp               # Concurrent GPU/CPU 3-tier MoE & prefill dedup parity
    ├── test_forward_parity.cpp           # Live 40-layer forward coherence, VRAM & RAM gate
    ├── test_mtp_sampler.cpp              # Sampler tests & live 32/32 bit-exact greedy MTP parity
    └── test_http_server.cpp              # JSON parser, ThinkStreamSplitter & Winsock2 SSE tests
```

---

## 📄 License

- **`q4engine`:** Licensed under the [Apache License, Version 2.0](LICENSE), matching the upstream **Qwen4-35B-A3B** license. See [LICENSE](LICENSE) for full terms and conditions.
- **Third-Party Attribution (`src/core/iq_tables.h`):** The GGML quantization lookup tables (`kIQ3SGrid[512]` and `kIQ4NLValues[16]`) are sourced from GGML under the **MIT License** (`Copyright (c) 2023-2026 The ggml authors`).
