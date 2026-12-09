# ⚡ q4engine — Qwen4-35B-A3B 3-Tier Hybrid Inference Engine

<p align="left">
  <a href="https://github.com/lucasram20/Q4ENGINE"><img src="https://img.shields.io/badge/GitHub-lucasram20%2FQ4ENGINE-181717?style=for-the-badge&logo=github" alt="GitHub Repo"></a>
  <a href="https://github.com/lucasram20/Q4ENGINE/actions/workflows/ci.yml"><img src="https://github.com/lucasram20/Q4ENGINE/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"><img src="https://img.shields.io/badge/🤗%20Hugging%20Face-AD--IQ3__S%20%7C%20AD--IQ2__XS-FFD21E?style=for-the-badge" alt="Hugging Face Models"></a>
  <img src="https://img.shields.io/badge/v1.3-15%2F15%20ctest%20%2B%20Go%20TUI-2EA44F?style=for-the-badge" alt="v1.3 Verified">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-0969DA?style=for-the-badge&logo=apache&logoColor=white" alt="License: Apache-2.0"></a>
</p>

<p align="left">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?style=flat-square&logo=cplusplus&logoColor=white" alt="C++20">
  <img src="https://img.shields.io/badge/Go-1.27%20Charm%20TUI-00ADD8?style=flat-square&logo=go&logoColor=white" alt="Go Charm TUI">
  <img src="https://img.shields.io/badge/CUDA-13%2B%20(sm__86)-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA 13+">
  <img src="https://img.shields.io/badge/CPU-AVX--512F%20%2F%20VNNI%20%2F%20AVX2-0071C5?style=flat-square&logo=intel&logoColor=white" alt="AVX-512">
  <img src="https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0078D6?style=flat-square&logo=windows&logoColor=white" alt="Windows x64">
  <img src="https://img.shields.io/badge/Build-CMake%203.24%2B%20%7C%20MSVC%202022-064F8C?style=flat-square&logo=cmake&logoColor=white" alt="CMake">
</p>

**`q4engine`** is a standalone, zero-dependency C++20 / CUDA / AVX-512 inference engine built from scratch to run **Qwen4-35B-A3B** (`qwen4exp` GGUF v3, [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) **`AD-IQ3_S`** 31.09 GB and **`AD-IQ2_XS`** 24.23 GB) on consumer laptops and desktops without OOM crashes or Windows pagefile thrashing.

- **Broad NVIDIA GPU & Multi-VRAM Scaling:** `q4engine` supports **NVIDIA RTX 30, 40, and 50 series GPUs** (plus GTX 16-series / Turing) across varying VRAM sizes (**4 GB, 6 GB, 8 GB, 12 GB, 16 GB, 24 GB+**), automatically scaling Tier-1 VRAM hot-expert caching to whatever VRAM is available — while being specifically engineered and optimized for lower-end **4 GB–8 GB GPUs** (RTX 3050 / 3050 Ti / GTX 1650 class).
- **High-VRAM & Custom Quantization Support:** On high-end NVIDIA RTX GPUs with large VRAM (**12 GB–32 GB+**), users can also bring or build their own higher-bit or custom `qwen4exp` GGUF quantizations (passed via `-m <path>`) using any of the **13 supported GGML types**: `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, and `IQ4_XS`.
- **Zero External Framework Dependencies:** No PyTorch, no `llama.cpp`/`ggml` linkage, and no Boost — only standard C++20, CUDA Runtime (`cudart`), runtime-loaded NVML (`nvml.dll` via `LoadLibraryA` for GPU thermal guard, gracefully skipped when unavailable), and Win32 APIs (`CreateFileW` overlapped unbuffered I/O, Winsock2, PSAPI).
- **Global CLI & Charm Bracelet Terminal UI (`q4`):** Run `.\scripts\install.ps1` once to install `q4.exe` and `q4engine.exe` into `bin\`, configure `Q4ENGINE_HOME` + User `PATH`, and launch the Charm Bracelet Go TUI (`q4`) or `q4engine` from any directory.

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
| **Token Embeddings** (`token_embd.weight`) | `Q8_0` / `Q4_0` | **0.540 GB** (`0.286 GB` on `AD-IQ2_XS`) | **Tier 2/3 · RAM / NVMe** | Single-row direct read / small LRU |
| **Routed MoE Experts** (`blk.0..40`, 10,496 experts) | `IQ4_XS`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `Q4_K`, `Q8_0` | **16.417 GB** (`10.435 GB` on `AD-IQ2_XS`) | **Tier 1 + Tier 2 + Tier 3** | Split trunk/MTP pools, non-PLE zero-copy `mmap` + `PrefetchVirtualMemory` (or split `direct` arena), single-barrier 4×4 AVX-512F CPU MoE |
| **PLE N-Gram Table** (`per_layer_token_embd.weight`) | `Q4_0` | **11.520 GB** | **Tier 3 · Gen4 NVMe Only** | 16 rows × 72 B (1.15 KB/tok) direct overlapped read + 64 MB row cache |

> **2-Bit (`AD-IQ2_XS`, 24.23 GB) Advantage on 4 GB VRAM:** `AD-IQ2_XS` shrinks dense trunk weights to **1.523 GB** (`Q6_K`/`Q5_K`/`BF16`/`F32`), output head to **0.421 GB** (`Q6_K`/`F32`), MTP dense to **0.034 GB** (`Q4_K`), token embeddings to **0.286 GB** (`Q4_0`), and routed experts to **10.435 GB** (`IQ2_XS`/`IQ2_S`/`IQ3_XXS` @ **1.02 MiB/trunk slot** vs `1.62 MiB` on `AD-IQ3_S`). With `--profile fast-2bit` (`--ctx 8192`), this leaves headroom for **600 Tier-1 VRAM hot trunk experts** (`995` with `--lm-head-cpu`) and keeps all `9.98 GB` trunk experts warm in RAM (`0.0%` NVMe expert stalls).

---

## 📊 Live RTX 3050 Ti Benchmarks (`--bench 512,128`)

Measured directly with `q4engine.exe` on **NVIDIA GeForce RTX 3050 Ti Laptop (4,096 MiB VRAM, WDDM)** + **Intel Core i7-11800H (8C/16T AVX-512F / VNNI)** + **16 GB DDR4-3200** + **PCIe Gen4 NVMe** (greedy `--temp 0`, live NVML GPU thermal telemetry, 0 CUDA OOMs, coherent output across all runs).

### v1.2: 3-Bit (`AD-IQ3_S`) vs 2-Bit (`AD-IQ2_XS`) Comparison (`--bench 512,128`)

| Profile / Command | Quality (Top-1 / Mean KL vs BF16) | Model Size | Prefill (512 tok) | Decode (128 tok) | MTP `blk.40` | Expert Tiers (VRAM / RAM / NVMe) | Peak VRAM (min free) | Peak RAM WS (`private`) | GPU Temp (start → peak) |
|---|---|---:|---|---|---|---|---|---|---|
| **`--profile quality-3bit`** (`AD-IQ3_S`, `direct`, `ctx=16384`, `6T`, `draft_k=2`) | **86.548%** / **0.1394** (`1/20` EN, `0/20` XSTest) | 31.09 GB | `30546.19 ms` (**16.76 tok/s**) | `22922.17 ms` (**5.58 tok/s**) | `69.2%` (`74/107`, `2.37 tok/step`) | `0.0%` / `76.1%` / `23.9%` | `4055.98 MiB` (`39.52 MiB`) | `5975.99 MiB` (`9056.86 MiB`) | `62°C → 65°C` (`23.5W`, `0` pauses) |
| **`--profile fast-2bit`** (`AD-IQ2_XS`, `mmap`, `ctx=8192`, `6T`, `draft_k=1`) | **79.756%** / **0.3376** (`0/20` EN, `0/20` XSTest) | 24.23 GB | `24367.33 ms` (**21.01 tok/s**, **1.25×**) | `16709.62 ms` (**7.66 tok/s** warm; **8.59 tok/s** cool, **1.37×**) | `85.5%` (`59/69`, `1.86 tok/step`) | `28.1%` (`600` slots) / `71.9%` / `0.0%` | `4042.92 MiB` (`52.58 MiB`) | `7088.32 MiB` (`3185.15 MiB`) | `63°C → 69°C` (`31.9W`, `0` pauses) |
| **`--profile fast-2bit --threads 8 --max-gpu-temp 0`** (`AD-IQ2_XS`, uncapped `8T`) | **79.756%** / **0.3376** | 24.23 GB | `24676.43 ms` (**20.75 tok/s**) | `16283.09 ms` (**7.86 tok/s** warm; **8.91 tok/s** cool) | `85.5%` (`59/69`, `1.86 tok/step`) | `28.1%` (`600` slots) / `71.9%` / `0.0%` | `4015.79 MiB` (`79.71 MiB`) | `7707.79 MiB` (`3187.09 MiB`) | `64°C → 69°C` (`29.0W`, `0` pauses) |
| **`--profile fast-2bit --lm-head-cpu`** (`AD-IQ2_XS`, `6T`, `995` VRAM slots) | **79.756%** / **0.3376** | 24.23 GB | `26456.23 ms` (**19.35 tok/s**) | `17453.63 ms` (**7.33 tok/s**) | `82.9%` (`58/70`, `1.83 tok/step`) | `32.7%` (`995` slots) / `67.3%` / `0.0%` | `4054.47 MiB` (`41.03 MiB`) | `8049.43 MiB` (`3585.67 MiB`) | `65°C → 69°C` (`25.7W`, `0` pauses) |

> **Notes:** Quality metrics (`Top-1` agreement, `Mean KL` vs Qwen BF16, and refusal counts) are from the [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) evaluation card. In `fast-2bit`, defaulting `--draft-k 1` achieves **85.5% MTP acceptance** (`+25%` decode throughput vs `draft_k=2` at `61.4%`), and the 6-thread + `400`-spin `ThreadPool` + `384 MiB` WDDM reserve keep peak GPU temperature at **65–69°C** without hitting thermal throttling.

### v1.0 vs v1.1 Performance Comparison (`AD-IQ3_S`, `--bench 512,128`)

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

## 🛠️ How to Build & Run

### Prerequisites
- **OS:** Windows 10 / 11 x64
- **Compiler:** Visual Studio 2022 (MSVC C++20 toolset)
- **GPU Toolchain:** NVIDIA CUDA Toolkit 13+ (tested on CUDA 13.3)
- **Build Tool:** CMake 3.24+
- **Go TUI Toolchain (for `q4.exe`):** Go 1.27+ (`tui/go.mod`)
- **Model Weights:** Hugging Face CLI (`hf`)

### 1. Clone the Repository
```powershell
git clone https://github.com/lucasram20/Q4ENGINE.git
cd Q4ENGINE
```

### 2. Download the GGUF Models
Choose **`AD-IQ2_XS`** (24.23 GB — fastest 2-bit preset, recommended for 16 GB RAM + 4 GB VRAM laptops) and/or **`AD-IQ3_S`** (31.09 GB — higher 3-bit quality):
```powershell
# 2-Bit Fast (24.23 GB) — used by `--profile fast-2bit`
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf --revision ee8ecdc2c786205fc3e46bb1ed9057225c36febf --local-dir models

# 3-Bit Quality (31.09 GB) — used by `--profile quality-3bit`
hf download AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --revision ee8ecdc2c786205fc3e46bb1ed9057225c36febf --local-dir models
```
> **Notes:**
> - Pinning `--revision ee8ecdc2c786205fc3e46bb1ed9057225c36febf` downloads the unified single-file GGUF v3 directly (newer commits on HF `main` split models into `-00001-of-00002` / `-00002-of-00002` shards).
> - Unit tests automatically fall back to synthetic coverage when the `.gguf` files are absent.

### 3. Configure & Build (Release)
`q4engine` supports **NVIDIA RTX 30, 40, and 50 series GPUs** (plus GTX 16-series / Turing) across varying VRAM sizes (**4 GB, 6 GB, 8 GB, 12 GB, 16 GB, 24 GB+**), automatically scaling Tier-1 VRAM hot-expert caching to whatever VRAM is available — while being specifically engineered and optimized for lower-end **4 GB–8 GB GPUs** (RTX 3050 / 3050 Ti / GTX 1650 class). On high-end RTX GPUs with large VRAM (**12 GB–32 GB+**), you can also bring or build higher-bit/custom `qwen4exp` GGUF quantizations via `-m <path>` using any of the 13 supported GGML types (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`).

Pick the `-DCMAKE_CUDA_ARCHITECTURES` target matching your GPU:
- `75` — GTX 16-series / Turing (e.g., GTX 1650 / 1660)
- `86` — RTX 30-series / Ampere (e.g., RTX 3050 / 3050 Ti / 3060 / 3080 / 3090, default)
- `89` — RTX 40-series / Ada (e.g., RTX 4050 / 4060 / 4070 / 4080 / 4090)
- `120` — RTX 50-series / Blackwell (e.g., RTX 5070 / 5080 / 5090)

```powershell
# RTX 30-series / Ampere (sm_86, default in CMakeLists.txt)
cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=86

# Other GPU generations:
# cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=75   # GTX 16-series / Turing
# cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=89   # RTX 40-series / Ada
# cmake -B build -G "Visual Studio 17 2022" -A x64 -DCMAKE_CUDA_ARCHITECTURES=120  # RTX 50-series / Blackwell

cmake --build build --config Release
```

### 4. Run the Full Test Suite (15/15 C++ & 15/15 Go TUI)
```powershell
# C++20 / CUDA test suite
ctest --test-dir build -C Release --output-on-failure

# Charm Bracelet Go TUI vet, tests & build
cd tui
go vet ./...
go test -v ./...
cd ..
```

### 5. Global Install (`PATH` + `Q4ENGINE_HOME` + `q4` TUI)
Run the portable installer script once from the repository root (`PowerShell 5.1` and `pwsh` compatible):
```powershell
.\scripts\install.ps1
```
What `scripts\install.ps1` does dynamically (with zero hardcoded drive paths):
- Compiles `build\Release\q4engine.exe` if missing (or forces rebuild with `-Rebuild`) and compiles `tui/` into `bin\q4.exe`.
- Copies `build\Release\q4engine.exe` to `bin\q4engine.exe`.
- Sets User environment variable `Q4ENGINE_HOME` to the cloned repository path.
- Idempotently appends `<repo>\bin` to your User `PATH` while preserving all existing entries.

Installer flags:
- `-SkipBuild` — Skip CMake/Go builds and only copy `build\Release\q4engine.exe` + configure `Q4ENGINE_HOME` / User `PATH`.
- `-Rebuild` — Force recompiling `q4engine.exe` and `q4.exe`.
- `-NoPath` — Skip modifying User `PATH` (still installs binaries into `bin\` and sets `Q4ENGINE_HOME`).
- `-CudaArch <75|86|89|120>` — CUDA architecture passed to CMake when configuring `build\` (default `86`).

Open a new terminal (or run `q4 setup` later from inside the repo) and launch `q4` or `q4engine` from **any directory** — relative model paths like `models\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf` automatically resolve across CWD, `%Q4ENGINE_HOME%\`, `<exe_dir>\`, `<exe_dir>\..\`, and `<exe_dir>\..\..\`.

---

## ✨ Charm Bracelet Terminal UI (`q4`)

Built with **Bubble Tea**, **Bubbles**, **Lip Gloss**, and **Glamour** (`tui/`), `q4` provides a sleek terminal interface with live NVML GPU thermal indicators (`<70°C` emerald, `70–77°C` amber, `>=78°C` rose), VRAM/tok/s telemetry, Markdown code rendering, and collapsible `<think>` reasoning blocks.

### Launch Modes
```powershell
# Launch the interactive Profile Picker (detects AD-IQ2_XS & AD-IQ3_S in $Q4ENGINE_HOME\models)
q4

# Skip the picker, auto-start q4engine --server, and enter Chat TUI
q4 --profile fast-2bit
q4 --profile quality-3bit
q4 -m path\to\custom.gguf

# Attach TUI to an already-running q4engine --server without spawning a child process
q4 --url http://127.0.0.1:8080

# Passthrough wrappers & setup helper
q4 bench 512,128 --profile fast-2bit
q4 serve --profile fast-2bit --port 8080
q4 setup [--skip-build] [--rebuild] [--no-path] [--cuda-arch 86]
q4 --version
q4 --help
```

### TUI Keybindings & Slash Commands

| Context | Key / Command | Action |
|---|---|---|
| **Launcher** | `↑` / `↓` | Select `fast-2bit`, `quality-3bit`, or custom GGUF |
| **Launcher** | `Enter` | Start `q4engine --server` on an ephemeral localhost port & open Chat |
| **Launcher** | `t` / `Ctrl+T` | Toggle `<think>` reasoning mode on/off |
| **Launcher** | `←` / `→` | Adjust `--max-gpu-temp` thermal limit |
| **Launcher** | `q` / `Ctrl+C` | Quit |
| **Chat** | `Enter` | Send prompt |
| **Chat** | `Alt+Enter` / `Ctrl+J` | Insert newline in composer |
| **Chat** | `Esc` | Cancel active streaming generation |
| **Chat** | `Ctrl+T` | Expand / collapse `<think>` reasoning blocks |
| **Chat** | `Ctrl+P` | Switch profile (cleanly stops managed child server) |
| **Chat** | `Ctrl+L` | Clear conversation |
| **Chat** | `PgUp` / `PgDn` | Scroll chat viewport |
| **Chat** | `Ctrl+C` | Quit cleanly (terminates managed child server) |
| **Slash** | `/clear`, `/profile`, `/think`, `/stats`, `/help`, `/quit` | Clear chat, switch profile, toggle `<think>`, insert live `/v1/stats` card, show help, or exit |

---

## 🚀 Usage (`q4engine.exe`)

### Profiles & Thermal Guard (`--profile`, `--max-gpu-temp`)

v1.2 adds two built-in hardware presets (`--profile`) plus live NVML GPU temperature telemetry and cooling pacing (`--max-gpu-temp`, default `78°C`, `0` = monitor only). Explicit CLI flags **always override** profile defaults in any order:

| Profile | Aliases | Model | Expert I/O | `--ctx` | `--vram-reserve` | `--threads` | `--draft-k` | `--max-gpu-temp` |
|---|---|---|---|---:|---:|---:|---:|---:|
| **`fast-2bit`** | `2bit`, `fast` | `models\Qwen4-35B-A3B-Uncensored-AD-IQ2_XS.gguf` | `mmap` | `8192` | `384` | `6` | `1` | `78` |
| **`quality-3bit`** | `3bit`, `quality` | `models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` | `direct` | `16384` | `384` | `6` | `2` | `78` |

When GPU temperature reaches `--max-gpu-temp` (`78°C` by default), `ThermalGuard` inserts an `8 ms` cooling pause between decode steps (`20 ms` at `>= limit + 3°C`) and reports `GPU Temp: start=XX°C, peak=YY°C, end=ZZ°C (power=PP.PW, pauses=N, cool=X.Xms)` in `--bench` and interactive `/stats`.

### CLI Options
| Flag | Default | Description |
|---|---|---|
| `--profile <name>` | — | Quant & thermal preset (`fast-2bit` / `2bit` / `fast` or `quality-3bit` / `3bit` / `quality`); explicit flags override |
| `-m, --model <path>` | `models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` | Path to `qwen4exp` GGUF v3 file |
| `--ctx <int>` | `16384` | Maximum context length |
| `--ram-budget <MB>` | `0` (auto) | Tier-2 expert RAM arena cap in MiB (`0` = `min(10240, avail - 2048)`) |
| `--vram-reserve <MB>` | `256` | Free VRAM headroom reserved for Windows WDDM |
| `--threads <int>` | `8` | CPU thread pool worker count |
| `--expert-io <mmap|direct>` | `mmap` | Routed expert I/O mode (`mmap` = zero-copy non-PLE view + `PrefetchVirtualMemory`; `direct` = split Tier-2 RAM arena + NVMe; 11.52 GB PLE always direct NVMe) |
| `--lm-head-cpu` | off | Place `output.weight` (`540 MiB` on `AD-IQ3_S`, `401 MiB` on `AD-IQ2_XS`) on CPU via VNNI `Q8_K` to free VRAM for hot trunk experts |
| `--cpu-vnni` | off | Opt-in experimental VNNI `Q8_K` quantization for CPU MoE (default uses FP32 4×4 AVX-512F for bit-exact MTP parity) |
| `--mtp` / `--no-mtp` | `--mtp` | Enable/disable `blk.40` MTP speculative decoding |
| `--draft-k <int>` | `2` | MTP speculative draft length (`1..2`) |
| `--max-gpu-temp <C>` | `78` | NVML GPU thermal pacing limit in °C (`0` = monitor only, no sleep pacing) |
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
Once installed via `scripts\install.ps1` (or `q4 setup`), run `q4` or `q4engine` from **any directory** (or directly via `.\build\Release\q4engine.exe`):

**Recommended: Charm Bracelet TUI (`q4`)**
```powershell
# Launch the interactive Profile Picker & Chat TUI
q4

# Jump directly into Chat TUI with the fast 2-bit or quality 3-bit profile
q4 --profile fast-2bit
q4 --profile quality-3bit

# Benchmark profiler via q4 wrapper (3-bit quality vs 2-bit fast)
q4 bench 512,128 --profile fast-2bit
q4 bench 512,128 --profile quality-3bit
```

**Lightweight Plain-Text REPL Fallback & One-Shot Modes (`q4engine`)**
```powershell
# Plain-text interactive streaming REPL fallback (supports /clear, /stats, /quit)
q4engine --profile fast-2bit -i
q4engine --profile quality-3bit -i

# Override profile settings (explicit flags always win)
q4engine --profile fast-2bit --threads 8 --max-gpu-temp 0 --bench 512,128

# One-shot prompt (greedy, thinking disabled)
q4engine --profile fast-2bit --no-thinking --temp 0 --max-tokens 256 --prompt "Write a C++ function to reverse a string."

# Benchmark profiler directly via q4engine
q4engine --profile quality-3bit --bench 512,128
q4engine --profile fast-2bit --bench 512,128
```

### OpenAI-Compatible Local HTTP/SSE Server
Start the server (either via `q4 serve` or directly via `q4engine --server`):
```powershell
q4 serve --profile fast-2bit --port 8080
# or directly:
q4engine --profile fast-2bit --server --host 127.0.0.1 --port 8080
```

Available endpoints:
- `GET /health` -> `200 {"status":"ok","model":"qwen4-35b-a3b"}`
- `GET /v1/models` -> `200` OpenAI models list (`"id":"qwen4-35b-a3b"`)
- `GET /v1/stats` -> `200` live telemetry JSON (`model`, `profile`, `expert_io`, `ctx`, `threads`, `gpu_temp_c`, `gpu_peak_temp_c`, `gpu_power_w`, `max_gpu_temp_c`, `vram_used_mib`, `vram_total_mib`, `ram_ws_mib`, `last_decode_tok_s`, `last_prefill_tok_s`, `mtp_enabled`, `mtp_acceptance_pct`, `tier_vram_pct`, `tier_ram_pct`, `tier_nvme_pct`)
- `POST /v1/chat/completions` -> OpenAI chat completions JSON (`stream: false`) or `text/event-stream` SSE (`stream: true`), automatically separating `<think>...</think>` into `reasoning_content` (or `delta.reasoning_content`) and final output into `content` (or `delta.content`).

Example `curl` requests:
```bash
# Health check & live GPU/cache telemetry
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/stats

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
│       └── ci.yml                        # Windows MSVC/CUDA sm_86 + Go TUI CI & hygiene checks
├── .gitignore
├── CMakeLists.txt
├── LICENSE
├── README.md
├── bin/                                  # Installed q4.exe & q4engine.exe via scripts/install.ps1 (git-ignored)
├── scripts/
│   └── install.ps1                       # Builds & installs bin/{q4,q4engine}.exe, Q4ENGINE_HOME & User PATH
├── tui/
│   ├── go.mod / go.sum                   # Charm Bracelet stack (bubbletea, bubbles, lipgloss, glamour)
│   ├── main.go                           # q4 CLI (TUI launcher, bench, serve, setup, --version, --help)
│   └── internal/
│       ├── backend/manager.go            # Engine/model discovery, ephemeral port server & process lifecycle
│       ├── client/client.go              # OpenAI SSE streaming client & /v1/stats telemetry fetcher
│       └── ui/{styles.go, model.go}      # Bubble Tea views, collapsible <think>, Glamour markdown & /stats card
├── cmake/
│   ├── task2.cmake                       # Task 2: ThreadPool, Profiler, ThermalGuard + test_thread_pool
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
│   └── task14.cmake                      # Task 14: q4_app, q4engine.exe, test_http_server & test_profiles_thermal
├── docs/
│   └── superpowers/
│       ├── specs/2026-12-08-q4engine-design.md
│       └── plans/2026-12-08-q4engine-implementation.md
├── models/
│   └── .gitkeep                          # Place downloaded *.gguf weights here (git-ignored)
├── src/
│   ├── core/
│   │   ├── status.h                      # Structured q4::Status result type
│   │   ├── types.h                       # GGMLType enum (13 types), packed quant structs, FP16/BF16 helpers
│   │   ├── iq_tables.h                   # Canonical GGML IQ grids & signs (IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL)
│   │   ├── thread_pool.h / .cpp          # Spin-then-park parallel_for worker pool (400-iter spin)
│   │   ├── thermal.h / .cpp              # Zero-dep runtime NVML GPU thermal monitor & cooling guard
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
    ├── test_gguf.cpp                     # GGUF header parser & live AD-IQ3_S / AD-IQ2_XS validation
    ├── test_tokenizer.cpp                # BPE round-trip, Qwen4 rules & chat template tests
    ├── test_quant_cpu.cpp                # Scalar vs AVX-512F/VNNI/AVX2 parity across all 13 formats
    ├── test_nvme_ple.cpp                 # Unbuffered NVMe parity & direct PLE cache/RAM tests
    ├── test_expert_cache.cpp             # MemoryPlan degradation & 3-tier LFU/LRU integrity tests
    ├── test_quant_cuda.cu                # CPU golden vs CUDA sm_86 GEMV/prefill parity (all 13 formats)
    ├── test_qwen4_ops.cu                 # HC, PLE, Gated DeltaNet & QSA sparse attention parity
    ├── test_kv_rollback.cpp              # GPU/host KvState MTP checkpoint & rollback tests
    ├── test_moe_hybrid.cpp               # Concurrent GPU/CPU 3-tier MoE & prefill dedup parity
    ├── test_forward_parity.cpp           # Live 40-layer forward coherence, VRAM & RAM gate
    ├── test_mtp_sampler.cpp              # Sampler tests & live 32/32 bit-exact greedy MTP parity
    ├── test_http_server.cpp              # JSON parser, ThinkStreamSplitter, /v1/stats & Winsock2 SSE tests
    └── test_profiles_thermal.cpp         # CLI preset override, portable path resolution & ThermalGuard tests
```

---

## 📄 License

- **`q4engine`:** Licensed under the [Apache License, Version 2.0](LICENSE), matching the upstream **Qwen4-35B-A3B** license. See [LICENSE](LICENSE) for full terms and conditions.
- **Third-Party Attribution (`src/core/iq_tables.h`):** The GGML quantization lookup tables (`kIQ4NLValues[16]`, `kSignsIQ2XS[128]`, `kIQ2XSGrid[512]`, `kIQ2SGrid[1024]`, `kIQ3XXSGrid[256]`, and `kIQ3SGrid[512]`) are sourced from GGML under the **MIT License** (`Copyright (c) 2023-2026 The ggml authors`).
