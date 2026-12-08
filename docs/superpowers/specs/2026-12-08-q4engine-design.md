# q4engine Design Specification — Qwen4-35B-A3B 3-Tier Hybrid Inference Engine

**Date:** 2026-12-08
**Status:** Design Specification (Approved Approach 1: 3-Tier Hybrid CUDA + AVX-512 + Direct NVMe)
**Target Workspace:** `G:\Qwen4-35B`
**Primary Model:** `G:\Qwen4-35B\models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf` (31.09 GB, `AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`, scale 1.8)

---

## 1. Goal & Target Hardware Profile

Build **`q4engine`**, a standalone, zero-dependency C++20 / CUDA / AVX-512 inference engine written from scratch specifically to run **Qwen4-35B-A3B** (`qwen4exp` GGUF) smoothly and rapidly on consumer 4 GB VRAM laptops without Out-Of-Memory crashes or Windows pagefile thrashing.

### Verified Target Machine Specs
- **GPU:** NVIDIA GeForce RTX 3050 Ti Laptop GPU — 4,096 MiB VRAM (Ampere `sm_86`, WDDM driver 621.24, CUDA Toolkit 13.3). Realistic free VRAM budget: ~2.9–3.5 GiB depending on desktop apps.
- **CPU:** Intel Core i7-11800H — 8 physical cores / 16 logical threads, **AVX2 + AVX-512F** verified active, ~35–42 GB/s DDR4-3200 dual-channel bandwidth.
- **System RAM:** 16 GB DDR4-3200 (~9–11 GB realistic working budget after Windows 11).
- **Storage:** XG7000 2 TB PCIe Gen4 NVMe SSD (`G:`, ~7 GB/s sequential read, 1.14 TB free).
- **Build Toolchain:** Visual Studio 2022 Community (MSVC C++20), CUDA 13.3 (`nvcc`), CMake.

### Global Engineering Constraints
- **Language & Build:** C++20 + CUDA 13 (`-arch=sm_86`) + Win32 native API (`CreateFileW`, `ReadFile` overlapped, Winsock2) built via CMake with MSVC 2022. Zero heavy external runtime dependencies (no PyTorch, no ggml/llama.cpp dependency, no Boost; optional single-header vendored JSON/test helpers or minimal in-repo implementations).
- **Model Format:** Reads `qwen4exp` GGUF v3 files directly with zero repack step. Primary quant kernels: `Q4_0`, `Q8_0`, `Q4_K`, `IQ3_S`, `IQ4_XS`, `BF16`, `F32` (covers 100% of tensors in `AD-IQ3_S.gguf` and extends cleanly to `AD-IQ2_XS` / `AD-Q4_K_M`).
- **Hard Memory Guardrails:**
  - Never map or load `per_layer_token_embd.weight` (11.52 GB) into RAM or VRAM.
  - Never pin >256 MB of host memory via `cudaHostAlloc` (protects 16 GB Windows 11 from non-paged pool exhaustion).
  - Always probe live VRAM (`cudaMemGetInfo`) and live RAM (`GlobalMemoryStatusEx`) at startup, reserving safety headroom (default `256 MiB` VRAM, `2048 MiB` RAM).
- **v1 Scope:** Text-only inference (no vision `mmproj` in v1), Interactive CLI chat, `--bench` layer/tier profiler, and OpenAI-compatible local HTTP server (`127.0.0.1:8080`, `/v1/chat/completions` + `/v1/models` + `/health`, SSE streaming, `<think>` reasoning tag pass-through/separation).

---

## 2. Verified Model Architecture (`qwen4exp` / `AD-IQ3_S.gguf`)

Measured directly from the live GGUF v3 header (`912` tensors, `66` KV metadata entries):

| Parameter | Value | GGUF Key |
|---|---|---|
| Trunk layers | 40 (`blk.0`–`blk.39`) | `block_count (41) - nextn_predict_layers (1)` |
| Layer pattern | 30 Gated DeltaNet + 10 Sparse Attention (every 4th: `3,7,11,...,39`) | `attention.recurrent_layers`, `full_attention_interval = 4` |
| Hidden dim (`D`) | 2048 | `embedding_length` |
| Hyper-connections (`hc`) | 4 streams (`HD = 8192`), low-rank `hc_lr = 256` | `hyper_connection.count`, `hyper_connection.low_rank` |
| Full Attention | 16 Q heads (gated), 2 KV heads, `head_dim = 256`, `n_rot = 64`, `rope_theta = 1e7` | `attention.*`, `rope.*` |
| QSA Sparse Indexer | 4 Q heads, 1 KV head, `idx_dim = 128`, `kpool = 4`, `top_k = 2048` (512 blocks) | `attention.indexer.*`, `attention.compress_ratios` |
| Gated DeltaNet (GDN) | `ssm_kh = 16`, `ssm_vh = 32`, `ssm_d = 128`, `inner = 4096`, `conv_k = 4` | `ssm.*` |
| MoE FFN | 256 routed experts (top-8, softmax + renormalize), `ff_exp = 512`, 1 shared expert (`ff_shexp = 512`, sigmoid gated) | `expert_*` |
| PLE N-gram Table | Layer `blk.1`, `ngram_size = 3` (bigrams + trigrams), `8` heads/gram = `16` heads, `ple_dim = 128`, `conv_k = 4`, `160,003,584` rows (`Q4_0`, 72 bytes/row = 11.520 GB) | `ple.*`, `per_layer_token_embd.weight` |
| Embedded MTP | `blk.40` (1 sparse-attention + MoE layer + `nextn.*` projection & HC head) | `nextn_predict_layers = 1` |
| Tokenizer | GPT-2 BPE (`qwen4` pre-tokenizer), vocab `248,320`, `eos = 248046`, `pad/bos = 248044` | `tokenizer.ggml.*` |

### Exact `AD-IQ3_S.gguf` Tensor Breakdown by Tier

| Component | Quant Types | Size | Default Residency Tier |
|---|---|---|---|
| Dense Trunk (`blk.0..39` GDN, Attn, HC, Routers, Shared Exp, `blk.1` PLE proj) | `Q8_0` (1.794 GB), `F32` (0.091 GB), `BF16` (0.026 GB) | **1.911 GB** | Tier 1 (GPU VRAM, pinned resident) |
| Output LM Head (`output.weight`, `output_hc_*`) | `Q8_0`, `F32` | **0.545 GB** | Tier 1 (GPU VRAM; falls back to CPU/streamed if VRAM < 2.9 GB) |
| MTP Dense (`blk.40` Attn, HC, Shared Exp, `nextn.*`) | `Q8_0`, `F32`, `BF16` | **0.055 GB** | Tier 1 (GPU VRAM, opt-out via `--no-mtp`) |
| KV Cache + DeltaNet State + Indexer (16K ctx, `Q8_0` KV) | `Q8_0`, `FP16`, `FP32` | **0.277 GB** | Tier 1 (GPU VRAM) |
| GPU Scratch & Activation Buffers | `FP32` / `FP16` | **~0.080 GB** | Tier 1 (GPU VRAM) |
| **Total Fixed GPU Footprint** | | **~2.868 GB** | Leaves **~300–900 MB** for Tier-1 Hot-Expert Cache |
| Token Embeddings (`token_embd.weight`) | `Q8_0` | **0.540 GB** | Tier 3/2 (single-row direct read / small LRU) |
| Routed MoE Experts (`blk.0..39` + `blk.40` = 10,496 experts) | `IQ4_XS` (7.13 GB), `IQ3_S` (6.92 GB), `Q4_K` (1.51 GB), `Q8_0` (0.86 GB) | **16.417 GB** | Split across Tier 1 (~0.3–0.9 GB), Tier 2 RAM Arena (~8–10 GB), Tier 3 Gen4 NVMe (~5.5–8 GB) |
| PLE N-gram Table (`per_layer_token_embd.weight`) | `Q4_0` | **11.520 GB** | Tier 3 Gen4 NVMe ONLY (1.15 KB/token direct read + 64 MB row cache) |

---

## 3. System Architecture & Module Decomposition

```
G:\Qwen4-35B\
├── CMakeLists.txt
├── docs/superpowers/
│   ├── specs/2026-12-08-q4engine-design.md
│   └── plans/2026-12-08-q4engine-implementation.md
├── models/
│   └── Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf
├── src/
│   ├── core/
│   │   ├── types.h              # GGML block structs (Q4_0, Q8_0, Q4_K, IQ3_S, IQ4_XS, BF16), TensorDesc
│   │   ├── iq_tables.h          # Official GGML IQ3_S / IQ4_XS lookup grids & kvalues
│   │   ├── thread_pool.h/.cpp   # Low-latency spin-then-park 8C/16T CPU worker pool
│   │   └── profiler.h/.cpp      # Per-stage / per-tier timing & cache hit-rate telemetry
│   ├── gguf/
│   │   ├── gguf_reader.h/.cpp   # Zero-copy GGUF v3 header parser (metadata + tensor directory)
│   │   ├── qwen4_config.h/.cpp  # Strict qwen4exp hyperparameter & tensor validation
│   │   └── tokenizer.h/.cpp     # GPT-2 BPE encoder/decoder + Qwen4 chat template & <think> handling
│   ├── memory/
│   │   ├── nvme_store.h/.cpp    # Win32 Overlapped async NVMe file reader (unbuffered/sector-aligned)
│   │   ├── ple_cache.h/.cpp     # Direct NVMe PLE n-gram reader (16 rows/tok + 64 MB lock-free LRU)
│   │   ├── expert_cache.h/.cpp  # 3-Tier Expert Residency Manager (VRAM Hot -> RAM Warm -> NVMe Cold)
│   │   └── vram_budget.h/.cpp   # Live cudaMemGetInfo / GlobalMemoryStatusEx probing & OOM hysteresis
│   ├── kernels/
│   │   ├── cpu/
│   │   │   ├── quant_cpu.h/.cpp       # Scalar reference dequant + dot (golden truth for unit tests)
│   │   │   ├── quant_avx512.h/.cpp    # AVX-512 (+ AVX2 fallback) fused dequant-GEMV for IQ3_S/IQ4_XS/Q4_K/Q8_0
│   │   │   └── moe_cpu.h/.cpp         # Parallel CPU SwiGLU expert runner over Tier-2 RAM arena
│   │   └── cuda/
│   │       ├── cuda_utils.cuh         # Error checks, pinned staging (<=64 MB), streams & events
│   │       ├── quant_cuda.cuh/.cu     # Ampere sm_86 DP4A/warp-reduce GEMV & tiled prefill GEMM
│   │       ├── hc_ple_cuda.cuh/.cu    # Hyper-Connections (4-stream norm/mix/combine) & PLE gating/conv1d
│   │       ├── deltanet_cuda.cuh/.cu  # Gated DeltaNet conv1d + L2 norm + 32-head 128x128 FP32 state recurrence
│   │       ├── attention_cuda.cuh/.cu # Partial NeoX RoPE, Q8_0 KV cache, QSA indexer top-512, Flash-style GQA
│   │       └── moe_cuda.cuh/.cu       # Router top-8 softmax, shared expert, Tier-1 VRAM hot-expert SwiGLU
│   ├── model/
│   │   ├── kv_state.h/.cpp      # Unified KV (Q8_0) + DeltaNet state + Conv history + QSA indexer cache + rollback
│   │   ├── qwen4_graph.h/.cpp   # 40-layer trunk forward pass (prefill chunked + decode) with concurrent GPU/CPU MoE
│   │   ├── mtp_drafter.h/.cpp   # blk.40 speculative drafter (1-2 draft tokens) + exact rejection sampling & rollback
│   │   └── sampler.h/.cpp       # Deterministic & stochastic sampler (temp, top-k, top-p, min-p, penalties)
│   └── app/
│       ├── cli.h/.cpp           # Argument parser, interactive streaming chat, --bench mode
│       ├── http_server.h/.cpp   # Native Winsock2 HTTP/1.1 OpenAI-compatible SSE server (/v1/chat/completions)
│       └── main.cpp             # Entrypoint wiring config, memory budgets, model, CLI/server
└── tests/
    ├── test_framework.h         # Minimal zero-dep C++ test runner
    ├── test_gguf.cpp            # GGUF parser + tokenizer + live AD-IQ3_S header validation
    ├── test_quant_cpu.cpp       # Scalar vs AVX-512 bit/ULP parity for Q4_0, Q8_0, Q4_K, IQ3_S, IQ4_XS
    ├── test_quant_cuda.cu       # CPU golden vs CUDA sm_86 parity for all quant GEMV/GEMM kernels
    ├── test_qwen4_ops.cu        # Unit parity tests for HC, PLE hash/conv, DeltaNet recurrence, QSA sparse attn
    ├── test_expert_cache.cpp    # 3-tier LFU/LRU eviction, promotion, thread safety, async NVMe I/O
    ├── test_forward_parity.cpp  # End-to-end 1-layer & full-model logit/perplexity sanity checks
    └── test_http_server.cpp     # OpenAI JSON request/SSE stream parsing & endpoint tests
```

---

## 4. Core Execution & Data Flow

### Per-Token Decode Data Flow (with Concurrent GPU/CPU MoE & MTP)
1. **Input & PLE Async Prefetch:**
   - Look up `token_embd[tok]` on CPU (2 KB), replicate to 4 Hyper-Connection streams (`res[4][2048]`) on GPU.
   - Immediately kick off **async Win32 NVMe read** for `blk.1`'s 16 PLE rows (`1,152 bytes` total from `per_layer_token_embd.weight`) so disk latency is 100% hidden behind `blk.0`!
2. **Trunk Layer Loop (`l = 0..39`):**
   - If `l == 1`: wait for PLE async read, upload `pe[2048]` (8 KB) to GPU, run `ple_block` (`ple_key`, `ple_value`, signed-sqrt sigmoid gate per stream, dilated causal conv1d `K=4, dil=3`, add to `res`).
   - **Pre-Attention Hyper-Connection Mixer (`hc_attn_*`):** 4-stream RMSNorm → down+inject (`8192→260`) → SiLU → up (`256→8192`) → sigmoid-gated mean → `h[2048]` + `inj[4]`.
   - **Sequence Mixer (GPU):**
     - If `l % 4 != 3` (**Gated DeltaNet**): `attn_qkv_gate` (`2048→12288`) + `ssm_beta_alpha` (`2048→64`) → causal conv1d (`K=4`) + SiLU → Q/K L2 norm → 32-head `128×128` FP32 state update → `ssm_norm` × gated output → `ssm_out` (`4096→2048`).
     - If `l % 4 == 3` (**Sparse Attention**): `attn_q` (gated `8192`), `attn_k/v` (`512`) → Q/K RMSNorm → partial NeoX RoPE (`n_rot=64`) → quantize K/V to `Q8_0` cache → if `pos + 1 > 2048`, run QSA indexer (`kpool=4`, top-512 blocks + tail) → GQA attention → `sigmoid(Q_gate)` → `attn_output` (`4096→2048`).
   - **Residual Inject (`hc_combine`):** `res[s] += 2 * sigmoid(inj[s]) * attn_out`.
   - **Pre-FFN Hyper-Connection Mixer (`hc_ffn_*`):** Produces `h[2048]` + `inj_ffn[4]`.
   - **Concurrent 3-Tier MoE FFN:**
     1. GPU computes router `ffn_gate_inp @ h` (`256`), top-8 softmax + renormalize; copies `(8 expert_ids, 8 weights, h[2048])` (8.1 KB) to pinned host mailbox.
     2. **Partition top-8:**
        - Experts present in **Tier-1 VRAM Cache** → scheduled on CUDA stream 0 right after the **Shared Expert** (`ffn_*_shexp`).
        - Experts NOT in Tier-1 → dispatched **simultaneously** to the **8C/16T AVX-512 CPU pool**:
          - Tier-2 RAM Arena hits execute immediately from RAM.
          - Tier-3 NVMe misses issue parallel Win32 Overlapped reads (`~1.45 MB/expert`, batched across all missed experts in the layer so NVMe queue depth stays ≥4!), compute on AVX-512, and promote into Tier-2 via LFU/LRU.
     3. Upload summed CPU expert vector (`8 KB`) to GPU, add to GPU shared+hot-expert accumulator, apply `hc_combine` to `res`.
     4. Periodically (every N tokens, off the critical path), promote top-frequency Tier-2 experts into Tier-1 VRAM slots via async `cudaMemcpyAsync` on stream 1.
3. **Output & Speculative MTP (`blk.40`):**
   - Run `output_hc_*` → `h_final[2048]` → `output.weight @ h_final` → sample token `t_1`.
   - If `--mtp` enabled (default on): run `blk.40` (`nextn.eh_proj` + sparse attn + MoE using Tier-2 RAM arena for `blk.40`'s `Q8_0` experts) to draft `k = 2` candidate tokens `[d_1, d_2]`, then verify `[t_1, d_1, d_2]` in a single batched `n = 3` trunk forward pass. Roll back DeltaNet/Conv/PLE/KV state cleanly on any rejected draft token using lightweight snapshot buffers!

---

## 5. Resilience, Error Handling & Verification

### 4 GB WDDM & 16 GB RAM Safety
- **Dynamic VRAM Hysteresis:** Query `cudaMemGetInfo` before allocating the Tier-1 Hot-Expert Cache. Reserve `256 MiB` free for Windows DWM. If free VRAM < `2.95 GiB` (e.g., user has Wallpaper Engine / games / browsers open), automatically degrade cleanly in priority order:
  1. Shrink Tier-1 Hot-Expert Cache (down to 0 experts — dense-only on GPU still runs fast!).
  2. Disable GPU residency of `blk.40` MTP dense (50 MB saved).
  3. Stream `output.weight` (`540 MB`) from RAM or reduce `--ctx` with a clear warning explaining exact MiB saved.
- **Deterministic RAM Cap:** Expert Arena uses a single pre-allocated virtual/physical slab bounded by `--ram-budget` (default `min(10 GiB, avail_ram - 2 GiB)`). Never grows unboundedly.
- **Zero-Crash Error Paths:** Truncated/corrupt GGUF, mismatched arch, unsupported quant type, CUDA OOM, and malformed HTTP requests all return structured `Status` error codes with actionable diagnostics.

### Verification Strategy (TDD & Parity Gates)
1. **Kernel Numerical Parity:** Every AVX-512 and CUDA quant kernel (`Q4_0`, `Q8_0`, `Q4_K`, `IQ3_S`, `IQ4_XS`) is unit-tested against a simple scalar reference (`max_abs_err < 1e-3`, cosine similarity `> 0.99995`).
2. **Qwen4 Architecture Op Parity:** Standalone tests verify Hyper-Connections, PLE n-gram hashing + dilated conv1d, Gated DeltaNet state update + rollback, and QSA top-k block selection against reference math formulas (and optional cross-check against `llama.cpp` / `Pithos` logits on the same prompt!).
3. **3-Tier Cache Stress Test:** Mock/real-file tests verify zero data races, exact byte integrity across NVMe→RAM→VRAM promotions, and strict adherence to RAM/VRAM byte caps.
4. **End-to-End Coherence & `--bench` Gate:** Run `q4engine.exe --model models\Qwen4-35B-A3B-Uncensored-AD-IQ3_S.gguf --bench 512,128` verifying:
   - Peak VRAM ≤ 3.85 GiB (no OOM under WDDM)
   - Peak Process RAM ≤ `--ram-budget + 1.5 GiB` (11.52 GB PLE table stays 0% in RAM)
   - Coherent greedy text generation + identical greedy outputs with `--mtp` on vs `--no-mtp` (bit-exact verification!).
