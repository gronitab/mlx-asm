<div align="center">

# `mlx-asm`

### Zero-Dependency LLM Inference in Pure C11, Hand-Written Assembly, and Metal 3

[![Language](https://img.shields.io/badge/C11_%2B_Assembly_%2B_Metal_3-zero_deps-0ea5e9?style=flat-square)](Makefile)
[![Binary Size](https://img.shields.io/badge/Linux_x86--64_Binary-89_KB-10b981?style=flat-square)](BENCHMARK_LOG.md)
[![ISA](https://img.shields.io/badge/ISA-AVX2_%7C_AVX--512_%7C_NEON_%7C_SDOT_%7C_I8MM_%7C_Metal_3_%7C_Portable_C-6366f1?style=flat-square)](#hardware--isa-support-matrix)
[![GGUF](https://img.shields.io/badge/GGUF_v2%2Fv3-Q8__0_%7C_Q4__0_%7C_F16_%7C_BF16_%7C_F32-f59e0b?style=flat-square)](#supported-models--quantizations)

*No MLX. No PyTorch. No CUDA toolkit. No third-party runtime libraries.*  
*Zero-copy `mmap` straight from GGUF files into hand-tuned x86-64, ARM64, and Apple Silicon Metal 3 compute pipelines.*

</div>

---

> **This is a fork of [lintware/mlx-asm](https://github.com/lintware/mlx-asm), which did all the hard work.** It adds two
> things for Qwen4-35B-A3B on Apple Silicon: the experts can stay on disk, and a second Mac can run the last layers over
> the network. See [docs/two-macs.md](docs/two-macs.md). The original has no licence yet, and
> [we have asked for one](https://github.com/lintware/mlx-asm/issues/7). Until then, this fork gives you no rights either.

## Abstract

`mlx-asm` is a minimal, inspectable LLM inference engine built from scratch to test a concrete systems hypothesis: **how fast can a zero-dependency C11 + hand-written assembly + raw Metal 3 engine run real quantized transformers across heterogeneous CPUs and Apple Silicon GPUs?**

In a single **89 KB** Linux binary (and **582 KB** macOS binary with Metal 3 + OpenAI/Anthropic HTTP/SSE server + embedded Studio UI), `mlx-asm` provides:
- **Runtime ISA dispatch** via `CPUID`/`XGETBV` (x86-64: AVX-512 VNNI → AVX2+FMA+F16C → Portable C) and `sysctlbyname`/`getauxval` (ARM64: I8MM `smmla` → DotProd `sdot`+FP16 → ARMv8.0 NEON → Portable C), plus a zero-assembly `PORTABLE=1` build for any POSIX architecture.
- **Hand-written quantized linear algebra** for native GGUF `Q8_0`, `Q4_0`, `F16`, `BF16`, and `F32` weights, including 4-token batched prefill (`matmul_q8_0_b4`) in AVX2, AVX-512 VNNI, ARM64 DotProd, and ARM64 I8MM `smmla`.
- **Fused Apple Silicon Metal 3 shaders** supporting dense GGUF models (**Qwen3-0.6B** at **341.4 tok/s** decode / **1,060.7 tok/s** prefill on M3 Ultra) and hybrid MoE + speculative decoding (**Qwen4-35B-A3B + DFlash2** up to **448.6 tok/s** peak JSON and **320.2 tok/s** live coding).

---

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="mlx-asm Execution Architecture" width="100%"/>
</p>

### Key Systems Techniques
1. **x86-64 AVX2 Port-5 Unblocking (`src/x86_64/matvec_q8_0.S`, `matmul_q8_0.S`, `matvec_q4_0.S`)**: Replaces Skylake Port-5-bound `vpmovsxbw` + `vphaddd` loops with `vpabsb` + `vpsignb` + `vpmaddubsw` + `vpmaddwd` (zero saturation for arbitrary `int8` weights with `[-127, 127]` activations), 4-row `vpunpck*` horizontal reduction, GP-packed 4-wide `vcvtph2ps`, and unbiased nibble `sum(nib * x) - 8 * sum(x)` for `Q4_0`.
2. **ARM64 I8MM `smmla` 2×4 Prefill & Prefetcher-Safe Linear SDOT (`src/aarch64/i8mm_q8_0.S`, `matvec_q8_0.S`)**: Uses ARMv8.6-A `smmla` (2×8 × 8×2 → 2×2 `int32` matrix multiply with zero horizontal reductions) to nearly double single-core prefill (`92.9 → 185.1 tok/s`), paired with a single-stream 4-block `zip1`-tree SDOT matvec designed for Apple Silicon's sequential L1/L2 prefetcher.
3. **Apple Silicon Metal 3 Occupancy & Single-Sync Speculation (`src/metal/`)**: High-occupancy `1-row/simdgroup` residual-add (`Wo`/`Wdown`) and `2-row/simdgroup` fused RMSNorm+QKV decode kernels saturate 60-core M3 Ultra GPUs (`+17.1%` end-to-end Qwen3-0.6B decode), while Qwen4-35B-A3B fuses target verify, single-sync GPU greedy accept, and DFlash2 draft proposal.
4. **Zero-Copy GGUF `mmap` & 64-Thread Spin-Barrier Pool (`src/gguf.c`, `src/ref/mt_dispatch.c`)**: Weights stay directly in page-aligned `mmap` memory (zero weight copies for CPU or Metal `newBufferWithBytesNoCopy`), dispatched across a persistent lock-free spin-barrier thread pool supporting up to 64 threads.

---

## Verified Benchmarks

<p align="center">
  <img src="docs/assets/benchmarks.svg" alt="mlx-asm Verified Throughput Gains" width="100%"/>
</p>

### 1. End-to-End Inference — Apple Mac Studio M3 Ultra (28-core ARM64 I8MM, 60-core Metal 3, 96 GB)

#### Dense Model: `Qwen3-0.6B-Q8_0.gguf` (633.2 MB zero-copy, 28L, 48 generated tokens, greedy)

| Backend / ISA | Prefill (tok/s) | Decode (tok/s) | Latency (ms/tok) | Speedup vs Baseline |
|---|---:|---:|---:|---:|
| C11 `-O3 -mcpu=native` (1T) | 81.7 | 72.8 | 13.73 | 1.00× (compiler ref) |
| ARM64 Asm 1T — Baseline (`sdot`) | 92.9 | 82.0 | 12.20 | — |
| **ARM64 Asm 1T — New (`i8mm` + `zip1` SDOT)** | **185.1** | **83.8** | **11.94** | **+99.2% PF / +2.2% Dec** |
| ARM64 Asm 8T — Baseline (`sdot`) | 394.5 | 241.2 | 4.15 | — |
| **ARM64 Asm 8T — New (`i8mm` + `zip1` SDOT)** | **599.0** | **251.3** | **3.98** | **+51.8% PF / +4.2% Dec** |
| Metal 3 GPU — Baseline (`4r/sg`) | 1,054.2 | 291.6 | 3.43 | — |
| **Metal 3 GPU — New (`1r add` + `2r QKV`)** | **1,060.7** | **341.4** | **2.93** | **+17.1% Dec (344.4 GPU)** |

#### Linear-Layer Kernel Throughput (`bench_0_8b`, 28L + 151,936 vocab LM head)

| Hardware | Kernel / Quant | Baseline (1T / MT) | Optimized (1T / MT) | Gain |
|---|---|---:|---:|---:|
| **Linux x86-64** (i5-10210U 4c/8t AVX2) | `Q8_0` MatVec (decode) | 14.2 / 36.7 tok/s | **21.4 / 61.4 tok/s** | **+50.7% / +67.3%** |
| **Linux x86-64** (i5-10210U 4c/8t AVX2) | `Q8_0` 4-Tok Prefill (`3072×1024`) | 3,123 / 11,647 l-t/s | **6,367 / 13,979 l-t/s** | **2.04× / +20.0%** |
| **Linux x86-64** (i5-10210U AVX2) | `ai_quantize_q8_0` (`n=3072`) | 12.37 µs | **1.08 µs** | **11.46×** |
| **Linux x86-64** (i5-10210U AVX2) | `Q4_0` MatVec (new native asm) | n/a | **25.2 / 62.5 tok/s** | new |
| **Apple M3 Ultra** (ARM64 16T) | `Q8_0` MatVec (decode) | 108.3 / 602.2 (8T) | **108.5 / 670.0 (16T)** | **534.5 GB/s FFN** |
| **Apple M3 Ultra** (ARM64 16T) | `Q4_0` MatVec (new native asm) | n/a | **105.5 / 799.0 (16T)** | **283.5 GB/s LM** |

#### Frontier Hybrid MoE: `Qwen4-35B-A3B` + DFlash2 (`--draft-n 7`, `temp=0`, Apple M3 Ultra 60-core GPU)

| Workload | `mlx-asm` Q4A (`MLXASM_TARGET_Q4=1`) | `mlx-asm` Q8_0 (default) | `llama.cpp` Q4_K_M (ref)* |
|---|---:|---:|---:|
| **Live Python LRU coding (755 tok)** | **320.2 tok/s wall** (`331.7` GPU) | **230.0 tok/s wall** (`236.2` GPU) | — |
| **Peak Structured JSON (512 tok)** | **438.0 tok/s** (`448.6` w/ `HC_Q8P`, `465.0` GPU) | **332.0 tok/s** | — |
| **Base `T=1` (plain decode, no draft)** | **123.7 tok/s** (`130.0` w/ `HC_Q8P`) | **104.9 tok/s** | 89.4 tok/s (`tg128`) |
| **Tiled Prefill** | **1,457.0 tok/s** warm | **1,811.8 tok/s** | 1,804.9 tok/s (`pp2048`) |
| **Cold Load (zero-copy mmap)** | **0.54 s** (cached) | **0.19 s** | — |
| **GPU RAM** | **18.6 GB** | **37.5 GB** (500K ctx) | 36.0 GB |

*\*`llama.cpp` reference measured on the same `hcserver` M3 Ultra with patched Metal kernels (`Q4_K_M`, `-ub 2048`). See [BENCHMARK_LOG.md](BENCHMARK_LOG.md) for full iteration logs, variance ranges, and live verification details.*

---

## Hardware & ISA Support Matrix

| Architecture / Backend | ISA Tier | Runtime Detection | Quantized Kernels | Verification Status |
|---|---|---|---|---|
| **Apple Silicon GPU** | Metal 3 (`MSL`) | macOS compile + runtime device | `Q8_0`, `Q4A` (Qwen4), `Q8P`, `F32` | Verified on M3 Ultra (`341.4 tok/s` 0.6B, `448.6` Qwen4) |
| **ARM64 (macOS / Linux)** | `aarch64-i8mm-dotprod-fp16` | `sysctlbyname` / `getauxval(AT_HWCAP2)` | `Q8_0` (`smmla` + `sdot`), `Q4_0`, `F32` | Verified on M3 Ultra (`ALL PASSED`) |
| **ARM64 (macOS / Linux)** | `aarch64-dotprod-fp16` | `sysctlbyname` / `getauxval(AT_HWCAP)` | `Q8_0` (`sdot`), `Q4_0`, `F32` | Verified via `MLXASM_ISA=dotprod` |
| **ARM64 (ARMv8.0+)** | `aarch64-neon` | Default ARM64 baseline | `F32` NEON + C quantized fallback | Verified via `MLXASM_ISA=neon` |
| **x86-64 (AVX-512)** | `x86_64-avx512-vnni` | `CPUID` + `XGETBV` (ZMM state) | `Q8_0` (`vpdpbusd` + b4), `Q4_0`, `F32` | Statically assembled; runtime untested on AVX-512 HW |
| **x86-64 (Haswell+)** | `x86_64-avx2-fma` | `CPUID` + `XGETBV` (YMM state) | `Q8_0` (`vpmaddubsw` + b4), `Q4_0`, `F32` | Verified on Intel i5-10210U (`ALL PASSED`) |
| **Any POSIX CPU** | `portable-c` (`PORTABLE=1`) | Auto on unknown arch or `MLXASM_ISA=scalar` | `Q8_0`, `Q4_0`, `F16`, `BF16`, `F32` | Verified on Linux x86-64 & macOS ARM64 (`ALL PASSED`) |

---

## Supported Models & Quantizations

- **Dense Transformers (`src/model.c`)**: Zero-copy GGUF v2/v3 support for **Qwen3 / Qwen2 / Llama-style** architectures across **`Q8_0`**, **`Q4_0`**, **`F16`**, **`BF16`**, and **`F32`** weights (with automatic tied/untied embeddings and optional QK-RMSNorm).
- **Hybrid MoE + Speculative (`src/metal/qwen4_*`)**: **Qwen4-35B-A3B** (40-layer Gated DeltaNet + 256-expert top-8 MoE + 4-stream Hyper-Connections + 500K native QSA sparse attention + **DFlash2** speculative decoding).

---

## Quick Start

### Build & Verify

```bash
make all              # builds build/mlx-asm + kernel tests + microbenchmarks
make test             # verifies all CPU asm & Metal kernels vs double-precision C ref
make bench-0.8b       # runs 28-layer 0.8B linear throughput benchmark
```

Build without any assembly (portable pure C11 for RISC-V, PPC64, legacy x86-64, or auditing):

```bash
make clean && make PORTABLE=1 all && make test
```

Override the runtime ISA tier without recompiling:

```bash
MLXASM_ISA=scalar ./build/test_kernels    # portable C fallback
MLXASM_ISA=avx2   ./build/bench_0_8b      # x86-64 AVX2 + FMA + F16C
MLXASM_ISA=i8mm   ./build/bench_0_8b      # ARM64 I8MM smmla + DotProd
```

### Run Dense GGUF Models (`Q8_0`, `Q4_0`, `F16`, `BF16`, `F32`)

```bash
./build/mlx-asm path/to/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend asm --threads 8
./build/mlx-asm path/to/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend metal
./build/mlx-asm path/to/Qwen3-0.6B-Q8_0.gguf -n 48 --threads 8 --compare
```

### Run Qwen4-35B-A3B + DFlash2 & HTTP/SSE Studio (macOS Metal 3)

```bash
# 4-bit Group-64 affine Q4A CLI (320+ tok/s coding, 438+ tok/s JSON)
MLXASM_TARGET_Q4=1 ./build/mlx-asm /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  --backend metal \
  --draft /path/to/Qwen4-35B-A3B-Dflash2-Q8_0.gguf --draft-n 7 \
  -p "Write a thread-safe LRU cache in Python" -n 755

# OpenAI /v1/chat/completions + Anthropic /v1/messages + Embedded SVG/Chat Studio
MLXASM_PF_CHUNK=2048 ./build/mlx-asm /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  --backend metal \
  --draft /path/to/Qwen4-35B-A3B-Dflash2-Q8_0.gguf --draft-n 7 \
  --serve --host 0.0.0.0 --port 8080 --ctx 500000
```

### Runtime Environment Flags

| Variable | Effect |
|---|---|
| `MLXASM_ISA` | Force CPU dispatch tier: `auto`, `scalar`, `avx2`, `avx512`, `neon`, `dotprod`, `i8mm` |
| `AI_THREADS` | Thread count for `bench_0_8b` (up to 64 threads) |
| `MLXASM_TARGET_Q4=1` | Group-64 affine 4-bit Q4A weights on Metal (18.6 GB GPU RAM; cached in `/tmp`) |
| `MLXASM_HC_Q8P=1` | Per-channel Q8 Hyper-Connections (`448.6 tok/s` JSON, `130.0 tok/s` Base `T=1`) |
| `MLXASM_PROFILE=2` | Per-stage Metal GPU timestamp profiler |
| `MLXASM_TEMP=0.0` | Deterministic greedy decoding |

---

## Repository Layout

```text
src/
├── kernels.h            Shared C11 ABI & ISA capability flags across all backends
├── cpu_dispatch.c       Runtime CPUID/XGETBV & sysctl/auxv multi-tier dispatcher
├── asm_macros.h         Cross-OS ELF (Linux) / Mach-O (macOS) assembly macros
├── x86_64/*.S           AVX2+FMA+F16C (Q8_0, Q4_0, b4 prefill, quantize) + AVX-512 VNNI
├── aarch64/*.S          ARM64 NEON, 4-block zip1-tree SDOT, I8MM smmla prefill, Q4_0
├── metal/               Metal 3 compute shaders & Obj-C hosts (Qwen3 dense + Qwen4/DFlash2)
├── ref/                 Double-precision reference, portable C11 fallbacks, 64T thread pool
├── gguf.c / model.c     Zero-copy GGUF v2/v3 mmap loader & multi-quant transformer runtime
├── tokenizer.c          Zero-dependency BPE tokenizer
└── server.c / web_ui.h  OpenAI/Anthropic HTTP+SSE server & embedded dark Studio UI
tests/                   Double-precision accuracy oracle for all CPU ISA tiers & Metal
bench/                   Side-by-side GB/s & 0.8B 28-layer throughput harnesses
docs/                    Architecture design, SVG diagrams, and protocol notes
BENCHMARK_LOG.md         Full hillclimb decision log, methodology, and variance ranges
```

See [BENCHMARK_LOG.md](BENCHMARK_LOG.md) for the complete optimization record and [docs/design.md](docs/design.md) for architecture notes.
