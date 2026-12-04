# Assembly Infer — Design Doc (v0.2)

## Goal
Build a minimal LLM inference engine (and later training experiments) to compare **raw hand-written assembly** head-to-head against **C compiler output**, **Apple Silicon Metal GPU kernels**, and **`llama.cpp`**, starting with a **~0.8B model trial run** before scaling up to larger models (7B–32B+).

Inspired by xAI moving its inference and training stack lower-level, this project tests where hand-written assembly actually wins, where GPU kernels win, and how to combine both cleanly on real hardware.

## Target hardware & 0.8B trial plan
Primary testbed: **Apple M4** (`lint-hqc-03`, 10-core CPU with NEON + `DotProd` + `I8MM` + **SME/SME2**, 10-core Metal 3 GPU, 16 GB unified memory @ ~120 GB/s). Secondary dev/CI host: **Linux x86-64** (AVX2/FMA).

### Side-by-side comparison matrix (0.8B trial)
Every op and, once assembled, the full **~0.8B transformer** (e.g., Qwen3.5-0.8B / Qwen3-0.6B in GGUF `Q8_0` & `Q4_0`) is benchmarked across four backends on the exact same weights and inputs:

| Backend | Implementation | Role |
|---|---|---|
| **Ref / C** | `src/ref/*.c` (`-fno-tree-vectorize` and `-O3`) | Correctness oracle + compiler baseline |
| **ARM64 Asm** | `src/aarch64/*.S` (NEON, `sdot`/`i8mm`, M4 `SME`) | Raw hand-tuned CPU assembly (1-thread & multi-thread) |
| **Metal GPU** | `src/metal/*.metal` + `metal_backend.m` | Custom Metal 3 compute shaders on M4 GPU (unified memory, zero-copy) |
| **x86-64 Asm** | `src/x86_64/*.S` (AVX2/FMA) | Linux dev & x86 comparison |
| **`llama.cpp`** | External baseline (CPU + Metal) | Ground-truth logits & tok/s bar to match/beat |

### Typical 0.8B model shapes (benchmarked from M1 onward)
Using Qwen-family 0.8B dimensions (`hidden=1024`, `intermediate=3072`, `vocab=151936`, ~24–28 layers):
- Attention QKV / O projections: `1024 × 1024` (and GQA K/V projections)
- FFN gate / up projections: `3072 × 1024`
- FFN down projection: `1024 × 3072`
- LM head projection: `151936 × 1024`
- RMSNorm: `1024`

## Honest performance premise
- **Single-token LLM decode is memory-bandwidth-bound.** Reading weights from RAM dominates compute.
- **Why quantization + assembly matters:** Moving from F32 (4 B/weight) to Q8_0 (~1.1 B/weight) or Q4_0 (~0.56 B/weight) cuts memory traffic 3.5–7×. Compilers frequently generate poor inner loops for quantized dequant-dot; hand-written ARM64 `sdot`/`i8mm` and M4 `SME` assembly can saturate cache and memory cleanly.
- **Why Metal GPU matters on Mac:** Apple does not expose GPU assembly (AGX ISA is private), only Metal Shading Language (MSL). However, on Apple Silicon the GPU has unified zero-copy access to the same RAM (`MTLResourceStorageModeShared`) and easily saturates full memory bandwidth (and dominates prompt prefill). Combining **raw ARM64 assembly** with **custom Metal GPU kernels** lets us measure the exact crossover point between CPU asm and GPU on a 0.8B model before scaling up.
- **Where assembly stays:** Hot math kernels live in `.S`; Metal shaders live in `.metal`; orchestration, GGUF loading, tokenizer, and the HTTP/SSE server stay thin in C/Obj-C (with an optional Linux pure-syscall server experiment later).

## Architecture
```
src/
├── kernels.h            # Shared C ABI across all backends
├── asm_macros.h         # ELF (Linux) / Mach-O (macOS) assembly macros
├── ref/                 # Portable C scalar + -O3 reference kernels
├── aarch64/             # Hand-written ARM64 NEON / sdot / SME assembly (.S)
├── x86_64/              # Hand-written x86-64 AVX2/FMA assembly (.S)
└── metal/               # Runtime-compiled Metal 3 compute shaders (.metal + .m)
tests/                   # Numerical accuracy tests vs double-precision reference
bench/                   # Side-by-side GB/s & 0.8B layer latency benchmarks
```

## Milestones
1. **M0 (done)** — x86-64 AVX2 `ai_dot_f32`, tests, bench.
2. **M1 (current)** — Cross-platform M4 + x86-64 core kernels & side-by-side benchmark at 0.8B shapes:
   - `dot_f32`, `matvec_f32`, `matvec_q8_0`, `rmsnorm_f32`
   - Backends: C scalar, C `-O3`, raw ARM64 NEON/`sdot` asm (1T + MT), Apple M4 Metal GPU, x86-64 AVX2 asm
   - Verified numerically against double-precision C reference on Linux x86-64 and Apple M4.
3. **M2** — Add remaining transformer ops (`softmax`, `rope`, `silu_mul`, `q4_0` matvec, M4 `SME` prefill GEMM tile) + GGUF loader + tokenizer.
4. **M3 (0.8B trial)** — End-to-end 0.8B GGUF forward pass & autoregressive decode (KV cache), logit-verified against `llama.cpp`, full side-by-side tok/s comparison (C vs ARM64 asm vs Metal GPU vs `llama.cpp`).
5. **M4 (Server)** — Minimal OpenAI-compatible HTTP + SSE streaming server (`/v1/completions`, `/v1/chat/completions`), continuous batching / prefix caching experiments.
6. **M5 (Scale up)** — Scale benchmark to 7B / 14B / 32B models; optimize multi-token prefill (SME + Metal simdgroup_matrix).
7. **M6 (Training — research)** — Backward-pass kernels, AdamW, bf16/fp16 experiments.

## Success criteria
- **Correctness:** All asm and Metal kernels match double-precision reference within tolerance; 0.8B model logits match `llama.cpp`.
- **Clarity:** Reproducible side-by-side benchmark table for 0.8B (C vs ARM64 asm vs Metal GPU vs `llama.cpp`) guiding which backend owns which op when scaling to larger models.
