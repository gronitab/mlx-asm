# Assembly Infer — Design Doc (v0.1)

## Goal
An LLM inference engine (training later) in the style of llama.cpp / SGLang, with the compute core written in hand-written assembly. Motivation: xAI's move to rewrite its inference/training stack in a lower-level language.

## Honest premise
LLM decode is memory-bandwidth-bound. Hand assembly only beats `gcc -O3 -mavx2` where the compiler makes poor choices (quantized dequant+dot, fused ops, tiling, prefetch). The PoC bench confirms it: asm wins at cache-resident sizes (135 vs 68 GB/s at n=1024) and ties the C AVX2 version once DRAM-bound (24 vs 22 GB/s at 16M). So the strategy is **assembly for hot kernels, minimal glue around them**, not assembly for everything.

## Architecture
| Layer | Language | Contents |
|---|---|---|
| L0 kernels | asm (`src/x86_64`, later `src/aarch64`) | dot, matvec, GEMM tiles, q8_0/q4_0 dequant-dot, RMSNorm, softmax, RoPE, SiLU |
| L1 runtime | asm + thin C ABI | mmap weights, arena allocator, thread pool (futex), CPU feature dispatch (cpuid) |
| L2 model | C first, asm later | GGUF loader, tokenizer, transformer forward pass, KV cache |
| L3 server | C/other | CLI, then HTTP API, batching/prefix cache (SGLang-style RadixAttention) |

Every asm kernel has a plain-C reference (`src/ref`) used for correctness tests and as a bench baseline. ABI: System V AMD64, so kernels are callable from C and testable anywhere.

## Milestones
1. **M0 (done)** — `ai_dot_f32` AVX2/FMA, tests vs reference, bench vs C scalar / C AVX2.
2. M1 — f32 matvec + RMSNorm, softmax, RoPE, SiLU; runtime cpuid dispatch (AVX2 / AVX-512 / scalar fallback).
3. M2 — q8_0 and q4_0 dequant-dot kernels; GGUF loader; load a tiny model (e.g. TinyLlama / SmolLM).
4. M3 — end-to-end single-token decode, validated against llama.cpp logits; tokens/s benchmark vs llama.cpp on the same box.
5. M4 — multithreading (row-partitioned matvec), KV cache, batched prefill GEMM tiles.
6. M5 — aarch64 NEON port; GPU is out of scope (would need PTX/SASS, not plain assembly).
7. M6 — training: backward kernels (matmul grads, norm/softmax backward), AdamW, bf16. Research stage.

## Risks
- Maintenance/portability cost of asm per ISA; mitigated by the C reference and a small kernel set.
- Little gain at DRAM bound; quantization (fewer bytes) matters more than instruction scheduling.
- Training on CPU is not competitive; real xAI-scale training needs GPUs.

## Success criteria
Logits match llama.cpp within tolerance; decode tokens/s ≥ llama.cpp CPU backend on at least one quantization format.
