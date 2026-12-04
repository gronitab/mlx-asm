# Assembly Infer

LLM inference engine built to compare **raw hand-written assembly** (ARM64 NEON/`sdot`/M4 SME & x86-64 AVX2), **C**, and **Apple Metal GPU kernels** side by side — starting with a **0.8B model trial** on Apple M4 before scaling up.

See [docs/design.md](docs/design.md) for architecture and milestones.

## Quick start (Linux x86-64 or macOS Apple Silicon)

```bash
make test          # correctness tests for all kernels vs double-precision reference
make bench         # dot product microbenchmark
make bench-0.8b    # side-by-side 0.8B transformer layer benchmark (C vs asm vs Metal GPU)
```

## Layout
- `src/aarch64/*.S` — hand-written ARM64 NEON & `sdot` assembly kernels (macOS + Linux)
- `src/x86_64/*.S` — hand-written x86-64 AVX2/FMA assembly kernels
- `src/metal/` — runtime-compiled Apple Metal 3 GPU compute shaders (no full Xcode required)
- `src/ref/` — portable C scalar and `-O3` auto-vectorized baselines
- `tests/` — accuracy verification against reference
- `bench/` — bandwidth and 0.8B-shape side-by-side benchmarks
- `docs/design.md` — design doc & roadmap
