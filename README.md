# Assembly Infer

Minimal, zero-dependency LLM inference engine built to compare **raw hand-written assembly** (ARM64 NEON/`sdot` & x86-64 AVX2), **C**, and **Apple Metal GPU kernels** end-to-end on a real small model (`Qwen3-0.6B-Q8_0.gguf`, 0.75B total params) before scaling up.

No Python, no PyTorch, no external libraries — just a **~48–89 KB** native binary (`build/ai-run`) using libc, pthreads, our `.S` kernels, and (on macOS) Apple's built-in Metal framework.

See [docs/design.md](docs/design.md) for architecture and milestones.

## Quick start (Linux x86-64 or macOS Apple Silicon)

```bash
make all           # builds ai-run + kernel tests + benchmarks
make test          # verify all CPU asm and Metal GPU kernels vs double-precision ref
make bench-0.8b    # layer-by-layer microbenchmark at 0.8B shapes

# End-to-end inference (download Qwen3-0.6B-Q8_0.gguf into models/ first):
./build/ai-run models/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend asm --threads 4
./build/ai-run models/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend metal   # macOS
./build/ai-run models/Qwen3-0.6B-Q8_0.gguf -n 48 --compare                                    # side-by-side
```

## Layout
- `src/aarch64/*.S` — raw ARM64 NEON & `sdot` assembly kernels (macOS + Linux)
- `src/x86_64/*.S` — raw x86-64 AVX2/FMA assembly kernels
- `src/metal/` — single-command-buffer Apple Metal 3 GPU shaders (`kernels.metal`, `metal_model.m`)
- `src/ref/` — portable C scalar and `-O3` baselines + thread dispatch
- `src/gguf.c`, `src/tokenizer.c`, `src/model.c`, `src/main.c` — zero-dep GGUF v3 mmap loader, BPE tokenizer, Qwen3 forward pass, CLI
- `tests/`, `bench/`, `docs/`
