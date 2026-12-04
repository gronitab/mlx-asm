# mlx-asm

Minimal, zero-dependency LLM inference engine built on **raw ARM64/x86-64 assembly** and **fused Apple Silicon Metal GPU kernels** — zero MLX, zero PyTorch, zero external libraries (~60–95 KB native binary).

See [docs/design.md](docs/design.md) for architecture and [docs/protocol.md](docs/protocol.md) for the multi-model execution protocol.

## Quick start (macOS Apple Silicon or Linux x86-64)

```bash
make all           # builds mlx-asm + kernel tests + benchmarks
make test          # verify all CPU asm and Metal GPU kernels vs double-precision ref
make bench-0.8b    # layer-by-layer microbenchmark at 0.8B shapes

# End-to-end Qwen3-0.6B Q8_0 inference (zero-copy mmap):
./build/mlx-asm models/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend asm --threads 6
./build/mlx-asm models/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend metal   # macOS
./build/mlx-asm models/Qwen3-0.6B-Q8_0.gguf -n 48 --compare                                    # side-by-side
```

## Layout
- `src/aarch64/*.S` — raw ARM64 NEON & `sdot`+`fp16` assembly kernels (`dot`, `matvec`, `matmul_b4`, `rmsnorm`, `vec_ops`)
- `src/x86_64/*.S` — raw x86-64 AVX2/FMA/F16C assembly kernels
- `src/metal/` — single-command-buffer fused Metal 3 GPU shaders (FlashDecoding split-KV, `32×32` `simdgroup_float8x8` prefill, 6-dispatch/layer decode)
- `src/ref/` — portable C scalar / `-O3` baselines + persistent spin-barrier thread pool
- `src/gguf.c`, `src/tokenizer.c`, `src/model.c`, `src/main.c` — zero-dep GGUF v3 mmap loader, BPE tokenizer, transformer runner, CLI
- `tests/`, `bench/`, `docs/`
