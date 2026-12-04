# Assembly Infer

LLM inference engine with an assembly compute core (x86-64 AVX2/FMA first). See [docs/design.md](docs/design.md).

```
make test    # correctness vs C reference
make bench   # asm vs C scalar vs C AVX2
```

Layout: `src/x86_64/*.S` asm kernels · `src/ref/` C references · `tests/` · `bench/` · `docs/`.
Status: M0 — `ai_dot_f32` working and benchmarked.
