# Benchmark & Hillclimb Log

Disciplined recursive self-improvement log on branch `rsi/perf-and-hardware` (base commit `9b9e15d` on `master`). Every kept iteration was gated on 100% passing correctness tests against double-precision C reference (`make test`) and repeatable multi-run measurements.

## Test Hardware

| Host | CPU / ISA | GPU | RAM | OS / Compiler |
|---|---|---|---|---|
| `lintlabs-1` | Intel Core i5-10210U (4c/8t, AVX2/FMA/F16C, 6 MB L3) | — | 31 GiB | Debian Linux 6.1, `gcc` |
| `hcserver` | Apple M3 Ultra (28c ARM64: NEON + DotProd + FP16 + BF16 + I8MM) | Apple M3 Ultra 60-core Metal 3 | 96 GB Unified | macOS 15.6 (Darwin 24.6), `clang` |

## Iteration Summary

| Iter | Commit | Target | Hypothesis / Mechanism | Before | After | Delta | Verdict |
|---:|---|---|---|---|---|---|---|
| 0 | `9b9e15d` | Baseline | Unmodified `master` (`build/mlx-asm`: 78,856 B Linux / 562,136 B macOS) | x86 Q8 14.2/36.7 t/s; M3U 0.6B: 92.9/394.5 PF, 82.0/241.2 CPU dec, 291.6 Metal dec | — | — | baseline |
| 1 | `fe52ee4` | x86-64 `Q8_0` decode | Replace Port-5-bound `vpmovsxbw`+`vphaddd` with `vpabsb`+`vpsignb`+`vpmaddubsw`+`vpmaddwd`, 4-row `vpunpck*` reduce, GP-packed 4-wide `vcvtph2ps` | 14.2 / 36.7 tok/s (1T/4T) | **20.7 / 58.2 tok/s** (med of 5, range 56.9–60.6) | **+45.8% / +58.6%** | **KEPT** |
| 2 | — | x86-64 `Q8_0` decode | 2-block unroll (68 B/iter) + 8-wide `vcvtph2ps` | 20.7 / 58.2 tok/s | 18.9 / 58.8 tok/s | -8.7% 1T / noise 4T | **REVERTED** (overflowed Skylake 64-uop LSD) |
| 3 | `1bafe20` | x86-64 `Q8_0` prefill | Add native AVX2+F16C `ai_matmul_q8_0_b4` (reads `W` and computes `vpabsb(W)` once across 4 tokens) | 3,123 / 11,647 layer-tok/s (1T/4T, `3072×1024`) | **6,367 / 13,979 layer-tok/s** (med of 5) | **+103.9% (2.04×) / +20.0%** | **KEPT** |
| 4 | `d55709e` | Runtime ISA + AVX-512 + Portable | Add `CPUID`/`XGETBV` & `sysctl`/`getauxval` dispatcher, AVX-512 VNNI `vpdpbusd` kernel, AVX2 `ai_quantize_q8_0`, and `PORTABLE=1` C11 fallback | quantize 12.37 µs (`n=3072`); Q8 4T 58.2 tok/s | **quantize 1.08 µs (11.46×)**; Q8 1T/4T **21.4 / 61.4 tok/s** | **11.46× quant / +5.5% Q8 4T** | **KEPT** |
| 5a | — | ARM64 `Q8_0` decode | 4-row strided SDOT tiling on Apple M3 Ultra | 58.8 GB/s 1T (108.3 tok/s) | 36.6 GB/s 1T (67.6 tok/s) | -37.6% | **REVERTED** (multi-stream stride aliasing defeated M3 prefetcher) |
| 5b | — | ARM64 `Q8_0` decode | 1-row 4-block linear SDOT using serial `mov v16.h[i]` lane inserts | 58.8 GB/s 1T | 36.7 GB/s 1T | -37.6% | **REVERTED** (4-deep serial partial-register write chain) |
| 5 | `edae30e` | ARM64 I8MM + SDOT + 64T | Add I8MM `smmla` 2×4 prefill (`i8mm_q8_0.S`), 1-row 4-block `zip1`-tree SDOT matvec, NEON `ai_quantize_q8_0`, 64-thread pool | M3U Qwen3-0.6B: 92.9/394.5 PF, 82.0/241.2 dec (1T/8T); `bench_0_8b` 602.2 (8T) | **185.1 / 599.0 PF**, **83.8 / 251.3 dec** (1T/8T); `bench_0_8b` **606.7 (8T) / 670.0 (16T)** | **+99.2% 1T PF / +51.8% 8T PF / +4.2% 8T dec** | **KEPT** |
| 6 | `4be425a` | Metal 3 GPU decode | Switch `matvec_q8_0_f32_add` to `1r/sg` (256→1024 sg) & `matvec_qkv_rms` to `2r/sg` (512→1024 sg) to lift 60-core M3 Ultra occupancy | M3U Qwen3-0.6B Metal decode: 291.6 tok/s (3.43 ms/tok) | **341.4 tok/s** (med of 5, range 339.9–342.1; 2.93 ms/tok, 344.4 GPU) | **+17.1%** (-27 net lines) | **KEPT** |
| 7 | `2a1bb1c` | Multi-quant GGUF (`Q4_0`/`F16`/`BF16`) | Native AVX2 (`nibble*x - 8*sum_x`) & ARM64 SDOT `ai_matvec_q4_0` + multi-quant `model.c` loader | `Q8_0` only | **Q4_0**: x86 **25.2 / 62.5 tok/s** (1T/4T); M3U **105.5 / 799.0 tok/s** (1T/16T) | New quant (+19% vs Q8 16T) | **KEPT** |

## Binary Size Evolution

| Milestone | Linux x86-64 (`build/mlx-asm`) | macOS ARM64+Metal (`build/mlx-asm`) |
|---|---:|---:|
| Baseline (`9b9e15d`) | 78,856 B (`text=58,661`) | 562,136 B (`__TEXT=475,136`) |
| Final (`rsi/perf-and-hardware`) | **89,120 B** (`text=67,926`) | **581,768 B** |

Delta: **+10.3 KB** on Linux for full runtime CPUID dispatch, AVX-512 VNNI kernels, 4-token prefill assembly, AVX2 quantizer, native `Q4_0` assembly, and `F16`/`BF16`/`Q4_0`/`F32` GGUF support.

## Hardware & Verification Matrix

- **Verified empirically (100% pass, 0 failures)**:
  - Linux x86-64 AVX2+FMA+F16C (`make test`, `bench_0_8b`, `bench_b4`, `bench_q`, `bench_q4`)
  - Linux x86-64 runtime fallback (`MLXASM_ISA=scalar ./build/test_kernels`)
  - Linux pure portable C11 build (`make PORTABLE=1 all && make test`)
  - macOS Apple M3 Ultra ARM64 I8MM (`aarch64-i8mm-dotprod-fp16`), DotProd (`MLXASM_ISA=dotprod`), ARMv8.0 NEON (`MLXASM_ISA=neon`), Portable (`MLXASM_ISA=scalar`), and Metal 3 (`make test`, `bench_0_8b`, `Qwen3-0.6B-Q8_0.gguf --compare`, `Qwen4-35B-A3B` Q8_0 + DFlash2 live runs: 221.1 tok/s wall / 268.7 tok/s GPU on JSON, 260.4 tok/s wall / 274.9 tok/s GPU on Tokyo SVG).
- **Statically verified only (untested on live silicon)**:
  - `src/x86_64/avx512_q8_0.S` (`vpdpbusd` EVEX): cleanly assembled and linked into `build/mlx-asm` and `test_kernels`, guarded by `CPUID` + `XGETBV` ZMM OS-save check, but `lintlabs-1` is Comet Lake (AVX2-only).

## Competitive Context (`nanoattention` Handoff Notes for Research)

Reference measurements captured on `hcserver` (Apple M3 Ultra 60-core GPU):
- **Qwen4-35B-A3B (`mlx-asm` Metal 3)**: Base `T=1` `123.7–130.0 tok/s`, live coding `320.2 tok/s`, peak JSON `438.0–448.6 tok/s`, tiled prefill `1,457–1,812 tok/s`.
- **Rach Pradhan's `nanoattention` v0.3.4** (`~/nanoattention-latest` on `hcserver`, tested on `Inkling-2-Mini` 3-pass looped model, M3 Ultra 60-core): Base `~57–64 tok/s`, DFlash2 `v0.3.4` coherent decode `~147.8 tok/s` (`2.59×` speedup), prefill `~1,500–1,570 tok/s`.
- **Note on matched benchmarking**: `nanoattention-latest` on `hcserver` targets `Inkling-2-Mini` / `Flint` / `LFM` checkpoints rather than `Qwen4-35B-A3B` GGUFs. To execute an apples-to-apples 2× head-to-head across **Tokyo SVG, peak JSON, plain decode, and speculative decode**, the next session should either (a) point both engines at the exact same prompt suite on `Qwen4-35B-A3B` (if `qwen4-nano` or a newer `nanoattention` branch supports Qwen4) or (b) add `Inkling` / matched GGUF support and run alternating-arm paired trials.

## Next Highest-Leverage Wins

1. **x86-64 & ARM64 `Q4_0` Batched Prefill (`ai_matmul_q4_0_b4`) + Metal `Q4_0` Shader**: Bring 4-bit zero-copy models to full prefill and Metal GPU parity (halving DRAM weight traffic vs `Q8_0` on Metal for ~500+ tok/s `Qwen3-0.6B` decode).
2. **Fused Multi-Matrix `b4` Prefill Barrier (`ai_matmul_q8_0_b4_multi_mt`)**: Fuse Q+K+V and gate+up prefill projections into single thread-pool barriers (cutting prefill syncs by 60% at 16–20 threads on M3 Ultra).
3. **ARM64 I8MM `smmla` 2-Row `Q8_0` MatVec & Qwen4 Metal `1r/sg` Occupancy Audit**: Apply the same M3 Ultra 60-core occupancy analysis (`1r/sg` on narrow projections, fused SwiGLU+Wdown staging) to `src/metal/qwen4_spec.metal` to push Qwen4-35B-A3B plain decode past 150+ tok/s and Tokyo SVG / JSON speculative decode past 500+ tok/s.
4. **Live AVX-512 VNNI Silicon Verification**: Run `make test && make bench-0_8b` on an AMD Zen 4/5 or Intel Sapphire Rapids host to validate `ai_matvec_q8_0_avx512` and `ai_matmul_q8_0_b4_avx512` empirically.
