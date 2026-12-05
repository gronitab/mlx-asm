# mlx-asm

Minimal, zero-dependency LLM inference engine built on **pure C11**, **hand-written ARM64 NEON/SDOT & x86-64 AVX2 assembly**, and **fused Apple Silicon Metal 3 GPU shaders** — zero MLX, zero PyTorch, zero external libraries.

Supports **Qwen4-35B-A3B** (40-layer hybrid Gated DeltaNet + 256-expert top-8 MoE + 4-stream Hyper-Connections + 500K native QSA sparse attention + **DFlash2** speculative decoding) and dense GGUF models like **Qwen3-0.6B**.

## Verified Throughput (Apple Mac Studio M3 Ultra, 60-core GPU, 96 GB)

Qwen4-35B-A3B + DFlash2 (`--draft-n 7`, `temp=0`):

| Workload | `mlx-asm` Q4A (`MLXASM_TARGET_Q4=1`) | `mlx-asm` Q8_0 (default) |
|---|---:|---:|
| **Live Python LRU coding (755 tok)** | **320.2 tok/s wall** (`331.7` GPU) | **230.0 tok/s wall** (`236.2` GPU) |
| **Peak Structured JSON (512 tok)** | **438.0 tok/s** (`448.6` w/ `HC_Q8P`, `465.0` GPU) | **332.0 tok/s** |
| **Base `T=1` (no draft)** | **123.7 tok/s** (`130.0` w/ `HC_Q8P`) | **104.9 tok/s** |
| **Tiled Prefill** | **1,457.0 tok/s** warm | **1,811.8 tok/s** |
| **Cold Load (zero-copy mmap)** | **0.54 s** (cached) | **0.19 s** |
| **GPU RAM** | **18.6 GB** | **37.5 GB** (500K ctx) |

## Quick Start (macOS Apple Silicon or Linux x86-64)

```bash
make all           # builds build/mlx-asm + kernel tests + microbenchmarks
make test          # verify all CPU asm and Metal GPU kernels vs double-precision ref
```

### Run Qwen4-35B-A3B + DFlash2 (Apple Silicon Metal)

Point `mlx-asm` at shard 1 of the Qwen4-35B-A3B `Q8_0` GGUF and the `DFlash2-Q8_0` draft GGUF (it auto-discovers all shards and zero-copy mmaps weights; `MLXASM_TARGET_Q4=1` converts & caches Group-64 affine `Q4A` weights on first run):

```bash
# 8-bit Q8_0 CLI (exact BF16 Hyper-Connections + pure-FP32 verification)
./build/mlx-asm /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  --backend metal \
  --draft /path/to/Qwen4-35B-A3B-Dflash2-Q8_0.gguf --draft-n 7 \
  -p "Write a thread-safe LRU cache in Python" -n 755

# 4-bit Group-64 affine Q4A CLI (320+ tok/s coding, 438+ tok/s JSON, zero extra flags)
MLXASM_TARGET_Q4=1 ./build/mlx-asm /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  --backend metal \
  --draft /path/to/Qwen4-35B-A3B-Dflash2-Q8_0.gguf --draft-n 7 \
  -p "Write a thread-safe LRU cache in Python" -n 755

# Production HTTP/SSE server (OpenAI /v1/chat/completions + tool calling + Anthropic /v1/messages + Web UI)
MLXASM_PF_CHUNK=2048 ./build/mlx-asm /path/to/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  --backend metal \
  --draft /path/to/Qwen4-35B-A3B-Dflash2-Q8_0.gguf --draft-n 7 \
  --serve --host 0.0.0.0 --port 8080 --ctx 500000
```

Useful runtime flags:
- `MLXASM_TARGET_Q4=1` — Group-64 affine 4-bit Q4A weights (18.6 GB GPU RAM; cached at `/tmp/mlxasm_qwen4_q4a_g64.bin`).
- `MLXASM_HC_Q8P=1` — Optional per-channel Q8 Hyper-Connections (`448.6 tok/s` peak JSON, `130.0 tok/s` Base `T=1`).
- `MLXASM_PROFILE=2` — Per-stage Metal GPU timestamp profiler.
- `MLXASM_TEMP=0.0` — Greedy decoding for deterministic benchmarks.

### Run Qwen3-0.6B (CPU Assembly or Metal)

```bash
./build/mlx-asm models/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend asm --threads 6
./build/mlx-asm models/Qwen3-0.6B-Q8_0.gguf -p "Why is assembly fast?" -n 64 --backend metal   # macOS
./build/mlx-asm models/Qwen3-0.6B-Q8_0.gguf -n 48 --compare                                    # side-by-side
```

## Layout
- `src/metal/` — custom Metal 3 shaders (`qwen4_spec.metal`, `qwen4_prefill.metal`, `qwen4_metal.m`, `kernels.metal`, `metal_model.m`, `metal_backend.m`): single-sync GPU accept+commit+DFlash2 propose, deduplicated MoE, exact `0x3C00|(nib<<6)` Q4A dequant, BF16-HC + pure-FP32 verify, 500K QSA sparse attention
- `src/aarch64/*.S` — raw ARM64 NEON & `sdot`+`fp16` assembly kernels (`dot`, `matvec`, `matmul_q8_0`, `rmsnorm`, `vec_ops`, `qwen4_ops`)
- `src/x86_64/*.S` — raw x86-64 AVX2/FMA/F16C assembly kernels
- `src/ref/` — portable C scalar / `-O3` baselines + persistent spin-barrier thread pool
- `src/gguf.c`, `src/tokenizer.c`, `src/model.c`, `src/server.c`, `src/main.c` — zero-dep GGUF v3 mmap loader, BPE tokenizer, OpenAI/Anthropic HTTP/SSE server with native tool calling, CLI
- `tests/`, `bench/`, `docs/`

See [docs/design.md](docs/design.md) for architecture and [docs/protocol.md](docs/protocol.md) for the multi-model execution protocol.
