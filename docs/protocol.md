# mlx-asm — Universal Metal + ARM64 Assembly Execution Protocol (v0.1)

## Purpose
Define a minimal, zero-dependency **bytecode execution protocol** so `mlx-asm` can run **any modern AI model** on Apple Silicon (Metal GPU + ARM64 NEON/SDOT/SME assembly) without hardcoding each model architecture in C/Obj-C:
- Dense LLMs (Qwen3, Llama 3, Gemma, Mistral)
- Sparse MoE LLMs (**Qwen3.5-35B-A3B**, Mixtral, DeepSeek)
- Hybrid linear-attention models (Gated DeltaNet / Mamba / Liquid LFM)
- Non-LLM models (Whisper / Qwen-ASR audio encoders, ViT vision encoders, embedding models)

Target runtime footprint: **<150 KB binary**, zero MLX / PyTorch / Python dependencies, zero-copy `mmap` weights.

## 1. Two-Layer Split
```
Model Artifact (GGUF / safetensors)
        │
        ▼ (zero-copy mmap + graph builder)
┌──────────────────────────────────────────────┐
│  mlx-asm Graph Program (flat bytecode)       │
│  - Tensor table (offsets, shapes, dtypes)    │
│  - Instruction stream (opcodes + fusion)     │
└──────────────────────────────────────────────┘
        │
        ├──▶ Metal GPU Compiler (1 MTLCommandBuffer per token/batch)
        └──▶ ARM64 / x86-64 Assembly Runner (spin-barrier thread pool)
```

## 2. Tensor Descriptor (`mlxasm_tensor_t`)
Every weight, activation, and persistent state buffer (KV cache / conv ring / DeltaNet recurrent state) is addressed by a 16-bit tensor ID:
- `uint16_t id`
- `uint8_t  dtype` (`F32=0, F16=1, BF16=2, Q8_0=8, Q4_0=2, Q4_K=12`)
- `uint8_t  storage` (`MMAP_WEIGHT=0, SCRATCH=1, STATE_KV=2`)
- `uint32_t dims[4]`
- `uint64_t byte_offset` (direct offset inside `mmap` weight arena or scratch pool)

## 3. Minimal Kernel ISA (~18 Opcodes)

| Group | Opcode | Fusion / Hardware Target |
|---|---|---|
| **Embed** | `OP_EMBED` | Direct Q8_0/Q4_0/F16 lookup |
| **Linear** | `OP_MATVEC` / `OP_MATMUL` | ARM64 `sdot`/SME · Metal `simdgroup_float8x8` |
| **Fused Linear** | `OP_RMS_QKV` | RMSNorm (4 KB SRAM) + Q/K/V direct to KV cache |
| **Fused Linear** | `OP_RMS_SWIGLU` | RMSNorm (4 KB SRAM) + gate/up + SwiGLU |
| **Fused Linear** | `OP_MATVEC_ADD` | Matvec + residual add |
| **MoE** | `OP_MOE_ROUTE` | Router matvec + top-K softmax + expert indices |
| **MoE** | `OP_MOE_FFN` | Sparse top-K expert SwiGLU + weighted sum (only active experts read from DRAM) |
| **Attention** | `OP_QK_NORM_ROPE` | Fused per-head RMSNorm + NeoX/standard RoPE |
| **Attention** | `OP_FLASH_DECODE` | Split-KV parallel FlashDecoding (2-stage online softmax across all GPU cores) |
| **Attention** | `OP_FLASH_PREFILL` | Causal batched online FlashAttention |
| **Hybrid / SSM** | `OP_CONV1D_RING` | Causal depthwise 1D conv with ring-buffer state (Qwen3.5 / LFM) |
| **Hybrid / SSM** | `OP_DELTANET_STEP` | Gated DeltaNet linear-attention recurrence (Qwen3.5-35B-A3B) |
| **Norm / Elem** | `OP_RMSNORM`, `OP_LAYERNORM`, `OP_ADD`, `OP_SILU_MUL`, `OP_GELU`, `OP_ARGMAX` | ARM64 NEON `.S` + Metal |

## 4. Fusion & Execution Contract
1. **Zero-copy weights:** All weight tensors remain in their on-disk quantized format (`34B` GGUF Q8_0, `18B` GGUF Q4_0) via `mmap` + `newBufferWithBytesNoCopy:` on Apple Silicon unified memory.
2. **Single command buffer per step:** The Metal runner encodes the entire instruction stream for a token (or prefill batch) into one `MTLCommandBuffer` — zero CPU-GPU syncs inside the layer loop.
3. **Deterministic verification gate:** Every opcode has a portable C reference (`src/ref/`) and unit test in `tests/test_kernels.c` checked against double precision before merging.

## 5. Rollout Order
1. **Phase A (current):** Qwen3-0.6B Q8_0 with full ARM64 assembly coverage + Metal **FlashDecoding** (split-KV) + batched `simdgroup_float8x8` prefill.
2. **Phase B:** `Q4_0` / `Q4_K` Metal + ARM64 assembly kernels + bytecode graph interpreter replacing the hardcoded layer loop.
3. **Phase C:** `OP_MOE_ROUTE` / `OP_MOE_FFN` + `OP_DELTANET_STEP` → run **`Qwen3.5-35B-A3B`** Q4 on 32 GB M5 (~50–65 tok/s) and 96 GB M3 Ultra (~150+ tok/s).
4. **Phase D:** Wire protocol (local Unix socket + OpenAI HTTP/SSE) and non-LLM graphs (Whisper / Qwen-ASR / ViT).
