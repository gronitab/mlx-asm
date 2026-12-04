#ifndef ASSEMBLY_INFER_GGUF_H
#define ASSEMBLY_INFER_GGUF_H

#include <stddef.h>
#include <stdint.h>
#include "kernels.h"

#define GGUF_TYPE_F32  0
#define GGUF_TYPE_Q8_0 8

typedef struct {
    char *name;
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t ggml_type;
    uint64_t offset;
} gguf_tensor_t;

typedef struct {
    void *mmap_base;
    size_t mmap_size;
    size_t data_offset;

    /* Model hyperparams */
    char arch[32];
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t context_len;
    float rope_theta;
    float rms_eps;

    /* Tokenizer metadata (views into mmap — not null-terminated!) */
    uint32_t vocab_size;
    const char **token_ptrs;
    uint32_t *token_lens;
    int32_t *token_types;

    uint32_t n_merges;
    const char **merge_ptrs;
    uint32_t *merge_lens;

    uint32_t bos_id;
    uint32_t eos_id;

    /* Tensors */
    uint64_t n_tensors;
    gguf_tensor_t *tensors;
} gguf_file_t;

int gguf_open(gguf_file_t *g, const char *path);
void gguf_close(gguf_file_t *g);

const gguf_tensor_t *gguf_find_tensor(const gguf_file_t *g, const char *name);
const void *gguf_tensor_data(const gguf_file_t *g, const gguf_tensor_t *t);

/* Convert GGUF's 34-byte Q8_0 blocks (fp16 d + int8[32]) to aligned 36-byte ai_block_q8_0 */
void gguf_repack_q8_0(ai_block_q8_0 *dst, const void *src_gguf_q8, size_t n_blocks);

#endif
