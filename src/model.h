#ifndef ASSEMBLY_INFER_MODEL_H
#define ASSEMBLY_INFER_MODEL_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"
#include "kernels.h"

typedef enum {
    AI_BACKEND_REF = 0,     /* C scalar (unvectorized) */
    AI_BACKEND_CVEC = 1,    /* C -O3 auto-vectorized */
    AI_BACKEND_ASM = 2,     /* Raw ARM64 / x86-64 assembly */
    AI_BACKEND_METAL = 3,   /* Apple Metal 3 GPU (macOS only) */
} ai_backend_t;

typedef struct {
    const float *attn_norm;      /* [n_embd] */
    const float *ffn_norm;       /* [n_embd] */
    const float *attn_q_norm;    /* [head_dim] (Qwen3, optional) */
    const float *attn_k_norm;    /* [head_dim] (Qwen3, optional) */

    ai_block_q8_0 *wq;           /* [q_dim, n_embd] */
    ai_block_q8_0 *wk;           /* [kv_dim, n_embd] */
    ai_block_q8_0 *wv;           /* [kv_dim, n_embd] */
    ai_block_q8_0 *wo;           /* [n_embd, q_dim] */
    ai_block_q8_0 *wgate;        /* [n_ff, n_embd] */
    ai_block_q8_0 *wup;          /* [n_ff, n_embd] */
    ai_block_q8_0 *wdown;        /* [n_embd, n_ff] */

    /* Byte offsets inside the single packed Q8_0 / F32 arenas (used by Metal GPU) */
    size_t off_attn_norm, off_ffn_norm, off_q_norm, off_k_norm;
    size_t off_wq, off_wk, off_wv, off_wo, off_wgate, off_wup, off_wdown;
} ai_layer_t;

typedef struct ai_metal_model ai_metal_model_t;

typedef struct {
    const gguf_file_t *g;
    uint32_t n_layers;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_heads;
    uint32_t n_kv_heads;
    uint32_t head_dim;
    uint32_t q_dim;
    uint32_t kv_dim;
    uint32_t vocab_size;
    uint32_t max_seq;
    float rope_theta;
    float rms_eps;

    /* Single contiguous arenas for all weights (shared by CPU & Metal) */
    uint8_t *q8_arena;
    size_t q8_arena_bytes;
    uint8_t *f32_arena;
    size_t f32_arena_bytes;

    ai_block_q8_0 *tok_embd;     /* [vocab_size, n_embd] */
    ai_block_q8_0 *lm_head;      /* [vocab_size, n_embd] (tied to tok_embd if absent) */
    const float *output_norm;    /* [n_embd] */
    size_t off_tok_embd, off_lm_head, off_output_norm;

    ai_layer_t *layers;

    /* CPU runtime scratch & KV cache */
    float *x, *xn, *q, *k, *v, *attn_out, *gate, *up, *tmp, *scores, *logits;
    ai_block_q8_0 *xq8;
    float *k_cache;              /* [n_layers, max_seq, kv_dim] */
    float *v_cache;              /* [n_layers, max_seq, kv_dim] */

    /* Optional Metal GPU state (initialized lazily when AI_BACKEND_METAL is used) */
    ai_metal_model_t *metal;
} ai_model_t;

int ai_model_init(ai_model_t *m, const gguf_file_t *g, uint32_t max_seq);
void ai_model_free(ai_model_t *m);
void ai_model_reset_kv(ai_model_t *m);

/* Run one token through all layers and return pointer to logits[vocab_size] */
const float *ai_model_forward(ai_model_t *m, int32_t token_id, uint32_t pos,
                              ai_backend_t backend, int nthreads);

int32_t ai_argmax(const float *logits, uint32_t n);

#ifdef AI_HAS_METAL
int ai_metal_model_init(ai_model_t *m, const char *shader_path);
void ai_metal_model_free(ai_model_t *m);
const float *ai_metal_model_forward(ai_model_t *m, int32_t token_id, uint32_t pos);
const char *ai_metal_model_device_name(const ai_model_t *m);
#endif

#endif
