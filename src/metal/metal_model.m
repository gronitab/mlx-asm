#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../model.h"

#define AI_METAL_MAX_BATCH 256
#define AI_FLASH_SPLITS    16
#define AI_PIPE_CHUNK      8

struct ai_metal_model {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_embed_indirect;
    id<MTLComputePipelineState> pso_matvec_rms_q8;
    id<MTLComputePipelineState> pso_matvec_q8_add;
    id<MTLComputePipelineState> pso_matvec_qkv_rms;
    id<MTLComputePipelineState> pso_matvec_swiglu_rms;
    id<MTLComputePipelineState> pso_qk_both;
    id<MTLComputePipelineState> pso_gqa;
    id<MTLComputePipelineState> pso_flash_s1;
    id<MTLComputePipelineState> pso_flash_red;
    id<MTLComputePipelineState> pso_argmax;

    /* Batched prefill PSOs */
    id<MTLComputePipelineState> pso_embed_batch;
    id<MTLComputePipelineState> pso_rmsnorm_batch;
    id<MTLComputePipelineState> pso_matmul_sg;
    id<MTLComputePipelineState> pso_matmul_h64;
    id<MTLComputePipelineState> pso_qk_both_batch;
    id<MTLComputePipelineState> pso_gqa_batch;
    id<MTLComputePipelineState> pso_silu_batch;

    id<MTLBuffer> gguf_buf;
    id<MTLBuffer> x, q, attn_out, gate, logits, argmax_out, hist_out;
    id<MTLBuffer> flash_acc, flash_ml;
    id<MTLBuffer> k_cache, v_cache;

    /* Batched prefill scratch (up to 256 tokens) */
    id<MTLBuffer> b_toks, b_x, b_xn, b_q, b_attn_out, b_gate, b_up;

    double last_gpu_sec;
    char device_name[128];
};

typedef struct { uint32_t rows, cols; } mv_params_t;
typedef struct { uint32_t rows, nblocks; float eps; } mv_rms_params_t;
typedef struct { uint32_t token_id, n_embd; } emb_params_t;
typedef struct { uint32_t q_dim, kv_dim, nblocks, kv_dst_off; float eps; } qkv_rms_params_t;
typedef struct {
    uint32_t n_q_heads, n_kv_heads, head_dim, pos;
    float theta, eps;
    uint32_t has_q_norm, has_k_norm, k_offset;
} qk_both_params_t;
typedef struct { uint32_t head_dim, kv_dim, kv_mul, pos, layer_offset; float scale; } gqa_params_t;
typedef struct { uint32_t head_dim, kv_dim, kv_mul, pos, layer_offset, n_splits; float scale; } flash_dec_params_t;
typedef struct { uint32_t n, hist_idx; } argmax_params_t;

typedef struct { uint32_t M, B, nblocks, y_stride, y_offset, add_res; } mm_sg_params_t;
typedef struct { uint32_t B, n_embd; } emb_batch_params_t;
typedef struct { uint32_t n; float eps; } rms_params_t;
typedef struct {
    uint32_t n_q_heads, n_kv_heads, head_dim, pos0, q_dim, kv_dim;
    float theta, eps;
    uint32_t has_q_norm, has_k_norm, k_base_offset;
} qk_batch_params_t;
typedef struct { uint32_t head_dim, q_dim, kv_dim, kv_mul, pos0, layer_offset; float scale; } gqa_batch_params_t;

static id<MTLComputePipelineState> build_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name)
{
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "metal_model: missing kernel %s\n", [name UTF8String]);
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "metal_model: pso %s failed: %s\n",
                [name UTF8String], [[err localizedDescription] UTF8String]);
    }
    return pso;
}

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    if (bytes == 0) bytes = 16;
    return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
}

int ai_metal_model_init(ai_model_t *m, const char *shader_path)
{
    if (m->metal) return 0;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -1;
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) return -1;

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        } else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opts.fastMathEnabled = YES;
#pragma clang diagnostic pop
        }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "metal_model: compile error:\n%s\n",
                    [[err localizedDescription] UTF8String]);
            return -1;
        }

        ai_metal_model_t *mm = calloc(1, sizeof(*mm));
        mm->device = dev;
        mm->queue = [dev newCommandQueue];
        mm->library = lib;
        snprintf(mm->device_name, sizeof(mm->device_name), "%s", [[dev name] UTF8String]);

        mm->pso_embed             = build_pso(dev, lib, @"embed_q8_0_kernel");
        mm->pso_embed_indirect    = build_pso(dev, lib, @"embed_q8_0_indirect_kernel");
        mm->pso_matvec_rms_q8     = build_pso(dev, lib, @"matvec_rms_q8_0_f32_kernel");
        mm->pso_matvec_q8_add     = build_pso(dev, lib, @"matvec_q8_0_f32_add_kernel");
        mm->pso_matvec_qkv_rms    = build_pso(dev, lib, @"matvec_qkv_rms_q8_0_f32_kernel");
        mm->pso_matvec_swiglu_rms = build_pso(dev, lib, @"matvec_swiglu_rms_q8_0_f32_kernel");
        mm->pso_qk_both           = build_pso(dev, lib, @"qk_norm_rope_both_kernel");
        mm->pso_gqa               = build_pso(dev, lib, @"gqa_attention_kernel");
        mm->pso_flash_s1          = build_pso(dev, lib, @"flash_decode_stage1_kernel");
        mm->pso_flash_red         = build_pso(dev, lib, @"flash_decode_reduce_kernel");
        mm->pso_argmax            = build_pso(dev, lib, @"argmax_f32_kernel");

        mm->pso_embed_batch       = build_pso(dev, lib, @"embed_q8_0_batch_kernel");
        mm->pso_rmsnorm_batch     = build_pso(dev, lib, @"rmsnorm_f32_batch_kernel");
        mm->pso_matmul_sg         = build_pso(dev, lib, @"matmul_q8_0_f32_sg_kernel");
        mm->pso_matmul_h64        = build_pso(dev, lib, @"matmul_q8_0_h64_sg_kernel");
        mm->pso_qk_both_batch     = build_pso(dev, lib, @"qk_norm_rope_both_batch_kernel");
        mm->pso_gqa_batch         = build_pso(dev, lib, @"gqa_attention_batch_kernel");
        mm->pso_silu_batch        = build_pso(dev, lib, @"silu_mul_batch_kernel");

        if (!mm->pso_embed || !mm->pso_embed_indirect || !mm->pso_matvec_rms_q8 ||
            !mm->pso_matvec_q8_add || !mm->pso_matvec_qkv_rms || !mm->pso_matvec_swiglu_rms ||
            !mm->pso_qk_both || !mm->pso_gqa || !mm->pso_flash_s1 || !mm->pso_flash_red || !mm->pso_argmax ||
            !mm->pso_embed_batch || !mm->pso_rmsnorm_batch || !mm->pso_matmul_sg || !mm->pso_matmul_h64 ||
            !mm->pso_qk_both_batch || !mm->pso_gqa_batch || !mm->pso_silu_batch) {
            m->metal = mm;
            ai_metal_model_free(m);
            return -1;
        }

        size_t page = (size_t)getpagesize();
        size_t aligned_len = (m->g->mmap_size + page - 1) & ~(page - 1);
        mm->gguf_buf = [dev newBufferWithBytesNoCopy:m->g->mmap_base
                                              length:aligned_len
                                             options:MTLResourceStorageModeShared
                                         deallocator:nil];
        if (!mm->gguf_buf) {
            mm->gguf_buf = [dev newBufferWithBytes:m->g->mmap_base
                                            length:m->g->mmap_size
                                           options:MTLResourceStorageModeShared];
        }

        mm->x          = alloc_shared(dev, m->n_embd * sizeof(float));
        mm->q          = alloc_shared(dev, m->q_dim * sizeof(float));
        mm->attn_out   = alloc_shared(dev, m->q_dim * sizeof(float));
        mm->gate       = alloc_shared(dev, m->n_ff * sizeof(float));
        mm->logits     = alloc_shared(dev, m->vocab_size * sizeof(float));
        mm->argmax_out = alloc_shared(dev, 16);
        mm->hist_out   = alloc_shared(dev, 4096 * sizeof(int32_t));
        mm->flash_acc  = alloc_shared(dev, (size_t)m->n_heads * AI_FLASH_SPLITS * m->head_dim * sizeof(float));
        mm->flash_ml   = alloc_shared(dev, (size_t)m->n_heads * AI_FLASH_SPLITS * 2 * sizeof(float));

        size_t kv_bytes = (size_t)m->n_layers * m->max_seq * m->kv_dim * sizeof(float);
        mm->k_cache    = alloc_shared(dev, kv_bytes);
        mm->v_cache    = alloc_shared(dev, kv_bytes);

        mm->b_toks     = alloc_shared(dev, AI_METAL_MAX_BATCH * sizeof(int32_t));
        mm->b_x        = alloc_shared(dev, (size_t)AI_METAL_MAX_BATCH * m->n_embd * sizeof(float));
        mm->b_xn       = alloc_shared(dev, (size_t)AI_METAL_MAX_BATCH * m->n_embd * sizeof(float));
        mm->b_q        = alloc_shared(dev, (size_t)AI_METAL_MAX_BATCH * m->q_dim * sizeof(float));
        mm->b_attn_out = alloc_shared(dev, (size_t)AI_METAL_MAX_BATCH * m->q_dim * sizeof(float));
        mm->b_gate     = alloc_shared(dev, (size_t)AI_METAL_MAX_BATCH * m->n_ff * sizeof(float));
        mm->b_up       = alloc_shared(dev, (size_t)AI_METAL_MAX_BATCH * m->n_ff * sizeof(float));

        m->metal = mm;
        return 0;
    }
}

void ai_metal_model_free(ai_model_t *m)
{
    if (!m || !m->metal) return;
    @autoreleasepool {
        ai_metal_model_t *mm = m->metal;
        mm->pso_embed = nil; mm->pso_embed_indirect = nil;
        mm->pso_matvec_rms_q8 = nil; mm->pso_matvec_q8_add = nil;
        mm->pso_matvec_qkv_rms = nil; mm->pso_matvec_swiglu_rms = nil;
        mm->pso_qk_both = nil; mm->pso_gqa = nil; mm->pso_flash_s1 = nil; mm->pso_flash_red = nil; mm->pso_argmax = nil;
        mm->pso_embed_batch = nil; mm->pso_rmsnorm_batch = nil; mm->pso_matmul_sg = nil; mm->pso_matmul_h64 = nil;
        mm->pso_qk_both_batch = nil; mm->pso_gqa_batch = nil; mm->pso_silu_batch = nil;
        mm->gguf_buf = nil;
        mm->x = nil; mm->q = nil; mm->attn_out = nil;
        mm->gate = nil; mm->logits = nil; mm->argmax_out = nil; mm->hist_out = nil;
        mm->flash_acc = nil; mm->flash_ml = nil; mm->k_cache = nil; mm->v_cache = nil;
        mm->b_toks = nil; mm->b_x = nil; mm->b_xn = nil; mm->b_q = nil;
        mm->b_attn_out = nil; mm->b_gate = nil; mm->b_up = nil;
        mm->library = nil; mm->queue = nil; mm->device = nil;
        free(mm);
        m->metal = NULL;
    }
}

const char *ai_metal_model_device_name(const ai_model_t *m)
{
    return (m && m->metal) ? m->metal->device_name : "none";
}

double ai_metal_model_last_gpu_sec(const ai_model_t *m)
{
    return (m && m->metal) ? m->metal->last_gpu_sec : 0.0;
}

int32_t ai_metal_model_last_argmax(const ai_model_t *m)
{
    return (m && m->metal) ? ((const int32_t *)[m->metal->argmax_out contents])[0] : 0;
}

static inline void enc_matvec_q8_add(id<MTLComputeCommandEncoder> enc, ai_metal_model_t *mm,
                                     id<MTLBuffer> y, size_t w_off, id<MTLBuffer> x, uint32_t rows, uint32_t nblocks)
{
    mv_params_t p = { rows, nblocks };
    NSUInteger num_tgs = (rows + 7) / 8;
    [enc setComputePipelineState:mm->pso_matvec_q8_add];
    [enc setBuffer:y offset:0 atIndex:0];
    [enc setBuffer:mm->gguf_buf offset:w_off atIndex:1];
    [enc setBuffer:x offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
}

static inline void enc_matmul_sg(id<MTLComputeCommandEncoder> enc, ai_metal_model_t *mm,
                                 id<MTLBuffer> Y, size_t w_off, id<MTLBuffer> X,
                                 uint32_t M, uint32_t B, uint32_t nblocks,
                                 uint32_t y_stride, uint32_t y_offset, uint32_t add_res, int use_h64)
{
    mm_sg_params_t p = { M, B, nblocks, y_stride, y_offset, add_res };
    if (use_h64 && B >= 16) {
        [enc setComputePipelineState:mm->pso_matmul_h64];
        [enc setBuffer:Y offset:0 atIndex:0];
        [enc setBuffer:mm->gguf_buf offset:w_off atIndex:1];
        [enc setBuffer:X offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 63) / 64, (B + 63) / 64, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        [enc setComputePipelineState:mm->pso_matmul_sg];
        [enc setBuffer:Y offset:0 atIndex:0];
        [enc setBuffer:mm->gguf_buf offset:w_off atIndex:1];
        [enc setBuffer:X offset:0 atIndex:2];
        [enc setBytes:&p length:sizeof(p) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((M + 31) / 32, (B + 31) / 32, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }
}

/* Encode 1 complete decode token into an already-open command encoder.
   If indirect_tok != 0, reads input token ID directly from mm->argmax_out[0]! */
static void encode_decode_step(id<MTLComputeCommandEncoder> enc, ai_model_t *m,
                               int32_t token_id, int indirect_tok, uint32_t pos, uint32_t hist_idx)
{
    ai_metal_model_t *mm = m->metal;
    uint32_t nb_embd = m->n_embd / AI_QK8_0;
    uint32_t nb_q    = m->q_dim / AI_QK8_0;
    uint32_t nb_ff   = m->n_ff / AI_QK8_0;
    uint32_t kv_mul  = m->n_heads / m->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);

    if (indirect_tok) {
        uint32_t ne = m->n_embd;
        [enc setComputePipelineState:mm->pso_embed_indirect];
        [enc setBuffer:mm->x offset:0 atIndex:0];
        [enc setBuffer:mm->gguf_buf offset:m->off_tok_embd atIndex:1];
        [enc setBuffer:mm->argmax_out offset:0 atIndex:2];
        [enc setBytes:&ne length:sizeof(ne) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((ne + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    } else {
        emb_params_t ep = { (uint32_t)token_id, m->n_embd };
        [enc setComputePipelineState:mm->pso_embed];
        [enc setBuffer:mm->x offset:0 atIndex:0];
        [enc setBuffer:mm->gguf_buf offset:m->off_tok_embd atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((m->n_embd + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const ai_layer_t *L = &m->layers[l];
        uint32_t layer_off = l * m->max_seq * m->kv_dim;
        uint32_t kv_dst_off = layer_off + pos * m->kv_dim;

        qkv_rms_params_t qkvp = { m->q_dim, m->kv_dim, nb_embd, kv_dst_off, m->rms_eps };
        uint32_t qkv_rows = m->q_dim + 2 * m->kv_dim;
        [enc setComputePipelineState:mm->pso_matvec_qkv_rms];
        [enc setBuffer:mm->q offset:0 atIndex:0];
        [enc setBuffer:mm->k_cache offset:0 atIndex:1];
        [enc setBuffer:mm->v_cache offset:0 atIndex:2];
        [enc setBuffer:mm->gguf_buf offset:L->off_wq atIndex:3];
        [enc setBuffer:mm->gguf_buf offset:L->off_wk atIndex:4];
        [enc setBuffer:mm->gguf_buf offset:L->off_wv atIndex:5];
        [enc setBuffer:mm->x offset:0 atIndex:6];
        [enc setBuffer:mm->gguf_buf offset:L->off_attn_norm atIndex:7];
        [enc setBytes:&qkvp length:sizeof(qkvp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake((qkv_rows + 15) / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        qk_both_params_t qkp = {
            m->n_heads, m->n_kv_heads, m->head_dim, pos,
            m->rope_theta, m->rms_eps,
            L->attn_q_norm ? 1u : 0u, L->attn_k_norm ? 1u : 0u, kv_dst_off
        };
        [enc setComputePipelineState:mm->pso_qk_both];
        [enc setBuffer:mm->q offset:0 atIndex:0];
        [enc setBuffer:mm->k_cache offset:0 atIndex:1];
        [enc setBuffer:mm->gguf_buf offset:L->off_q_norm atIndex:2];
        [enc setBuffer:mm->gguf_buf offset:L->off_k_norm atIndex:3];
        [enc setBytes:&qkp length:sizeof(qkp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(m->n_heads + m->n_kv_heads, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

        if (pos >= 64) {
            flash_dec_params_t fp_dec = {
                m->head_dim, m->kv_dim, kv_mul, pos, layer_off, AI_FLASH_SPLITS, attn_scale
            };
            [enc setComputePipelineState:mm->pso_flash_s1];
            [enc setBuffer:mm->flash_acc offset:0 atIndex:0];
            [enc setBuffer:mm->flash_ml offset:0 atIndex:1];
            [enc setBuffer:mm->q offset:0 atIndex:2];
            [enc setBuffer:mm->k_cache offset:0 atIndex:3];
            [enc setBuffer:mm->v_cache offset:0 atIndex:4];
            [enc setBytes:&fp_dec length:sizeof(fp_dec) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, AI_FLASH_SPLITS, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

            [enc setComputePipelineState:mm->pso_flash_red];
            [enc setBuffer:mm->attn_out offset:0 atIndex:0];
            [enc setBuffer:mm->flash_acc offset:0 atIndex:1];
            [enc setBuffer:mm->flash_ml offset:0 atIndex:2];
            [enc setBytes:&fp_dec length:sizeof(fp_dec) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];
        } else {
            gqa_params_t gp = { m->head_dim, m->kv_dim, kv_mul, pos, layer_off, attn_scale };
            [enc setComputePipelineState:mm->pso_gqa];
            [enc setBuffer:mm->attn_out offset:0 atIndex:0];
            [enc setBuffer:mm->q offset:0 atIndex:1];
            [enc setBuffer:mm->k_cache offset:0 atIndex:2];
            [enc setBuffer:mm->v_cache offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];
        }

        enc_matvec_q8_add(enc, mm, mm->x, L->off_wo, mm->attn_out, m->n_embd, nb_q);

        mv_rms_params_t fp = { m->n_ff, nb_embd, m->rms_eps };
        [enc setComputePipelineState:mm->pso_matvec_swiglu_rms];
        [enc setBuffer:mm->gate offset:0 atIndex:0];
        [enc setBuffer:mm->gguf_buf offset:L->off_wgate atIndex:1];
        [enc setBuffer:mm->gguf_buf offset:L->off_wup atIndex:2];
        [enc setBuffer:mm->x offset:0 atIndex:3];
        [enc setBuffer:mm->gguf_buf offset:L->off_ffn_norm atIndex:4];
        [enc setBytes:&fp length:sizeof(fp) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake((m->n_ff + 7) / 8, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        enc_matvec_q8_add(enc, mm, mm->x, L->off_wdown, mm->gate, m->n_embd, nb_ff);
    }

    mv_rms_params_t lp = { m->vocab_size, nb_embd, m->rms_eps };
    [enc setComputePipelineState:mm->pso_matvec_rms_q8];
    [enc setBuffer:mm->logits offset:0 atIndex:0];
    [enc setBuffer:mm->gguf_buf offset:m->off_lm_head atIndex:1];
    [enc setBuffer:mm->x offset:0 atIndex:2];
    [enc setBuffer:mm->gguf_buf offset:m->off_output_norm atIndex:3];
    [enc setBytes:&lp length:sizeof(lp) atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 15) / 16, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    argmax_params_t ap = { m->vocab_size, hist_idx };
    [enc setComputePipelineState:mm->pso_argmax];
    [enc setBuffer:mm->argmax_out offset:0 atIndex:0];
    [enc setBuffer:mm->hist_out offset:0 atIndex:1];
    [enc setBuffer:mm->logits offset:0 atIndex:2];
    [enc setBytes:&ap length:sizeof(ap) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

const float *ai_metal_model_prefill(ai_model_t *m, const int32_t *tokens, size_t n_tokens, uint32_t pos0)
{
    if (!m->metal || n_tokens == 0 || pos0 + n_tokens > m->max_seq) return NULL;
    if (n_tokens == 1) return ai_metal_model_forward(m, tokens[0], pos0);

    ai_metal_model_t *mm = m->metal;
    uint32_t nb_embd = m->n_embd / AI_QK8_0;
    uint32_t nb_q    = m->q_dim / AI_QK8_0;
    uint32_t nb_ff   = m->n_ff / AI_QK8_0;
    uint32_t kv_mul  = m->n_heads / m->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);

    size_t done = 0;
    while (done < n_tokens) {
        uint32_t B = (uint32_t)(n_tokens - done);
        if (B > AI_METAL_MAX_BATCH) B = AI_METAL_MAX_BATCH;
        uint32_t cur_pos = pos0 + (uint32_t)done;
        int is_last_chunk = (done + B == n_tokens);

        memcpy([mm->b_toks contents], tokens + done, B * sizeof(int32_t));

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [mm->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

            emb_batch_params_t ep = { B, m->n_embd };
            [enc setComputePipelineState:mm->pso_embed_batch];
            [enc setBuffer:mm->b_x offset:0 atIndex:0];
            [enc setBuffer:mm->gguf_buf offset:m->off_tok_embd atIndex:1];
            [enc setBuffer:mm->b_toks offset:0 atIndex:2];
            [enc setBytes:&ep length:sizeof(ep) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((m->n_embd + 255) / 256, B, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (uint32_t l = 0; l < m->n_layers; l++) {
                const ai_layer_t *L = &m->layers[l];
                uint32_t layer_off = l * m->max_seq * m->kv_dim;
                uint32_t kv_off = layer_off + cur_pos * m->kv_dim;

                rms_params_t rp = { m->n_embd, m->rms_eps };
                [enc setComputePipelineState:mm->pso_rmsnorm_batch];
                [enc setBuffer:mm->b_xn offset:0 atIndex:0];
                [enc setBuffer:mm->b_x offset:0 atIndex:1];
                [enc setBuffer:mm->gguf_buf offset:L->off_attn_norm atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                /* 64x64 half8x8->float8x8 MMA GEMM on normalized inputs! */
                enc_matmul_sg(enc, mm, mm->b_q,     L->off_wq, mm->b_xn, m->q_dim,  B, nb_embd, m->q_dim,  0,      0, 1);
                enc_matmul_sg(enc, mm, mm->k_cache, L->off_wk, mm->b_xn, m->kv_dim, B, nb_embd, m->kv_dim, kv_off, 0, 1);
                enc_matmul_sg(enc, mm, mm->v_cache, L->off_wv, mm->b_xn, m->kv_dim, B, nb_embd, m->kv_dim, kv_off, 0, 1);

                qk_batch_params_t qkp = {
                    m->n_heads, m->n_kv_heads, m->head_dim, cur_pos, m->q_dim, m->kv_dim,
                    m->rope_theta, m->rms_eps,
                    L->attn_q_norm ? 1u : 0u, L->attn_k_norm ? 1u : 0u, kv_off
                };
                [enc setComputePipelineState:mm->pso_qk_both_batch];
                [enc setBuffer:mm->b_q offset:0 atIndex:0];
                [enc setBuffer:mm->k_cache offset:0 atIndex:1];
                [enc setBuffer:mm->gguf_buf offset:L->off_q_norm atIndex:2];
                [enc setBuffer:mm->gguf_buf offset:L->off_k_norm atIndex:3];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(m->n_heads + m->n_kv_heads, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

                gqa_batch_params_t gp = { m->head_dim, m->q_dim, m->kv_dim, kv_mul, cur_pos, layer_off, attn_scale };
                [enc setComputePipelineState:mm->pso_gqa_batch];
                [enc setBuffer:mm->b_attn_out offset:0 atIndex:0];
                [enc setBuffer:mm->b_q offset:0 atIndex:1];
                [enc setBuffer:mm->k_cache offset:0 atIndex:2];
                [enc setBuffer:mm->v_cache offset:0 atIndex:3];
                [enc setBytes:&gp length:sizeof(gp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, B, 1)
                    threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

                enc_matmul_sg(enc, mm, mm->b_x, L->off_wo, mm->b_attn_out, m->n_embd, B, nb_q, m->n_embd, 0, 1, 1);

                [enc setComputePipelineState:mm->pso_rmsnorm_batch];
                [enc setBuffer:mm->b_xn offset:0 atIndex:0];
                [enc setBuffer:mm->b_x offset:0 atIndex:1];
                [enc setBuffer:mm->gguf_buf offset:L->off_ffn_norm atIndex:2];
                [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                enc_matmul_sg(enc, mm, mm->b_gate, L->off_wgate, mm->b_xn, m->n_ff, B, nb_embd, m->n_ff, 0, 0, 1);
                enc_matmul_sg(enc, mm, mm->b_up,   L->off_wup,   mm->b_xn, m->n_ff, B, nb_embd, m->n_ff, 0, 0, 1);

                uint32_t total_ff = B * m->n_ff;
                [enc setComputePipelineState:mm->pso_silu_batch];
                [enc setBuffer:mm->b_gate offset:0 atIndex:0];
                [enc setBuffer:mm->b_up offset:0 atIndex:1];
                [enc setBytes:&total_ff length:sizeof(total_ff) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((total_ff + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                /* Keep float8x8 on Wdown to avoid FP16 overflow on SwiGLU outlier channels */
                enc_matmul_sg(enc, mm, mm->b_x, L->off_wdown, mm->b_gate, m->n_embd, B, nb_ff, m->n_embd, 0, 1, 0);
            }

            if (is_last_chunk) {
                size_t last_x_off = (size_t)(B - 1) * m->n_embd * sizeof(float);
                mv_rms_params_t lp = { m->vocab_size, nb_embd, m->rms_eps };
                [enc setComputePipelineState:mm->pso_matvec_rms_q8];
                [enc setBuffer:mm->logits offset:0 atIndex:0];
                [enc setBuffer:mm->gguf_buf offset:m->off_lm_head atIndex:1];
                [enc setBuffer:mm->b_x offset:last_x_off atIndex:2];
                [enc setBuffer:mm->gguf_buf offset:m->off_output_norm atIndex:3];
                [enc setBytes:&lp length:sizeof(lp) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 15) / 16, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                argmax_params_t ap = { m->vocab_size, 0 };
                [enc setComputePipelineState:mm->pso_argmax];
                [enc setBuffer:mm->argmax_out offset:0 atIndex:0];
                [enc setBuffer:mm->hist_out offset:0 atIndex:1];
                [enc setBuffer:mm->logits offset:0 atIndex:2];
                [enc setBytes:&ap length:sizeof(ap) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "metal_model: prefill command buffer failed\n");
                return NULL;
            }
            mm->last_gpu_sec = [cb GPUEndTime] - [cb GPUStartTime];
        }
        done += B;
    }

    return (const float *)[mm->logits contents];
}

const float *ai_metal_model_forward(ai_model_t *m, int32_t token_id, uint32_t pos)
{
    if (!m->metal || pos >= m->max_seq) return NULL;
    ai_metal_model_t *mm = m->metal;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [mm->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        encode_decode_step(enc, m, token_id, 0, pos, 0);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) return NULL;
        mm->last_gpu_sec = [cb GPUEndTime] - [cb GPUStartTime];
        return (const float *)[mm->logits contents];
    }
}

/*
 * Zero-sync GPU-autonomous decode:
 * Encodes AI_PIPE_CHUNK (8) consecutive tokens into ONE command buffer,
 * and double-buffers command buffers so the GPU NEVER sits idle between tokens!
 */
int ai_metal_model_generate(ai_model_t *m, int32_t first_token, uint32_t pos0, int max_new,
                            int32_t eos_id, int32_t *out_tokens, double *gpu_sec_total)
{
    if (!m->metal || max_new <= 0) return 0;
    ai_metal_model_t *mm = m->metal;
    if (gpu_sec_total) *gpu_sec_total = 0.0;

    int produced = 0;
    if (first_token == eos_id) return 0;
    out_tokens[produced++] = first_token;
    if (produced >= max_new) return produced;

    /* Seed argmax_out with first_token so step 0 reads it indirectly */
    ((int32_t *)[mm->argmax_out contents])[0] = first_token;

    int remaining = max_new - produced;
    uint32_t cur_pos = pos0;

    /* Double-buffered async command buffers: commit chunk k+1 BEFORE waiting for chunk k! */
    @autoreleasepool {
        int chunks_total = (remaining + AI_PIPE_CHUNK - 1) / AI_PIPE_CHUNK;
        id<MTLCommandBuffer> cbs[64];
        int chunk_sizes[64];
        int chunk_hist_off[64];
        if (chunks_total > 64) chunks_total = 64;

        /* Encode & commit chunks asynchronously in flight (depth 2) */
        int issued = 0;
        int waited = 0;
        int hist_cursor = 0;

        while (waited < chunks_total) {
            while (issued < chunks_total && (issued - waited) < 2) {
                int csz = remaining - hist_cursor;
                if (csz > AI_PIPE_CHUNK) csz = AI_PIPE_CHUNK;
                if (cur_pos + (uint32_t)csz > m->max_seq) csz = (int)(m->max_seq - cur_pos);
                if (csz <= 0) { chunks_total = issued; break; }

                id<MTLCommandBuffer> cb = [mm->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                for (int s = 0; s < csz; s++) {
                    encode_decode_step(enc, m, 0, 1, cur_pos + (uint32_t)s, (uint32_t)(hist_cursor + s));
                }
                [enc endEncoding];
                [cb commit];

                cbs[issued] = cb;
                chunk_sizes[issued] = csz;
                chunk_hist_off[issued] = hist_cursor;
                cur_pos += (uint32_t)csz;
                hist_cursor += csz;
                issued++;
            }

            if (waited >= issued) break;
            [cbs[waited] waitUntilCompleted];
            if ([cbs[waited] status] != MTLCommandBufferStatusCompleted) return produced;
            if (gpu_sec_total) {
                *gpu_sec_total += ([cbs[waited] GPUEndTime] - [cbs[waited] GPUStartTime]);
            }

            const int32_t *hist = (const int32_t *)[mm->hist_out contents];
            int hit_eos = 0;
            for (int s = 0; s < chunk_sizes[waited]; s++) {
                int32_t tok = hist[chunk_hist_off[waited] + s];
                if (tok == eos_id) { hit_eos = 1; break; }
                out_tokens[produced++] = tok;
            }
            cbs[waited] = nil;
            waited++;
            if (hit_eos) {
                for (int j = waited; j < issued; j++) {
                    [cbs[j] waitUntilCompleted];
                    cbs[j] = nil;
                }
                break;
            }
        }
    }
    return produced;
}
