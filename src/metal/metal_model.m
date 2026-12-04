#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../model.h"

struct ai_metal_model {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_rmsnorm;
    id<MTLComputePipelineState> pso_quantize;
    id<MTLComputePipelineState> pso_matvec_q8;
    id<MTLComputePipelineState> pso_qk_rope;
    id<MTLComputePipelineState> pso_kv_copy;
    id<MTLComputePipelineState> pso_gqa;
    id<MTLComputePipelineState> pso_res_add;
    id<MTLComputePipelineState> pso_silu_mul;

    /* Shared unified-memory weight & activation buffers */
    id<MTLBuffer> w_q8;
    id<MTLBuffer> w_f32;
    id<MTLBuffer> x, xn, xq8, q, k, v, attn_out, gate, up, tmp, logits;
    id<MTLBuffer> k_cache, v_cache;
    char device_name[128];
};

typedef struct { uint32_t rows, cols; } mv_params_t;
typedef struct { uint32_t n; float eps; } rms_params_t;
typedef struct { uint32_t token_id, n_embd; } emb_params_t;
typedef struct { uint32_t head_dim, pos; float theta, eps; uint32_t has_norm; } qk_params_t;
typedef struct { uint32_t kv_dim, dst_offset; } kv_params_t;
typedef struct { uint32_t head_dim, kv_dim, kv_mul, pos, layer_offset; float scale; } gqa_params_t;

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
        if (!dev) {
            fprintf(stderr, "metal_model: no Metal device\n");
            return -1;
        }
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
                                                  encoding:NSUTF8StringEncoding
                                                     error:&err];
        if (!src) {
            fprintf(stderr, "metal_model: failed to read %s\n", shader_path);
            return -1;
        }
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

        mm->pso_embed     = build_pso(dev, lib, @"embed_q8_0_kernel");
        mm->pso_rmsnorm   = build_pso(dev, lib, @"rmsnorm_f32_kernel");
        mm->pso_quantize  = build_pso(dev, lib, @"quantize_q8_0_kernel");
        mm->pso_matvec_q8 = build_pso(dev, lib, @"matvec_q8_0_kernel");
        mm->pso_qk_rope   = build_pso(dev, lib, @"qk_norm_rope_kernel");
        mm->pso_kv_copy   = build_pso(dev, lib, @"kv_copy_kernel");
        mm->pso_gqa       = build_pso(dev, lib, @"gqa_attention_kernel");
        mm->pso_res_add   = build_pso(dev, lib, @"residual_add_kernel");
        mm->pso_silu_mul  = build_pso(dev, lib, @"silu_mul_kernel");

        if (!mm->pso_embed || !mm->pso_rmsnorm || !mm->pso_quantize || !mm->pso_matvec_q8 ||
            !mm->pso_qk_rope || !mm->pso_kv_copy || !mm->pso_gqa || !mm->pso_res_add || !mm->pso_silu_mul) {
            m->metal = mm;
            ai_metal_model_free(m);
            return -1;
        }

        /* Upload packed weight arenas once into unified memory */
        mm->w_q8  = [dev newBufferWithBytes:m->q8_arena length:m->q8_arena_bytes options:MTLResourceStorageModeShared];
        mm->w_f32 = [dev newBufferWithBytes:m->f32_arena length:m->f32_arena_bytes options:MTLResourceStorageModeShared];

        uint32_t max_q8_dim = m->n_ff > m->q_dim ? m->n_ff : m->q_dim;
        if (m->n_embd > max_q8_dim) max_q8_dim = m->n_embd;

        mm->x        = alloc_shared(dev, m->n_embd * sizeof(float));
        mm->xn       = alloc_shared(dev, m->n_embd * sizeof(float));
        mm->xq8      = alloc_shared(dev, (max_q8_dim / AI_QK8_0) * sizeof(ai_block_q8_0));
        mm->q        = alloc_shared(dev, m->q_dim * sizeof(float));
        mm->k        = alloc_shared(dev, m->kv_dim * sizeof(float));
        mm->v        = alloc_shared(dev, m->kv_dim * sizeof(float));
        mm->attn_out = alloc_shared(dev, m->q_dim * sizeof(float));
        mm->gate     = alloc_shared(dev, m->n_ff * sizeof(float));
        mm->up       = alloc_shared(dev, m->n_ff * sizeof(float));
        mm->tmp      = alloc_shared(dev, m->n_embd * sizeof(float));
        mm->logits   = alloc_shared(dev, m->vocab_size * sizeof(float));

        size_t kv_bytes = (size_t)m->n_layers * m->max_seq * m->kv_dim * sizeof(float);
        mm->k_cache  = alloc_shared(dev, kv_bytes);
        mm->v_cache  = alloc_shared(dev, kv_bytes);

        m->metal = mm;
        return 0;
    }
}

void ai_metal_model_free(ai_model_t *m)
{
    if (!m || !m->metal) return;
    @autoreleasepool {
        ai_metal_model_t *mm = m->metal;
        mm->pso_embed = nil; mm->pso_rmsnorm = nil; mm->pso_quantize = nil;
        mm->pso_matvec_q8 = nil; mm->pso_qk_rope = nil; mm->pso_kv_copy = nil;
        mm->pso_gqa = nil; mm->pso_res_add = nil; mm->pso_silu_mul = nil;
        mm->w_q8 = nil; mm->w_f32 = nil;
        mm->x = nil; mm->xn = nil; mm->xq8 = nil; mm->q = nil; mm->k = nil; mm->v = nil;
        mm->attn_out = nil; mm->gate = nil; mm->up = nil; mm->tmp = nil; mm->logits = nil;
        mm->k_cache = nil; mm->v_cache = nil;
        mm->library = nil; mm->queue = nil; mm->device = nil;
        free(mm);
        m->metal = NULL;
    }
}

const char *ai_metal_model_device_name(const ai_model_t *m)
{
    return (m && m->metal) ? m->metal->device_name : "none";
}

static inline void enc_rmsnorm(id<MTLComputeCommandEncoder> enc, ai_metal_model_t *mm,
                               id<MTLBuffer> out, id<MTLBuffer> x, size_t w_off, uint32_t n, float eps)
{
    rms_params_t p = { n, eps };
    [enc setComputePipelineState:mm->pso_rmsnorm];
    [enc setBuffer:out offset:0 atIndex:0];
    [enc setBuffer:x offset:0 atIndex:1];
    [enc setBuffer:mm->w_f32 offset:w_off atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static inline void enc_quantize(id<MTLComputeCommandEncoder> enc, ai_metal_model_t *mm,
                                id<MTLBuffer> dst, id<MTLBuffer> src, uint32_t nblocks)
{
    [enc setComputePipelineState:mm->pso_quantize];
    [enc setBuffer:dst offset:0 atIndex:0];
    [enc setBuffer:src offset:0 atIndex:1];
    [enc setBytes:&nblocks length:sizeof(nblocks) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(nblocks, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
}

static inline void enc_matvec_q8(id<MTLComputeCommandEncoder> enc, ai_metal_model_t *mm,
                                 id<MTLBuffer> y, size_t w_off, id<MTLBuffer> xq, uint32_t rows, uint32_t nblocks)
{
    mv_params_t p = { rows, nblocks };
    NSUInteger num_tgs = (rows + 15) / 16;
    [enc setComputePipelineState:mm->pso_matvec_q8];
    [enc setBuffer:y offset:0 atIndex:0];
    [enc setBuffer:mm->w_q8 offset:w_off atIndex:1];
    [enc setBuffer:xq offset:0 atIndex:2];
    [enc setBytes:&p length:sizeof(p) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(num_tgs, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static inline void enc_res_add(id<MTLComputeCommandEncoder> enc, ai_metal_model_t *mm,
                               id<MTLBuffer> x, id<MTLBuffer> tmp, uint32_t n)
{
    [enc setComputePipelineState:mm->pso_res_add];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:tmp offset:0 atIndex:1];
    [enc setBytes:&n length:sizeof(n) atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((n + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

const float *ai_metal_model_forward(ai_model_t *m, int32_t token_id, uint32_t pos)
{
    if (!m->metal || pos >= m->max_seq) return NULL;
    ai_metal_model_t *mm = m->metal;
    uint32_t nb_embd = m->n_embd / AI_QK8_0;
    uint32_t nb_q    = m->q_dim / AI_QK8_0;
    uint32_t nb_ff   = m->n_ff / AI_QK8_0;
    uint32_t kv_mul  = m->n_heads / m->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [mm->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* 1. Embedding lookup */
        emb_params_t ep = { (uint32_t)token_id, m->n_embd };
        [enc setComputePipelineState:mm->pso_embed];
        [enc setBuffer:mm->x offset:0 atIndex:0];
        [enc setBuffer:mm->w_q8 offset:m->off_tok_embd atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((m->n_embd + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* 2. All transformer layers in ONE command buffer */
        for (uint32_t l = 0; l < m->n_layers; l++) {
            const ai_layer_t *L = &m->layers[l];

            enc_rmsnorm(enc, mm, mm->xn, mm->x, L->off_attn_norm, m->n_embd, m->rms_eps);
            enc_quantize(enc, mm, mm->xq8, mm->xn, nb_embd);

            enc_matvec_q8(enc, mm, mm->q, L->off_wq, mm->xq8, m->q_dim, nb_embd);
            enc_matvec_q8(enc, mm, mm->k, L->off_wk, mm->xq8, m->kv_dim, nb_embd);
            enc_matvec_q8(enc, mm, mm->v, L->off_wv, mm->xq8, m->kv_dim, nb_embd);

            /* Fused QK-Norm + NeoX RoPE */
            qk_params_t qp = { m->head_dim, pos, m->rope_theta, m->rms_eps, L->attn_q_norm ? 1u : 0u };
            [enc setComputePipelineState:mm->pso_qk_rope];
            [enc setBuffer:mm->q offset:0 atIndex:0];
            [enc setBuffer:mm->w_f32 offset:L->off_q_norm atIndex:1];
            [enc setBytes:&qp length:sizeof(qp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

            qk_params_t kp = { m->head_dim, pos, m->rope_theta, m->rms_eps, L->attn_k_norm ? 1u : 0u };
            [enc setBuffer:mm->k offset:0 atIndex:0];
            [enc setBuffer:mm->w_f32 offset:L->off_k_norm atIndex:1];
            [enc setBytes:&kp length:sizeof(kp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(m->n_kv_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

            /* Copy K, V into KV cache */
            uint32_t layer_off = l * m->max_seq * m->kv_dim;
            kv_params_t kvp = { m->kv_dim, layer_off + pos * m->kv_dim };
            [enc setComputePipelineState:mm->pso_kv_copy];
            [enc setBuffer:mm->k_cache offset:0 atIndex:0];
            [enc setBuffer:mm->v_cache offset:0 atIndex:1];
            [enc setBuffer:mm->k offset:0 atIndex:2];
            [enc setBuffer:mm->v offset:0 atIndex:3];
            [enc setBytes:&kvp length:sizeof(kvp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((m->kv_dim + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            /* Online FlashAttention GQA */
            gqa_params_t gp = { m->head_dim, m->kv_dim, kv_mul, pos, layer_off, attn_scale };
            [enc setComputePipelineState:mm->pso_gqa];
            [enc setBuffer:mm->attn_out offset:0 atIndex:0];
            [enc setBuffer:mm->q offset:0 atIndex:1];
            [enc setBuffer:mm->k_cache offset:0 atIndex:2];
            [enc setBuffer:mm->v_cache offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

            /* Output projection + residual */
            enc_quantize(enc, mm, mm->xq8, mm->attn_out, nb_q);
            enc_matvec_q8(enc, mm, mm->tmp, L->off_wo, mm->xq8, m->n_embd, nb_q);
            enc_res_add(enc, mm, mm->x, mm->tmp, m->n_embd);

            /* FFN SwiGLU + residual */
            enc_rmsnorm(enc, mm, mm->xn, mm->x, L->off_ffn_norm, m->n_embd, m->rms_eps);
            enc_quantize(enc, mm, mm->xq8, mm->xn, nb_embd);
            enc_matvec_q8(enc, mm, mm->gate, L->off_wgate, mm->xq8, m->n_ff, nb_embd);
            enc_matvec_q8(enc, mm, mm->up,   L->off_wup,   mm->xq8, m->n_ff, nb_embd);

            uint32_t n_ff = m->n_ff;
            [enc setComputePipelineState:mm->pso_silu_mul];
            [enc setBuffer:mm->gate offset:0 atIndex:0];
            [enc setBuffer:mm->up offset:0 atIndex:1];
            [enc setBytes:&n_ff length:sizeof(n_ff) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_ff + 255) / 256, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_quantize(enc, mm, mm->xq8, mm->gate, nb_ff);
            enc_matvec_q8(enc, mm, mm->tmp, L->off_wdown, mm->xq8, m->n_embd, nb_ff);
            enc_res_add(enc, mm, mm->x, mm->tmp, m->n_embd);
        }

        /* 3. Final RMSNorm + LM Head */
        enc_rmsnorm(enc, mm, mm->xn, mm->x, m->off_output_norm, m->n_embd, m->rms_eps);
        enc_quantize(enc, mm, mm->xq8, mm->xn, nb_embd);
        enc_matvec_q8(enc, mm, mm->logits, m->off_lm_head, mm->xq8, m->vocab_size, nb_embd);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "metal_model: command buffer failed\n");
            return NULL;
        }
        return (const float *)[mm->logits contents];
    }
}
