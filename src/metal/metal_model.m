#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "../model.h"

struct ai_metal_model {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_embed;
    id<MTLComputePipelineState> pso_matvec_rms_q8;
    id<MTLComputePipelineState> pso_matvec_q8_add;
    id<MTLComputePipelineState> pso_matvec_qkv_rms;
    id<MTLComputePipelineState> pso_matvec_swiglu_rms;
    id<MTLComputePipelineState> pso_qk_both;
    id<MTLComputePipelineState> pso_gqa;
    id<MTLComputePipelineState> pso_argmax;

    id<MTLBuffer> gguf_buf;
    id<MTLBuffer> x, q, attn_out, gate, logits, argmax_out;
    id<MTLBuffer> k_cache, v_cache;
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
        mm->pso_matvec_rms_q8     = build_pso(dev, lib, @"matvec_rms_q8_0_f32_kernel");
        mm->pso_matvec_q8_add     = build_pso(dev, lib, @"matvec_q8_0_f32_add_kernel");
        mm->pso_matvec_qkv_rms    = build_pso(dev, lib, @"matvec_qkv_rms_q8_0_f32_kernel");
        mm->pso_matvec_swiglu_rms = build_pso(dev, lib, @"matvec_swiglu_rms_q8_0_f32_kernel");
        mm->pso_qk_both           = build_pso(dev, lib, @"qk_norm_rope_both_kernel");
        mm->pso_gqa               = build_pso(dev, lib, @"gqa_attention_kernel");
        mm->pso_argmax            = build_pso(dev, lib, @"argmax_f32_kernel");

        if (!mm->pso_embed || !mm->pso_matvec_rms_q8 || !mm->pso_matvec_q8_add ||
            !mm->pso_matvec_qkv_rms || !mm->pso_matvec_swiglu_rms ||
            !mm->pso_qk_both || !mm->pso_gqa || !mm->pso_argmax) {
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

        size_t kv_bytes = (size_t)m->n_layers * m->max_seq * m->kv_dim * sizeof(float);
        mm->k_cache    = alloc_shared(dev, kv_bytes);
        mm->v_cache    = alloc_shared(dev, kv_bytes);

        m->metal = mm;
        return 0;
    }
}

void ai_metal_model_free(ai_model_t *m)
{
    if (!m || !m->metal) return;
    @autoreleasepool {
        ai_metal_model_t *mm = m->metal;
        mm->pso_embed = nil; mm->pso_matvec_rms_q8 = nil; mm->pso_matvec_q8_add = nil;
        mm->pso_matvec_qkv_rms = nil; mm->pso_matvec_swiglu_rms = nil;
        mm->pso_qk_both = nil; mm->pso_gqa = nil; mm->pso_argmax = nil;
        mm->gguf_buf = nil;
        mm->x = nil; mm->q = nil; mm->attn_out = nil;
        mm->gate = nil; mm->logits = nil; mm->argmax_out = nil; mm->k_cache = nil; mm->v_cache = nil;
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

        emb_params_t ep = { (uint32_t)token_id, m->n_embd };
        [enc setComputePipelineState:mm->pso_embed];
        [enc setBuffer:mm->x offset:0 atIndex:0];
        [enc setBuffer:mm->gguf_buf offset:m->off_tok_embd atIndex:1];
        [enc setBytes:&ep length:sizeof(ep) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((m->n_embd + 255) / 256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        /* ONLY 6 fused dispatches/layer — ZERO separate rmsnorm, quantize, kv_copy, silu, or add! */
        for (uint32_t l = 0; l < m->n_layers; l++) {
            const ai_layer_t *L = &m->layers[l];
            uint32_t layer_off = l * m->max_seq * m->kv_dim;
            uint32_t kv_dst_off = layer_off + pos * m->kv_dim;

            /* (1) Fused Attn RMSNorm (in SRAM) + Q + K + V */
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

            /* (2) Fused Q + K norm + NeoX RoPE */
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

            /* (3) Online FlashAttention GQA */
            gqa_params_t gp = { m->head_dim, m->kv_dim, kv_mul, pos, layer_off, attn_scale };
            [enc setComputePipelineState:mm->pso_gqa];
            [enc setBuffer:mm->attn_out offset:0 atIndex:0];
            [enc setBuffer:mm->q offset:0 atIndex:1];
            [enc setBuffer:mm->k_cache offset:0 atIndex:2];
            [enc setBuffer:mm->v_cache offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(m->n_heads, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(m->head_dim, 1, 1)];

            /* (4) Fused Wo + residual add */
            enc_matvec_q8_add(enc, mm, mm->x, L->off_wo, mm->attn_out, m->n_embd, nb_q);

            /* (5) Fused FFN RMSNorm (in SRAM) + gate + up + SwiGLU */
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

            /* (6) Fused Wdown + residual add */
            enc_matvec_q8_add(enc, mm, mm->x, L->off_wdown, mm->gate, m->n_embd, nb_ff);
        }

        /* Fused final RMSNorm (in SRAM) + LM Head */
        mv_rms_params_t lp = { m->vocab_size, nb_embd, m->rms_eps };
        [enc setComputePipelineState:mm->pso_matvec_rms_q8];
        [enc setBuffer:mm->logits offset:0 atIndex:0];
        [enc setBuffer:mm->gguf_buf offset:m->off_lm_head atIndex:1];
        [enc setBuffer:mm->x offset:0 atIndex:2];
        [enc setBuffer:mm->gguf_buf offset:m->off_output_norm atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((m->vocab_size + 15) / 16, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        uint32_t vocab = m->vocab_size;
        [enc setComputePipelineState:mm->pso_argmax];
        [enc setBuffer:mm->argmax_out offset:0 atIndex:0];
        [enc setBuffer:mm->logits offset:0 atIndex:1];
        [enc setBytes:&vocab length:sizeof(vocab) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "metal_model: command buffer failed\n");
            return NULL;
        }
        mm->last_gpu_sec = [cb GPUEndTime] - [cb GPUStartTime];
        return (const float *)[mm->logits contents];
    }
}
