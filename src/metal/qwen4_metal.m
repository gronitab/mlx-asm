#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include "../gguf.h"
#include "../kernels.h"
#include "../qwen4.h"
#include "../tokenizer.h"

#define Q4_MAX_SHARDS 8
#define Q4_MAX_WINDOWS 64
#define Q4_MAX_SEQ 2048

static double q4_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    id<MTLBuffer> buf;
    NSUInteger off;
    uint32_t ggml_type;
    const uint8_t *cpu_ptr;
} q4_slice_t;

typedef struct {
    void *mmap_base;
    size_t mmap_size;
    size_t data_offset;
    uint64_t win_start[Q4_MAX_WINDOWS];
    uint64_t win_len[Q4_MAX_WINDOWS];
    id<MTLBuffer> win_buf[Q4_MAX_WINDOWS];
    int n_windows;
} q4_shard_t;

typedef struct {
    char *name;
    int shard_idx;
    uint32_t ggml_type;
    uint64_t offset;
    uint64_t nbytes;
} q4_tinfo_t;

typedef struct {
    q4_shard_t shards[Q4_MAX_SHARDS];
    int n_shards;
    q4_tinfo_t *tensors;
    size_t n_tensors;
    size_t cap_tensors;

    /* PLE metadata */
    uint64_t ple_mult[4];
    uint64_t ple_off[16];
    uint64_t ple_vsz[16];
    uint32_t ple_eos;
    uint32_t ple_ngram;
    uint32_t ple_per_gram;

    /* GGUF view for tokenizer reuse */
    gguf_file_t tok_gguf;
} q4_model_files_t;

typedef struct { const uint8_t *p, *end; } q4_rd_t;
static int qr_b(q4_rd_t *r, void *out, size_t n) {
    if ((size_t)(r->end - r->p) < n) return -1;
    if (out) memcpy(out, r->p, n);
    r->p += n;
    return 0;
}
static uint32_t qr_u32(q4_rd_t *r) { uint32_t v=0; qr_b(r,&v,4); return v; }
static uint64_t qr_u64(q4_rd_t *r) { uint64_t v=0; qr_b(r,&v,8); return v; }
static int qr_str(q4_rd_t *r, const char **p, uint32_t *l) {
    uint64_t n = 0; if (qr_b(r,&n,8) != 0 || (size_t)(r->end - r->p) < n) return -1;
    if (p) *p = (const char *)r->p; if (l) *l = (uint32_t)n;
    r->p += n; return 0;
}
static int qr_skip(q4_rd_t *r, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return qr_b(r,NULL,1);
        case 2: case 3:         return qr_b(r,NULL,2);
        case 4: case 5: case 6: return qr_b(r,NULL,4);
        case 10: case 11: case 12: return qr_b(r,NULL,8);
        case 8: return qr_str(r,NULL,NULL);
        case 9: {
            uint32_t et = qr_u32(r); uint64_t cnt = qr_u64(r);
            for (uint64_t i = 0; i < cnt; i++) if (qr_skip(r, et) != 0) return -1;
            return 0;
        }
        default: return -1;
    }
}

static size_t ggml_type_bytes(uint32_t gt, uint64_t ne) {
    switch (gt) {
        case 0:  return (size_t)ne * 4;
        case 1:  return (size_t)ne * 2;
        case 8:  return (size_t)(ne / 32) * 34;
        case 20: return (size_t)(ne / 32) * 18; /* IQ4_NL */
        case 30: return (size_t)ne * 2;         /* BF16 */
        default: return (size_t)ne * 4;
    }
}

static int parse_shard(q4_model_files_t *mf, int si, const char *path)
{
    int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); return -1; }
    struct stat st;
    if (fstat(fd, &st) != 0) { close(fd); return -1; }
    size_t fsize = (size_t)st.st_size;
    void *base = mmap(NULL, fsize, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (base == MAP_FAILED) { perror("mmap shard"); return -1; }

    mf->shards[si].mmap_base = base;
    mf->shards[si].mmap_size = fsize;

    q4_rd_t r = { (const uint8_t *)base, (const uint8_t *)base + fsize };
    char magic[4];
    if (qr_b(&r, magic, 4) != 0 || memcmp(magic, "GGUF", 4) != 0) return -1;
    (void)qr_u32(&r); /* ver */
    uint64_t nt = qr_u64(&r);
    uint64_t nkv = qr_u64(&r);
    uint64_t align = 32;

    for (uint64_t i = 0; i < nkv; i++) {
        const char *k = NULL; uint32_t klen = 0;
        if (qr_str(&r, &k, &klen) != 0) return -1;
        uint32_t vt = qr_u32(&r);

        if (klen == 17 && memcmp(k, "general.alignment", 17) == 0 && vt == 4) {
            align = qr_u32(&r);
        } else if (si == 0 && klen == 24 && memcmp(k, "qwen4exp.ple.eos_token_id", 24) == 0) {
            mf->ple_eos = qr_u32(&r);
        } else if (si == 0 && klen == 25 && memcmp(k, "qwen4exp.ple.eos_token_id", 25) == 0 && vt == 4) {
            mf->ple_eos = qr_u32(&r);
        } else if (si == 0 && klen == 23 && memcmp(k, "qwen4exp.ple.ngram_size", 23) == 0 && vt == 4) {
            mf->ple_ngram = qr_u32(&r);
        } else if (si == 0 && klen == 28 && memcmp(k, "qwen4exp.ple.heads_per_ngram", 28) == 0 && vt == 4) {
            mf->ple_per_gram = qr_u32(&r);
        } else if (si == 0 && klen == 30 && memcmp(k, "qwen4exp.ple.layer_multipliers", 30) == 0 && vt == 9) {
            (void)qr_u32(&r); uint64_t cnt = qr_u64(&r);
            for (uint64_t j = 0; j < cnt; j++) { uint64_t v = qr_u64(&r); if (j < 4) mf->ple_mult[j] = v; }
        } else if (si == 0 && klen == 25 && memcmp(k, "qwen4exp.ple.head_offsets", 25) == 0 && vt == 9) {
            (void)qr_u32(&r); uint64_t cnt = qr_u64(&r);
            for (uint64_t j = 0; j < cnt; j++) { uint64_t v = qr_u64(&r); if (j < 16) mf->ple_off[j] = v; }
        } else if (si == 0 && klen == 29 && memcmp(k, "qwen4exp.ple.head_vocab_sizes", 29) == 0 && vt == 9) {
            (void)qr_u32(&r); uint64_t cnt = qr_u64(&r);
            for (uint64_t j = 0; j < cnt; j++) { uint64_t v = qr_u64(&r); if (j < 16) mf->ple_vsz[j] = v; }
        } else {
            if (qr_skip(&r, vt) != 0) return -1;
        }
    }

    if (mf->n_tensors + nt > mf->cap_tensors) {
        mf->cap_tensors = mf->n_tensors + nt + 64;
        mf->tensors = realloc(mf->tensors, mf->cap_tensors * sizeof(q4_tinfo_t));
    }
    for (uint64_t i = 0; i < nt; i++) {
        const char *name = NULL; uint32_t nlen = 0;
        if (qr_str(&r, &name, &nlen) != 0) return -1;
        uint32_t nd = qr_u32(&r);
        uint64_t ne = 1;
        for (uint32_t d = 0; d < nd; d++) ne *= qr_u64(&r);
        uint32_t gt = qr_u32(&r);
        uint64_t off = qr_u64(&r);

        q4_tinfo_t *ti = &mf->tensors[mf->n_tensors++];
        ti->name = malloc(nlen + 1);
        memcpy(ti->name, name, nlen);
        ti->name[nlen] = '\0';
        ti->shard_idx = si;
        ti->ggml_type = gt;
        ti->offset = off;
        ti->nbytes = ggml_type_bytes(gt, ne);
    }

    size_t hend = (size_t)(r.p - (const uint8_t *)base);
    mf->shards[si].data_offset = (hend + align - 1) & ~(size_t)(align - 1);
    return 0;
}

static const q4_tinfo_t *q4_find(const q4_model_files_t *mf, const char *name)
{
    for (size_t i = 0; i < mf->n_tensors; i++) {
        if (strcmp(mf->tensors[i].name, name) == 0) return &mf->tensors[i];
    }
    return NULL;
}

typedef struct { uint64_t a, b; } q4_range_t;
static int q4_cmp_range(const void *p1, const void *p2) {
    const q4_range_t *r1 = (const q4_range_t *)p1;
    const q4_range_t *r2 = (const q4_range_t *)p2;
    if (r1->a < r2->a) return -1;
    if (r1->a > r2->a) return 1;
    return 0;
}

/* Build tight, non-overlapping zero-copy Metal windows per shard (excluding CPU-only PLE) */
static int q4_init_metal_windows(id<MTLDevice> dev, q4_model_files_t *mf)
{
    uint64_t page = (uint64_t)getpagesize();
    uint64_t max_win = (uint64_t)[dev maxBufferLength];
    max_win &= ~(page - 1);
    uint64_t total_gpu_bytes = 0;

    for (int s = 0; s < mf->n_shards; s++) {
        q4_shard_t *sh = &mf->shards[s];
        q4_range_t *ranges = calloc(mf->n_tensors + 1, sizeof(q4_range_t));
        size_t nr = 0;
        for (size_t i = 0; i < mf->n_tensors; i++) {
            const q4_tinfo_t *ti = &mf->tensors[i];
            if (ti->shard_idx != s) continue;
            if (strcmp(ti->name, "per_layer_token_embd.weight") == 0) continue;
            uint64_t a = sh->data_offset + ti->offset;
            uint64_t b = a + ti->nbytes;
            ranges[nr].a = a;
            ranges[nr].b = b;
            nr++;
        }
        if (nr == 0) { free(ranges); continue; }
        qsort(ranges, nr, sizeof(q4_range_t), q4_cmp_range);

        q4_range_t segs[Q4_MAX_WINDOWS];
        int nseg = 0;
        for (size_t i = 0; i < nr; i++) {
            uint64_t ra = ranges[i].a;
            uint64_t rb = ranges[i].b;
            if (nseg == 0) {
                segs[nseg++] = (q4_range_t){ ra, rb };
            } else {
                uint64_t cur_st = segs[nseg - 1].a & ~(page - 1);
                uint64_t new_en = ((rb > segs[nseg - 1].b ? rb : segs[nseg - 1].b) + page - 1) & ~(page - 1);
                if (ra <= segs[nseg - 1].b + (64ULL << 20) && (new_en - cur_st) <= max_win) {
                    if (rb > segs[nseg - 1].b) segs[nseg - 1].b = rb;
                } else {
                    if (nseg >= Q4_MAX_WINDOWS) { free(ranges); return -1; }
                    segs[nseg++] = (q4_range_t){ ra, rb };
                }
            }
        }
        free(ranges);

        uint64_t file_aligned = (sh->mmap_size + page - 1) & ~(page - 1);
        for (int k = 0; k < nseg; k++) {
            uint64_t st = segs[k].a & ~(page - 1);
            uint64_t en = (segs[k].b + page - 1) & ~(page - 1);
            if (en > file_aligned) en = file_aligned;
            uint64_t len = en - st;
            id<MTLBuffer> mb = [dev newBufferWithBytesNoCopy:(uint8_t *)sh->mmap_base + st
                                                      length:(NSUInteger)len
                                                     options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                 deallocator:nil];
            if (!mb) {
                fprintf(stderr, "qwen4: window alloc failed shard=%d st=%llu len=%llu (max=%llu)\n",
                        s, (unsigned long long)st, (unsigned long long)len, (unsigned long long)max_win);
                return -1;
            }
            int idx = sh->n_windows++;
            sh->win_start[idx] = st;
            sh->win_len[idx]   = len;
            sh->win_buf[idx]   = mb;
            total_gpu_bytes += len;
        }
    }
    fprintf(stderr, "qwen4: mapped %.2f GB GPU weights across %d Metal windows (PLE 11.52 GB kept CPU-only)\n",
            (double)total_gpu_bytes / 1e9,
            mf->shards[0].n_windows + mf->shards[1].n_windows + mf->shards[2].n_windows);
    return 0;
}

/* Zero-copy slice into pre-built page-aligned Metal window covering [start, end) */
static q4_slice_t q4_bind(id<MTLDevice> dev, q4_model_files_t *mf, const char *name)
{
    (void)dev;
    q4_slice_t s = { nil, 0, 0, NULL };
    const q4_tinfo_t *ti = q4_find(mf, name);
    if (!ti) {
        fprintf(stderr, "qwen4: missing tensor %s\n", name);
        return s;
    }
    q4_shard_t *sh = &mf->shards[ti->shard_idx];
    uint64_t abs_start = sh->data_offset + ti->offset;
    uint64_t abs_end   = abs_start + ti->nbytes;
    s.ggml_type = ti->ggml_type;
    s.cpu_ptr   = (const uint8_t *)sh->mmap_base + abs_start;

    for (int w = 0; w < sh->n_windows; w++) {
        if (abs_start >= sh->win_start[w] && abs_end <= sh->win_start[w] + sh->win_len[w]) {
            s.buf = sh->win_buf[w];
            s.off = (NSUInteger)(abs_start - sh->win_start[w]);
            return s;
        }
    }
    fprintf(stderr, "qwen4: tensor %s not covered by any Metal window!\n", name);
    return s;
}

static const int8_t KVALUES_IQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

/* Gather 16 x 128 = 2048 floats from IQ4_NL (type 20) per_layer_token_embd (72 bytes/row) */
static void ple_gather_iq4nl_cpu(const q4_model_files_t *mf, const uint8_t *ple_base,
                                 const int32_t *hist, size_t len, float *dst)
{
    int n_gram = (int)mf->ple_ngram;
    int per_gram = (int)mf->ple_per_gram;
    int64_t eos = (int64_t)mf->ple_eos;
    int64_t ctx[4] = { eos, eos, eos, eos };
    ctx[0] = hist[len - 1];
    for (int k = 1; k < n_gram; k++) {
        ctx[k] = (len > (size_t)k) ? (int64_t)hist[len - 1 - k] : eos;
    }
    for (int ng = 0; ng < n_gram - 1; ng++) {
        int order = ng + 2;
        for (int h = 0; h < per_gram; h++) {
            int hi = ng * per_gram + h;
            uint64_t acc = 0;
            for (int k = 0; k < order; k++) acc ^= (uint64_t)ctx[k] * mf->ple_mult[k];
            uint64_t row = mf->ple_off[hi] + (acc % mf->ple_vsz[hi]);
            const uint8_t *rptr = ple_base + row * 72; /* 4 blocks * 18 bytes */
            float *out = dst + hi * 128;
            for (int b = 0; b < 4; b++) {
                const uint8_t *bp = rptr + b * 18;
                uint16_t dh;
                memcpy(&dh, bp, 2);
                float d = ai_fp16_to_f32(dh);
                const uint8_t *qs = bp + 2;
                for (int j = 0; j < 16; j++) {
                    out[b * 32 + j]      = (float)KVALUES_IQ4NL[qs[j] & 0x0Fu] * d;
                    out[b * 32 + j + 16] = (float)KVALUES_IQ4NL[qs[j] >> 4]    * d;
                }
            }
        }
    }
}

typedef struct {
    int is_gdn;
    q4_slice_t hc_attn_norm, hc_attn_down, hc_attn_up;
    q4_slice_t hc_ffn_norm, hc_ffn_down, hc_ffn_up;
    q4_slice_t attn_qkv_gate, ssm_beta_alpha, ssm_dt, ssm_a, ssm_conv1d, ssm_norm, ssm_out;
    q4_slice_t attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    q4_slice_t ffn_gate_inp, ffn_gate_inp_shexp;
    q4_slice_t ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    q4_slice_t ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
} q4_layer_t;

static id<MTLComputePipelineState> q4_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) { fprintf(stderr, "qwen4: missing kernel %s\n", [name UTF8String]); return nil; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) fprintf(stderr, "qwen4: pso %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
    return p;
}

static id<MTLBuffer> q4_alloc(id<MTLDevice> dev, size_t n) {
    id<MTLBuffer> b = [dev newBufferWithLength:(n ? n : 16)
                                       options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
    if (b) memset([b contents], 0, n ? n : 16);
    return b;
}

static uint16_t q4_f32_to_fp16(float x) {
    __fp16 h = (__fp16)x;
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

/* Quantize BF16 tensor [n_elems] -> native 34-byte Q8_0 blocks in parallel on CPU (64 coarse chunks) */
static void q4_bf16_to_q8(const uint16_t *src, uint8_t *dst, size_t n_elems)
{
    size_t n_blocks = n_elems / 32;
    const size_t n_chunks = 64;
    const size_t per = (n_blocks + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t beg = c * per;
        size_t end = beg + per;
        if (end > n_blocks) end = n_blocks;
        for (size_t b = beg; b < end; b++) {
            const uint16_t *in = src + b * 32;
            float vals[32];
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) {
                uint32_t u = ((uint32_t)in[i]) << 16;
                float v;
                memcpy(&v, &u, 4);
                vals[i] = v;
                float av = fabsf(v);
                if (av > amax) amax = av;
            }
            float d = amax / 127.0f;
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t *out = dst + b * 34;
            uint16_t dh = q4_f32_to_fp16(d);
            memcpy(out, &dh, 2);
            int8_t *qs = (int8_t *)(out + 2);
            for (int i = 0; i < 32; i++) {
                int q = (int)lrintf(vals[i] * id);
                if (q > 127) q = 127;
                else if (q < -127) q = -127;
                qs[i] = (int8_t)q;
            }
        }
    });
}

static id<MTLComputePipelineState> q4_pso_nt(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, uint32_t nt) {
    NSError *err = nil;
    MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&nt type:MTLDataTypeUInt atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) {
        fprintf(stderr, "qwen4: missing specialized kernel %s(nt=%u): %s\n",
                [name UTF8String], nt, err ? [[err localizedDescription] UTF8String] : "");
        return nil;
    }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) fprintf(stderr, "qwen4: pso %s(nt=%u) failed: %s\n", [name UTF8String], nt, [[err localizedDescription] UTF8String]);
    return p;
}

typedef struct {
    q4_slice_t attn_norm, attn_conv_proj, attn_conv_base;
    q4_slice_t attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    q4_slice_t ffn_norm, ffn_conv_proj, ffn_conv_base;
    q4_slice_t ffn_gate, ffn_up, ffn_down;
} q4_df_layer_t;

static void q4_dequant_q8_row256(const uint8_t *base, int32_t row, float *dst)
{
    const uint8_t *rp = base + (size_t)row * (8 * 34);
    for (int b = 0; b < 8; b++) {
        uint16_t dh;
        memcpy(&dh, rp + b * 34, 2);
        float d = ai_fp16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(rp + b * 34 + 2);
        for (int j = 0; j < 32; j++) dst[b * 32 + j] = (float)qs[j] * d;
    }
}

/* Quantize Q8_0 [n_blocks * 32] -> Q4_0 [n_blocks * 18B] in parallel on CPU (64 coarse chunks -> ~40ms!) */
static void q4_q8_to_q4_0(const uint8_t *src_q8, uint8_t *dst_q4, size_t n_blocks)
{
    const size_t n_chunks = 64;
    const size_t per = (n_blocks + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t beg = c * per;
        size_t end = beg + per;
        if (end > n_blocks) end = n_blocks;
        for (size_t b = beg; b < end; b++) {
            const uint8_t *in = src_q8 + b * 34;
            uint16_t dh;
            memcpy(&dh, in, 2);
            float d8 = ai_fp16_to_f32(dh);
            const int8_t *qs8 = (const int8_t *)(in + 2);
            int amax_i = 0;
            for (int i = 0; i < 32; i++) {
                int v = qs8[i] < 0 ? -qs8[i] : qs8[i];
                if (v > amax_i) amax_i = v;
            }
            float d4 = (d8 * (float)amax_i) / 7.5f;
            float inv = (d4 > 0.0f) ? (d8 / d4) : 0.0f;
            uint8_t *out = dst_q4 + b * 18;
            uint16_t d4h = q4_f32_to_fp16(d4);
            memcpy(out, &d4h, 2);
            uint8_t *qs4 = out + 2;
            for (int i = 0; i < 16; i++) {
                int q0 = (int)lrintf((float)qs8[i]      * inv) + 8;
                int q1 = (int)lrintf((float)qs8[i + 16] * inv) + 8;
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                qs4[i] = (uint8_t)(q0 | (q1 << 4));
            }
        }
    });
}

static int q4_run_dflash(
    id<MTLDevice> dev, id<MTLCommandQueue> queue,
    const q4_model_files_t *mf, const ai_tokenizer_t *tok,
    const char *spec_shader_path, const char *draft_path, int n_draft_in,
    const int32_t *prompt_ids, size_t n_prompt, int max_new,
    const uint8_t *ple_cpu_base,
    q4_slice_t tok_embd, q4_slice_t out_weight,
    q4_slice_t out_hc_norm, q4_slice_t out_hc_down, q4_slice_t out_hc_up,
    q4_slice_t ple_key, q4_slice_t ple_val, q4_slice_t ple_nk,
    q4_slice_t ple_nq, q4_slice_t ple_nc, q4_slice_t ple_conv,
    const q4_layer_t *layers, const int *gdn_idx, const int *attn_idx,
    NSArray<id<MTLBuffer>> *b_k_cache, NSArray<id<MTLBuffer>> *b_v_cache,
    double t_load_start)
{
    uint32_t n_draft = (uint32_t)(n_draft_in < 1 ? 1 : (n_draft_in > 7 ? 7 : n_draft_in));
    q4_model_files_t df_mf = {0};
    df_mf.n_shards = 1;
    if (parse_shard(&df_mf, 0, draft_path) != 0) {
        fprintf(stderr, "qwen4: failed to parse draft model %s\n", draft_path);
        return -1;
    }
    if (q4_init_metal_windows(dev, &df_mf) != 0) return -1;

    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:spec_shader_path]
                                              encoding:NSUTF8StringEncoding error:&err];
    if (!src) { fprintf(stderr, "qwen4: failed to read %s\n", spec_shader_path); return -1; }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) { opts.mathMode = MTLMathModeFast; }
    id<MTLLibrary> slib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!slib) {
        fprintf(stderr, "qwen4: spec Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
        return -1;
    }

    /* Compile specialized FC_NT=1..8 pipelines for small/fallback kernels */
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_down_nt = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_up_nt   = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_nt    = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_hc_nt = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_ba_nt      = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_router_nt  = [NSMutableArray arrayWithCapacity:9];
    [p_hc_down_nt addObject:(id)[NSNull null]];
    [p_hc_up_nt addObject:(id)[NSNull null]];
    [p_gemv_nt addObject:(id)[NSNull null]];
    [p_gemv_hc_nt addObject:(id)[NSNull null]];
    [p_ba_nt addObject:(id)[NSNull null]];
    [p_router_nt addObject:(id)[NSNull null]];
    for (uint32_t nt = 1; nt <= 8; nt++) {
        [p_hc_down_nt addObject:q4_pso_nt(dev, slib, @"q4_hc_down_q8_nt", nt)];
        [p_hc_up_nt   addObject:q4_pso_nt(dev, slib, @"q4_hc_up_pre_q8_nt", nt)];
        [p_gemv_nt    addObject:q4_pso_nt(dev, slib, @"q4_gemv_q8_nt", nt)];
        [p_gemv_hc_nt addObject:q4_pso_nt(dev, slib, @"q4_gemv_q8_hc_post_nt", nt)];
        [p_ba_nt      addObject:q4_pso_nt(dev, slib, @"q4_gdn_ba_gates_nt", nt)];
        [p_router_nt  addObject:q4_pso_nt(dev, slib, @"q4_router_gemv_nt", nt)];
    }

    /* Tensor-Core simdgroup_half8x8 -> float8x8 MMA pipelines (nt = 2..8) */
    id<MTLComputePipelineState> p_hc_norm_nt      = q4_pso(dev, slib, @"q4_hc_norm_nt");
    id<MTLComputePipelineState> p_mm_hc_down_s4   = q4_pso(dev, slib, @"q4_mm_q8_0_hc_down_split4_nt");
    id<MTLComputePipelineState> p_mm_hc_up_nt     = q4_pso(dev, slib, @"q4_mm_q8_0_hc_up_pre_nt");
    id<MTLComputePipelineState> p_mm_q8_nt4       = q4_pso(dev, slib, @"q4_mm_q8_0_nt4");
    id<MTLComputePipelineState> p_mm_q4_nt4       = q4_pso(dev, slib, @"q4_mm_q4_0_nt4");
    id<MTLComputePipelineState> p_mm_q4_swiglu    = q4_pso(dev, slib, @"q4_mm_q4_0_gate_up_swiglu_nt");
    id<MTLComputePipelineState> p_mm_q8_hc_post   = q4_pso(dev, slib, @"q4_mm_q8_0_hc_post_nt");
    id<MTLComputePipelineState> p_moe_down_par    = q4_pso(dev, slib, @"q4_moe_down_dedup_par_q8");
    id<MTLComputePipelineState> p_moe_down_red    = q4_pso(dev, slib, @"q4_moe_down_reduce_hc_post_nt");
    id<MTLComputePipelineState> p_moe_down_red_n  = q4_pso(dev, slib, @"q4_moe_down_reduce_hc_post_norm_nt");

    id<MTLComputePipelineState> p_embed_nt      = q4_pso(dev, slib, @"q4_embed_init_q8_nt");
    id<MTLComputePipelineState> p_capture_nt    = q4_pso(dev, slib, @"q4_capture_hc_mean_nt");
    id<MTLComputePipelineState> p_ple_apply_nt  = q4_pso(dev, slib, @"q4_ple_apply_nt");
    id<MTLComputePipelineState> p_conv_l2_nt    = q4_pso(dev, slib, @"q4_conv_step_l2_nt");
    id<MTLComputePipelineState> p_conv_commit   = q4_pso(dev, slib, @"q4_conv_commit_all");
    id<MTLComputePipelineState> p_gdn_wide_nt   = q4_pso(dev, slib, @"q4_gdn_step_wide_nt");
    id<MTLComputePipelineState> p_gdn_commit    = q4_pso(dev, slib, @"q4_gdn_commit_partial_all");
    id<MTLComputePipelineState> p_norm_gated_nt = q4_pso(dev, slib, @"q4_norm_gated_nt");
    id<MTLComputePipelineState> p_qk_rope_nt    = q4_pso(dev, slib, @"q4_qk_norm_rope_kv_nt");
    id<MTLComputePipelineState> p_gqa_gate_nt   = q4_pso(dev, slib, @"q4_gqa_attn_gate_nt");
    id<MTLComputePipelineState> p_router_groups = q4_pso(dev, slib, @"q4_router_topk8_groups_nt");
    id<MTLComputePipelineState> p_moe_gu_dedup  = q4_pso(dev, slib, @"q4_moe_gate_up_dedup_q8");
    id<MTLComputePipelineState> p_am_nt_s1      = q4_pso(dev, slib, @"q4_argmax_nt_s1");
    id<MTLComputePipelineState> p_am_nt_s2      = q4_pso(dev, slib, @"q4_argmax_nt_s2");

    id<MTLComputePipelineState> p_df_embed      = q4_pso(dev, slib, @"q4_df_embed_q8_nt");
    id<MTLComputePipelineState> p_rms_norm_nt   = q4_pso(dev, slib, @"q4_rms_norm_nt");
    id<MTLComputePipelineState> p_df_conv       = q4_pso(dev, slib, @"q4_df_conv_nt");
    id<MTLComputePipelineState> p_df_conv_add   = q4_pso(dev, slib, @"q4_df_conv_add_nt");
    id<MTLComputePipelineState> p_df_kv_inj     = q4_pso(dev, slib, @"q4_df_kv_inject_nt");
    id<MTLComputePipelineState> p_df_qk_rope    = q4_pso(dev, slib, @"q4_df_qk_norm_rope_nt");
    id<MTLComputePipelineState> p_df_gqa        = q4_pso(dev, slib, @"q4_df_gqa_attn_causal");
    id<MTLComputePipelineState> p_df_swiglu     = q4_pso(dev, slib, @"q4_df_swiglu_nt");
    id<MTLComputePipelineState> p_add_nt        = q4_pso(dev, slib, @"q4_add_nt");
    id<MTLComputePipelineState> p_df_top16_s1   = q4_pso(dev, slib, @"q4_df_top16_s1");
    id<MTLComputePipelineState> p_df_top16_s2   = q4_pso(dev, slib, @"q4_df_top16_s2");

    /* Bind DFlash2 weights */
    q4_slice_t df_fc         = q4_bind(dev, &df_mf, "fc.weight");
    q4_slice_t df_enc_norm   = q4_bind(dev, &df_mf, "enc.output_norm.weight");
    q4_slice_t df_out_norm   = q4_bind(dev, &df_mf, "output_norm.weight");
    q4_slice_t df_sel_hidden = q4_bind(dev, &df_mf, "selector_hidden.weight");
    const uint8_t *df_sel_prev = q4_bind(dev, &df_mf, "selector_predecessor.weight").cpu_ptr;
    const uint8_t *df_sel_next = q4_bind(dev, &df_mf, "selector_successor.weight").cpu_ptr;

    q4_df_layer_t *df_layers = calloc(5, sizeof(q4_df_layer_t));
    char nm[96];
    for (int il = 0; il < 5; il++) {
        q4_df_layer_t *D = &df_layers[il];
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight", il);       D->attn_norm      = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_conv_proj.weight", il);  D->attn_conv_proj = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_conv_base", il);         D->attn_conv_base = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", il);          D->attn_q         = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", il);          D->attn_k         = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", il);          D->attn_v         = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", il);     D->attn_q_norm    = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", il);     D->attn_k_norm    = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", il);     D->attn_output    = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight", il);        D->ffn_norm       = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_conv_proj.weight", il);   D->ffn_conv_proj  = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_conv_base", il);          D->ffn_conv_base  = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight", il);        D->ffn_gate       = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", il);          D->ffn_up         = q4_bind(dev, &df_mf, nm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", il);        D->ffn_down       = q4_bind(dev, &df_mf, nm);
    }

    /* Double-buffered GDN recurrent states + batched scratch buffers */
    id<MTLBuffer> b_gdn_conv_all     = q4_alloc(dev, (size_t)30 * 3  * 8192 * sizeof(float));
    id<MTLBuffer> b_gdn_conv_win_all = q4_alloc(dev, (size_t)30 * 11 * 8192 * sizeof(float));
    id<MTLBuffer> b_conv_out_all     = q4_alloc(dev, (size_t)30 * 8  * 8192 * sizeof(float));
    id<MTLBuffer> b_bg_all           = q4_alloc(dev, (size_t)30 * 8  * 64   * sizeof(float));
    NSArray<id<MTLBuffer>> *b_gdn_ssm = @[
        q4_alloc(dev, (size_t)30 * 32 * 128 * 128 * sizeof(float)),
        q4_alloc(dev, (size_t)30 * 32 * 128 * 128 * sizeof(float))
    ];
    id<MTLBuffer> b_ple_hist     = q4_alloc(dev, 32 * 8192 * sizeof(float));

    id<MTLBuffer> b_tok_nt       = q4_alloc(dev, 8 * sizeof(int32_t));
    id<MTLBuffer> b_ple_emb_nt   = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_ple_key_nt   = q4_alloc(dev, 8 * 8192 * sizeof(float));
    id<MTLBuffer> b_ple_val_nt   = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_res_hc_nt    = q4_alloc(dev, 8 * 8192 * sizeof(float));
    id<MTLBuffer> b_res_norm_nt  = q4_alloc(dev, 8 * 8192 * sizeof(float));
    id<MTLBuffer> b_hc_part_nt   = q4_alloc(dev, 4 * 8 * 268 * sizeof(float));
    id<MTLBuffer> b_hc_down_nt   = q4_alloc(dev, 8 * 268 * sizeof(float));
    id<MTLBuffer> b_cur_nt       = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_qkvz_nt      = q4_alloc(dev, 8 * 12288 * sizeof(float));
    id<MTLBuffer> b_gdn_raw_nt   = q4_alloc(dev, 8 * 4096 * sizeof(float));
    id<MTLBuffer> b_gdn_out_nt   = q4_alloc(dev, 8 * 4096 * sizeof(float));
    id<MTLBuffer> b_attn_q_nt    = q4_alloc(dev, 8 * 4096 * sizeof(float));
    id<MTLBuffer> b_attn_k_nt    = q4_alloc(dev, 8 * 512 * sizeof(float));
    id<MTLBuffer> b_attn_v_nt    = q4_alloc(dev, 8 * 512 * sizeof(float));
    id<MTLBuffer> b_attn_out_nt  = q4_alloc(dev, 8 * 4096 * sizeof(float));
    id<MTLBuffer> b_r_logits_nt  = q4_alloc(dev, 8 * 260 * sizeof(float));
    id<MTLBuffer> b_top_ids_nt   = q4_alloc(dev, 8 * 8 * sizeof(int32_t));
    id<MTLBuffer> b_top_w_nt     = q4_alloc(dev, 8 * 9 * sizeof(float));
    id<MTLBuffer> b_moe_n_uniq   = q4_alloc(dev, 16);
    id<MTLBuffer> b_moe_u_exp    = q4_alloc(dev, 65 * sizeof(int32_t));
    id<MTLBuffer> b_moe_u_mask   = q4_alloc(dev, 65 * sizeof(uint32_t));
    id<MTLBuffer> b_moe_u_slot   = q4_alloc(dev, 65 * 8 * sizeof(uint32_t));
    id<MTLBuffer> b_moe_act_nt   = q4_alloc(dev, 8 * 9 * 512 * sizeof(float));
    id<MTLBuffer> b_moe_down_buf = q4_alloc(dev, 8 * 9 * 2048 * sizeof(float));
    id<MTLBuffer> b_logits_nt    = q4_alloc(dev, 8 * 248320 * sizeof(float));
    id<MTLBuffer> b_am_vals_nt   = q4_alloc(dev, 8 * 32 * sizeof(float));
    id<MTLBuffer> b_am_idxs_nt   = q4_alloc(dev, 8 * 32 * sizeof(int32_t));
    id<MTLBuffer> b_argmax_nt    = q4_alloc(dev, 8 * sizeof(int32_t));
    id<MTLBuffer> b_target_feats = q4_alloc(dev, 8 * 10240 * sizeof(float));

    /* DFlash2 KV cache & scratch */
    NSMutableArray<id<MTLBuffer>> *b_df_k_cache = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLBuffer>> *b_df_v_cache = [NSMutableArray arrayWithCapacity:5];
    for (int il = 0; il < 5; il++) {
        [b_df_k_cache addObject:q4_alloc(dev, 2048 * 2 * 128 * sizeof(uint16_t))];
        [b_df_v_cache addObject:q4_alloc(dev, 2048 * 2 * 128 * sizeof(uint16_t))];
    }
    id<MTLBuffer> b_df_tok_nt     = q4_alloc(dev, 8 * sizeof(int32_t));
    id<MTLBuffer> b_df_inp_g      = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_inp_g_norm = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_inj_k      = q4_alloc(dev, 5 * 8 * 256 * sizeof(float));
    id<MTLBuffer> b_df_inj_v      = q4_alloc(dev, 5 * 8 * 256 * sizeof(float));
    id<MTLBuffer> b_df_h          = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_norm       = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_dyn        = q4_alloc(dev, 8 * 512 * sizeof(float));
    id<MTLBuffer> b_df_conv       = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_q          = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_k          = q4_alloc(dev, 8 * 256 * sizeof(float));
    id<MTLBuffer> b_df_v          = q4_alloc(dev, 8 * 256 * sizeof(float));
    id<MTLBuffer> b_df_q_rot      = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_k_rot      = q4_alloc(dev, 8 * 256 * sizeof(float));
    id<MTLBuffer> b_df_attn       = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_o          = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_ffn_g      = q4_alloc(dev, 8 * 6144 * sizeof(float));
    id<MTLBuffer> b_df_ffn_u      = q4_alloc(dev, 8 * 6144 * sizeof(float));
    id<MTLBuffer> b_df_ffn_act    = q4_alloc(dev, 8 * 6144 * sizeof(float));
    id<MTLBuffer> b_df_embd       = q4_alloc(dev, 8 * 2048 * sizeof(float));
    id<MTLBuffer> b_df_logits     = q4_alloc(dev, 8 * 248320 * sizeof(float));
    id<MTLBuffer> b_df_sel_gate   = q4_alloc(dev, 8 * 256 * sizeof(float));
    id<MTLBuffer> b_df_p_id       = q4_alloc(dev, 8 * 1024 * sizeof(int32_t));
    id<MTLBuffer> b_df_p_v        = q4_alloc(dev, 8 * 1024 * sizeof(float));
    id<MTLBuffer> b_df_top_id     = q4_alloc(dev, 8 * 16 * sizeof(int32_t));
    id<MTLBuffer> b_df_top_v      = q4_alloc(dev, 8 * 16 * sizeof(float));

    /* Quantize DFlash2 draft-only weights (5 layers + fc + draft LM head) to Q4_0 in RAM (~50 ms total!).
       Target verify stays 100.00% native Q8_0 -> mathematically lossless Q8_0 output! */
    const size_t lm_blocks = (size_t)248320 * (2048 / 32);
    id<MTLBuffer> b_df_lm_q4 = q4_alloc(dev, lm_blocks * 18);
    q4_q8_to_q4_0(out_weight.cpu_ptr, (uint8_t *)[b_df_lm_q4 contents], lm_blocks);

    /* Pack all 5 DFlash2 Q8_0 matrices + fc.weight into one contiguous Q4_0 buffer (~208 MB) */
    const size_t fc_blks   = (size_t)10240 * 2048 / 32;
    const size_t l_blks    = ((size_t)2048*512 + 2048*2048 + 2048*256 + 2048*256 + 2048*2048
                            + 2048*512 + 2048*6144 + 2048*6144 + 6144*2048) / 32;
    const size_t sh_blks   = (size_t)2048 * 256 / 32;
    id<MTLBuffer> b_df_w_q4 = q4_alloc(dev, (fc_blks + 5 * l_blks + sh_blks) * 18);
    uint8_t *dfq4_ptr = (uint8_t *)[b_df_w_q4 contents];
    __block size_t dfq4_off = 0;
    void (^conv_df_q4)(q4_slice_t *, size_t) = ^(q4_slice_t *sl, size_t n_elems) {
        size_t nb = n_elems / 32;
        q4_q8_to_q4_0(sl->cpu_ptr, dfq4_ptr + dfq4_off, nb);
        sl->buf = b_df_w_q4; sl->off = dfq4_off; sl->ggml_type = 2; /* Q4_0 */
        dfq4_off += nb * 18;
    };
    conv_df_q4(&df_fc, (size_t)10240 * 2048);
    conv_df_q4(&df_sel_hidden, (size_t)2048 * 256);
    for (int il = 0; il < 5; il++) {
        q4_df_layer_t *D = &df_layers[il];
        conv_df_q4(&D->attn_conv_proj, (size_t)2048 * 512);
        conv_df_q4(&D->attn_q,         (size_t)2048 * 2048);
        conv_df_q4(&D->attn_k,         (size_t)2048 * 256);
        conv_df_q4(&D->attn_v,         (size_t)2048 * 256);
        conv_df_q4(&D->attn_output,    (size_t)2048 * 2048);
        conv_df_q4(&D->ffn_conv_proj,  (size_t)2048 * 512);
        conv_df_q4(&D->ffn_gate,       (size_t)2048 * 6144);
        conv_df_q4(&D->ffn_up,         (size_t)2048 * 6144);
        conv_df_q4(&D->ffn_down,       (size_t)6144 * 2048);
    }

    double t_load = q4_now_sec() - t_load_start;
    fprintf(stderr, "Loaded Qwen4-35B-A3B-Q8_0 + DFlash2-Q8_0 (n_draft=%u) in %.3fs | GPU: %s\n",
            n_draft, t_load, [[dev name] UTF8String]);
    fprintf(stderr, "Prompt tokens: %zu | Max new: %d\n", n_prompt, max_new);

    int32_t *hist = calloc(Q4_MAX_SEQ + 32, sizeof(int32_t));
    __block uint32_t pos = 0;
    __block int ssm_cur = 0;
    __block double verify_gpu_sec = 0.0, draft_gpu_sec = 0.0, ple_sec = 0.0;

    /* Helper: encode batched Q8_0 or Q4_0 GEMM (Tensor-Core MMA for nt>=2 & n>=256) */
    void (^enc_gemv)(id<MTLComputeCommandEncoder>, q4_slice_t, id<MTLBuffer>, NSUInteger, id<MTLBuffer>, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> dst, uint32_t k, uint32_t n, uint32_t nt) {
            if (w.ggml_type == 2) {
                uint32_t cfg[3] = {k, n, nt};
                [enc setComputePipelineState:p_mm_q4_nt4];
                [enc setBytes:cfg length:12 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:xoff atIndex:2];
                [enc setBuffer:dst offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (nt >= 2 && (k % 64 == 0) && n >= 256) {
                uint32_t cfg[3] = {k, n, nt};
                [enc setComputePipelineState:p_mm_q8_nt4];
                [enc setBytes:cfg length:12 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:xoff atIndex:2];
                [enc setBuffer:dst offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t cfg[2] = {k, n};
                [enc setComputePipelineState:p_gemv_nt[nt]];
                [enc setBytes:cfg length:8 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:xoff atIndex:2];
                [enc setBuffer:dst offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 7) / 8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        };

    /* Helper: encode batched HC Down + Up Pre-Mix (skip_norm=1 when previous fused MoE reduce already wrote b_res_norm_nt!) */
    void (^enc_hc_nt)(id<MTLComputeCommandEncoder>, q4_slice_t, q4_slice_t, q4_slice_t, uint32_t, uint32_t, int) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w_norm, q4_slice_t w_down, q4_slice_t w_up, uint32_t n_rows, uint32_t nt, int skip_norm) {
            if (nt >= 2) {
                if (!skip_norm) {
                    [enc setComputePipelineState:p_hc_norm_nt];
                    [enc setBytes:&n_rows length:4 atIndex:0];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                    [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                    [enc setBuffer:b_res_norm_nt offset:0 atIndex:3];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                uint32_t dcfg[3] = {n_rows, 256, nt};
                [enc setComputePipelineState:p_mm_hc_down_s4];
                [enc setBytes:dcfg length:12 atIndex:0];
                [enc setBuffer:w_down.buf offset:w_down.off atIndex:1];
                [enc setBuffer:b_res_norm_nt offset:0 atIndex:2];
                [enc setBuffer:b_hc_part_nt offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7) / 8, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t ucfg[2] = {n_rows, nt};
                [enc setComputePipelineState:p_mm_hc_up_nt];
                [enc setBytes:ucfg length:8 atIndex:0];
                [enc setBuffer:b_res_norm_nt offset:0 atIndex:1];
                [enc setBuffer:b_hc_part_nt offset:0 atIndex:2];
                [enc setBuffer:w_up.buf offset:w_up.off atIndex:3];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:4];
                [enc setBuffer:b_cur_nt offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                uint32_t hd_cfg[3] = {2048, n_rows, 256};
                [enc setComputePipelineState:p_hc_down_nt[nt]];
                [enc setBytes:hd_cfg length:12 atIndex:0];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                [enc setBuffer:w_down.buf offset:w_down.off atIndex:3];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t hu_cfg[2] = {2048, n_rows};
                [enc setComputePipelineState:p_hc_up_nt[nt]];
                [enc setBytes:hu_cfg length:8 atIndex:0];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                [enc setBuffer:w_up.buf offset:w_up.off atIndex:4];
                [enc setBuffer:b_cur_nt offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        };

    /* Helper: encode batched Q8_0 GEMM + HC Post Residual */
    void (^enc_gemv_hc_post)(id<MTLComputeCommandEncoder>, q4_slice_t, id<MTLBuffer>, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w, id<MTLBuffer> x, uint32_t k, uint32_t n, uint32_t nt) {
            if (nt >= 2) {
                uint32_t ocfg[4] = {k, n, nt, 256};
                [enc setComputePipelineState:p_mm_q8_hc_post];
                [enc setBytes:ocfg length:16 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:0 atIndex:2];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t ocfg[3] = {k, n, 256};
                [enc setComputePipelineState:p_gemv_hc_nt[nt]];
                [enc setBytes:ocfg length:12 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:0 atIndex:2];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        };

    /* Encode 40-layer batched target verification (can be pre-encoded while GPU runs draft!) */
    id<MTLCommandBuffer> (^encode_verify_nt)(uint32_t, uint32_t, int, int, int) =
        ^id<MTLCommandBuffer>(uint32_t pos0, uint32_t nt, int cur_ssm, int compute_logits, int capture_feats) {
            int nxt_ssm = cur_ssm ^ 1;
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            [enc setComputePipelineState:p_embed_nt];
            [enc setBuffer:b_tok_nt offset:0 atIndex:0];
            [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:1];
            [enc setBuffer:b_res_hc_nt offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (int l = 0; l < 40; l++) {
                if (capture_feats && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36)) {
                    uint32_t tap = (uint32_t)((l - 20) / 4);
                    [enc setComputePipelineState:p_capture_nt];
                    [enc setBytes:&tap length:4 atIndex:0];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                    [enc setBuffer:b_target_feats offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                if (l == 1) {
                    enc_gemv(enc, ple_key, b_ple_emb_nt, 0, b_ple_key_nt, 2048, 8192, nt);
                    enc_gemv(enc, ple_val, b_ple_emb_nt, 0, b_ple_val_nt, 2048, 2048, nt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t pcfg[2] = {pos0, nt};
                    [enc setComputePipelineState:p_ple_apply_nt];
                    [enc setBytes:pcfg length:8 atIndex:0];
                    [enc setBuffer:b_ple_key_nt offset:0 atIndex:1];
                    [enc setBuffer:b_ple_val_nt offset:0 atIndex:2];
                    [enc setBuffer:ple_nk.buf offset:ple_nk.off atIndex:3];
                    [enc setBuffer:ple_nq.buf offset:ple_nq.off atIndex:4];
                    [enc setBuffer:ple_nc.buf offset:ple_nc.off atIndex:5];
                    [enc setBuffer:ple_conv.buf offset:ple_conv.off atIndex:6];
                    [enc setBuffer:b_ple_hist offset:0 atIndex:7];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                const q4_layer_t *L = &layers[l];
                /* Layer 0 needs fresh norm; layer 1 was modified by PLE; layers 2..39 ALREADY have fused norm from previous MoE reduce! */
                int skip_attn_norm = (nt >= 2 && l >= 2);
                enc_hc_nt(enc, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, 260, nt, skip_attn_norm);

                if (L->is_gdn) {
                    int gi = gdn_idx[l];
                    NSUInteger conv_off = (NSUInteger)gi * 3  * 8192 * 4;
                    NSUInteger cwin_off = (NSUInteger)gi * 11 * 8192 * 4;
                    NSUInteger cout_off = (NSUInteger)gi * 8  * 8192 * 4;
                    NSUInteger bg_off   = (NSUInteger)gi * 8  * 64   * 4;
                    NSUInteger ssm_off  = (NSUInteger)gi * 32 * 128 * 128 * 4;

                    enc_gemv(enc, L->attn_qkv_gate, b_cur_nt, 0, b_qkvz_nt, 2048, 12288, nt);

                    [enc setComputePipelineState:p_ba_nt[nt]];
                    [enc setBuffer:L->ssm_beta_alpha.buf offset:L->ssm_beta_alpha.off atIndex:0];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:1];
                    [enc setBuffer:L->ssm_dt.buf offset:L->ssm_dt.off atIndex:2];
                    [enc setBuffer:L->ssm_a.buf offset:L->ssm_a.off atIndex:3];
                    [enc setBuffer:b_bg_all offset:bg_off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_conv_l2_nt];
                    [enc setBytes:&nt length:4 atIndex:0];
                    [enc setBuffer:b_qkvz_nt offset:0 atIndex:1];
                    [enc setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                    [enc setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                    [enc setBuffer:b_gdn_conv_win_all offset:cwin_off atIndex:4];
                    [enc setBuffer:b_conv_out_all offset:cout_off atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_gdn_wide_nt];
                    [enc setBytes:&nt length:4 atIndex:0];
                    [enc setBuffer:b_conv_out_all offset:cout_off atIndex:1];
                    [enc setBuffer:b_bg_all offset:bg_off atIndex:2];
                    [enc setBuffer:b_gdn_ssm[cur_ssm] offset:ssm_off atIndex:3];
                    [enc setBuffer:b_gdn_ssm[nxt_ssm] offset:ssm_off atIndex:4];
                    [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_norm_gated_nt];
                    [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:0];
                    [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:1];
                    [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                    [enc setBuffer:b_gdn_out_nt offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, nt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    enc_gemv_hc_post(enc, L->ssm_out, b_gdn_out_nt, 4096, 2048, nt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    int ai = attn_idx[l];
                    enc_gemv(enc, L->attn_q, b_cur_nt, 0, b_qkvz_nt, 2048, 8192, nt);
                    enc_gemv(enc, L->attn_k, b_cur_nt, 0, b_attn_k_nt, 2048, 512, nt);
                    enc_gemv(enc, L->attn_v, b_cur_nt, 0, b_attn_v_nt, 2048, 512, nt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_qk_rope_nt];
                    [enc setBytes:&pos0 length:4 atIndex:0];
                    [enc setBuffer:b_qkvz_nt offset:0 atIndex:1];
                    [enc setBuffer:b_attn_k_nt offset:0 atIndex:2];
                    [enc setBuffer:b_attn_v_nt offset:0 atIndex:3];
                    [enc setBuffer:L->attn_q_norm.buf offset:L->attn_q_norm.off atIndex:4];
                    [enc setBuffer:L->attn_k_norm.buf offset:L->attn_k_norm.off atIndex:5];
                    [enc setBuffer:b_attn_q_nt offset:0 atIndex:6];
                    [enc setBuffer:b_k_cache[ai] offset:0 atIndex:7];
                    [enc setBuffer:b_v_cache[ai] offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(18, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_gqa_gate_nt];
                    [enc setBytes:&pos0 length:4 atIndex:0];
                    [enc setBuffer:b_attn_q_nt offset:0 atIndex:1];
                    [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                    [enc setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                    [enc setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                    [enc setBuffer:b_attn_out_nt offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    enc_gemv_hc_post(enc, L->attn_output, b_attn_out_nt, 4096, 2048, nt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                /* HC FFN (Q8_0 MMA) */
                enc_hc_nt(enc, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, 260, nt, 0);

                /* Deduplicated Unique-Expert MoE */
                [enc setComputePipelineState:p_router_nt[nt]];
                [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:0];
                [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:1];
                [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                [enc setBuffer:b_r_logits_nt offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_router_groups];
                [enc setBytes:&nt length:4 atIndex:0];
                [enc setBuffer:b_r_logits_nt offset:0 atIndex:1];
                [enc setBuffer:b_top_ids_nt offset:0 atIndex:2];
                [enc setBuffer:b_top_w_nt offset:0 atIndex:3];
                [enc setBuffer:b_moe_n_uniq offset:0 atIndex:4];
                [enc setBuffer:b_moe_u_exp offset:0 atIndex:5];
                [enc setBuffer:b_moe_u_mask offset:0 atIndex:6];
                [enc setBuffer:b_moe_u_slot offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_moe_gu_dedup];
                [enc setBuffer:L->ffn_gate_exps.buf offset:L->ffn_gate_exps.off atIndex:0];
                [enc setBuffer:L->ffn_up_exps.buf offset:L->ffn_up_exps.off atIndex:1];
                [enc setBuffer:L->ffn_gate_shexp.buf offset:L->ffn_gate_shexp.off atIndex:2];
                [enc setBuffer:L->ffn_up_shexp.buf offset:L->ffn_up_shexp.off atIndex:3];
                [enc setBuffer:b_cur_nt offset:0 atIndex:4];
                [enc setBuffer:b_moe_n_uniq offset:0 atIndex:5];
                [enc setBuffer:b_moe_u_exp offset:0 atIndex:6];
                [enc setBuffer:b_moe_u_mask offset:0 atIndex:7];
                [enc setBuffer:b_moe_u_slot offset:0 atIndex:8];
                [enc setBuffer:b_moe_act_nt offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(32, nt * 8 + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_moe_down_par];
                [enc setBuffer:L->ffn_down_exps.buf offset:L->ffn_down_exps.off atIndex:0];
                [enc setBuffer:L->ffn_down_shexp.buf offset:L->ffn_down_shexp.off atIndex:1];
                [enc setBuffer:b_moe_act_nt offset:0 atIndex:2];
                [enc setBuffer:b_moe_n_uniq offset:0 atIndex:3];
                [enc setBuffer:b_moe_u_exp offset:0 atIndex:4];
                [enc setBuffer:b_moe_u_mask offset:0 atIndex:5];
                [enc setBuffer:b_moe_u_slot offset:0 atIndex:6];
                [enc setBuffer:b_top_w_nt offset:0 atIndex:7];
                [enc setBuffer:b_moe_down_buf offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(128, nt * 8 + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (nt >= 2 && (l >= 1)) {
                    /* Fuse MoE reduce + HC post + NEXT layer's HC norm (eliminates 39 hc_norm dispatches + barriers!) */
                    q4_slice_t next_wn = (l < 39) ? layers[l + 1].hc_attn_norm : out_hc_norm;
                    uint32_t next_nr = (l < 39) ? 260 : 256;
                    [enc setComputePipelineState:p_moe_down_red_n];
                    [enc setBytes:&next_nr length:4 atIndex:0];
                    [enc setBuffer:b_moe_down_buf offset:0 atIndex:1];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                    [enc setBuffer:next_wn.buf offset:next_wn.off atIndex:3];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                    [enc setBuffer:b_res_norm_nt offset:0 atIndex:5];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_moe_down_red];
                    [enc setBuffer:b_moe_down_buf offset:0 atIndex:0];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:1];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            if (compute_logits) {
                enc_hc_nt(enc, out_hc_norm, out_hc_down, out_hc_up, 256, nt, (nt >= 2));

                enc_gemv(enc, out_weight, b_cur_nt, 0, b_logits_nt, 2048, 248320, nt);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t nv = 248320;
                [enc setComputePipelineState:p_am_nt_s1];
                [enc setBytes:&nv length:4 atIndex:0];
                [enc setBuffer:b_logits_nt offset:0 atIndex:1];
                [enc setBuffer:b_am_vals_nt offset:0 atIndex:2];
                [enc setBuffer:b_am_idxs_nt offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, nt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_am_nt_s2];
                [enc setBuffer:b_am_vals_nt offset:0 atIndex:0];
                [enc setBuffer:b_am_idxs_nt offset:0 atIndex:1];
                [enc setBuffer:b_argmax_nt offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            }

            [enc endEncoding];
            return cb;
        };

    /* Helper: encode GDN commit + DFlash2 target feature KV inject */
    void (^encode_commit_and_inject)(id<MTLComputeCommandEncoder>, uint32_t, uint32_t, uint32_t, int) =
        ^(id<MTLComputeCommandEncoder> enc, uint32_t pos0, uint32_t n_acc, uint32_t nt, int do_inject) {
            [enc setComputePipelineState:p_conv_commit];
            [enc setBytes:&n_acc length:4 atIndex:0];
            [enc setBuffer:b_gdn_conv_win_all offset:0 atIndex:1];
            [enc setBuffer:b_gdn_conv_all offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64, 30, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (n_acc == nt) {
                ssm_cur ^= 1;
            } else {
                [enc setComputePipelineState:p_gdn_commit];
                [enc setBytes:&n_acc length:4 atIndex:0];
                [enc setBuffer:b_conv_out_all offset:0 atIndex:1];
                [enc setBuffer:b_bg_all offset:0 atIndex:2];
                [enc setBuffer:b_gdn_ssm[ssm_cur] offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, 32, 30) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (do_inject) {
                enc_gemv(enc, df_fc, b_target_feats, 0, b_df_inp_g, 10240, 2048, n_acc);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_rms_norm_nt];
                [enc setBuffer:b_df_inp_g offset:0 atIndex:0];
                [enc setBuffer:df_enc_norm.buf offset:df_enc_norm.off atIndex:1];
                [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_acc, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                /* All 5 layers of DFlash2 K/V inject run IN PARALLEL (10 barriers -> 2 barriers!) */
                for (int il = 0; il < 5; il++) {
                    const q4_df_layer_t *D = &df_layers[il];
                    NSUInteger ioff = (NSUInteger)il * 8 * 256 * 4;
                    uint32_t kcfg[3] = {2048, 256, n_acc};
                    [enc setComputePipelineState:p_mm_q4_nt4];
                    [enc setBytes:kcfg length:12 atIndex:0];
                    [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                    [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                    [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                    [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                for (int il = 0; il < 5; il++) {
                    const q4_df_layer_t *D = &df_layers[il];
                    NSUInteger ioff = (NSUInteger)il * 8 * 256 * 4;
                    [enc setComputePipelineState:p_df_kv_inj];
                    [enc setBytes:&pos0 length:4 atIndex:0];
                    [enc setBuffer:b_df_inj_k offset:ioff atIndex:1];
                    [enc setBuffer:b_df_inj_v offset:ioff atIndex:2];
                    [enc setBuffer:D->attn_k_norm.buf offset:D->attn_k_norm.off atIndex:3];
                    [enc setBuffer:b_df_k_cache[il] offset:0 atIndex:4];
                    [enc setBuffer:b_df_v_cache[il] offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(2, n_acc, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        };

    /* Helper: encode 5-layer DFlash2 block-diffusion draft (B = n_draft + 1) */
    void (^encode_dflash_draft)(id<MTLComputeCommandEncoder>, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, uint32_t n_ctx_now, uint32_t B) {
            [enc setComputePipelineState:p_df_embed];
            [enc setBuffer:b_df_tok_nt offset:0 atIndex:0];
            [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:1];
            [enc setBuffer:b_df_h offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t s0 = 0, s1 = 1, dim = 2048;
            for (int il = 0; il < 5; il++) {
                const q4_df_layer_t *D = &df_layers[il];
                [enc setComputePipelineState:p_rms_norm_nt];
                [enc setBuffer:b_df_h offset:0 atIndex:0];
                [enc setBuffer:D->attn_norm.buf offset:D->attn_norm.off atIndex:1];
                [enc setBuffer:b_df_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                enc_gemv(enc, D->attn_conv_proj, b_df_norm, 0, b_df_dyn, 2048, 512, B);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_df_conv];
                [enc setBytes:&s0 length:4 atIndex:0];
                [enc setBuffer:b_df_norm offset:0 atIndex:1];
                [enc setBuffer:b_df_dyn offset:0 atIndex:2];
                [enc setBuffer:D->attn_conv_base.buf offset:D->attn_conv_base.off atIndex:3];
                [enc setBuffer:b_df_conv offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                enc_gemv(enc, D->attn_q, b_df_conv, 0, b_df_q, 2048, 2048, B);
                enc_gemv(enc, D->attn_k, b_df_conv, 0, b_df_k, 2048, 256, B);
                enc_gemv(enc, D->attn_v, b_df_conv, 0, b_df_v, 2048, 256, B);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_df_qk_rope];
                [enc setBytes:&n_ctx_now length:4 atIndex:0];
                [enc setBuffer:b_df_q offset:0 atIndex:1];
                [enc setBuffer:b_df_k offset:0 atIndex:2];
                [enc setBuffer:D->attn_q_norm.buf offset:D->attn_q_norm.off atIndex:3];
                [enc setBuffer:D->attn_k_norm.buf offset:D->attn_k_norm.off atIndex:4];
                [enc setBuffer:b_df_q_rot offset:0 atIndex:5];
                [enc setBuffer:b_df_k_rot offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(18, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_df_gqa];
                [enc setBytes:&n_ctx_now length:4 atIndex:0];
                [enc setBuffer:b_df_q_rot offset:0 atIndex:1];
                [enc setBuffer:b_df_k_cache[il] offset:0 atIndex:2];
                [enc setBuffer:b_df_v_cache[il] offset:0 atIndex:3];
                [enc setBuffer:b_df_k_rot offset:0 atIndex:4];
                [enc setBuffer:b_df_v offset:0 atIndex:5];
                [enc setBuffer:b_df_attn offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                enc_gemv(enc, D->attn_output, b_df_attn, 0, b_df_o, 2048, 2048, B);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_df_conv_add];
                [enc setBuffer:b_df_o offset:0 atIndex:0];
                [enc setBuffer:b_df_dyn offset:0 atIndex:1];
                [enc setBuffer:D->attn_conv_base.buf offset:D->attn_conv_base.off atIndex:2];
                [enc setBuffer:b_df_h offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_rms_norm_nt];
                [enc setBuffer:b_df_h offset:0 atIndex:0];
                [enc setBuffer:D->ffn_norm.buf offset:D->ffn_norm.off atIndex:1];
                [enc setBuffer:b_df_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                enc_gemv(enc, D->ffn_conv_proj, b_df_norm, 0, b_df_dyn, 2048, 512, B);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_df_conv];
                [enc setBytes:&s0 length:4 atIndex:0];
                [enc setBuffer:b_df_norm offset:0 atIndex:1];
                [enc setBuffer:b_df_dyn offset:0 atIndex:2];
                [enc setBuffer:D->ffn_conv_base.buf offset:D->ffn_conv_base.off atIndex:3];
                [enc setBuffer:b_df_conv offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                /* Fused Q4_0 MMA Gate+Up+SwiGLU (eliminates 5 barriers + ffn_g/ffn_u memory passes!) */
                uint32_t gu_cfg[3] = {2048, 6144, B};
                [enc setComputePipelineState:p_mm_q4_swiglu];
                [enc setBytes:gu_cfg length:12 atIndex:0];
                [enc setBuffer:D->ffn_gate.buf offset:D->ffn_gate.off atIndex:1];
                [enc setBuffer:D->ffn_up.buf offset:D->ffn_up.off atIndex:2];
                [enc setBuffer:b_df_conv offset:0 atIndex:3];
                [enc setBuffer:b_df_ffn_act offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((6144 + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                enc_gemv(enc, D->ffn_down, b_df_ffn_act, 0, b_df_o, 6144, 2048, B);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_df_conv_add];
                [enc setBuffer:b_df_o offset:0 atIndex:0];
                [enc setBuffer:b_df_dyn offset:0 atIndex:1];
                [enc setBuffer:D->ffn_conv_base.buf offset:D->ffn_conv_base.off atIndex:2];
                [enc setBuffer:b_df_h offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            [enc setComputePipelineState:p_rms_norm_nt];
            [enc setBuffer:b_df_h offset:0 atIndex:0];
            [enc setBuffer:df_out_norm.buf offset:df_out_norm.off atIndex:1];
            [enc setBuffer:b_df_embd offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t n_pred = B - 1;
            {
                uint32_t lm_cfg[3] = {2048, 248320, n_pred};
                [enc setComputePipelineState:p_mm_q4_nt4];
                [enc setBytes:lm_cfg length:12 atIndex:0];
                [enc setBuffer:b_df_lm_q4 offset:0 atIndex:1];
                [enc setBuffer:b_df_embd offset:2048 * 4 atIndex:2];
                [enc setBuffer:b_df_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((248320 + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            enc_gemv(enc, df_sel_hidden, b_df_embd, 2048 * 4, b_df_sel_gate, 2048, 256,    n_pred);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t nv = 248320;
            [enc setComputePipelineState:p_df_top16_s1];
            [enc setBytes:&nv length:4 atIndex:0];
            [enc setBuffer:b_df_logits offset:0 atIndex:1];
            [enc setBuffer:b_df_p_id offset:0 atIndex:2];
            [enc setBuffer:b_df_p_v offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(64, n_pred, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_df_top16_s2];
            [enc setBuffer:b_df_p_id offset:0 atIndex:0];
            [enc setBuffer:b_df_p_v offset:0 atIndex:1];
            [enc setBuffer:b_df_top_id offset:0 atIndex:2];
            [enc setBuffer:b_df_top_v offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_pred, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        };

    void (^selector_walk)(int32_t, uint32_t, int32_t *, float *) =
        ^(int32_t anchor, uint32_t nd, int32_t *out_draft, float *out_conf) {
        const int32_t *top_id = (const int32_t *)[b_df_top_id contents];
        const float   *top_v  = (const float   *)[b_df_top_v contents];
        const float   *gates  = (const float   *)[b_df_sel_gate contents];
        int32_t prev = anchor;
        float prev_vec[256], succ_vec[256], cond[256], scores[16];
        for (uint32_t t = 0; t < nd; t++) {
            q4_dequant_q8_row256(df_sel_prev, prev, prev_vec);
            const float *gt = gates + t * 256;
            for (int r = 0; r < 256; r++) cond[r] = prev_vec[r] * gt[r];
            float best_s = -1e30f;
            int32_t best_id = top_id[t * 16];
            for (int k = 0; k < 16; k++) {
                int32_t cid = top_id[t * 16 + k];
                q4_dequant_q8_row256(df_sel_next, cid, succ_vec);
                float dp = ai_dot_f32(succ_vec, cond, 256); /* ARM64 NEON assembly dot! */
                float sc = top_v[t * 16 + k] + dp;
                scores[k] = sc;
                if (sc > best_s) { best_s = sc; best_id = cid; }
            }
            if (out_conf) {
                float sum_e = 0.0f;
                for (int k = 0; k < 16; k++) sum_e += expf(scores[k] - best_s);
                out_conf[t] = 1.0f / sum_e;
            }
            out_draft[t] = best_id;
            prev = best_id;
        }
    };

    /* Lossless D-cut: choose r* in [0..max_r] maximizing U(r) / (t_draft + t_verify(r)) */
    const int use_dcut = (getenv("MLXASM_NO_DCUT") == NULL);
    static const double est_verify_ms[8] = { 9.2, 13.6, 14.8, 15.8, 16.8, 17.8, 18.7, 19.6 };
    const double est_draft_ms = 2.4;
    uint32_t (^pick_dcut_r)(const float *, uint32_t) = ^uint32_t(const float *conf, uint32_t max_r) {
        if (!use_dcut || max_r == 0) return max_r;
        uint32_t best_r = 0;
        double best_rate = 1.0 / (est_draft_ms + est_verify_ms[0]);
        double prod = 1.0;
        double exp_acc = 1.0;
        for (uint32_t r = 1; r <= max_r; r++) {
            prod *= (double)conf[r - 1] * 0.90;
            exp_acc += prod;
            double rate = exp_acc / (est_draft_ms + est_verify_ms[r]);
            if (rate > best_rate) { best_rate = rate; best_r = r; }
        }
        return best_r;
    };

    void (^fill_ple_parallel)(const int32_t *, uint32_t) = ^(const int32_t *toks, uint32_t nt) {
        double tp = q4_now_sec();
        for (uint32_t t = 0; t < nt; t++) hist[pos + t] = toks[t];
        float *dst_base = (float *)[b_ple_emb_nt contents];
        uint32_t base_pos = pos;
        dispatch_apply(nt, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
            ple_gather_iq4nl_cpu(mf, ple_cpu_base, hist, (size_t)(base_pos + t + 1), dst_base + t * 2048);
        });
        memcpy([b_tok_nt contents], toks, nt * sizeof(int32_t));
        ple_sec += q4_now_sec() - tp;
    };

    /* 1. Batched Prefill (chunks of 8) + DFlash2 KV Injection */
    double tp0 = q4_now_sec();
    int32_t first_tok = 0;
    size_t idx = 0;
    while (idx < n_prompt) {
        uint32_t chunk = (uint32_t)((n_prompt - idx > 8) ? 8 : (n_prompt - idx));
        int is_last = (idx + chunk == n_prompt);
        fill_ple_parallel(prompt_ids + idx, chunk);

        id<MTLCommandBuffer> cb = encode_verify_nt(pos, chunk, ssm_cur, is_last, 1);
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "qwen4: prefill Metal error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            return -1;
        }
        if (is_last) first_tok = ((const int32_t *)[b_argmax_nt contents])[chunk - 1];

        id<MTLCommandBuffer> cbi = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> enci = [cbi computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_commit_and_inject(enci, pos, chunk, chunk, 1);
        [enci endEncoding];
        [cbi commit];
        [cbi waitUntilCompleted];
        pos += chunk;
        idx += chunk;
    }
    double t_pre = q4_now_sec() - tp0;
    ple_sec = 0.0; /* Reset PLE timer for decode measurement */

    /* 2. Speculative Decode Loop (Lossless Q8_0 + DFlash2) */
    double td0 = q4_now_sec();
    int n_gen = 0, rounds = 0, accepted_drafts = 0, total_drafts = 0;
    char piece[256];

    if (max_new > 0 && (uint32_t)first_tok != mf->tok_gguf.eos_id && first_tok != 248046 && first_tok != 248044) {
        size_t plen = ai_tokenizer_decode_piece(tok, first_tok, piece, sizeof(piece));
        fwrite(piece, 1, plen, stdout);
        fflush(stdout);
        n_gen = 1;
    }

    int32_t draft[8] = {0};
    float draft_conf[8] = {0};
    int32_t cur_last = first_tok;
    id<MTLCommandBuffer> cb_verify_pre = nil;
    uint32_t pre_nt = 0;
    uint32_t last_nt = n_draft + 1;

    /* Initial draft from first_tok (while pre-encoding first verify cb on CPU!) */
    if (n_gen > 0 && n_gen < max_new) {
        uint32_t B = n_draft + 1;
        int32_t *dtoks = (int32_t *)[b_df_tok_nt contents];
        dtoks[0] = first_tok;
        for (uint32_t i = 1; i < B; i++) dtoks[i] = 248077;

        id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        encode_dflash_draft(encd, pos, B);
        [encd endEncoding];
        [cbd commit];

        uint32_t rem0 = (uint32_t)(max_new - n_gen);
        uint32_t ud0  = (rem0 > 1) ? ((n_draft < rem0 - 1) ? n_draft : (rem0 - 1)) : 0;
        if (ud0 > 0) {
            pre_nt = ud0 + 1;
            cb_verify_pre = encode_verify_nt(pos, pre_nt, ssm_cur, 1, 1);
        }

        [cbd waitUntilCompleted];
        if ([cbd status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "qwen4: draft0 Metal error: %s\n", [[[cbd error] localizedDescription] UTF8String]);
            return -1;
        }
        draft_gpu_sec += [cbd GPUEndTime] - [cbd GPUStartTime];
        selector_walk(first_tok, n_draft, draft, draft_conf);
    }

    while (n_gen > 0 && n_gen < max_new) {
        uint32_t rem = (uint32_t)(max_new - n_gen);
        uint32_t max_r = (rem > 1) ? ((n_draft < rem - 1) ? n_draft : (rem - 1)) : 0;
        uint32_t use_draft = pick_dcut_r(draft_conf, max_r);
        uint32_t nt = use_draft + 1;
        last_nt = nt;

        int32_t vtoks[8];
        vtoks[0] = cur_last;
        for (uint32_t i = 0; i < use_draft; i++) vtoks[i + 1] = draft[i];
        fill_ple_parallel(vtoks, nt);

        /* Use pre-encoded verify cb if it matches nt, else encode now */
        id<MTLCommandBuffer> cbv = (cb_verify_pre && pre_nt == nt)
            ? cb_verify_pre
            : encode_verify_nt(pos, nt, ssm_cur, 1, 1);
        cb_verify_pre = nil; pre_nt = 0;

        [cbv commit];
        [cbv waitUntilCompleted];
        if ([cbv status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "qwen4: verify Metal error: %s\n", [[[cbv error] localizedDescription] UTF8String]);
            return -1;
        }
        verify_gpu_sec += [cbv GPUEndTime] - [cbv GPUStartTime];

        if (n_gen > 0 && rounds == 3 && getenv("MLXASM_PROFILE")) {
            /* Per-component GPU timing breakdown for 1 verify(nt) round */
            double ms_hc = 0, ms_gdn = 0, ms_attn = 0, ms_rtr = 0, ms_mgu = 0, ms_mdn = 0, ms_lm = 0;
            uint32_t avg_uniq = 0;
            for (int l = 0; l < 40; l++) {
                const q4_layer_t *L = &layers[l];
                id<MTLCommandBuffer> c1 = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e1 = [c1 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                enc_hc_nt(e1, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, 260, nt, (nt >= 2 && l >= 2));
                [e1 endEncoding]; [c1 commit]; [c1 waitUntilCompleted];
                ms_hc += ([c1 GPUEndTime] - [c1 GPUStartTime]) * 1e3;

                id<MTLCommandBuffer> c2 = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e2 = [c2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (L->is_gdn) {
                    int gi = gdn_idx[l];
                    enc_gemv(e2, L->attn_qkv_gate, b_cur_nt, 0, b_qkvz_nt, 2048, 12288, nt);
                    [e2 setComputePipelineState:p_ba_nt[nt]];
                    [e2 setBuffer:L->ssm_beta_alpha.buf offset:L->ssm_beta_alpha.off atIndex:0];
                    [e2 setBuffer:b_cur_nt offset:0 atIndex:1];
                    [e2 setBuffer:L->ssm_dt.buf offset:L->ssm_dt.off atIndex:2];
                    [e2 setBuffer:L->ssm_a.buf offset:L->ssm_a.off atIndex:3];
                    [e2 setBuffer:b_bg_all offset:(NSUInteger)gi * 8 * 64 * 4 atIndex:4];
                    [e2 dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e2 setComputePipelineState:p_conv_l2_nt];
                    [e2 setBytes:&nt length:4 atIndex:0];
                    [e2 setBuffer:b_qkvz_nt offset:0 atIndex:1];
                    [e2 setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                    [e2 setBuffer:b_gdn_conv_all offset:(NSUInteger)gi * 3 * 8192 * 4 atIndex:3];
                    [e2 setBuffer:b_gdn_conv_win_all offset:(NSUInteger)gi * 11 * 8192 * 4 atIndex:4];
                    [e2 setBuffer:b_conv_out_all offset:(NSUInteger)gi * 8 * 8192 * 4 atIndex:5];
                    [e2 dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e2 setComputePipelineState:p_gdn_wide_nt];
                    [e2 setBytes:&nt length:4 atIndex:0];
                    [e2 setBuffer:b_conv_out_all offset:(NSUInteger)gi * 8 * 8192 * 4 atIndex:1];
                    [e2 setBuffer:b_bg_all offset:(NSUInteger)gi * 8 * 64 * 4 atIndex:2];
                    [e2 setBuffer:b_gdn_ssm[ssm_cur] offset:(NSUInteger)gi * 32 * 128 * 128 * 4 atIndex:3];
                    [e2 setBuffer:b_gdn_ssm[ssm_cur ^ 1] offset:(NSUInteger)gi * 32 * 128 * 128 * 4 atIndex:4];
                    [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:5];
                    [e2 dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e2 setComputePipelineState:p_norm_gated_nt];
                    [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:0];
                    [e2 setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:1];
                    [e2 setBuffer:b_qkvz_nt offset:0 atIndex:2];
                    [e2 setBuffer:b_gdn_out_nt offset:0 atIndex:3];
                    [e2 dispatchThreadgroups:MTLSizeMake(32, nt, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_gemv_hc_post(e2, L->ssm_out, b_gdn_out_nt, 4096, 2048, nt);
                } else {
                    int ai = attn_idx[l];
                    enc_gemv(e2, L->attn_q, b_cur_nt, 0, b_qkvz_nt, 2048, 8192, nt);
                    enc_gemv(e2, L->attn_k, b_cur_nt, 0, b_attn_k_nt, 2048, 512, nt);
                    enc_gemv(e2, L->attn_v, b_cur_nt, 0, b_attn_v_nt, 2048, 512, nt);
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e2 setComputePipelineState:p_qk_rope_nt];
                    [e2 setBytes:&pos length:4 atIndex:0];
                    [e2 setBuffer:b_qkvz_nt offset:0 atIndex:1];
                    [e2 setBuffer:b_attn_k_nt offset:0 atIndex:2];
                    [e2 setBuffer:b_attn_v_nt offset:0 atIndex:3];
                    [e2 setBuffer:L->attn_q_norm.buf offset:L->attn_q_norm.off atIndex:4];
                    [e2 setBuffer:L->attn_k_norm.buf offset:L->attn_k_norm.off atIndex:5];
                    [e2 setBuffer:b_attn_q_nt offset:0 atIndex:6];
                    [e2 setBuffer:b_k_cache[ai] offset:0 atIndex:7];
                    [e2 setBuffer:b_v_cache[ai] offset:0 atIndex:8];
                    [e2 dispatchThreadgroups:MTLSizeMake(18, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e2 setComputePipelineState:p_gqa_gate_nt];
                    [e2 setBytes:&pos length:4 atIndex:0];
                    [e2 setBuffer:b_attn_q_nt offset:0 atIndex:1];
                    [e2 setBuffer:b_qkvz_nt offset:0 atIndex:2];
                    [e2 setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                    [e2 setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                    [e2 setBuffer:b_attn_out_nt offset:0 atIndex:5];
                    [e2 dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    enc_gemv_hc_post(e2, L->attn_output, b_attn_out_nt, 4096, 2048, nt);
                }
                [e2 endEncoding]; [c2 commit]; [c2 waitUntilCompleted];
                double d2 = ([c2 GPUEndTime] - [c2 GPUStartTime]) * 1e3;
                if (L->is_gdn) ms_gdn += d2; else ms_attn += d2;

                id<MTLCommandBuffer> c3 = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e3 = [c3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                enc_hc_nt(e3, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, 260, nt, 0);
                [e3 endEncoding]; [c3 commit]; [c3 waitUntilCompleted];
                ms_hc += ([c3 GPUEndTime] - [c3 GPUStartTime]) * 1e3;

                id<MTLCommandBuffer> c4 = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e4 = [c4 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [e4 setComputePipelineState:p_router_nt[nt]];
                [e4 setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:0];
                [e4 setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:1];
                [e4 setBuffer:b_cur_nt offset:0 atIndex:2];
                [e4 setBuffer:b_r_logits_nt offset:0 atIndex:3];
                [e4 dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e4 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e4 setComputePipelineState:p_router_groups];
                [e4 setBytes:&nt length:4 atIndex:0];
                [e4 setBuffer:b_r_logits_nt offset:0 atIndex:1];
                [e4 setBuffer:b_top_ids_nt offset:0 atIndex:2];
                [e4 setBuffer:b_top_w_nt offset:0 atIndex:3];
                [e4 setBuffer:b_moe_n_uniq offset:0 atIndex:4];
                [e4 setBuffer:b_moe_u_exp offset:0 atIndex:5];
                [e4 setBuffer:b_moe_u_mask offset:0 atIndex:6];
                [e4 setBuffer:b_moe_u_slot offset:0 atIndex:7];
                [e4 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e4 endEncoding]; [c4 commit]; [c4 waitUntilCompleted];
                ms_rtr += ([c4 GPUEndTime] - [c4 GPUStartTime]) * 1e3;
                avg_uniq += *(uint32_t *)[b_moe_n_uniq contents];

                id<MTLCommandBuffer> c5 = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e5 = [c5 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [e5 setComputePipelineState:p_moe_gu_dedup];
                [e5 setBuffer:L->ffn_gate_exps.buf offset:L->ffn_gate_exps.off atIndex:0];
                [e5 setBuffer:L->ffn_up_exps.buf offset:L->ffn_up_exps.off atIndex:1];
                [e5 setBuffer:L->ffn_gate_shexp.buf offset:L->ffn_gate_shexp.off atIndex:2];
                [e5 setBuffer:L->ffn_up_shexp.buf offset:L->ffn_up_shexp.off atIndex:3];
                [e5 setBuffer:b_cur_nt offset:0 atIndex:4];
                [e5 setBuffer:b_moe_n_uniq offset:0 atIndex:5];
                [e5 setBuffer:b_moe_u_exp offset:0 atIndex:6];
                [e5 setBuffer:b_moe_u_mask offset:0 atIndex:7];
                [e5 setBuffer:b_moe_u_slot offset:0 atIndex:8];
                [e5 setBuffer:b_moe_act_nt offset:0 atIndex:9];
                [e5 dispatchThreadgroups:MTLSizeMake(32, nt * 8 + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e5 endEncoding]; [c5 commit]; [c5 waitUntilCompleted];
                ms_mgu += ([c5 GPUEndTime] - [c5 GPUStartTime]) * 1e3;

                id<MTLCommandBuffer> c6 = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e6 = [c6 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                [e6 setComputePipelineState:p_moe_down_par];
                [e6 setBuffer:L->ffn_down_exps.buf offset:L->ffn_down_exps.off atIndex:0];
                [e6 setBuffer:L->ffn_down_shexp.buf offset:L->ffn_down_shexp.off atIndex:1];
                [e6 setBuffer:b_moe_act_nt offset:0 atIndex:2];
                [e6 setBuffer:b_moe_n_uniq offset:0 atIndex:3];
                [e6 setBuffer:b_moe_u_exp offset:0 atIndex:4];
                [e6 setBuffer:b_moe_u_mask offset:0 atIndex:5];
                [e6 setBuffer:b_moe_u_slot offset:0 atIndex:6];
                [e6 setBuffer:b_top_w_nt offset:0 atIndex:7];
                [e6 setBuffer:b_moe_down_buf offset:0 atIndex:8];
                [e6 dispatchThreadgroups:MTLSizeMake(128, nt * 8 + 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e6 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                [e6 setComputePipelineState:p_moe_down_red];
                [e6 setBuffer:b_moe_down_buf offset:0 atIndex:0];
                [e6 setBuffer:b_hc_down_nt offset:0 atIndex:1];
                [e6 setBuffer:b_res_hc_nt offset:0 atIndex:2];
                [e6 dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e6 endEncoding]; [c6 commit]; [c6 waitUntilCompleted];
                ms_mdn += ([c6 GPUEndTime] - [c6 GPUStartTime]) * 1e3;
            }
            id<MTLCommandBuffer> c7 = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> e7 = [c7 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            enc_hc_nt(e7, out_hc_norm, out_hc_down, out_hc_up, 256, nt, (nt >= 2));
            enc_gemv(e7, out_weight, b_cur_nt, 0, b_logits_nt, 2048, 248320, nt);
            [e7 endEncoding]; [c7 commit]; [c7 waitUntilCompleted];
            ms_lm = ([c7 GPUEndTime] - [c7 GPUStartTime]) * 1e3;
            fprintf(stderr, "\n[PROFILE nt=%u] hc=%.2fms gdn=%.2fms attn=%.2fms rtr=%.2fms moe_gu=%.2fms moe_dn=%.2fms lm=%.2fms (avg_uniq=%.1f/layer) sum=%.2fms\n",
                    nt, ms_hc, ms_gdn, ms_attn, ms_rtr, ms_mgu, ms_mdn, ms_lm, (double)avg_uniq / 40.0,
                    ms_hc + ms_gdn + ms_attn + ms_rtr + ms_mgu + ms_mdn + ms_lm);
            return 0;
        }

        const int32_t *am = (const int32_t *)[b_argmax_nt contents];
        rounds++;
        total_drafts += (int)use_draft;

        uint32_t n_acc = 1;
        int32_t next_last = am[0];
        int hit_eos = 0;
        for (uint32_t k = 0; k < use_draft; k++) {
            if (am[k] == draft[k]) {
                int32_t tk = draft[k];
                if ((uint32_t)tk == mf->tok_gguf.eos_id || tk == 248046 || tk == 248044) { hit_eos = 1; break; }
                size_t plen = ai_tokenizer_decode_piece(tok, tk, piece, sizeof(piece));
                fwrite(piece, 1, plen, stdout);
                n_gen++;
                n_acc++;
                accepted_drafts++;
                next_last = am[k + 1];
                if (n_gen >= max_new) break;
            } else {
                break;
            }
        }
        if (!hit_eos && n_gen < max_new) {
            if ((uint32_t)next_last == mf->tok_gguf.eos_id || next_last == 248046 || next_last == 248044) {
                hit_eos = 1;
            } else {
                size_t plen = ai_tokenizer_decode_piece(tok, next_last, piece, sizeof(piece));
                fwrite(piece, 1, plen, stdout);
                n_gen++;
            }
        }
        fflush(stdout);
        cur_last = next_last;

        if (!hit_eos && n_gen < max_new) {
            uint32_t B = n_draft + 1;
            int32_t *dtoks = (int32_t *)[b_df_tok_nt contents];
            dtoks[0] = cur_last;
            for (uint32_t i = 1; i < B; i++) dtoks[i] = 248077;

            uint32_t pos0 = pos;
            id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_commit_and_inject(encd, pos0, n_acc, nt, 1);
            [encd memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_dflash_draft(encd, pos0 + n_acc, B);
            [encd endEncoding];
            [cbd commit];

            pos += n_acc;
            /* Pre-encode next verify cb on CPU WHILE DFlash2 drafts on GPU! */
            uint32_t rem_nxt = (uint32_t)(max_new - n_gen);
            uint32_t max_rn  = (rem_nxt > 1) ? ((n_draft < rem_nxt - 1) ? n_draft : (rem_nxt - 1)) : 0;
            pre_nt = (last_nt <= max_rn + 1) ? last_nt : (max_rn + 1);
            cb_verify_pre = encode_verify_nt(pos, pre_nt, ssm_cur, 1, 1);

            [cbd waitUntilCompleted];
            if ([cbd status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "qwen4: commit+draft Metal error: %s\n", [[[cbd error] localizedDescription] UTF8String]);
                return -1;
            }
            draft_gpu_sec += [cbd GPUEndTime] - [cbd GPUStartTime];
            selector_walk(cur_last, n_draft, draft, draft_conf);
        } else {
            break;
        }
    }

    double t_dec = q4_now_sec() - td0;
    int dsteps = n_gen > 1 ? (n_gen - 1) : 1;
    double tot_gpu = verify_gpu_sec + draft_gpu_sec;
    printf("\n");
    fprintf(stderr,
            "\n[qwen4-35b-a3b Q8_0 + DFlash2(n=%u)] prefill: %.1f tok/s (%zu tok) | "
            "decode: %.1f tok/s (%.2f ms/tok, %d tok) | GPU active: %.1f tok/s (verify=%.2fms draft=%.2fms/rnd) | "
            "PLE: %.2f ms/rnd | accept: %.1f%% (mean %.2f tok/rnd, %d rnds)\n",
            n_draft,
            (double)n_prompt / t_pre, n_prompt,
            (double)dsteps / t_dec, (t_dec * 1e3) / dsteps, n_gen,
            tot_gpu > 0 ? (double)dsteps / tot_gpu : 0.0,
            rounds > 0 ? (verify_gpu_sec * 1e3) / rounds : 0.0,
            rounds > 0 ? (draft_gpu_sec * 1e3) / rounds : 0.0,
            rounds > 0 ? (ple_sec * 1e3) / rounds : 0.0,
            total_drafts > 0 ? 100.0 * accepted_drafts / total_drafts : 0.0,
            rounds > 0 ? (double)dsteps / rounds : 0.0, rounds);

    free(hist);
    free(df_layers);
    for (int w = 0; w < df_mf.shards[0].n_windows; w++) df_mf.shards[0].win_buf[w] = nil;
    if (df_mf.shards[0].mmap_base && df_mf.shards[0].mmap_base != MAP_FAILED)
        munmap(df_mf.shards[0].mmap_base, df_mf.shards[0].mmap_size);
    for (size_t i = 0; i < df_mf.n_tensors; i++) free(df_mf.tensors[i].name);
    free(df_mf.tensors);
    return 0;
}

int mlxasm_run_qwen4(const char *shard0_path, const char *shader_path,
                     const char *spec_shader_path, const char *draft_path,
                     int n_draft, const char *prompt, int max_new, int raw)
{
    double t0 = q4_now_sec();
    q4_model_files_t mf = {0};
    mf.ple_eos = 248044; mf.ple_ngram = 3; mf.ple_per_gram = 8;

    /* Open tokenizer metadata via gguf_open on shard 0 */
    if (gguf_open(&mf.tok_gguf, shard0_path) != 0) return -1;
    ai_tokenizer_t tok;
    ai_tokenizer_init(&tok, &mf.tok_gguf);

    /* Discover shard paths (-00001-of-00003.gguf -> 00001, 00002, 00003) */
    const char *marker = strstr(shard0_path, "-00001-of-");
    int n_shards = 1;
    if (marker) {
        n_shards = atoi(marker + 10);
        if (n_shards < 1 || n_shards > Q4_MAX_SHARDS) n_shards = 1;
    }
    mf.n_shards = n_shards;
    for (int s = 0; s < n_shards; s++) {
        char spath[1024];
        if (marker && n_shards > 1) {
            size_t prefix_len = (size_t)(marker - shard0_path);
            snprintf(spath, sizeof(spath), "%.*s-%05d-of-%05d.gguf",
                     (int)prefix_len, shard0_path, s + 1, n_shards);
        } else {
            snprintf(spath, sizeof(spath), "%s", shard0_path);
        }
        if (parse_shard(&mf, s, spath) != 0) {
            fprintf(stderr, "qwen4: failed to parse shard %s\n", spath);
            return -1;
        }
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "qwen4: no Metal device\n"); return -1; }
        id<MTLCommandQueue> queue = [dev newCommandQueue];

        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:shader_path]
                                                  encoding:NSUTF8StringEncoding error:&err];
        if (!src) { fprintf(stderr, "qwen4: failed to read %s\n", shader_path); return -1; }

        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, *)) { opts.mathMode = MTLMathModeFast; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "qwen4: Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            return -1;
        }

        id<MTLComputePipelineState> p_embed       = q4_pso(dev, lib, @"q4_embed_init_q8");
        id<MTLComputePipelineState> p_ple_apply   = q4_pso(dev, lib, @"q4_ple_apply");
        id<MTLComputePipelineState> p_hc_down_q8  = q4_pso(dev, lib, @"q4_hc_down_q8");
        id<MTLComputePipelineState> p_hc_down_bf  = q4_pso(dev, lib, @"q4_hc_down_bf16");
        id<MTLComputePipelineState> p_hc_up_q8    = q4_pso(dev, lib, @"q4_hc_up_pre_q8");
        id<MTLComputePipelineState> p_hc_up_bf    = q4_pso(dev, lib, @"q4_hc_up_pre_bf16");
        id<MTLComputePipelineState> p_gemv_q8     = q4_pso(dev, lib, @"q4_gemv_q8");
        id<MTLComputePipelineState> p_gemv_q8_hc  = q4_pso(dev, lib, @"q4_gemv_q8_hc_post");
        id<MTLComputePipelineState> p_ba_gates    = q4_pso(dev, lib, @"q4_gdn_ba_gates");
        id<MTLComputePipelineState> p_conv_l2     = q4_pso(dev, lib, @"q4_conv_step_l2");
        id<MTLComputePipelineState> p_gdn_wide    = q4_pso(dev, lib, @"q4_gdn_step_wide");
        id<MTLComputePipelineState> p_norm_gated  = q4_pso(dev, lib, @"q4_norm_gated");
        id<MTLComputePipelineState> p_qk_rope     = q4_pso(dev, lib, @"q4_qk_norm_rope_kv");
        id<MTLComputePipelineState> p_gqa_gate    = q4_pso(dev, lib, @"q4_gqa_attn_gate");
        id<MTLComputePipelineState> p_router      = q4_pso(dev, lib, @"q4_router_gemv");
        id<MTLComputePipelineState> p_topk8       = q4_pso(dev, lib, @"q4_router_topk8");
        id<MTLComputePipelineState> p_moe_gu      = q4_pso(dev, lib, @"q4_moe_gate_up_swiglu_q8");
        id<MTLComputePipelineState> p_moe_down    = q4_pso(dev, lib, @"q4_moe_down_shexp_hc_post_q8");
        id<MTLComputePipelineState> p_argmax1     = q4_pso(dev, lib, @"q4_argmax_stage1");
        id<MTLComputePipelineState> p_argmax2     = q4_pso(dev, lib, @"q4_argmax_stage2");

        if (q4_init_metal_windows(dev, &mf) != 0) return -1;

        /* Bind all model weights zero-copy from mmap'd shards */
        q4_slice_t tok_embd    = q4_bind(dev, &mf, "token_embd.weight");
        q4_slice_t out_weight  = q4_bind(dev, &mf, "output.weight");
        q4_slice_t out_hc_norm = q4_bind(dev, &mf, "output_hc_norm.weight");
        q4_slice_t out_hc_down = q4_bind(dev, &mf, "output_hc_down.weight");
        q4_slice_t out_hc_up   = q4_bind(dev, &mf, "output_hc_up.weight");

        const q4_tinfo_t *ple_ti = q4_find(&mf, "per_layer_token_embd.weight");
        const uint8_t *ple_cpu_base = (const uint8_t *)mf.shards[ple_ti->shard_idx].mmap_base
                                    + mf.shards[ple_ti->shard_idx].data_offset + ple_ti->offset;

        q4_slice_t ple_key  = q4_bind(dev, &mf, "blk.1.ple_key.weight");
        q4_slice_t ple_val  = q4_bind(dev, &mf, "blk.1.ple_value.weight");
        q4_slice_t ple_nk   = q4_bind(dev, &mf, "blk.1.ple_norm_key.weight");
        q4_slice_t ple_nq   = q4_bind(dev, &mf, "blk.1.ple_norm_query.weight");
        q4_slice_t ple_nc   = q4_bind(dev, &mf, "blk.1.ple_norm_conv.weight");
        q4_slice_t ple_conv = q4_bind(dev, &mf, "blk.1.ple_conv1d.weight");

        q4_layer_t *layers = calloc(40, sizeof(q4_layer_t));
        int *gdn_idx = calloc(40, sizeof(int));
        int *attn_idx = calloc(40, sizeof(int));
        int ng = 0, na = 0;
        char nm[96];

        for (int l = 0; l < 40; l++) {
            q4_layer_t *L = &layers[l];
            L->is_gdn = ((l + 1) % 4 != 0);
            if (L->is_gdn) { gdn_idx[l] = ng++; attn_idx[l] = -1; }
            else           { attn_idx[l] = na++; gdn_idx[l] = -1; }

            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_norm.weight", l); L->hc_attn_norm = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_down_inject.weight", l); L->hc_attn_down = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_up.weight", l);   L->hc_attn_up   = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_norm.weight", l);  L->hc_ffn_norm  = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_down_inject.weight", l); L->hc_ffn_down = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_up.weight", l);    L->hc_ffn_up    = q4_bind(dev, &mf, nm);

            if (L->is_gdn) {
                snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", l); L->attn_qkv_gate = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", l); L->ssm_beta_alpha = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", l);          L->ssm_dt      = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_a", l);                L->ssm_a       = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", l);    L->ssm_conv1d  = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", l);      L->ssm_norm    = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", l);       L->ssm_out     = q4_bind(dev, &mf, nm);
            } else {
                snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);        L->attn_q      = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);        L->attn_k      = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);        L->attn_v      = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l);   L->attn_q_norm = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l);   L->attn_k_norm = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);   L->attn_output = q4_bind(dev, &mf, nm);
            }
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", l);       L->ffn_gate_inp       = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", l); L->ffn_gate_inp_shexp = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", l);      L->ffn_gate_exps      = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", l);        L->ffn_up_exps        = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", l);      L->ffn_down_exps      = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", l);     L->ffn_gate_shexp     = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", l);       L->ffn_up_shexp       = q4_bind(dev, &mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", l);     L->ffn_down_shexp     = q4_bind(dev, &mf, nm);
        }

        /* Quantize BF16 HC weights (hc_ffn_down/up & output_hc_down/up) to Q8_0 in RAM -> saves ~165 MB/tok! */
        const size_t hc_down_elems = (size_t)8192 * 260;
        const size_t hc_up_elems   = (size_t)256  * 8192;
        const size_t out_hc_elems  = (size_t)8192 * 256;
        const size_t hc_down_q8_sz = (hc_down_elems / 32) * 34;
        const size_t hc_up_q8_sz   = (hc_up_elems   / 32) * 34;
        const size_t out_hc_q8_sz  = (out_hc_elems  / 32) * 34;
        size_t total_hc_q8 = (size_t)40 * (hc_down_q8_sz + hc_up_q8_sz) + 2 * out_hc_q8_sz;
        id<MTLBuffer> b_hc_q8 = q4_alloc(dev, total_hc_q8);
        uint8_t *hc_q8_ptr = (uint8_t *)[b_hc_q8 contents];
        size_t hc_q8_off = 0;
        for (int l = 0; l < 40; l++) {
            q4_layer_t *L = &layers[l];
            if (L->hc_ffn_down.ggml_type == 30) {
                q4_bf16_to_q8((const uint16_t *)L->hc_ffn_down.cpu_ptr, hc_q8_ptr + hc_q8_off, hc_down_elems);
                L->hc_ffn_down.buf = b_hc_q8; L->hc_ffn_down.off = hc_q8_off; L->hc_ffn_down.ggml_type = 8;
                hc_q8_off += hc_down_q8_sz;
            }
            if (L->hc_ffn_up.ggml_type == 30) {
                q4_bf16_to_q8((const uint16_t *)L->hc_ffn_up.cpu_ptr, hc_q8_ptr + hc_q8_off, hc_up_elems);
                L->hc_ffn_up.buf = b_hc_q8; L->hc_ffn_up.off = hc_q8_off; L->hc_ffn_up.ggml_type = 8;
                hc_q8_off += hc_up_q8_sz;
            }
        }
        if (out_hc_down.ggml_type == 30) {
            q4_bf16_to_q8((const uint16_t *)out_hc_down.cpu_ptr, hc_q8_ptr + hc_q8_off, out_hc_elems);
            out_hc_down.buf = b_hc_q8; out_hc_down.off = hc_q8_off; out_hc_down.ggml_type = 8;
            hc_q8_off += out_hc_q8_sz;
        }
        if (out_hc_up.ggml_type == 30) {
            q4_bf16_to_q8((const uint16_t *)out_hc_up.cpu_ptr, hc_q8_ptr + hc_q8_off, out_hc_elems);
            out_hc_up.buf = b_hc_q8; out_hc_up.off = hc_q8_off; out_hc_up.ggml_type = 8;
            hc_q8_off += out_hc_q8_sz;
        }

        /* Format & tokenize prompt */
        char formatted[4096];
        if (raw) {
            snprintf(formatted, sizeof(formatted), "%s", prompt);
        } else {
            snprintf(formatted, sizeof(formatted),
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                     prompt);
        }
        int32_t prompt_ids[512];
        size_t n_prompt = ai_tokenizer_encode(&tok, formatted, prompt_ids, 512);

        if (draft_path && draft_path[0]) {
            NSMutableArray<id<MTLBuffer>> *b_k_cache = [NSMutableArray arrayWithCapacity:10];
            NSMutableArray<id<MTLBuffer>> *b_v_cache = [NSMutableArray arrayWithCapacity:10];
            for (int a = 0; a < 10; a++) {
                [b_k_cache addObject:q4_alloc(dev, (size_t)Q4_MAX_SEQ * 2 * 256 * sizeof(uint16_t))];
                [b_v_cache addObject:q4_alloc(dev, (size_t)Q4_MAX_SEQ * 2 * 256 * sizeof(uint16_t))];
            }
            int rc = q4_run_dflash(dev, queue, &mf, &tok, spec_shader_path, draft_path, n_draft,
                                   prompt_ids, n_prompt, max_new, ple_cpu_base,
                                   tok_embd, out_weight, out_hc_norm, out_hc_down, out_hc_up,
                                   ple_key, ple_val, ple_nk, ple_nq, ple_nc, ple_conv,
                                   layers, gdn_idx, attn_idx, b_k_cache, b_v_cache, t0);
            free(layers); free(gdn_idx); free(attn_idx);
            for (int s = 0; s < mf.n_shards; s++) {
                for (int w = 0; w < mf.shards[s].n_windows; w++) mf.shards[s].win_buf[w] = nil;
                if (mf.shards[s].mmap_base && mf.shards[s].mmap_base != MAP_FAILED) {
                    munmap(mf.shards[s].mmap_base, mf.shards[s].mmap_size);
                }
            }
            for (size_t i = 0; i < mf.n_tensors; i++) free(mf.tensors[i].name);
            free(mf.tensors);
            ai_tokenizer_free(&tok);
            gguf_close(&mf.tok_gguf);
            return rc;
        }

        /* Scratch & recurrent/KV state buffers (~90 MB total!) */
        id<MTLBuffer> b_tok_in   = q4_alloc(dev, 16);
        id<MTLBuffer> b_ple_emb  = q4_alloc(dev, 2048 * sizeof(float));
        id<MTLBuffer> b_ple_key  = q4_alloc(dev, 8192 * sizeof(float));
        id<MTLBuffer> b_ple_val  = q4_alloc(dev, 2048 * sizeof(float));
        id<MTLBuffer> b_ple_hist = q4_alloc(dev, 32 * 8192 * sizeof(float));
        id<MTLBuffer> b_res_hc   = q4_alloc(dev, 8192 * sizeof(float));
        id<MTLBuffer> b_hc_down  = q4_alloc(dev, 268 * sizeof(float));
        id<MTLBuffer> b_cur      = q4_alloc(dev, 2048 * sizeof(float));
        id<MTLBuffer> b_qkvz     = q4_alloc(dev, 12288 * sizeof(float));
        id<MTLBuffer> b_bg       = q4_alloc(dev, 64 * sizeof(float));
        id<MTLBuffer> b_conv_out = q4_alloc(dev, 8192 * sizeof(float));
        id<MTLBuffer> b_gdn_raw  = q4_alloc(dev, 4096 * sizeof(float));
        id<MTLBuffer> b_gdn_out  = q4_alloc(dev, 4096 * sizeof(float));
        id<MTLBuffer> b_attn_q   = q4_alloc(dev, 4096 * sizeof(float));
        id<MTLBuffer> b_attn_k   = q4_alloc(dev, 512 * sizeof(float));
        id<MTLBuffer> b_attn_v   = q4_alloc(dev, 512 * sizeof(float));
        id<MTLBuffer> b_attn_out = q4_alloc(dev, 4096 * sizeof(float));
        id<MTLBuffer> b_r_logits = q4_alloc(dev, 257 * sizeof(float));
        id<MTLBuffer> b_top_ids  = q4_alloc(dev, 16 * sizeof(int32_t));
        id<MTLBuffer> b_top_w    = q4_alloc(dev, 16 * sizeof(float));
        id<MTLBuffer> b_moe_act  = q4_alloc(dev, 9 * 512 * sizeof(float));
        id<MTLBuffer> b_logits   = q4_alloc(dev, 248320 * sizeof(float));
        id<MTLBuffer> b_am_vals  = q4_alloc(dev, 64 * sizeof(float));
        id<MTLBuffer> b_am_idxs  = q4_alloc(dev, 64 * sizeof(int32_t));

        id<MTLBuffer> b_gdn_conv = q4_alloc(dev, (size_t)30 * 3 * 8192 * sizeof(float));
        id<MTLBuffer> b_gdn_ssm  = q4_alloc(dev, (size_t)30 * 32 * 128 * 128 * sizeof(float));
        NSMutableArray<id<MTLBuffer>> *b_k_cache = [NSMutableArray arrayWithCapacity:10];
        NSMutableArray<id<MTLBuffer>> *b_v_cache = [NSMutableArray arrayWithCapacity:10];
        for (int a = 0; a < 10; a++) {
            [b_k_cache addObject:q4_alloc(dev, (size_t)Q4_MAX_SEQ * 2 * 256 * sizeof(uint16_t))];
            [b_v_cache addObject:q4_alloc(dev, (size_t)Q4_MAX_SEQ * 2 * 256 * sizeof(uint16_t))];
        }

        double t_load = q4_now_sec() - t0;
        fprintf(stderr, "Loaded Qwen4-35B-A3B-Q8_0 (%d shards, %zu tensors, zero-copy mmap) in %.3fs | GPU: %s\n",
                mf.n_shards, mf.n_tensors, t_load, [[dev name] UTF8String]);
        fprintf(stderr, "Prompt tokens: %zu | Max new: %d\n", n_prompt, max_new);

        int32_t *hist = calloc(Q4_MAX_SEQ, sizeof(int32_t));
        size_t hist_len = 0;
        uint32_t pos = 0;
        double gpu_dec_sec = 0.0;

        /* Encode 1 full 40-layer token step into a ready-to-commit MTLCommandBuffer.
           Can run completely on CPU in parallel while the previous token executes on GPU! */
        id<MTLCommandBuffer> (^encode_step)(uint32_t, int) = ^id<MTLCommandBuffer>(uint32_t step_pos, int compute_logits) {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            /* Embed (reads b_tok_in written by CPU or previous GPU argmax!) */
            [enc setComputePipelineState:p_embed];
            [enc setBuffer:b_tok_in offset:0 atIndex:0];
            [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:1];
            [enc setBuffer:b_res_hc offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (int l = 0; l < 40; l++) {
                if (l == 1) {
                    uint32_t pk_cfg[2] = {2048, 8192}, pv_cfg[2] = {2048, 2048};
                    [enc setComputePipelineState:p_gemv_q8];
                    [enc setBytes:pk_cfg length:8 atIndex:0];
                    [enc setBuffer:ple_key.buf offset:ple_key.off atIndex:1];
                    [enc setBuffer:b_ple_emb offset:0 atIndex:2];
                    [enc setBuffer:b_ple_key offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setBytes:pv_cfg length:8 atIndex:0];
                    [enc setBuffer:ple_val.buf offset:ple_val.off atIndex:1];
                    [enc setBuffer:b_ple_emb offset:0 atIndex:2];
                    [enc setBuffer:b_ple_val offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t hpos = step_pos;
                    [enc setComputePipelineState:p_ple_apply];
                    [enc setBytes:&hpos length:4 atIndex:0];
                    [enc setBuffer:b_ple_key offset:0 atIndex:1];
                    [enc setBuffer:b_ple_val offset:0 atIndex:2];
                    [enc setBuffer:ple_nk.buf offset:ple_nk.off atIndex:3];
                    [enc setBuffer:ple_nq.buf offset:ple_nq.off atIndex:4];
                    [enc setBuffer:ple_nc.buf offset:ple_nc.off atIndex:5];
                    [enc setBuffer:ple_conv.buf offset:ple_conv.off atIndex:6];
                    [enc setBuffer:b_ple_hist offset:0 atIndex:7];
                    [enc setBuffer:b_res_hc offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                const q4_layer_t *L = &layers[l];

                /* HC Attn (Q8_0: 1 row/TG -> 260 TGs) */
                uint32_t hd_cfg[3] = {2048, 260, 256};
                [enc setComputePipelineState:(L->hc_attn_down.ggml_type == 8 ? p_hc_down_q8 : p_hc_down_bf)];
                [enc setBytes:hd_cfg length:12 atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:L->hc_attn_norm.buf offset:L->hc_attn_norm.off atIndex:2];
                [enc setBuffer:L->hc_attn_down.buf offset:L->hc_attn_down.off atIndex:3];
                [enc setBuffer:b_hc_down offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(L->hc_attn_down.ggml_type == 8 ? 260 : 130, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t hu_cfg[2] = {2048, 260};
                [enc setComputePipelineState:(L->hc_attn_up.ggml_type == 8 ? p_hc_up_q8 : p_hc_up_bf)];
                [enc setBytes:hu_cfg length:8 atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:L->hc_attn_norm.buf offset:L->hc_attn_norm.off atIndex:2];
                [enc setBuffer:b_hc_down offset:0 atIndex:3];
                [enc setBuffer:L->hc_attn_up.buf offset:L->hc_attn_up.off atIndex:4];
                [enc setBuffer:b_cur offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (L->is_gdn) {
                    int gi = gdn_idx[l];
                    NSUInteger conv_off = (NSUInteger)gi * 3 * 8192 * 4;
                    NSUInteger ssm_off  = (NSUInteger)gi * 32 * 128 * 128 * 4;

                    uint32_t qkv_cfg[2] = {2048, 12288};
                    [enc setComputePipelineState:p_gemv_q8];
                    [enc setBytes:qkv_cfg length:8 atIndex:0];
                    [enc setBuffer:L->attn_qkv_gate.buf offset:L->attn_qkv_gate.off atIndex:1];
                    [enc setBuffer:b_cur offset:0 atIndex:2];
                    [enc setBuffer:b_qkvz offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(768, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setComputePipelineState:p_ba_gates];
                    [enc setBuffer:L->ssm_beta_alpha.buf offset:L->ssm_beta_alpha.off atIndex:0];
                    [enc setBuffer:b_cur offset:0 atIndex:1];
                    [enc setBuffer:L->ssm_dt.buf offset:L->ssm_dt.off atIndex:2];
                    [enc setBuffer:L->ssm_a.buf offset:L->ssm_a.off atIndex:3];
                    [enc setBuffer:b_bg offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_conv_l2];
                    [enc setBuffer:b_qkvz offset:0 atIndex:0];
                    [enc setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:1];
                    [enc setBuffer:b_gdn_conv offset:conv_off atIndex:2];
                    [enc setBuffer:b_conv_out offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_gdn_wide];
                    [enc setBuffer:b_conv_out offset:0 atIndex:0];
                    [enc setBuffer:b_bg offset:0 atIndex:1];
                    [enc setBuffer:b_gdn_ssm offset:ssm_off atIndex:2];
                    [enc setBuffer:b_gdn_raw offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_norm_gated];
                    [enc setBuffer:b_gdn_raw offset:0 atIndex:0];
                    [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:1];
                    [enc setBuffer:b_qkvz offset:0 atIndex:2];
                    [enc setBuffer:b_gdn_out offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t ocfg[3] = {4096, 2048, 256};
                    [enc setComputePipelineState:p_gemv_q8_hc];
                    [enc setBytes:ocfg length:12 atIndex:0];
                    [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                    [enc setBuffer:b_gdn_out offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down offset:0 atIndex:3];
                    [enc setBuffer:b_res_hc offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    int ai = attn_idx[l];
                    uint32_t qcfg[2] = {2048, 8192}, kvcfg[2] = {2048, 512};
                    [enc setComputePipelineState:p_gemv_q8];
                    [enc setBytes:qcfg length:8 atIndex:0];
                    [enc setBuffer:L->attn_q.buf offset:L->attn_q.off atIndex:1];
                    [enc setBuffer:b_cur offset:0 atIndex:2];
                    [enc setBuffer:b_qkvz offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    [enc setBytes:kvcfg length:8 atIndex:0];
                    [enc setBuffer:L->attn_k.buf offset:L->attn_k.off atIndex:1];
                    [enc setBuffer:b_cur offset:0 atIndex:2];
                    [enc setBuffer:b_attn_k offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                    [enc setBytes:kvcfg length:8 atIndex:0];
                    [enc setBuffer:L->attn_v.buf offset:L->attn_v.off atIndex:1];
                    [enc setBuffer:b_cur offset:0 atIndex:2];
                    [enc setBuffer:b_attn_v offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t rpos = step_pos;
                    [enc setComputePipelineState:p_qk_rope];
                    [enc setBytes:&rpos length:4 atIndex:0];
                    [enc setBuffer:b_qkvz offset:0 atIndex:1];
                    [enc setBuffer:b_attn_k offset:0 atIndex:2];
                    [enc setBuffer:b_attn_v offset:0 atIndex:3];
                    [enc setBuffer:L->attn_q_norm.buf offset:L->attn_q_norm.off atIndex:4];
                    [enc setBuffer:L->attn_k_norm.buf offset:L->attn_k_norm.off atIndex:5];
                    [enc setBuffer:b_attn_q offset:0 atIndex:6];
                    [enc setBuffer:b_k_cache[ai] offset:0 atIndex:7];
                    [enc setBuffer:b_v_cache[ai] offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(18, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t nkv = step_pos + 1;
                    [enc setComputePipelineState:p_gqa_gate];
                    [enc setBytes:&nkv length:4 atIndex:0];
                    [enc setBuffer:b_attn_q offset:0 atIndex:1];
                    [enc setBuffer:b_qkvz offset:0 atIndex:2];
                    [enc setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                    [enc setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                    [enc setBuffer:b_attn_out offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t ocfg[3] = {4096, 2048, 256};
                    [enc setComputePipelineState:p_gemv_q8_hc];
                    [enc setBytes:ocfg length:12 atIndex:0];
                    [enc setBuffer:L->attn_output.buf offset:L->attn_output.off atIndex:1];
                    [enc setBuffer:b_attn_out offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down offset:0 atIndex:3];
                    [enc setBuffer:b_res_hc offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                /* HC FFN (now quantized to Q8_0 -> 260 TGs!) */
                [enc setComputePipelineState:(L->hc_ffn_down.ggml_type == 8 ? p_hc_down_q8 : p_hc_down_bf)];
                [enc setBytes:hd_cfg length:12 atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:2];
                [enc setBuffer:L->hc_ffn_down.buf offset:L->hc_ffn_down.off atIndex:3];
                [enc setBuffer:b_hc_down offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(L->hc_ffn_down.ggml_type == 8 ? 260 : 130, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:(L->hc_ffn_up.ggml_type == 8 ? p_hc_up_q8 : p_hc_up_bf)];
                [enc setBytes:hu_cfg length:8 atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:2];
                [enc setBuffer:b_hc_down offset:0 atIndex:3];
                [enc setBuffer:L->hc_ffn_up.buf offset:L->hc_ffn_up.off atIndex:4];
                [enc setBuffer:b_cur offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                /* MoE Router + Top-8 + Fused Gate/Up/SwiGLU + Fused Down/Shexp/HC-Post */
                [enc setComputePipelineState:p_router];
                [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:0];
                [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:1];
                [enc setBuffer:b_cur offset:0 atIndex:2];
                [enc setBuffer:b_r_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_topk8];
                [enc setBuffer:b_r_logits offset:0 atIndex:0];
                [enc setBuffer:b_top_ids offset:0 atIndex:1];
                [enc setBuffer:b_top_w offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_moe_gu];
                [enc setBuffer:L->ffn_gate_exps.buf offset:L->ffn_gate_exps.off atIndex:0];
                [enc setBuffer:L->ffn_up_exps.buf offset:L->ffn_up_exps.off atIndex:1];
                [enc setBuffer:L->ffn_gate_shexp.buf offset:L->ffn_gate_shexp.off atIndex:2];
                [enc setBuffer:L->ffn_up_shexp.buf offset:L->ffn_up_shexp.off atIndex:3];
                [enc setBuffer:b_cur offset:0 atIndex:4];
                [enc setBuffer:b_top_ids offset:0 atIndex:5];
                [enc setBuffer:b_moe_act offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(64, 9, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_moe_down];
                [enc setBuffer:L->ffn_down_exps.buf offset:L->ffn_down_exps.off atIndex:0];
                [enc setBuffer:L->ffn_down_shexp.buf offset:L->ffn_down_shexp.off atIndex:1];
                [enc setBuffer:b_moe_act offset:0 atIndex:2];
                [enc setBuffer:b_top_ids offset:0 atIndex:3];
                [enc setBuffer:b_top_w offset:0 atIndex:4];
                [enc setBuffer:b_hc_down offset:0 atIndex:5];
                [enc setBuffer:b_res_hc offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            if (compute_logits) {
                uint32_t ohd_cfg[3] = {2048, 256, 256};
                [enc setComputePipelineState:(out_hc_down.ggml_type == 8 ? p_hc_down_q8 : p_hc_down_bf)];
                [enc setBytes:ohd_cfg length:12 atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:out_hc_norm.buf offset:out_hc_norm.off atIndex:2];
                [enc setBuffer:out_hc_down.buf offset:out_hc_down.off atIndex:3];
                [enc setBuffer:b_hc_down offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(out_hc_down.ggml_type == 8 ? 256 : 128, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t ohu_cfg[2] = {2048, 256};
                [enc setComputePipelineState:(out_hc_up.ggml_type == 8 ? p_hc_up_q8 : p_hc_up_bf)];
                [enc setBytes:ohu_cfg length:8 atIndex:0];
                [enc setBuffer:b_res_hc offset:0 atIndex:1];
                [enc setBuffer:out_hc_norm.buf offset:out_hc_norm.off atIndex:2];
                [enc setBuffer:b_hc_down offset:0 atIndex:3];
                [enc setBuffer:out_hc_up.buf offset:out_hc_up.off atIndex:4];
                [enc setBuffer:b_cur offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t lm_cfg[2] = {2048, 248320};
                [enc setComputePipelineState:p_gemv_q8];
                [enc setBytes:lm_cfg length:8 atIndex:0];
                [enc setBuffer:out_weight.buf offset:out_weight.off atIndex:1];
                [enc setBuffer:b_cur offset:0 atIndex:2];
                [enc setBuffer:b_logits offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(15520, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                /* 2-stage parallel argmax -> writes winning token directly into b_tok_in! */
                uint32_t nv = 248320, ntgs = 64;
                [enc setComputePipelineState:p_argmax1];
                [enc setBytes:&nv length:4 atIndex:0];
                [enc setBuffer:b_logits offset:0 atIndex:1];
                [enc setBuffer:b_am_vals offset:0 atIndex:2];
                [enc setBuffer:b_am_idxs offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_argmax2];
                [enc setBytes:&ntgs length:4 atIndex:0];
                [enc setBuffer:b_am_vals offset:0 atIndex:1];
                [enc setBuffer:b_am_idxs offset:0 atIndex:2];
                [enc setBuffer:b_tok_in offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            [enc endEncoding];
            return cb;
        };

        /* Prefill with overlapped CPU command encoding */
        double tp0 = q4_now_sec();
        id<MTLCommandBuffer> cb_cur = nil;
        id<MTLCommandBuffer> cb_next = nil;
        for (size_t i = 0; i < n_prompt; i++) {
            hist[hist_len++] = prompt_ids[i];
            ple_gather_iq4nl_cpu(&mf, ple_cpu_base, hist, hist_len, (float *)[b_ple_emb contents]);
            *(int32_t *)[b_tok_in contents] = prompt_ids[i];
            cb_cur = cb_next ? cb_next : encode_step(pos, (i + 1 == n_prompt));
            [cb_cur commit];
            /* Pre-encode next step WHILE GPU executes current token! */
            if (i + 1 < n_prompt) {
                cb_next = encode_step(pos + 1, (i + 2 == n_prompt));
            } else {
                cb_next = encode_step(pos + 1, 1); /* pre-encode decode step 0! */
            }
            [cb_cur waitUntilCompleted];
            if ([cb_cur status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "qwen4: Metal error: %s\n", [[[cb_cur error] localizedDescription] UTF8String]);
                return -1;
            }
            pos++;
        }
        int32_t next = *(int32_t *)[b_tok_in contents];
        double t_pre = q4_now_sec() - tp0;

        /* Decode with zero-stall overlapped CPU encoding + GPU execution */
        double td0 = q4_now_sec();
        double ple_sec = 0.0;
        int n_gen = 0;
        char piece[256];
        for (int step = 0; step < max_new; step++) {
            if ((uint32_t)next == mf.tok_gguf.eos_id || next == 248046 || next == 248044) break;
            n_gen++;
            if (step + 1 < max_new) {
                /* Token `next` is already in b_tok_in (written by GPU argmax!) */
                double tp = q4_now_sec();
                hist[hist_len++] = next;
                ple_gather_iq4nl_cpu(&mf, ple_cpu_base, hist, hist_len, (float *)[b_ple_emb contents]);
                ple_sec += q4_now_sec() - tp;

                /* Commit pre-encoded cb_next IMMEDIATELY -> GPU starts flying! */
                cb_cur = cb_next;
                [cb_cur commit];

                /* While GPU executes cb_cur (~8.5 ms), print token AND encode cb_next! */
                size_t plen = ai_tokenizer_decode_piece(&tok, next, piece, sizeof(piece));
                fwrite(piece, 1, plen, stdout);
                fflush(stdout);

                if (step + 2 < max_new) {
                    cb_next = encode_step(pos + 1, 1);
                } else {
                    cb_next = nil;
                }

                [cb_cur waitUntilCompleted];
                if ([cb_cur status] != MTLCommandBufferStatusCompleted) {
                    fprintf(stderr, "qwen4: Metal error: %s\n", [[[cb_cur error] localizedDescription] UTF8String]);
                    return -1;
                }
                gpu_dec_sec += [cb_cur GPUEndTime] - [cb_cur GPUStartTime];
                pos++;
                next = *(int32_t *)[b_tok_in contents];
            } else {
                size_t plen = ai_tokenizer_decode_piece(&tok, next, piece, sizeof(piece));
                fwrite(piece, 1, plen, stdout);
                fflush(stdout);
            }
        }
        cb_cur = nil; cb_next = nil;
        double t_dec = q4_now_sec() - td0;
        int dsteps = n_gen > 1 ? (n_gen - 1) : 1;
        printf("\n");
        fprintf(stderr, "\n[qwen4-35b-a3b Q8_0] prefill: %.1f tok/s (%zu tok) | decode: %.1f tok/s (%.2f ms/tok, %d tok) | GPU active: %.1f tok/s (%.2f ms/tok) | PLE: %.2f ms/tok\n",
                (double)n_prompt / t_pre, n_prompt,
                (double)dsteps / t_dec, (t_dec * 1e3) / dsteps, n_gen,
                gpu_dec_sec > 0 ? (double)dsteps / gpu_dec_sec : 0.0,
                gpu_dec_sec > 0 ? (gpu_dec_sec * 1e3) / dsteps : 0.0,
                (ple_sec * 1e3) / dsteps);

        free(hist);
        free(layers); free(gdn_idx); free(attn_idx);
        /* Release shard windows */
        for (int s = 0; s < mf.n_shards; s++) {
            for (int w = 0; w < mf.shards[s].n_windows; w++) mf.shards[s].win_buf[w] = nil;
            if (mf.shards[s].mmap_base && mf.shards[s].mmap_base != MAP_FAILED) {
                munmap(mf.shards[s].mmap_base, mf.shards[s].mmap_size);
            }
        }
    }

    for (size_t i = 0; i < mf.n_tensors; i++) free(mf.tensors[i].name);
    free(mf.tensors);
    ai_tokenizer_free(&tok);
    gguf_close(&mf.tok_gguf);
    return 0;
}
