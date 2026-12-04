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

/* Quantize BF16 tensor [n_elems] -> native 34-byte Q8_0 blocks in parallel on CPU */
static void q4_bf16_to_q8(const uint16_t *src, uint8_t *dst, size_t n_elems)
{
    size_t n_blocks = n_elems / 32;
    dispatch_apply(n_blocks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t b) {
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
    });
}

int mlxasm_run_qwen4(const char *shard0_path, const char *shader_path,
                     const char *prompt, int max_new, int raw)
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
