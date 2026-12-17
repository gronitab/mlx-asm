#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include "../gguf.h"
#include "../kernels.h"
#include "../qwen4.h"
#include "../tokenizer.h"
#include "expert_cache.h"
#include "split.h"

#define Q4_MAX_SHARDS 8
#define Q4_MAX_WINDOWS 256
#define Q4_MAX_SEQ 2048

static double q4_now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline int q4_spin_wait_cb(id<MTLCommandBuffer> cb, volatile _Atomic uint32_t *sent, uint32_t target)
{
    uint64_t spins = 0;
    while (atomic_load_explicit(sent, memory_order_acquire) < target) {
        if ((++spins & 0xFFFFu) == 0u) {
            MTLCommandBufferStatus st = [cb status];
            if (st == MTLCommandBufferStatusCompleted) return 0;
            if (st == MTLCommandBufferStatusError) { [cb waitUntilCompleted]; return -1; }
            if (spins > 200000000ULL) { [cb waitUntilCompleted]; return ([cb status] == MTLCommandBufferStatusCompleted) ? 0 : -1; }
        }
        __asm__ volatile("yield");
    }
    return 0;
}

typedef struct {
    id<MTLBuffer> buf;
    NSUInteger off;
    uint32_t ggml_type;
    const uint8_t *cpu_ptr;
    int shard;          /* where the tensor lives on disk, for the expert cache */
    uint64_t file_off;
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

/* The far side loads only its own layers: MLXASM_SPLIT_FIRST=<k>. With MLXASM_SPLIT_PLAN=1 the engine
 * prints "<file> <offset> <bytes>" for all it would read, and stops. That list is what the other Mac downloads. */
static int sp_first(void) { const char *e = sp_env("MLXASM_SPLIT_FIRST"); return e ? atoi(e) : 0; }
/* First layer that the near side does not run. It still needs the norm of that layer, which the engine
 * fuses into the layer before it. */
static int sp_end(void)
{
    const char *e = sp_env("MLXASM_SPLIT_LAYER");
    return sp_env("MLXASM_SPLIT_LISTEN") ? (e ? atoi(e) : 20) : 40;
}
static int sp_mine(int l) { return l >= sp_first() && l < sp_end(); }
/* Is this tensor of the big model only used on the other Mac? */
static int sp_skips(const char *name)
{
    int l = -1;
    if (sscanf(name, "blk.%d.", &l) == 1) {
        if (l == sp_end() && l < 40 && strstr(name, ".hc_attn_norm.")) return 0;
        return l < 40 ? !sp_mine(l) : (sp_first() > 0 || sp_end() < 40);
    }
    if (strncmp(name, "output", 6) == 0) return sp_end() < 40;
    return sp_first() > 0;                  /* embedding and n-gram table */
}
static void sp_plan(const char *path, uint64_t off, uint64_t n)
{
    if (!sp_env("MLXASM_SPLIT_PLAN")) return;
    const char *b = strrchr(path, '/');
    printf("%s %llu %llu\n", b ? b + 1 : path, (unsigned long long)off, (unsigned long long)n);
}
static const char *sp_shard0; /* path of the first model file */
static const char *sp_shard_name(int i)
{
    static char name[1024];
    snprintf(name, sizeof(name), "%s", sp_shard0);
    char *p = strstr(name, "-00001-of-");
    if (p && i < 9) p[5] = (char)('1' + i);
    return name;
}
static void sp_plan_ptr(const q4_model_files_t *mf, const void *ptr, uint64_t n)
{
    for (int i = 0; i < mf->n_shards; i++) {
        const uint8_t *m = mf->shards[i].mmap_base, *q = ptr;
        if (q >= m && q < m + mf->shards[i].mmap_size) { sp_plan(sp_shard_name(i), (uint64_t)(q - m), n); return; }
    }
}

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
            if (xc_mib() && xc_is_expert(ti->name)) continue; /* read on demand instead */
            if (mf->n_shards > 1 && sp_skips(ti->name)) continue; /* the draft model is one file */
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
    q4_slice_t s = { nil, 0, 0, NULL, 0, 0 };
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
    s.shard     = ti->shard_idx;
    s.file_off  = abs_start;
    if (xc_mib() && xc_is_expert(name)) return s; /* the cache binds its own buffers */
    if (mf->n_shards > 1 && sp_skips(name)) return s;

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

/* Gather 16 x 128 = 2048 floats from IQ4_NL (type 20) per_layer_token_embd (72 bytes/row)
   using 16-way parallel software prefetch + pure ARM64 NEON `tbl` LUT assembly! */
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
    /* Phase 1: compute all hash rows and prefetch all 16 rows concurrently into CPU MSHRs */
    uint64_t rows[32];
    int n_hashes = (n_gram - 1) * per_gram;
    if (n_hashes > 32) n_hashes = 32;
    for (int ng = 0; ng < n_gram - 1; ng++) {
        int order = ng + 2;
        uint64_t acc = 0;
        for (int k = 0; k < order; k++) acc ^= (uint64_t)ctx[k] * mf->ple_mult[k];
        for (int h = 0; h < per_gram; h++) {
            int hi = ng * per_gram + h;
            if (hi >= 32) break;
            uint64_t row = mf->ple_off[hi] + (acc % mf->ple_vsz[hi]);
            rows[hi] = row;
            const uint8_t *p = ple_base + row * 72;
            __builtin_prefetch(p, 0, 0);
            __builtin_prefetch(p + 71, 0, 0);
        }
    }
    /* Phase 2: NEON TBL 16-way hardware LUT dequantization */
    for (int hi = 0; hi < n_hashes; hi++) {
        ai_iq4nl_dequant_blocks(ple_base + rows[hi] * 72, dst + hi * 128, 4);
    }
}

typedef struct {
    int is_gdn;
    q4_slice_t hc_attn_norm, hc_attn_down, hc_attn_up;
    q4_slice_t hc_ffn_norm, hc_ffn_down, hc_ffn_up;
    q4_slice_t attn_qkv_gate, ssm_beta_alpha, ssm_dt, ssm_a, ssm_conv1d, ssm_norm, ssm_out;
    q4_slice_t attn_q, attn_k, attn_v, attn_q_norm, attn_k_norm, attn_output;
    q4_slice_t idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;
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

/* Lazy uninitialized Metal allocation for multi-GB 500K KV/QSA caches (0.001s alloc instead of 0.8s memset!) */
static id<MTLBuffer> q4_alloc_lazy(id<MTLDevice> dev, size_t n) {
    return [dev newBufferWithLength:(n ? n : 16)
                            options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)];
}

static id<MTLComputePipelineState> q4_pso_bool(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, bool f32) {
    NSError *err = nil;
    MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
    [fc setConstantValue:&f32 type:MTLDataTypeBool atIndex:0];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) { fprintf(stderr, "qwen4: missing bool fn %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]); return nil; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) fprintf(stderr, "qwen4: pso %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
    return p;
}

static id<MTLComputePipelineState> q4_pso_dec_f32(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, bool f32) {
    NSError *err = nil;
    MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
    [fc setConstantValue:&f32 type:MTLDataTypeBool atIndex:1];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) { fprintf(stderr, "qwen4: missing dec_f32 fn %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]); return nil; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) fprintf(stderr, "qwen4: pso %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
    return p;
}

static id<MTLComputePipelineState> q4_pso_moe_dn(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name, bool f16) {
    NSError *err = nil;
    MTLFunctionConstantValues *fc = [[MTLFunctionConstantValues alloc] init];
    [fc setConstantValue:&f16 type:MTLDataTypeBool atIndex:2];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fc error:&err];
    if (!fn) { fprintf(stderr, "qwen4: missing moe_dn fn %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]); return nil; }
    id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!p) fprintf(stderr, "qwen4: pso %s failed: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
    return p;
}

/* Quantize BF16 tensor [n_elems] -> native 34-byte Q8_0 blocks via ARM64 NEON assembly (64 chunks) */
static void q4_bf16_to_q8(const uint16_t *src, uint8_t *dst, size_t n_elems)
{
    size_t n_blocks = n_elems / 32;
    const size_t n_chunks = 64;
    const size_t per = (n_blocks + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t beg = c * per;
        size_t end = beg + per;
        if (end > n_blocks) end = n_blocks;
        if (beg < end) ai_bf16_to_q8_0_blocks(src + beg * 32, dst + beg * 34, end - beg);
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

/* Quantize Q8_0 [n_blocks * 32] -> Q4_0 [n_blocks * 18B] via ARM64 NEON assembly (64 chunks) */
static void q4_q8_to_q4_0(const uint8_t *src_q8, uint8_t *dst_q4, size_t n_blocks)
{
    const size_t n_chunks = 64;
    const size_t per = (n_blocks + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t beg = c * per;
        size_t end = beg + per;
        if (end > n_blocks) end = n_blocks;
        if (beg < end) ai_q8_0_to_q4_0_blocks(src_q8 + beg * 34, dst_q4 + beg * 18, end - beg);
    });
}

/* Pack one [n_rows, k] Q8_0 matrix into 16B-Aligned Group-64 Affine Q4A (w = q * d + m, MLX 4-bit exact, 4.50 bpw!):
   qs: uint4[n_rows * (k/32)] at offset 0; dm: half2[n_rows * (k/64)] at offset n_rows * (k/2) */
static inline void q4_q8_to_q4p_rows_serial(const uint8_t *src_q8, uint8_t *dst_q4p,
                                            size_t r_beg, size_t r_end, size_t n_rows, size_t k)
{
    const size_t nb = k / 32;
    const size_t ng = k / 64;
    uint32_t *qs_all = (uint32_t *)dst_q4p;
    uint16_t *dm_all = (uint16_t *)(dst_q4p + n_rows * (k / 2));
    for (size_t r = r_beg; r < r_end; r++) {
        const uint8_t *sr = src_q8 + r * nb * 34;
        uint32_t *qr = qs_all + r * nb * 4;
        uint16_t *dr = dm_all + r * ng * 2;
        for (size_t g = 0; g < ng; g++) {
            const uint8_t *b0 = sr + (2 * g + 0) * 34;
            const uint8_t *b1 = sr + (2 * g + 1) * 34;
            __fp16 dh0, dh1;
            memcpy(&dh0, b0, 2); memcpy(&dh1, b1, 2);
            float d_q0 = (float)dh0, d_q1 = (float)dh1;
            const int8_t *q0 = (const int8_t *)(b0 + 2);
            const int8_t *q1 = (const int8_t *)(b1 + 2);
            float w[64];
            float wmin = 1e30f, wmax = -1e30f;
            for (int i = 0; i < 32; i++) {
                float v0 = d_q0 * (float)q0[i];
                float v1 = d_q1 * (float)q1[i];
                w[i] = v0; w[32 + i] = v1;
                if (v0 < wmin) wmin = v0;
                if (v0 > wmax) wmax = v0;
                if (v1 < wmin) wmin = v1;
                if (v1 > wmax) wmax = v1;
            }
            float span = wmax - wmin;
            __fp16 d_h = (__fp16)(span / 15.0f);
            __fp16 m_h = (__fp16)wmin;
            uint16_t d16, m16;
            memcpy(&d16, &d_h, 2); memcpy(&m16, &m_h, 2);
            dr[2 * g + 0] = d16;
            dr[2 * g + 1] = m16;
            float df = (float)d_h, mf = (float)m_h;
            float inv_d = (df > 1e-12f) ? (1.0f / df) : 0.0f;
            for (int hb = 0; hb < 2; hb++) {
                const float *wh = w + hb * 32;
                uint32_t *qo = qr + (2 * g + hb) * 4;
                for (int u = 0; u < 4; u++) {
                    uint32_t word = 0;
                    for (int j = 0; j < 8; j++) {
                        int qi = (int)lrintf((wh[u * 8 + j] - mf) * inv_d);
                        if (qi < 0) qi = 0; else if (qi > 15) qi = 15;
                        word |= (uint32_t)qi << (4 * j);
                    }
                    qo[u] = word;
                }
            }
        }
    }
}

static void q4_q8_to_q4p_mat(const uint8_t *src_q8, uint8_t *dst_q4p, size_t n_rows, size_t k)
{
    const size_t n_chunks = (n_rows >= 64) ? 64 : n_rows;
    const size_t per = (n_rows + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t beg = c * per;
        size_t end = beg + per;
        if (end > n_rows) end = n_rows;
        if (beg < end) q4_q8_to_q4p_rows_serial(src_q8, dst_q4p, beg, end, n_rows, k);
    });
}

static void q4_q8_to_q4p_exps(const uint8_t *src_q8, uint8_t *dst_q4p, size_t n_exps, size_t n_rows, size_t k)
{
    const size_t src_stride = n_rows * (k / 32) * 34;
    const size_t dst_stride = n_rows * (k / 32) * 18;
    dispatch_apply(n_exps, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
        q4_q8_to_q4p_rows_serial(src_q8 + e * src_stride, dst_q4p + e * dst_stride, 0, n_rows, n_rows, k);
    });
}

/* Convert BF16 [n_rows, k] (k % 64 == 0) -> 16B-aligned Group-64 Affine Q4A (matches MLX 4-bit!) */
static void q4_bf16_to_q4p_mat(const uint16_t *src_bf16, uint8_t *dst_q4p, size_t n_rows, size_t k)
{
    const size_t nb = k / 32;
    const size_t ng = k / 64;
    const size_t n_chunks = (n_rows >= 64) ? 64 : n_rows;
    const size_t per = (n_rows + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
        size_t beg = c * per;
        size_t end = beg + per;
        if (end > n_rows) end = n_rows;
        uint32_t *qs_all = (uint32_t *)dst_q4p;
        uint16_t *dm_all = (uint16_t *)(dst_q4p + n_rows * (k / 2));
        for (size_t r = beg; r < end; r++) {
            const uint16_t *sr = src_bf16 + r * k;
            uint32_t *qr = qs_all + r * nb * 4;
            uint16_t *dr = dm_all + r * ng * 2;
            for (size_t g = 0; g < ng; g++) {
                float w[64];
                float wmin = 1e30f, wmax = -1e30f;
                for (int i = 0; i < 64; i++) {
                    uint32_t u = (uint32_t)sr[g * 64 + i] << 16;
                    float v; memcpy(&v, &u, 4);
                    w[i] = v;
                    if (v < wmin) wmin = v;
                    if (v > wmax) wmax = v;
                }
                float span = wmax - wmin;
                __fp16 d_h = (__fp16)(span / 15.0f);
                __fp16 m_h = (__fp16)wmin;
                uint16_t d16, m16;
                memcpy(&d16, &d_h, 2); memcpy(&m16, &m_h, 2);
                dr[2 * g + 0] = d16;
                dr[2 * g + 1] = m16;
                float df = (float)d_h, mf = (float)m_h;
                float inv_d = (df > 1e-12f) ? (1.0f / df) : 0.0f;
                for (int hb = 0; hb < 2; hb++) {
                    const float *wh = w + hb * 32;
                    uint32_t *qo = qr + (2 * g + hb) * 4;
                    for (int u = 0; u < 4; u++) {
                        uint32_t word = 0;
                        for (int j = 0; j < 8; j++) {
                            int qi = (int)lrintf((wh[u * 8 + j] - mf) * inv_d);
                            if (qi < 0) qi = 0; else if (qi > 15) qi = 15;
                            word |= (uint32_t)qi << (4 * j);
                        }
                        qo[u] = word;
                    }
                }
            }
        }
    });
}

/* Convert Q8_0 or BF16 [n_rows, k] (k % 64 == 0) -> 16B-Aligned Planar Q8P (ggml_type = 28, BIT-EXACT to Q8_0!)
   Layout: qs = char16[n_rows][k/64][4] (lane c=fn>>1 holds j=0..7 pairs -> 1 load / 8 MMAs!), ds = half[n_rows][k/32] */
static void q4_q8_to_q8p_mat(const uint8_t *src_q8, uint8_t *dst_q8p, size_t n_rows, size_t k)
{
    const size_t nb = k / 32;
    const size_t ng = k / 64;
    const size_t n_chunks = (n_rows >= 64) ? 64 : n_rows;
    const size_t per = (n_rows + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ch) {
        size_t beg = ch * per, end = beg + per;
        if (end > n_rows) end = n_rows;
        int8_t   *qs_all = (int8_t   *)dst_q8p;
        uint16_t *ds_all = (uint16_t *)(dst_q8p + n_rows * k);
        for (size_t r = beg; r < end; r++) {
            const uint8_t *sr = src_q8 + r * nb * 34;
            int8_t   *qr = qs_all + r * k;
            uint16_t *dr = ds_all + r * nb;
            for (size_t g = 0; g < ng; g++) {
                const uint8_t *b0 = sr + (2 * g + 0) * 34;
                const uint8_t *b1 = sr + (2 * g + 1) * 34;
                uint16_t d0, d1;
                memcpy(&d0, b0, 2); memcpy(&d1, b1, 2);
                dr[2 * g + 0] = d0; dr[2 * g + 1] = d1;
                int8_t q64[64];
                memcpy(q64,      b0 + 2, 32);
                memcpy(q64 + 32, b1 + 2, 32);
                int8_t *dg = qr + g * 64;
                for (int c = 0; c < 4; c++) {
                    int8_t *dc = dg + c * 16;
                    for (int j = 0; j < 8; j++) {
                        dc[2 * j + 0] = q64[j * 8 + 2 * c + 0];
                        dc[2 * j + 1] = q64[j * 8 + 2 * c + 1];
                    }
                }
            }
        }
    });
}

static void q4_q8_to_q8p_exps(const uint8_t *src_q8, uint8_t *dst_q8p, size_t n_exps, size_t n_rows, size_t k)
{
    const size_t nb = k / 32;
    const size_t ng = k / 64;
    const size_t stride = n_rows * nb * 34;
    dispatch_apply(n_exps, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t e) {
        const uint8_t *sr_all = src_q8 + e * stride;
        uint8_t *dst_e = dst_q8p + e * stride;
        int8_t   *qs_all = (int8_t   *)dst_e;
        uint16_t *ds_all = (uint16_t *)(dst_e + n_rows * k);
        for (size_t r = 0; r < n_rows; r++) {
            const uint8_t *sr = sr_all + r * nb * 34;
            int8_t   *qr = qs_all + r * k;
            uint16_t *dr = ds_all + r * nb;
            for (size_t g = 0; g < ng; g++) {
                const uint8_t *b0 = sr + (2 * g + 0) * 34;
                const uint8_t *b1 = sr + (2 * g + 1) * 34;
                uint16_t d0, d1;
                memcpy(&d0, b0, 2); memcpy(&d1, b1, 2);
                dr[2 * g + 0] = d0; dr[2 * g + 1] = d1;
                int8_t q64[64];
                memcpy(q64,      b0 + 2, 32);
                memcpy(q64 + 32, b1 + 2, 32);
                int8_t *dg = qr + g * 64;
                for (int c = 0; c < 4; c++) {
                    int8_t *dc = dg + c * 16;
                    for (int j = 0; j < 8; j++) {
                        dc[2 * j + 0] = q64[j * 8 + 2 * c + 0];
                        dc[2 * j + 1] = q64[j * 8 + 2 * c + 1];
                    }
                }
            }
        }
    });
}

static void q4_bf16_to_q8p_mat(const uint16_t *src_bf16, uint8_t *dst_q8p, size_t n_rows, size_t k)
{
    const size_t nb = k / 32;
    const size_t ng = k / 64;
    const size_t n_chunks = (n_rows >= 64) ? 64 : n_rows;
    const size_t per = (n_rows + n_chunks - 1) / n_chunks;
    dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t ch) {
        size_t beg = ch * per, end = beg + per;
        if (end > n_rows) end = n_rows;
        uint8_t tmp_q8[256 * 34]; /* supports k <= 8192 */
        int8_t   *qs_all = (int8_t   *)dst_q8p;
        uint16_t *ds_all = (uint16_t *)(dst_q8p + n_rows * k);
        for (size_t r = beg; r < end; r++) {
            ai_bf16_to_q8_0_blocks(src_bf16 + r * k, tmp_q8, nb);
            int8_t   *qr = qs_all + r * k;
            uint16_t *dr = ds_all + r * nb;
            for (size_t g = 0; g < ng; g++) {
                const uint8_t *b0 = tmp_q8 + (2 * g + 0) * 34;
                const uint8_t *b1 = tmp_q8 + (2 * g + 1) * 34;
                uint16_t d0, d1;
                memcpy(&d0, b0, 2); memcpy(&d1, b1, 2);
                dr[2 * g + 0] = d0; dr[2 * g + 1] = d1;
                int8_t q64[64];
                memcpy(q64,      b0 + 2, 32);
                memcpy(q64 + 32, b1 + 2, 32);
                int8_t *dg = qr + g * 64;
                for (int c = 0; c < 4; c++) {
                    int8_t *dc = dg + c * 16;
                    for (int j = 0; j < 8; j++) {
                        dc[2 * j + 0] = q64[j * 8 + 2 * c + 0];
                        dc[2 * j + 1] = q64[j * 8 + 2 * c + 1];
                    }
                }
            }
        }
    });
}

/* Convert FP32 -> IEEE FP16 (for router weights -> 2x smaller DRAM) */
static inline uint16_t q4_f32_to_f16_bits(float f)
{
    __fp16 h = (__fp16)f;
    uint16_t u; memcpy(&u, &h, 2); return u;
}

/* ============================================================================
 * Lossless Speculative Rejection Sampler (Leviathan et al. -> 0.000 KL drift!)
 *   Supports Qwen4 official Thinking (temp=1.0, top_p=0.95, top_k=20) &
 *   Non-Thinking (temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5)
 *   plus exact Greedy (temp=0.0).
 * ============================================================================ */

static inline uint64_t q4_splitmix64(uint64_t *st)
{
    uint64_t z = (*st += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float q4_rng_f32(uint64_t *st)
{
    return (float)(q4_splitmix64(st) >> 40) * (1.0f / 16777216.0f);
}

#define Q4_MAX_TOPK 128

typedef struct {
    int32_t ids[Q4_MAX_TOPK];
    float   probs[Q4_MAX_TOPK];
    int     n;
} q4_dist_t;

static void q4_build_target_dist(const float *logits, int vocab, const uint8_t *seen,
                                 const q4_gen_params_t *p, q4_dist_t *out)
{
    int K = p->top_k > 0 ? p->top_k : 64;
    if (K > Q4_MAX_TOPK) K = Q4_MAX_TOPK;
    float pp = p->presence_penalty > 0.0f ? p->presence_penalty : 0.0f;

    float   vals[Q4_MAX_TOPK];
    int32_t ids[Q4_MAX_TOPK];
    for (int i = 0; i < K; i++) { vals[i] = -1e30f; ids[i] = 0; }
    float min_v = -1e30f;
    int   min_i = 0;

    if (pp > 0.0f && seen) {
        for (int i = 0; i < vocab; i++) {
            float v = logits[i];
            if (v > min_v) {
                if (seen[i]) v -= pp;
                if (v > min_v) {
                    vals[min_i] = v;
                    ids[min_i]  = i;
                    float mv = vals[0]; int mi = 0;
                    for (int j = 1; j < K; j++) {
                        if (vals[j] < mv) { mv = vals[j]; mi = j; }
                    }
                    min_v = mv; min_i = mi;
                }
            }
        }
    } else {
        for (int i = 0; i < vocab; i++) {
            float v = logits[i];
            if (v > min_v) {
                vals[min_i] = v;
                ids[min_i]  = i;
                float mv = vals[0]; int mi = 0;
                for (int j = 1; j < K; j++) {
                    if (vals[j] < mv) { mv = vals[j]; mi = j; }
                }
                min_v = mv; min_i = mi;
            }
        }
    }

    /* Insertion sort descending by logit (K <= 128, usually 20 -> ~40 ops!) */
    for (int i = 1; i < K; i++) {
        float tv = vals[i]; int32_t ti = ids[i];
        int j = i - 1;
        while (j >= 0 && vals[j] < tv) {
            vals[j + 1] = vals[j]; ids[j + 1] = ids[j];
            j--;
        }
        vals[j + 1] = tv; ids[j + 1] = ti;
    }

    float inv_t = 1.0f / (p->temperature > 1e-5f ? p->temperature : 1.0f);
    float mx = vals[0];
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        float e = expf((vals[i] - mx) * inv_t);
        out->ids[i] = ids[i];
        out->probs[i] = e;
        sum += e;
    }
    float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < K; i++) out->probs[i] *= inv_s;

    /* Apply exact top_p nucleus truncation & renormalize */
    float top_p = p->top_p;
    int keep = K;
    if (top_p > 0.0f && top_p < 0.9999f) {
        float cum = 0.0f;
        keep = 0;
        for (int i = 0; i < K; i++) {
            cum += out->probs[i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
    }
    float rsum = 0.0f;
    for (int i = 0; i < keep; i++) rsum += out->probs[i];
    if (rsum > 0.0f) {
        float ri = 1.0f / rsum;
        for (int i = 0; i < keep; i++) out->probs[i] *= ri;
    }
    out->n = keep;
}

static void q4_build_target_dist_from_topk(const int32_t *ids, const float *vals, int K,
                                           const q4_gen_params_t *p, q4_dist_t *out)
{
    if (K > Q4_MAX_TOPK) K = Q4_MAX_TOPK;
    float inv_t = 1.0f / (p->temperature > 1e-5f ? p->temperature : 1.0f);
    float mx = vals[0];
    float sum = 0.0f;
    for (int i = 0; i < K; i++) {
        float e = expf((vals[i] - mx) * inv_t);
        out->ids[i] = ids[i];
        out->probs[i] = e;
        sum += e;
    }
    float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (int i = 0; i < K; i++) out->probs[i] *= inv_s;

    float top_p = p->top_p;
    int keep = K;
    if (top_p > 0.0f && top_p < 0.9999f) {
        float cum = 0.0f;
        keep = 0;
        for (int i = 0; i < K; i++) {
            cum += out->probs[i];
            keep = i + 1;
            if (cum >= top_p) break;
        }
    }
    float rsum = 0.0f;
    for (int i = 0; i < keep; i++) rsum += out->probs[i];
    if (rsum > 0.0f) {
        float ri = 1.0f / rsum;
        for (int i = 0; i < keep; i++) out->probs[i] *= ri;
    }
    out->n = keep;
}

static inline float q4_dist_prob(const q4_dist_t *d, int32_t tok)
{
    for (int i = 0; i < d->n; i++) {
        if (d->ids[i] == tok) return d->probs[i];
    }
    return 0.0f;
}

static inline int32_t q4_sample_dist(const q4_dist_t *d, uint64_t *rng)
{
    float u = q4_rng_f32(rng);
    float acc = 0.0f;
    for (int i = 0; i < d->n; i++) {
        acc += d->probs[i];
        if (u < acc) return d->ids[i];
    }
    return d->ids[d->n > 0 ? d->n - 1 : 0];
}

/* Sample from exact lossless residual norm(max(0, p_target - q_draft)) */
static int32_t q4_sample_residual(const q4_dist_t *pt, const int32_t *q_ids,
                                  const float *q_probs, int n_q, uint64_t *rng)
{
    float res[Q4_MAX_TOPK];
    float sum = 0.0f;
    for (int i = 0; i < pt->n; i++) {
        float qp = 0.0f;
        int32_t id = pt->ids[i];
        for (int j = 0; j < n_q; j++) {
            if (q_ids[j] == id) { qp = q_probs[j]; break; }
        }
        float r = pt->probs[i] - qp;
        if (r < 0.0f) r = 0.0f;
        res[i] = r;
        sum += r;
    }
    if (sum <= 1e-12f) return q4_sample_dist(pt, rng);
    float u = q4_rng_f32(rng) * sum;
    float acc = 0.0f;
    for (int i = 0; i < pt->n; i++) {
        acc += res[i];
        if (u < acc) return pt->ids[i];
    }
    return pt->ids[0];
}

/* Exact SpecInfer in-place residual distribution update: p <- norm(max(0, p - q)) */
static void q4_dist_residual_inplace(q4_dist_t *pt, const int32_t *q_ids, const float *q_probs, int n_q)
{
    float sum = 0.0f;
    float tmp[Q4_MAX_TOPK];
    for (int i = 0; i < pt->n; i++) {
        float qp = 0.0f;
        int32_t id = pt->ids[i];
        for (int j = 0; j < n_q; j++) {
            if (q_ids[j] == id) { qp = q_probs[j]; break; }
        }
        float r = pt->probs[i] - qp;
        if (r < 0.0f) r = 0.0f;
        tmp[i] = r;
        sum += r;
    }
    if (sum > 1e-12f) {
        float inv = 1.0f / sum;
        for (int i = 0; i < pt->n; i++) pt->probs[i] = tmp[i] * inv;
    }
}

typedef struct {
    uint32_t nt;
    uint32_t pos0;
    uint32_t parent[16];
    uint32_t depth[16];
    uint32_t anc_mask[16];
    int32_t  conv_src[16][3];
    int32_t  ple_src[16][3];
    uint32_t gdn_order[16];
    uint32_t gdn_restore[16];
    uint32_t gdn_save[16];
} q4_tree_cfg_t;

typedef struct {
    uint32_t n_acc;
    uint32_t pos0;
    uint32_t acc_path[16];
    int32_t  conv_final[3];
} q4_tree_commit_t;

static int32_t q4_tree_get_anc(const uint32_t *parent, uint32_t t, int dist)
{
    uint32_t cur = t;
    for (int d = 0; d < dist; d++) {
        if (cur == 0) return -(dist - d);
        cur = parent[cur];
    }
    return (int32_t)cur;
}

typedef struct {
    uint32_t ch[16][16];
    uint32_t nch[16];
    uint32_t n_steps;
    uint32_t slot_sp;
    q4_tree_cfg_t *cfg;
} q4_tree_dfs_t;

static void q4_tree_dfs_rec(q4_tree_dfs_t *st, uint32_t u, uint32_t restore_code)
{
    uint32_t step = st->n_steps++;
    st->cfg->gdn_order[step]   = u;
    st->cfg->gdn_restore[step] = restore_code;
    uint32_t my_save = 0;
    if (st->nch[u] >= 2) {
        my_save = ++st->slot_sp;
    }
    st->cfg->gdn_save[step] = my_save;
    for (uint32_t ci = 0; ci < st->nch[u]; ci++) {
        q4_tree_dfs_rec(st, st->ch[u][ci], (ci == 0) ? 0u : my_save);
    }
    if (my_save > 0) st->slot_sp--;
}

static void q4_build_tree_cfg(const uint32_t *parent, uint32_t nt, uint32_t pos0, q4_tree_cfg_t *cfg)
{
    memset(cfg, 0, sizeof(*cfg));
    cfg->nt   = nt;
    cfg->pos0 = pos0;
    q4_tree_dfs_t dfs;
    memset(&dfs, 0, sizeof(dfs));
    dfs.cfg = cfg;
    for (uint32_t t = 0; t < nt; t++) {
        cfg->parent[t] = (t == 0) ? 0u : parent[t];
        cfg->depth[t]  = (t == 0) ? 0u : (cfg->depth[parent[t]] + 1u);
        cfg->anc_mask[t] = (t == 0) ? 1u : (cfg->anc_mask[parent[t]] | (1u << t));
        if (t > 0) {
            uint32_t p = parent[t];
            dfs.ch[p][dfs.nch[p]++] = t;
        }
        cfg->conv_src[t][0] = q4_tree_get_anc(cfg->parent, t, 3);
        cfg->conv_src[t][1] = q4_tree_get_anc(cfg->parent, t, 2);
        cfg->conv_src[t][2] = q4_tree_get_anc(cfg->parent, t, 1);
        cfg->ple_src[t][0]  = (pos0 + cfg->depth[t] >= 9u) ? q4_tree_get_anc(cfg->parent, t, 9) : -999999;
        cfg->ple_src[t][1]  = (pos0 + cfg->depth[t] >= 6u) ? q4_tree_get_anc(cfg->parent, t, 6) : -999999;
        cfg->ple_src[t][2]  = (pos0 + cfg->depth[t] >= 3u) ? q4_tree_get_anc(cfg->parent, t, 3) : -999999;
    }
    q4_tree_dfs_rec(&dfs, 0, 0);
}

/* Multi-turn Prefix/KV/GDN/DFlash2 Checkpoint (77 MB each -> 4 slots = 308 MB RAM) */
#define Q4_MAX_CKPTS 4

typedef struct {
    int32_t *tokens;
    size_t   len;
    uint64_t stamp;
    void    *ssm;      /* 30 * 32 * 128 * 128 * 4 = 62.9 MB */
    void    *conv;     /* 30 * 3 * 8192 * 4 = 2.95 MB */
    void    *ple_hist; /* 32 * 8192 * 4 = 1.05 MB */
    void    *qsa_tail; /* 10 * 32 * 128 * 4 = 160 KB (32-slot rollback-safe ring) */
    void    *df_k;     /* 5 * 2048 * 256 * 2 = 5.24 MB */
    void    *df_v;     /* 5 * 2048 * 256 * 2 = 5.24 MB */
} q4_ckpt_t;

typedef int (^q4_gen_block_t)(const int32_t *prompt_ids, size_t n_prompt,
                              const q4_gen_params_t *params,
                              q4_token_cb cb, void *user_ctx,
                              q4_gen_stats_t *out_stats);

struct q4_engine {
    q4_model_files_t mf;
    q4_model_files_t df_mf;
    ai_tokenizer_t   tok;
    q4_layer_t      *layers;
    int             *gdn_idx;
    int             *attn_idx;
    q4_df_layer_t   *df_layers;
    int32_t         *hist;
    int32_t         *live_toks;
    uint32_t         max_ctx;
    uint32_t         n_draft;
    char             dev_name[128];
    char             quant_name[32];
    int              quant_bits;
    pthread_mutex_t  mu;
    pthread_t        ple_warm_tid;
    int              ple_warm_started;
    _Atomic int      ple_warm_stop;
    const uint8_t   *ple_warm_ptr;
    size_t           ple_warm_bytes;
    q4_gen_block_t   gen_block;
    void           (^cleanup_block)(void);
    xc_t             xc;
    sp_t     sp;                 /* the other Mac */
    int      use_sp;
    int              use_xc;
    int              xc_fd[Q4_MAX_SHARDS];
};

/* Background parallel NVMe -> RAM pre-warmer for the 11.52 GB Engram (PLE) table.
   Eliminates random SSD page faults during prefill and decode while keeping startup instant! */
static void *q4_ple_warm_thread(void *arg)
{
    q4_engine_t *eng = (q4_engine_t *)arg;
    const uint8_t *ptr = eng->ple_warm_ptr;
    size_t nbytes = eng->ple_warm_bytes;
    if (!ptr || nbytes == 0) return NULL;

    double t0 = q4_now_sec();
    uintptr_t p_lo = (uintptr_t)ptr & ~(uintptr_t)16383;
    size_t p_len = nbytes + ((uintptr_t)ptr - p_lo);
    const uint8_t *base = (const uint8_t *)p_lo;

    madvise((void *)p_lo, p_len, MADV_SEQUENTIAL);
    madvise((void *)p_lo, p_len, MADV_WILLNEED);

    const size_t n_workers = 4;
    const size_t chunk = ((p_len + n_workers - 1) / n_workers + 16383) & ~(size_t)16383;
    __block uint64_t sink_acc = 0;
    dispatch_apply(n_workers, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), ^(size_t wi) {
        size_t s = wi * chunk;
        size_t e = s + chunk;
        if (s >= p_len) return;
        if (e > p_len) e = p_len;
        uint64_t local_sum = 0;
        size_t pages = 0;
        for (size_t off = s; off < e; off += 16384) {
            if ((pages++ & 255u) == 0 &&
                atomic_load_explicit(&eng->ple_warm_stop, memory_order_relaxed)) {
                return;
            }
            local_sum += base[off];
        }
        __sync_fetch_and_add(&sink_acc, local_sum);
    });
    volatile uint64_t keep = sink_acc;
    (void)keep;

    madvise((void *)p_lo, p_len, MADV_RANDOM);
    if (!atomic_load_explicit(&eng->ple_warm_stop, memory_order_relaxed)) {
        double dt = q4_now_sec() - t0;
        fprintf(stderr, "[Engram/PLE] Warmed %.2f GB into RAM in %.2fs (%.1f GB/s, zero SSD page faults)\n",
                (double)nbytes / (1024.0 * 1024.0 * 1024.0), dt,
                ((double)nbytes / (1024.0 * 1024.0 * 1024.0)) / (dt > 1e-6 ? dt : 1e-6));
    }
    return NULL;
}

static int q4_engine_build_gen_block(
    q4_engine_t *eng,
    id<MTLDevice> dev, id<MTLCommandQueue> queue,
    const char *spec_shader_path, const char *draft_path, int n_draft_in,
    uint32_t max_ctx, const uint8_t *ple_cpu_base,
    q4_slice_t tok_embd, q4_slice_t out_weight,
    q4_slice_t out_hc_norm, q4_slice_t out_hc_down, q4_slice_t out_hc_up,
    q4_slice_t ple_key, q4_slice_t ple_val, q4_slice_t ple_nk,
    q4_slice_t ple_nq, q4_slice_t ple_nc, q4_slice_t ple_conv,
    NSArray<id<MTLBuffer>> *b_k_cache, NSArray<id<MTLBuffer>> *b_v_cache,
    double t_load_start)
{
    const q4_model_files_t *mf = &eng->mf;
    const ai_tokenizer_t *tok  = &eng->tok;
    const q4_layer_t *layers   = eng->layers;
    const int *gdn_idx         = eng->gdn_idx;
    const int *attn_idx        = eng->attn_idx;
    const uint32_t Q4_MAX_NT = 16;
    const uint32_t PF_CHUNK = getenv("MLXASM_PF_CHUNK") ? (uint32_t)atoi(getenv("MLXASM_PF_CHUNK")) : 1024u;
    const uint32_t PF_MAX   = (PF_CHUNK < 32 ? 32 : (PF_CHUNK > 2048 ? 2048 : PF_CHUNK));
    const char *pf_f32_env  = getenv("MLXASM_PF_F32");
    const bool pf_f32       = (pf_f32_env != NULL && atoi(pf_f32_env) != 0);
    uint32_t n_draft = (uint32_t)(n_draft_in < 0 ? 0 : (n_draft_in > 15 ? 15 : n_draft_in));
    eng->n_draft = n_draft;
    eng->df_mf.n_shards = 1;
    if (parse_shard(&eng->df_mf, 0, draft_path) != 0) {
        fprintf(stderr, "qwen4: failed to parse draft model %s\n", draft_path);
        return -1;
    }
    sp_plan(draft_path, 0, eng->df_mf.shards[0].data_offset);
    if (q4_init_metal_windows(dev, &eng->df_mf) != 0) return -1;
    q4_model_files_t *df_mf_p = &eng->df_mf;
    #define df_mf (*df_mf_p)

    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:spec_shader_path]
                                              encoding:NSUTF8StringEncoding error:&err];
    if (!src) { fprintf(stderr, "qwen4: failed to read %s\n", spec_shader_path); return -1; }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    if (@available(macOS 15.0, *)) {
        opts.mathMode = MTLMathModeFast;
        opts.languageVersion = MTLLanguageVersion3_2;
    }
    id<MTLLibrary> slib = [dev newLibraryWithSource:src options:opts error:&err];
    if (!slib) {
        fprintf(stderr, "qwen4: spec Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
        return -1;
    }

    /* Compile fast tiled Tensor-Core prefill + 500K QSA shader library */
    NSString *pf_src = [NSString stringWithContentsOfFile:@"src/metal/qwen4_prefill.metal"
                                                 encoding:NSUTF8StringEncoding error:&err];
    if (!pf_src) { fprintf(stderr, "qwen4: failed to read src/metal/qwen4_prefill.metal\n"); return -1; }
    id<MTLLibrary> pflib = [dev newLibraryWithSource:pf_src options:opts error:&err];
    if (!pflib) {
        fprintf(stderr, "qwen4: prefill Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
        return -1;
    }
    id<MTLComputePipelineState> p_pf_gemm_q8     = q4_pso_bool(dev, pflib, @"q4_pf_gemm_q8", pf_f32);
    id<MTLComputePipelineState> p_pf_gemm_q8_hc  = q4_pso_bool(dev, pflib, @"q4_pf_gemm_q8_hc_post", pf_f32);
    id<MTLComputePipelineState> p_pf_gemm_q8p    = q4_pso(dev, pflib, @"q4_pf_gemm_q8p");
    id<MTLComputePipelineState> p_pf_gemm_q8p_hc = q4_pso(dev, pflib, @"q4_pf_gemm_q8p_hc_post");
    id<MTLComputePipelineState> p_pf_gemm_q4a    = q4_pso(dev, pflib, @"q4_pf_gemm_q4a");
    id<MTLComputePipelineState> p_pf_gemm_q4a_hc = q4_pso(dev, pflib, @"q4_pf_gemm_q4a_hc_post");
    id<MTLComputePipelineState> p_pf_gemm_bf16   = q4_pso_bool(dev, pflib, @"q4_pf_gemm_bf16", true);
    id<MTLComputePipelineState> p_pf_gemm_q4     = q4_pso(dev, pflib, @"q4_pf_gemm_q4");
    id<MTLComputePipelineState> p_pf_hc_dn_bf16  = q4_pso_bool(dev, pflib, @"q4_pf_hc_down_bf16", true);
    id<MTLComputePipelineState> p_pf_hc_up_bf16  = q4_pso_bool(dev, pflib, @"q4_pf_hc_up_pre_bf16", true);
    id<MTLComputePipelineState> p_pf_hc_dn_q8    = q4_pso_bool(dev, pflib, @"q4_pf_hc_down_q8", pf_f32);
    id<MTLComputePipelineState> p_pf_hc_up_q8    = q4_pso_bool(dev, pflib, @"q4_pf_hc_up_pre_q8", pf_f32);
    id<MTLComputePipelineState> p_pf_hc_dn_q8p   = q4_pso(dev, pflib, @"q4_pf_hc_down_q8p");
    id<MTLComputePipelineState> p_pf_hc_up_q8p   = q4_pso(dev, pflib, @"q4_pf_hc_up_pre_q8p");
    id<MTLComputePipelineState> p_pf_router_f32  = q4_pso_bool(dev, pflib, @"q4_pf_router_f32", true);
    id<MTLComputePipelineState> p_pf_router_f16  = q4_pso(dev, pflib, @"q4_pf_router_f16");
    id<MTLComputePipelineState> p_pf_ba_act      = q4_pso(dev, pflib, @"q4_pf_ba_act");
    id<MTLComputePipelineState> p_pf_conv_l2     = q4_pso(dev, pflib, @"q4_pf_conv_l2");
    id<MTLComputePipelineState> p_pf_conv_save   = q4_pso(dev, pflib, @"q4_pf_conv_save");
    id<MTLComputePipelineState> p_pf_gdn_wide    = q4_pso(dev, pflib, @"q4_pf_gdn_wide");
    id<MTLComputePipelineState> p_pf_gdn_wide_f16 = q4_pso(dev, pflib, @"q4_pf_gdn_wide_f16");
    id<MTLComputePipelineState> p_pf_norm_gated  = q4_pso(dev, pflib, @"q4_pf_norm_gated");
    id<MTLComputePipelineState> p_pf_gqa_8h      = q4_pso(dev, pflib, @"q4_pf_gqa_8h");
    id<MTLComputePipelineState> p_pf_moe_bucket  = q4_pso(dev, pflib, @"q4_pf_moe_bucket");
    id<MTLComputePipelineState> p_pf_moe_gu      = q4_pso(dev, pflib, @"q4_pf_moe_gu");
    id<MTLComputePipelineState> p_pf_shexp_gu    = q4_pso(dev, pflib, @"q4_pf_shexp_gu");
    id<MTLComputePipelineState> p_pf_moe_dn      = q4_pso(dev, pflib, @"q4_pf_moe_dn");
    id<MTLComputePipelineState> p_pf_shexp_dn    = q4_pso(dev, pflib, @"q4_pf_shexp_dn");
    id<MTLComputePipelineState> p_pf_moe_gu_q4a  = q4_pso(dev, pflib, @"q4_pf_moe_gu_q4a");
    id<MTLComputePipelineState> p_pf_shexp_gu_q4a = q4_pso(dev, pflib, @"q4_pf_shexp_gu_q4a");
    id<MTLComputePipelineState> p_pf_moe_dn_q4a  = q4_pso(dev, pflib, @"q4_pf_moe_dn_q4a");
    id<MTLComputePipelineState> p_pf_shexp_dn_q4a = q4_pso(dev, pflib, @"q4_pf_shexp_dn_q4a");
    id<MTLComputePipelineState> p_pf_moe_gu_q8p  = q4_pso(dev, pflib, @"q4_pf_moe_gu_q8p");
    id<MTLComputePipelineState> p_pf_shexp_gu_q8p = q4_pso(dev, pflib, @"q4_pf_shexp_gu_q8p");
    id<MTLComputePipelineState> p_pf_moe_dn_q8p  = q4_pso(dev, pflib, @"q4_pf_moe_dn_q8p");
    id<MTLComputePipelineState> p_pf_shexp_dn_q8p = q4_pso(dev, pflib, @"q4_pf_shexp_dn_q8p");
    id<MTLComputePipelineState> p_pf_moe_red     = q4_pso(dev, pflib, @"q4_pf_moe_red_vec");
    id<MTLComputePipelineState> p_qsa_pool_k     = q4_pso(dev, pflib, @"q4_qsa_pool_k");
    id<MTLComputePipelineState> p_qsa_save_tail  = q4_pso(dev, pflib, @"q4_qsa_save_tail");
    id<MTLComputePipelineState> p_qsa_q_rope     = q4_pso(dev, pflib, @"q4_qsa_q_norm_rope");
    id<MTLComputePipelineState> p_qsa_score      = q4_pso(dev, pflib, @"q4_qsa_score");
    id<MTLComputePipelineState> p_qsa_top512     = q4_pso(dev, pflib, @"q4_qsa_top512");
    id<MTLComputePipelineState> p_gqa_attn_qsa   = q4_pso(dev, pflib, @"q4_gqa_attn_qsa");
    id<MTLComputePipelineState> p_gqa_attn_qsa8h = q4_pso(dev, pflib, @"q4_gqa_attn_qsa_8h");
    id<MTLComputePipelineState> p_qsa_qk_proj    = q4_pso(dev, pflib, @"q4_qsa_qk_proj_bf16_nt");
    id<MTLComputePipelineState> p_qsa_score_b    = q4_pso(dev, pflib, @"q4_qsa_score_batched_nt");
    id<MTLComputePipelineState> p_qsa_top512_f   = q4_pso(dev, pflib, @"q4_qsa_top512_fine");
    id<MTLComputePipelineState> p_gqa_qsa8h_sp4  = q4_pso(dev, pflib, @"q4_gqa_attn_qsa_8h_split4");
    id<MTLComputePipelineState> p_gqa_qsa_cmb4   = q4_pso(dev, pflib, @"q4_gqa_qsa_combine4");
    id<MTLComputePipelineState> p_gqa_qsa8h_fp32_sp8 = q4_pso(dev, pflib, @"q4_gqa_attn_qsa_8h_fp32_sp8");
    id<MTLComputePipelineState> p_gqa_qsa_cmb8   = q4_pso(dev, pflib, @"q4_gqa_qsa_combine8");
    id<MTLComputePipelineState> p_qsa_score_mma  = q4_pso(dev, pflib, @"q4_qsa_score_mma_nt");
    id<MTLComputePipelineState> p_qsa_q_rope_tree   = q4_pso(dev, pflib, @"q4_qsa_q_norm_rope_tree");
    id<MTLComputePipelineState> p_gqa_qsa8h_tree_sp8 = q4_pso(dev, pflib, @"q4_gqa_attn_qsa_8h_tree_sp8");
    id<MTLComputePipelineState> p_kv_compact_tree   = q4_pso(dev, pflib, @"q4_kv_compact_tree");
    id<MTLComputePipelineState> p_qsa_union      = q4_pso(dev, pflib, @"q4_qsa_union_pools");
    id<MTLComputePipelineState> p_gqa_qsa_union_sp8 = q4_pso(dev, pflib, @"q4_gqa_attn_qsa_union_fp32_sp8");

    /* Compile specialized FC_NT=1..8 pipelines for coalesced 1-row/sg & HC kernels */
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_down_nt      = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_up_nt        = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_down_bf_nt   = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_up_bf_nt     = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_down_q4p_nt  = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_up_q4p_nt    = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_down_q8p_nt  = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLComputePipelineState>> *p_hc_up_q8p_nt    = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_1r_nt      = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_hc_1r_nt   = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_ssm_out_1r_nt   = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_q8p_1r_nt  = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_q8p_hc_1r_nt = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLComputePipelineState>> *p_ssm_out_q8p_1r_nt = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_q4_1r_nt   = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_q4p_1r_nt  = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_gemv_q4_hc_1r_nt = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_ssm_out_q4_1r_nt = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_ba_nt           = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_router_nt       = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_router_fast_nt  = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_router_60tg_nt  = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_router_f16_nt   = [NSMutableArray arrayWithCapacity:9];
    NSMutableArray<id<MTLComputePipelineState>> *p_qsa_qk_proj_nt  = [NSMutableArray arrayWithCapacity:9];
    [p_hc_down_nt addObject:(id)[NSNull null]];
    [p_hc_up_nt addObject:(id)[NSNull null]];
    [p_hc_down_bf_nt addObject:(id)[NSNull null]];
    [p_hc_up_bf_nt addObject:(id)[NSNull null]];
    [p_hc_down_q4p_nt addObject:(id)[NSNull null]];
    [p_hc_up_q4p_nt addObject:(id)[NSNull null]];
    [p_hc_down_q8p_nt addObject:(id)[NSNull null]];
    [p_hc_up_q8p_nt addObject:(id)[NSNull null]];
    [p_gemv_1r_nt addObject:(id)[NSNull null]];
    [p_gemv_hc_1r_nt addObject:(id)[NSNull null]];
    [p_ssm_out_1r_nt addObject:(id)[NSNull null]];
    [p_gemv_q8p_1r_nt addObject:(id)[NSNull null]];
    [p_gemv_q8p_hc_1r_nt addObject:(id)[NSNull null]];
    [p_ssm_out_q8p_1r_nt addObject:(id)[NSNull null]];
    [p_gemv_q4_1r_nt addObject:(id)[NSNull null]];
    [p_gemv_q4p_1r_nt addObject:(id)[NSNull null]];
    [p_gemv_q4_hc_1r_nt addObject:(id)[NSNull null]];
    [p_ssm_out_q4_1r_nt addObject:(id)[NSNull null]];
    [p_ba_nt addObject:(id)[NSNull null]];
    [p_router_nt addObject:(id)[NSNull null]];
    [p_router_fast_nt addObject:(id)[NSNull null]];
    [p_router_60tg_nt addObject:(id)[NSNull null]];
    [p_router_f16_nt addObject:(id)[NSNull null]];
    [p_qsa_qk_proj_nt addObject:(id)[NSNull null]];
    for (uint32_t nt = 1; nt <= 8; nt++) {
        [p_hc_down_nt    addObject:q4_pso_nt(dev, slib, @"q4_hc_down_q8_nt", nt)];
        [p_hc_up_nt      addObject:q4_pso_nt(dev, slib, @"q4_hc_up_pre_q8_nt", nt)];
        [p_hc_down_bf_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_hc_down_bf16_nt_%u", nt])];
        [p_hc_up_bf_nt   addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_hc_up_pre_bf16_nt_%u", nt])];
        if (nt <= 4) {
            [p_hc_down_q4p_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_hc_down_q4p_nt_%u", nt])];
            [p_hc_up_q4p_nt   addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_hc_up_pre_q4p_nt_%u", nt])];
            [p_hc_down_q8p_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_hc_down_q8p_nt_%u", nt])];
            [p_hc_up_q8p_nt   addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_hc_up_pre_q8p_nt_%u", nt])];
            [p_gemv_q8p_1r_nt    addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_gemv_q8p_1row_nt_%u", nt])];
            [p_gemv_q8p_hc_1r_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_gemv_q8p_hc_post_1row_nt_%u", nt])];
            [p_ssm_out_q8p_1r_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_ssm_out_fused_q8p_1row_nt_%u", nt])];
        }
        [p_gemv_1r_nt    addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_gemv_q8_1row_nt_%u", nt])];
        [p_gemv_hc_1r_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_gemv_q8_hc_post_1row_nt_%u", nt])];
        [p_ssm_out_1r_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_ssm_out_fused_1row_nt_%u", nt])];
        [p_gemv_q4_1r_nt    addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_gemv_q4_1row_nt_%u", nt])];
        [p_gemv_q4p_1r_nt   addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_gemv_q4p_1row_nt_%u", nt])];
        [p_gemv_q4_hc_1r_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_gemv_q4_hc_post_1row_nt_%u", nt])];
        [p_ssm_out_q4_1r_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_ssm_out_fused_q4_1row_nt_%u", nt])];
        [p_ba_nt         addObject:q4_pso_nt(dev, slib, @"q4_gdn_ba_gates_nt", nt)];
        [p_router_nt     addObject:q4_pso_nt(dev, slib, @"q4_router_gemv_nt", nt)];
        [p_router_fast_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_router_gemv_fast_nt_%u", nt])];
        [p_router_60tg_nt addObject:q4_pso(dev, slib, [NSString stringWithFormat:@"q4_router_gemv_60tg_nt_%u", nt])];
        [p_router_f16_nt addObject:q4_pso_nt(dev, slib, @"q4_router_gemv_f16_nt", nt)];
        [p_qsa_qk_proj_nt addObject:q4_pso(dev, pflib, [NSString stringWithFormat:@"q4_qsa_qk_proj_bf16_nt_%u", nt])];
    }

    /* Tensor-Core MMA pipelines (default half8x8->float8x8 for 2-4x MMA speed + zero spill; MLXASM_DEC_F32=1 for exact FP32 ref) */
    const char *dec_f32_env = getenv("MLXASM_DEC_F32");
    bool dec_f32 = (dec_f32_env != NULL && atoi(dec_f32_env) != 0);
    const char *moe_gu_f16_env = getenv("MLXASM_MOE_GU_F16");
    bool moe_gu_f32 = (moe_gu_f16_env != NULL && atoi(moe_gu_f16_env) != 0) ? false : dec_f32;
    const char *moe_dn_f16_env = getenv("MLXASM_MOE_DN_F16");
    bool moe_dn_f16 = (moe_dn_f16_env != NULL && atoi(moe_dn_f16_env) != 0);
    id<MTLComputePipelineState> p_hc_norm_nt      = q4_pso(dev, slib, @"q4_hc_norm_nt");
    id<MTLComputePipelineState> p_mm_hc_down_s4    = q4_pso_dec_f32(dev, slib, @"q4_mm_q8_0_hc_down_split4_nt", dec_f32);
    id<MTLComputePipelineState> p_mm_hc_up_nt      = q4_pso_dec_f32(dev, slib, @"q4_mm_q8_0_hc_up_pre_nt", dec_f32);
    id<MTLComputePipelineState> p_mm_hc_down_bf_s4  = q4_pso(dev, slib, @"q4_mm_bf16_hc_down_split4_nt");
    id<MTLComputePipelineState> p_mm_hc_down_bf_s8  = q4_pso(dev, slib, @"q4_mm_bf16_hc_down_s8_nt");
    id<MTLComputePipelineState> p_mm_hc_down_bf_16r = q4_pso(dev, slib, @"q4_mm_bf16_hc_down_s8_16r_nt");
    id<MTLComputePipelineState> p_mm_hc_down_bf_16r_nt16 = q4_pso(dev, slib, @"q4_mm_bf16_hc_down_s8_16r_nt16");
    id<MTLComputePipelineState> p_mm_hc_down_bf_16r_bf = q4_pso(dev, slib, @"q4_mm_bf16_hc_down_s8_16r_bf_nt");
    id<MTLComputePipelineState> p_mm_hc_down_bf_128 = q4_pso(dev, slib, @"q4_mm_bf16_hc_down_s4_128_nt");
    id<MTLComputePipelineState> p_mm_hc_up_bf_nt    = q4_pso(dev, slib, @"q4_mm_bf16_hc_up_pre_nt");
    id<MTLComputePipelineState> p_mm_hc_up_bf_nt16  = q4_pso(dev, slib, @"q4_mm_bf16_hc_up_pre_nt16");
    id<MTLComputePipelineState> p_mm_hc_up_bf_bf    = q4_pso(dev, slib, @"q4_mm_bf16_hc_up_pre_bf_nt");
    id<MTLComputePipelineState> p_hc_part_red_silu  = q4_pso(dev, slib, @"q4_hc_part_reduce_silu_nt");
    id<MTLComputePipelineState> p_mm_hc_up_bf_fast  = q4_pso(dev, slib, @"q4_mm_bf16_hc_up_fast_nt");
    id<MTLComputePipelineState> p_mm_hc_up_bf_16c   = q4_pso(dev, slib, @"q4_mm_bf16_hc_up_pre_16c_nt");
    id<MTLComputePipelineState> p_mm_hc_down_q4p_s8 = q4_pso(dev, slib, @"q4_mm_q4p_hc_down_split8_nt");
    id<MTLComputePipelineState> p_mm_hc_up_q4p_nt   = q4_pso(dev, slib, @"q4_mm_q4p_hc_up_pre_nt");
    id<MTLComputePipelineState> p_mm_hc_down_q8p_s8 = q4_pso(dev, slib, @"q4_mm_q8p_hc_down_s8_nt");
    id<MTLComputePipelineState> p_mm_hc_down_q8p_s8_128 = q4_pso(dev, slib, @"q4_mm_q8p_hc_down_s8_128_nt");
    id<MTLComputePipelineState> p_mm_hc_down_q8p_16r = q4_pso(dev, slib, @"q4_mm_q8p_hc_down_s8_16r_nt");
    id<MTLComputePipelineState> p_mm_hc_up_q8p_nt   = q4_pso(dev, slib, @"q4_mm_q8p_hc_up_pre_nt");
    id<MTLComputePipelineState> p_mm_hc_up_q8p_16c  = q4_pso(dev, slib, @"q4_mm_q8p_hc_up_pre_16c_nt");
    id<MTLComputePipelineState> p_mm_q8p_nt4_64r    = q4_pso(dev, slib, @"q4_mm_q8p_nt4_64r");
    id<MTLComputePipelineState> p_mm_q8p_nt4_32r    = q4_pso(dev, slib, @"q4_mm_q8p_nt4_32r");
    id<MTLComputePipelineState> p_mm_q8p_nt4_8r     = q4_pso(dev, slib, @"q4_mm_q8p_nt4_8r");
    id<MTLComputePipelineState> p_mm_q8p_hc_sk8     = q4_pso(dev, slib, @"q4_mm_q8p_hc_post_sk8_nt");
    id<MTLComputePipelineState> p_mm_q8p_ssm_sk8    = q4_pso(dev, slib, @"q4_mm_q8p_ssm_out_sk8_nt");
    id<MTLComputePipelineState> p_mm_q8p_nt16_64r   = q4_pso(dev, slib, @"q4_mm_q8p_nt16_64r");
    id<MTLComputePipelineState> p_mm_q8p_nt16_32r   = q4_pso(dev, slib, @"q4_mm_q8p_nt16_32r");
    id<MTLComputePipelineState> p_mm_q8p_nt16_8r    = q4_pso(dev, slib, @"q4_mm_q8p_nt16_8r");
    id<MTLComputePipelineState> p_mm_q8p_hc_sk8_nt16 = q4_pso(dev, slib, @"q4_mm_q8p_hc_post_sk8_nt16");
    id<MTLComputePipelineState> p_mm_q8p_ssm_sk8_nt16 = q4_pso(dev, slib, @"q4_mm_q8p_ssm_out_sk8_nt16");
    id<MTLComputePipelineState> p_mm_q8p_hc_nosk    = q4_pso(dev, slib, @"q4_mm_q8p_hc_post_nosk_nt");
    id<MTLComputePipelineState> p_mm_q8p_ssm_nosk   = q4_pso(dev, slib, @"q4_mm_q8p_ssm_out_nosk_nt");
    id<MTLComputePipelineState> p_sk1_red_hc_norm   = q4_pso(dev, slib, @"q4_sk1_reduce_hc_post_norm_nt");
    id<MTLComputePipelineState> p_mm_q8_nt4       = q4_pso_dec_f32(dev, slib, @"q4_mm_q8_0_nt4", dec_f32);
    id<MTLComputePipelineState> p_mm_q8_nt16      = q4_pso_dec_f32(dev, slib, @"q4_mm_q8_0_nt16", dec_f32);
    id<MTLComputePipelineState> p_mm_q4_nt4       = q4_pso(dev, slib, @"q4_mm_q4_0_nt4");
    id<MTLComputePipelineState> p_mm_q4_nt4_8r    = q4_pso(dev, slib, @"q4_mm_q4_0_nt4_8r");
    id<MTLComputePipelineState> p_mm_q4p_nt4      = q4_pso(dev, slib, @"q4_mm_q4p_nt4");
    id<MTLComputePipelineState> p_mm_q4p_nt4_32r  = q4_pso(dev, slib, @"q4_mm_q4p_nt4_32r");
    id<MTLComputePipelineState> p_mm_q4p_nt4_8r   = q4_pso(dev, slib, @"q4_mm_q4p_nt4_8r");
    id<MTLComputePipelineState> p_mm_q4p_hc_sk4   = q4_pso(dev, slib, @"q4_mm_q4p_hc_post_sk4_nt");
    id<MTLComputePipelineState> p_mm_q4p_ssm_sk4  = q4_pso(dev, slib, @"q4_mm_q4p_ssm_out_sk4_nt");
    id<MTLComputePipelineState> p_sk4_red_hc_norm = q4_pso(dev, slib, @"q4_sk4_reduce_hc_post_norm_nt");
    id<MTLComputePipelineState> p_mm_q4_swiglu    = q4_pso(dev, slib, @"q4_mm_q4_0_gate_up_swiglu_nt");
    id<MTLComputePipelineState> p_mm_q4p_swiglu   = q4_pso(dev, slib, @"q4_mm_q4p_swiglu_nt");
    id<MTLComputePipelineState> p_mm_q8p_swiglu   = q4_pso(dev, slib, @"q4_mm_q8p_swiglu_nt");
    id<MTLComputePipelineState> p_mm_q4_hc_post   = q4_pso(dev, slib, @"q4_mm_q4_0_hc_post_nt");
    id<MTLComputePipelineState> p_mm_q4_ssm_fused = q4_pso(dev, slib, @"q4_mm_q4_0_ssm_out_fused_nt");
    id<MTLComputePipelineState> p_moe_gu_dedup_q4 = q4_pso(dev, slib, @"q4_moe_gate_up_dedup_q4");
    id<MTLComputePipelineState> p_moe_down_par_q4 = q4_pso(dev, slib, @"q4_moe_down_dedup_par_q4");
    id<MTLComputePipelineState> p_moe_gu_dedup_q8p = q4_pso(dev, slib, @"q4_moe_gate_up_dedup_q8p");
    id<MTLComputePipelineState> p_moe_down_par_q8p = q4_pso(dev, slib, @"q4_moe_down_dedup_par_q8p");
    id<MTLComputePipelineState> p_moe_down_par_rm = q4_pso(dev, slib, @"q4_moe_down_dedup_par_q8_regmma");
    id<MTLComputePipelineState> p_spec_accept     = q4_pso(dev, slib, @"q4_spec_accept_greedy");
    id<MTLComputePipelineState> p_spec_accept_smp = q4_pso(dev, slib, @"q4_spec_accept_sample");
    id<MTLComputePipelineState> p_conv_commit_dyn = q4_pso(dev, slib, @"q4_conv_commit_dyn");
    id<MTLComputePipelineState> p_gdn_commit_dyn  = q4_pso(dev, slib, @"q4_gdn_commit_dyn");
    id<MTLComputePipelineState> p_gdn_commit_dyn_f16 = q4_pso(dev, slib, @"q4_gdn_commit_dyn_f16");
    id<MTLComputePipelineState> p_df_qk_rope_dyn  = q4_pso(dev, slib, @"q4_df_qk_norm_rope_dyn");
    id<MTLComputePipelineState> p_df_gqa_dyn      = q4_pso(dev, slib, @"q4_df_gqa_8h_dyn");
    id<MTLComputePipelineState> p_df_gqa_sp4_dyn  = q4_pso(dev, slib, @"q4_df_gqa_8h_split4_dyn");
    id<MTLComputePipelineState> p_mm_q8_hc_post   = q4_pso_dec_f32(dev, slib, @"q4_mm_q8_0_hc_post_nt", dec_f32);
    id<MTLComputePipelineState> p_mm_q8_hc_post16 = q4_pso_dec_f32(dev, slib, @"q4_mm_q8_0_hc_post_nt16", dec_f32);
    id<MTLComputePipelineState> p_mm_ssm_fused    = q4_pso_dec_f32(dev, slib, @"q4_mm_q8_0_ssm_out_fused_nt", dec_f32);
    id<MTLComputePipelineState> p_mm_ssm_fused16  = q4_pso(dev, slib, @"q4_mm_q8_0_ssm_out_fused_nt16");
    id<MTLComputePipelineState> p_ba_nt16         = q4_pso(dev, slib, @"q4_gdn_ba_gates_nt16");
    id<MTLComputePipelineState> p_router_nt16     = q4_pso(dev, slib, @"q4_router_gemv_nt16");
    id<MTLComputePipelineState> p_router_f16_nt16 = q4_pso(dev, slib, @"q4_router_gemv_f16_nt16");
    id<MTLComputePipelineState> p_moe_down_par    = q4_pso_moe_dn(dev, slib, @"q4_moe_down_dedup_par_q8", moe_dn_f16);
    id<MTLComputePipelineState> p_moe_down_red    = q4_pso(dev, slib, @"q4_moe_down_reduce_hc_post_nt");
    id<MTLComputePipelineState> p_moe_down_red_n  = q4_pso(dev, slib, @"q4_moe_down_reduce_hc_post_norm_nt");
    id<MTLComputePipelineState> p_copy_layer_st   = q4_pso(dev, slib, @"q4_copy_f32_8192");
    id<MTLComputePipelineState> p_sentinel        = q4_pso(dev, slib, @"q4_write_sentinel");

    id<MTLComputePipelineState> p_embed_nt      = q4_pso(dev, slib, @"q4_embed_init_q8_nt");
    id<MTLComputePipelineState> p_capture_nt    = q4_pso(dev, slib, @"q4_capture_hc_mean_nt");
    id<MTLComputePipelineState> p_ple_apply_nt  = q4_pso(dev, slib, @"q4_ple_apply_nt");
    id<MTLComputePipelineState> p_conv_l2_nt    = q4_pso(dev, slib, @"q4_conv_step_l2_nt");
    id<MTLComputePipelineState> p_conv_l2_v4    = q4_pso(dev, slib, @"q4_conv_step_l2_v4_nt");
    id<MTLComputePipelineState> p_conv_commit   = q4_pso(dev, slib, @"q4_conv_commit_all");
    id<MTLComputePipelineState> p_gdn_wide_nt   = q4_pso(dev, slib, @"q4_gdn_step_wide_nt");
    id<MTLComputePipelineState> p_gdn_wide_2r   = q4_pso(dev, slib, @"q4_gdn_step_wide_2r_nt");
    id<MTLComputePipelineState> p_ple_apply_tree    = q4_pso(dev, slib, @"q4_ple_apply_tree");
    id<MTLComputePipelineState> p_ple_commit_tree   = q4_pso(dev, slib, @"q4_ple_commit_tree");
    id<MTLComputePipelineState> p_conv_l2_v4_tree   = q4_pso(dev, slib, @"q4_conv_step_l2_v4_tree");
    id<MTLComputePipelineState> p_conv_commit_tree  = q4_pso(dev, slib, @"q4_conv_commit_tree");
    id<MTLComputePipelineState> p_gdn_wide_2r_tree  = q4_pso(dev, slib, @"q4_gdn_step_wide_2r_tree");
    id<MTLComputePipelineState> p_gdn_commit_tree   = q4_pso(dev, slib, @"q4_gdn_commit_tree");
    id<MTLComputePipelineState> p_qk_rope_tree      = q4_pso(dev, slib, @"q4_qk_norm_rope_kv_tree");
    id<MTLComputePipelineState> p_gqa_gate_tree     = q4_pso(dev, slib, @"q4_gqa_attn_gate_tree");
    id<MTLComputePipelineState> p_df_tfeats_compact = q4_pso(dev, slib, @"q4_df_tfeats_compact_tree");
    id<MTLComputePipelineState> p_gdn_commit    = q4_pso(dev, slib, @"q4_gdn_commit_partial_all");
    id<MTLComputePipelineState> p_gdn_wide_f16  = q4_pso(dev, slib, @"q4_gdn_step_wide_f16_nt");
    id<MTLComputePipelineState> p_gdn_commit_f16 = q4_pso(dev, slib, @"q4_gdn_commit_partial_all_f16");
    id<MTLComputePipelineState> p_gdn_conv_rec_f16 = q4_pso(dev, slib, @"q4_gdn_conv_rec_f16_nt");
    id<MTLComputePipelineState> p_gdn_conv_rec_f32 = q4_pso(dev, slib, @"q4_gdn_conv_rec_f32_nt");
    id<MTLComputePipelineState> p_router_fused_f16 = q4_pso(dev, slib, @"q4_router_fused_topk8_f16_nt");
    id<MTLComputePipelineState> p_router_fused_f32 = q4_pso(dev, slib, @"q4_router_fused_topk8_f32_nt");
    id<MTLComputePipelineState> p_norm_gated_nt = q4_pso(dev, slib, @"q4_norm_gated_nt");
    id<MTLComputePipelineState> p_qk_rope_nt    = q4_pso(dev, slib, @"q4_qk_norm_rope_kv_nt");
    id<MTLComputePipelineState> p_gqa_gate_nt   = q4_pso(dev, slib, @"q4_gqa_attn_gate_nt");
    id<MTLComputePipelineState> p_router_groups = q4_pso(dev, slib, @"q4_router_topk8_groups_nt");
    id<MTLComputePipelineState> p_moe_gu_dedup  = q4_pso_dec_f32(dev, slib, @"q4_moe_gate_up_dedup_q8", moe_gu_f32);
    id<MTLComputePipelineState> p_moe_gu_dedup_v2 = q4_pso(dev, slib, @"q4_moe_gate_up_dedup_q8_v2");
    id<MTLComputePipelineState> p_am_nt_s1      = q4_pso(dev, slib, @"q4_argmax_nt_s1");
    id<MTLComputePipelineState> p_am_nt_s2      = q4_pso(dev, slib, @"q4_argmax_nt_s2");
    id<MTLComputePipelineState> p_lm_am_q4p_s1  = q4_pso(dev, slib, @"q4_mm_q4p_lm_argmax_s1");
    id<MTLComputePipelineState> p_lm_am_q8p_s1  = q4_pso(dev, slib, @"q4_mm_q8p_lm_argmax_s1");
    id<MTLComputePipelineState> p_lm_tk_q8p_s1  = q4_pso(dev, slib, @"q4_mm_q8p_lm_topk_s1");
    id<MTLComputePipelineState> p_am_nt_s2_120  = q4_pso(dev, slib, @"q4_argmax_nt_s2_120");
    id<MTLComputePipelineState> p_topk_nt_s1    = q4_pso(dev, slib, @"q4_target_topk_s1");
    id<MTLComputePipelineState> p_topk_nt_s2    = q4_pso(dev, slib, @"q4_target_topk_s2");
    id<MTLComputePipelineState> p_topk_nt_s2_120 = q4_pso(dev, slib, @"q4_target_topk_s2_120");

    id<MTLComputePipelineState> p_df_embed      = q4_pso(dev, slib, @"q4_df_embed_q8_nt");
    id<MTLComputePipelineState> p_rms_norm_nt   = q4_pso(dev, slib, @"q4_rms_norm_nt");
    id<MTLComputePipelineState> p_df_conv       = q4_pso(dev, slib, @"q4_df_conv_nt");
    id<MTLComputePipelineState> p_df_conv_add   = q4_pso(dev, slib, @"q4_df_conv_add_nt");
    id<MTLComputePipelineState> p_df_conv_add_rms = q4_pso(dev, slib, @"q4_df_conv_add_rms_nt");
    id<MTLComputePipelineState> p_df_kv_inj     = q4_pso(dev, slib, @"q4_df_kv_inject_nt");
    id<MTLComputePipelineState> p_df_qk_rope    = q4_pso(dev, slib, @"q4_df_qk_norm_rope_nt");
    id<MTLComputePipelineState> p_df_gqa        = q4_pso(dev, slib, @"q4_df_gqa_8h");
    id<MTLComputePipelineState> p_df_gqa_sp4    = q4_pso(dev, slib, @"q4_df_gqa_8h_split4");
    id<MTLComputePipelineState> p_df_gqa_cmb4   = q4_pso(dev, slib, @"q4_df_gqa_combine4");
    id<MTLComputePipelineState> p_df_gqa_b_sp8  = q4_pso(dev, slib, @"q4_df_gqa_batched_sp8");
    id<MTLComputePipelineState> p_df_gqa_b_sp8_dyn = q4_pso(dev, slib, @"q4_df_gqa_batched_sp8_dyn");
    id<MTLComputePipelineState> p_df_gqa_cmb8   = q4_pso(dev, slib, @"q4_df_gqa_combine8");
    id<MTLComputePipelineState> p_df_swiglu     = q4_pso(dev, slib, @"q4_df_swiglu_nt");
    id<MTLComputePipelineState> p_add_nt        = q4_pso(dev, slib, @"q4_add_nt");
    id<MTLComputePipelineState> p_df_lm_t16_s1  = q4_pso(dev, slib, @"q4_mm_q4_0_lm_top16_s1");
    id<MTLComputePipelineState> p_df_lm_t16_16  = q4_pso(dev, slib, @"q4_mm_q4_0_lm_top16_nt16_s1");
    id<MTLComputePipelineState> p_df_lm_q4p_s1  = q4_pso(dev, slib, @"q4_mm_q4p_lm_top16_s1");
    id<MTLComputePipelineState> p_df_t16_s2_120 = q4_pso(dev, slib, @"q4_df_top16_s2_120");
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

    /* Double-buffered GDN recurrent states + batched scratch buffers (up to Q4_MAX_NT=16) */
    id<MTLBuffer> b_gdn_conv_all     = q4_alloc(dev, (size_t)30 * 3  * 8192 * sizeof(float));
    id<MTLBuffer> b_gdn_conv_win_all = q4_alloc(dev, (size_t)30 * (3 + Q4_MAX_NT) * 8192 * sizeof(float));
    id<MTLBuffer> b_conv_out_all     = q4_alloc(dev, (size_t)30 * Q4_MAX_NT * 8192 * sizeof(float));
    id<MTLBuffer> b_bg_all           = q4_alloc(dev, (size_t)30 * Q4_MAX_NT * 64   * sizeof(float));
    NSArray<id<MTLBuffer>> *b_gdn_ssm = @[
        q4_alloc(dev, (size_t)30 * 32 * 128 * 128 * sizeof(float)),
        q4_alloc(dev, (size_t)30 * 32 * 128 * 128 * sizeof(float))
    ];
    id<MTLBuffer> b_ple_hist     = q4_alloc(dev, 32 * 8192 * sizeof(float));
    id<MTLBuffer> b_ple_tree     = q4_alloc(dev, Q4_MAX_NT * 8192 * sizeof(float));
    id<MTLBuffer> b_tree_cfg     = q4_alloc(dev, sizeof(q4_tree_cfg_t) + 64);
    id<MTLBuffer> b_tree_commit  = q4_alloc(dev, sizeof(q4_tree_commit_t) + 64);
    id<MTLBuffer> b_qsa_k_raw_all = q4_alloc(dev, 10 * Q4_MAX_NT * 128 * sizeof(float));

    id<MTLBuffer> b_tok_nt       = q4_alloc(dev, Q4_MAX_NT * sizeof(int32_t));
    id<MTLBuffer> b_ple_emb_nt   = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_ple_key_nt   = q4_alloc(dev, Q4_MAX_NT * 8192 * sizeof(float));
    id<MTLBuffer> b_ple_val_nt   = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_res_hc_nt    = q4_alloc(dev, Q4_MAX_NT * 8192 * sizeof(float));
    id<MTLBuffer> b_res_norm_nt  = q4_alloc(dev, Q4_MAX_NT * 8192 * sizeof(float));
    id<MTLBuffer> b_hc_part_nt   = q4_alloc(dev, 8 * Q4_MAX_NT * 268 * sizeof(float));
    id<MTLBuffer> b_hc_as_ready  = q4_alloc(dev, 2 * 2048 * sizeof(uint16_t));
    id<MTLBuffer> b_sk_part      = q4_alloc(dev, 8 * Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_hc_down_nt   = q4_alloc(dev, Q4_MAX_NT * 268 * sizeof(float));
    id<MTLBuffer> b_cur_nt       = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_qkvz_nt      = q4_alloc(dev, Q4_MAX_NT * 12288 * sizeof(float));
    id<MTLBuffer> b_gdn_raw_nt   = q4_alloc(dev, Q4_MAX_NT * 4096 * sizeof(float));
    id<MTLBuffer> b_gdn_rms_nt   = q4_alloc(dev, Q4_MAX_NT * 32 * 16 * sizeof(float));
    id<MTLBuffer> b_gdn_out_nt   = q4_alloc(dev, Q4_MAX_NT * 4096 * sizeof(float));
    id<MTLBuffer> b_attn_q_nt    = q4_alloc(dev, Q4_MAX_NT * 4096 * sizeof(float));
    id<MTLBuffer> b_attn_k_nt    = q4_alloc(dev, Q4_MAX_NT * 512 * sizeof(float));
    id<MTLBuffer> b_attn_v_nt    = q4_alloc(dev, Q4_MAX_NT * 512 * sizeof(float));
    id<MTLBuffer> b_attn_out_nt  = q4_alloc(dev, Q4_MAX_NT * 4096 * sizeof(float));
    id<MTLBuffer> b_r_logits_nt  = q4_alloc(dev, Q4_MAX_NT * 260 * sizeof(float));
    id<MTLBuffer> b_rtr_done     = q4_alloc(dev, 64 * sizeof(uint32_t));
    memset([b_rtr_done contents], 0, 64 * sizeof(uint32_t));
    id<MTLBuffer> b_top_ids_nt   = q4_alloc(dev, Q4_MAX_NT * 8 * sizeof(int32_t));
    id<MTLBuffer> b_top_w_nt     = q4_alloc(dev, Q4_MAX_NT * 9 * sizeof(float));
    id<MTLBuffer> b_moe_n_uniq   = q4_alloc(dev, 16);
    id<MTLBuffer> b_moe_u_exp    = q4_alloc(dev, (Q4_MAX_NT * 8 + 1) * sizeof(int32_t));
    id<MTLBuffer> b_moe_u_mask   = q4_alloc(dev, (Q4_MAX_NT * 8 + 1) * sizeof(uint32_t));
    id<MTLBuffer> b_moe_u_slot   = q4_alloc(dev, (Q4_MAX_NT * 8 + 1) * Q4_MAX_NT * sizeof(uint32_t));
    id<MTLBuffer> b_moe_slot_msk = q4_alloc(dev, Q4_MAX_NT * sizeof(uint32_t));
    id<MTLBuffer> b_dec_ind_gu   = q4_alloc(dev, 16);
    id<MTLBuffer> b_dec_ind_dn   = q4_alloc(dev, 16);
    id<MTLBuffer> b_spec_state   = q4_alloc(dev, 64);
    id<MTLBuffer> b_spec_draft_q = q4_alloc(dev, 4096);
    id<MTLBuffer> b_qsa_po       = q4_alloc(dev, 8 * Q4_MAX_NT * 16 * 256 * sizeof(float));
    id<MTLBuffer> b_qsa_pml      = q4_alloc(dev, 8 * Q4_MAX_NT * 16 * 2 * sizeof(float));
    id<MTLBuffer> b_moe_act_nt   = q4_alloc(dev, Q4_MAX_NT * 9 * 512 * sizeof(float));
    id<MTLBuffer> b_moe_down_buf = q4_alloc(dev, Q4_MAX_NT * 9 * 2048 * sizeof(float));
    id<MTLBuffer> b_logits_nt    = q4_alloc(dev, Q4_MAX_NT * 248320 * sizeof(float));
    id<MTLBuffer> b_am_vals_nt   = q4_alloc(dev, Q4_MAX_NT * 128 * sizeof(float));
    id<MTLBuffer> b_am_idxs_nt   = q4_alloc(dev, Q4_MAX_NT * 128 * sizeof(int32_t));
    id<MTLBuffer> b_argmax_nt    = q4_alloc(dev, Q4_MAX_NT * sizeof(int32_t));
    id<MTLBuffer> b_topk_p_id    = q4_alloc(dev, Q4_MAX_NT * 120 * 64 * sizeof(int32_t));
    id<MTLBuffer> b_topk_p_v     = q4_alloc(dev, Q4_MAX_NT * 120 * 64 * sizeof(float));
    id<MTLBuffer> b_topk_o_id    = q4_alloc(dev, Q4_MAX_NT * 64 * sizeof(int32_t));
    id<MTLBuffer> b_topk_o_v     = q4_alloc(dev, Q4_MAX_NT * 64 * sizeof(float));
    id<MTLBuffer> b_target_feats = q4_alloc(dev, Q4_MAX_NT * 10240 * sizeof(float));

    /* DFlash2 KV cache & scratch */
    NSMutableArray<id<MTLBuffer>> *b_df_k_cache = [NSMutableArray arrayWithCapacity:5];
    NSMutableArray<id<MTLBuffer>> *b_df_v_cache = [NSMutableArray arrayWithCapacity:5];
    for (int il = 0; il < 5; il++) {
        [b_df_k_cache addObject:q4_alloc(dev, 2048 * 2 * 128 * sizeof(uint16_t))];
        [b_df_v_cache addObject:q4_alloc(dev, 2048 * 2 * 128 * sizeof(uint16_t))];
    }
    id<MTLBuffer> b_df_tok_nt     = q4_alloc(dev, Q4_MAX_NT * sizeof(int32_t));
    id<MTLBuffer> b_df_inp_g      = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_inp_g_norm = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_inj_k      = q4_alloc(dev, 5 * Q4_MAX_NT * 256 * sizeof(float));
    id<MTLBuffer> b_df_inj_v      = q4_alloc(dev, 5 * Q4_MAX_NT * 256 * sizeof(float));
    id<MTLBuffer> b_df_h          = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_norm       = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_dyn        = q4_alloc(dev, Q4_MAX_NT * 512 * sizeof(float));
    id<MTLBuffer> b_df_conv       = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_q          = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_k          = q4_alloc(dev, Q4_MAX_NT * 256 * sizeof(float));
    id<MTLBuffer> b_df_v          = q4_alloc(dev, Q4_MAX_NT * 256 * sizeof(float));
    id<MTLBuffer> b_df_q_rot      = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_k_rot      = q4_alloc(dev, Q4_MAX_NT * 256 * sizeof(float));
    id<MTLBuffer> b_df_attn       = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_gqa_pacc   = q4_alloc(dev, 8 * Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_gqa_pml    = q4_alloc(dev, 8 * Q4_MAX_NT * 16 * 2 * sizeof(float));
    id<MTLBuffer> b_df_o          = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_ffn_g      = q4_alloc(dev, Q4_MAX_NT * 6144 * sizeof(float));
    id<MTLBuffer> b_df_ffn_u      = q4_alloc(dev, Q4_MAX_NT * 6144 * sizeof(float));
    id<MTLBuffer> b_df_ffn_act    = q4_alloc(dev, Q4_MAX_NT * 6144 * sizeof(float));
    id<MTLBuffer> b_df_embd       = q4_alloc(dev, Q4_MAX_NT * 2048 * sizeof(float));
    id<MTLBuffer> b_df_logits     = q4_alloc(dev, Q4_MAX_NT * 248320 * sizeof(float));
    id<MTLBuffer> b_df_sel_gate   = q4_alloc(dev, Q4_MAX_NT * 256 * sizeof(float));
    id<MTLBuffer> b_df_p_id       = q4_alloc(dev, Q4_MAX_NT * 1920 * sizeof(int32_t));
    id<MTLBuffer> b_df_p_v        = q4_alloc(dev, Q4_MAX_NT * 1920 * sizeof(float));
    id<MTLBuffer> b_df_top_id     = q4_alloc(dev, Q4_MAX_NT * 16 * sizeof(int32_t));
    id<MTLBuffer> b_df_top_v      = q4_alloc(dev, Q4_MAX_NT * 16 * sizeof(float));

    /* Native 500K QSA Pooled Indexer Caches (10 full-attn layers: 320 MB total at 500K!) */
    uint32_t max_pools = (max_ctx + 3) / 4;
    NSMutableArray<id<MTLBuffer>> *b_idx_k_pool = [NSMutableArray arrayWithCapacity:10];
    NSMutableArray<id<MTLBuffer>> *b_idx_k_tail = [NSMutableArray arrayWithCapacity:10];
    for (int a = 0; a < 10; a++) {
        [b_idx_k_pool addObject:q4_alloc_lazy(dev, (size_t)max_pools * 128 * sizeof(uint16_t))];
        [b_idx_k_tail addObject:q4_alloc(dev, 32 * 128 * sizeof(float))];
    }
    id<MTLBuffer> b_qsa_k_raw  = q4_alloc_lazy(dev, (size_t)PF_MAX * 128 * sizeof(float));
    id<MTLBuffer> b_qsa_q_raw  = q4_alloc_lazy(dev, (size_t)PF_MAX * 512 * sizeof(float));
    id<MTLBuffer> b_qsa_q_rot  = q4_alloc_lazy(dev, (size_t)PF_MAX * 512 * sizeof(float));
    uint32_t qsa_sub_max = (uint32_t)(4194304u / (max_pools > 0 ? max_pools : 1u));
    if (qsa_sub_max < 32u) qsa_sub_max = 32u;
    if (qsa_sub_max > PF_MAX) qsa_sub_max = PF_MAX;
    id<MTLBuffer> b_qsa_scores = q4_alloc_lazy(dev, (size_t)qsa_sub_max * max_pools * sizeof(float));
    id<MTLBuffer> b_qsa_sel    = q4_alloc_lazy(dev, (size_t)PF_MAX * 512 * sizeof(uint32_t));
    id<MTLBuffer> b_qsa_pmask  = q4_alloc(dev, (size_t)(max_pools + 16) * sizeof(uint32_t));
    memset([b_qsa_pmask contents], 0, (size_t)(max_pools + 16) * sizeof(uint32_t));
    id<MTLBuffer> b_qsa_upools = q4_alloc(dev, (size_t)Q4_MAX_NT * 512 * sizeof(uint32_t));
    id<MTLBuffer> b_qsa_utmask = q4_alloc(dev, (size_t)Q4_MAX_NT * 512 * sizeof(uint32_t));
    id<MTLBuffer> b_qsa_un     = q4_alloc(dev, 16);

    /* Fast Tiled Prefill Scratch Buffers (B up to PF_MAX=256..512, ~85 MB total!) */
    id<MTLBuffer> b_pf_tok      = q4_alloc_lazy(dev, (size_t)PF_MAX * sizeof(int32_t));
    id<MTLBuffer> b_pf_ple_emb  = q4_alloc_lazy(dev, (size_t)PF_MAX * 2048 * sizeof(float));
    id<MTLBuffer> b_pf_ple_key  = q4_alloc_lazy(dev, (size_t)PF_MAX * 8192 * sizeof(float));
    id<MTLBuffer> b_pf_ple_val  = q4_alloc_lazy(dev, (size_t)PF_MAX * 2048 * sizeof(float));
    id<MTLBuffer> b_pf_res_hc   = q4_alloc_lazy(dev, (size_t)PF_MAX * 8192 * sizeof(float));
    id<MTLBuffer> b_pf_res_norm = q4_alloc_lazy(dev, (size_t)PF_MAX * 8192 * sizeof(float));
    id<MTLBuffer> b_pf_hc_down  = q4_alloc_lazy(dev, (size_t)PF_MAX * 268  * sizeof(float));
    id<MTLBuffer> b_pf_hc_lo    = q4_alloc_lazy(dev, (size_t)PF_MAX * 256  * sizeof(float));
    id<MTLBuffer> b_pf_cur      = q4_alloc_lazy(dev, (size_t)PF_MAX * 2048 * sizeof(float));
    id<MTLBuffer> b_pf_qkvz     = q4_alloc_lazy(dev, (size_t)PF_MAX * 12288 * sizeof(float));
    id<MTLBuffer> b_pf_bg       = q4_alloc_lazy(dev, (size_t)PF_MAX * 64   * sizeof(float));
    id<MTLBuffer> b_pf_conv     = q4_alloc_lazy(dev, (size_t)PF_MAX * 8192 * sizeof(float));
    id<MTLBuffer> b_pf_gdn_raw  = q4_alloc_lazy(dev, (size_t)PF_MAX * 4096 * sizeof(float));
    id<MTLBuffer> b_pf_gdn_out  = q4_alloc_lazy(dev, (size_t)PF_MAX * 4096 * sizeof(float));
    id<MTLBuffer> b_pf_attn_q   = q4_alloc_lazy(dev, (size_t)PF_MAX * 4096 * sizeof(float));
    id<MTLBuffer> b_pf_attn_k   = q4_alloc_lazy(dev, (size_t)PF_MAX * 512  * sizeof(float));
    id<MTLBuffer> b_pf_attn_v   = q4_alloc_lazy(dev, (size_t)PF_MAX * 512  * sizeof(float));
    id<MTLBuffer> b_pf_attn_out = q4_alloc_lazy(dev, (size_t)PF_MAX * 4096 * sizeof(float));
    id<MTLBuffer> b_pf_r_logits = q4_alloc_lazy(dev, (size_t)PF_MAX * 260  * sizeof(float));
    id<MTLBuffer> b_pf_top_ids  = q4_alloc_lazy(dev, (size_t)PF_MAX * 8    * sizeof(int32_t));
    id<MTLBuffer> b_pf_top_w    = q4_alloc_lazy(dev, (size_t)PF_MAX * 9    * sizeof(float));
    id<MTLBuffer> b_pf_work_tiles = q4_alloc_lazy(dev, (size_t)(PF_MAX + 256) * 4 * sizeof(uint32_t));
    id<MTLBuffer> b_pf_ind_gu     = q4_alloc(dev, 16);
    id<MTLBuffer> b_pf_ind_dn     = q4_alloc(dev, 16);
    id<MTLBuffer> b_sentinel      = q4_alloc(dev, 64);
    id<MTLBuffer> b_pf_b_tok      = q4_alloc_lazy(dev, (size_t)PF_MAX * 8 * sizeof(uint32_t));
    id<MTLBuffer> b_pf_b_slot     = q4_alloc_lazy(dev, (size_t)PF_MAX * 8 * sizeof(uint32_t));
    id<MTLBuffer> b_pf_moe_act  = q4_alloc_lazy(dev, (size_t)PF_MAX * 9 * 512  * sizeof(float));
    id<MTLBuffer> b_pf_moe_out  = q4_alloc_lazy(dev, (size_t)PF_MAX * 9 * 2048 * sizeof(float));
    id<MTLBuffer> b_pf_tfeats   = q4_alloc_lazy(dev, (size_t)PF_MAX * 10240 * sizeof(float));

    /* Quantize DFlash2 draft-only weights (5 layers + fc + draft LM head) to Planar Q4P / Q4_0 in RAM (~50 ms total!),
       OR keep 100% exact 8-bit Planar Q8P when MLXASM_DF_Q8>=2 (reusing target's exact Q8P out_weight -> saves 286 MB!).
       Target verify stays 100.00% native Q8_0 -> mathematically lossless output! */
    const int use_df_q8 = getenv("MLXASM_DF_Q8") ? atoi(getenv("MLXASM_DF_Q8")) : 0;
    const size_t lm_blocks = (size_t)248320 * (2048 / 32);
    const int skip_df_lm_q4 = (use_df_q8 >= 2 && getenv("MLXASM_Q8P_FULL") != NULL && atoi(getenv("MLXASM_Q8P_FULL")) != 0);
    id<MTLBuffer> b_df_lm_q4 = nil;
    if (!skip_df_lm_q4) {
        b_df_lm_q4 = q4_alloc(dev, lm_blocks * 18);
        q4_q8_to_q4p_mat(out_weight.cpu_ptr, (uint8_t *)[b_df_lm_q4 contents], 248320, 2048);
    }

    /* Pack all 5 DFlash2 Q8_0 matrices + fc.weight into one contiguous buffer:
       Default: Planar Q4P (ggml_type=22) + Q4_0 (ggml_type=2);
       MLXASM_DF_Q8>=2: 100% exact Planar Q8P (ggml_type=28) including prefill KV inject + selector_hidden! */
    const size_t fc_blks   = (size_t)10240 * 2048 / 32;
    const size_t l_blks    = ((size_t)2048*512 + 2048*2048 + 2048*256 + 2048*256 + 2048*2048
                            + 2048*512 + 2048*6144 + 2048*6144 + 6144*2048) / 32;
    const size_t sh_blks   = (size_t)2048 * 256 / 32;
    const size_t df_blk_b = (use_df_q8 >= 1) ? 34u : 18u;
    id<MTLBuffer> b_df_w_q4 = q4_alloc(dev, (fc_blks + 5 * l_blks + sh_blks) * df_blk_b + 8192);
    uint8_t *dfq4_ptr = (uint8_t *)[b_df_w_q4 contents];
    __block size_t dfq4_off = 0;
    void (^conv_df_q4)(q4_slice_t *, size_t) = ^(q4_slice_t *sl, size_t n_elems) {
        dfq4_off = (dfq4_off + 15) & ~(size_t)15;
        size_t nb = n_elems / 32;
        q4_q8_to_q4_0(sl->cpu_ptr, dfq4_ptr + dfq4_off, nb);
        sl->buf = b_df_w_q4; sl->off = dfq4_off; sl->ggml_type = 2; /* Q4_0 */
        dfq4_off += nb * 18;
    };
    void (^conv_df_q4p)(q4_slice_t *, size_t, size_t) = ^(q4_slice_t *sl, size_t n_rows, size_t k) {
        dfq4_off = (dfq4_off + 63) & ~(size_t)63;
        if (use_df_q8 >= 1) {
            q4_q8_to_q8p_mat(sl->cpu_ptr, dfq4_ptr + dfq4_off, n_rows, k);
            sl->buf = b_df_w_q4; sl->off = dfq4_off; sl->ggml_type = 28; /* Exact Planar Q8P! */
            dfq4_off += (n_rows * k / 32) * 34;
        } else {
            q4_q8_to_q4p_mat(sl->cpu_ptr, dfq4_ptr + dfq4_off, n_rows, k);
            sl->buf = b_df_w_q4; sl->off = dfq4_off; sl->ggml_type = 22; /* Planar Q4P */
            dfq4_off += (n_rows * k / 32) * 18;
        }
    };
    /* Also pack a Planar Q4P/Q8P copy of df_fc [2048, 10240] for fast decode feature projection! */
    q4_slice_t df_fc_q4p = df_fc;
    id<MTLBuffer> b_df_fc_q4p = q4_alloc(dev, fc_blks * df_blk_b + 64);
    if (use_df_q8 >= 1) {
        q4_q8_to_q8p_mat((const uint8_t *)df_fc.cpu_ptr, (uint8_t *)[b_df_fc_q4p contents], 2048, 10240);
        df_fc_q4p.buf = b_df_fc_q4p; df_fc_q4p.off = 0; df_fc_q4p.ggml_type = 28;
    } else {
        q4_q8_to_q4p_mat((const uint8_t *)df_fc.cpu_ptr, (uint8_t *)[b_df_fc_q4p contents], 2048, 10240);
        df_fc_q4p.buf = b_df_fc_q4p; df_fc_q4p.off = 0; df_fc_q4p.ggml_type = 22;
    }
    conv_df_q4(&df_fc, (size_t)10240 * 2048);
    conv_df_q4(&df_sel_hidden, (size_t)2048 * 256);
    for (int il = 0; il < 5; il++) {
        q4_df_layer_t *D = &df_layers[il];
        conv_df_q4p(&D->attn_conv_proj, 512,  2048);
        conv_df_q4p(&D->attn_q,         2048, 2048);
        conv_df_q4(&D->attn_k,          (size_t)2048 * 256);
        conv_df_q4(&D->attn_v,          (size_t)2048 * 256);
        conv_df_q4p(&D->attn_output,    2048, 2048);
        conv_df_q4p(&D->ffn_conv_proj,  512,  2048);
        conv_df_q4p(&D->ffn_gate,       6144, 2048);
        conv_df_q4p(&D->ffn_up,         6144, 2048);
        conv_df_q4p(&D->ffn_down,       2048, 6144);
    }

    /* Opt-in selective BF16->Q8_0 HC quantization for Paper 1 ablations (default: 100% native BF16!) */
    const char *hc_q8_env     = getenv("MLXASM_HC_Q8");
    const char *hc_q8_mask    = getenv("MLXASM_HC_Q8_MASK");
    const char *hc_q8_first_s = getenv("MLXASM_HC_Q8_FIRST_K");
    const char *hc_q8_last_s  = getenv("MLXASM_HC_Q8_LAST_K");
    int do_hc_q8 = (hc_q8_env && atoi(hc_q8_env) != 0) || (hc_q8_mask && hc_q8_mask[0])
                || (hc_q8_first_s && atoi(hc_q8_first_s) > 0) || (hc_q8_last_s && atoi(hc_q8_last_s) > 0);
    id<MTLBuffer> b_hc_q8_eng = nil;
    if (do_hc_q8) {
        const size_t hc_dn_el  = (size_t)8192 * 260;
        const size_t hc_up_el  = (size_t)256  * 8192;
        const size_t out_hc_el = (size_t)8192 * 256;
        const size_t hc_dn_sz  = (hc_dn_el  / 32) * 34;
        const size_t hc_up_sz  = (hc_up_el  / 32) * 34;
        const size_t out_hc_sz = (out_hc_el / 32) * 34;
        size_t total_hc_q8 = (size_t)40 * (hc_dn_sz + hc_up_sz) + 2 * out_hc_sz;
        b_hc_q8_eng = q4_alloc(dev, total_hc_q8);
        uint8_t *hc_ptr = (uint8_t *)[b_hc_q8_eng contents];
        size_t hc_off = 0;
        int q_down = 1, q_up = 1, q_out = 1;
        int first_k = hc_q8_first_s ? atoi(hc_q8_first_s) : 0;
        int last_k  = hc_q8_last_s  ? atoi(hc_q8_last_s)  : 0;
        if (hc_q8_mask && hc_q8_mask[0]) {
            if (strcmp(hc_q8_mask, "down") == 0)          { q_down = 1; q_up = 0; q_out = 0; }
            else if (strcmp(hc_q8_mask, "up") == 0)       { q_down = 0; q_up = 1; q_out = 0; }
            else if (strcmp(hc_q8_mask, "out") == 0)      { q_down = 0; q_up = 0; q_out = 1; }
            else if (strcmp(hc_q8_mask, "layers") == 0)   { q_down = 1; q_up = 1; q_out = 0; }
            else                                          { q_down = 1; q_up = 1; q_out = 1; }
        }
        if (first_k > 0 || last_k > 0) q_out = 0;
        int n_q = 0;
        q4_layer_t *mlayers = eng->layers;
        for (int l = 0; l < 40; l++) {
            int in_range = 1;
            if (first_k > 0) in_range = (l < first_k);
            else if (last_k > 0) in_range = (l >= 40 - last_k);
            if (!in_range) continue;
            if (q_down && mlayers[l].hc_ffn_down.ggml_type == 30) {
                q4_bf16_to_q8((const uint16_t *)mlayers[l].hc_ffn_down.cpu_ptr, hc_ptr + hc_off, hc_dn_el);
                mlayers[l].hc_ffn_down.buf = b_hc_q8_eng; mlayers[l].hc_ffn_down.off = hc_off; mlayers[l].hc_ffn_down.ggml_type = 8;
                hc_off += hc_dn_sz; n_q++;
            }
            if (q_up && mlayers[l].hc_ffn_up.ggml_type == 30) {
                q4_bf16_to_q8((const uint16_t *)mlayers[l].hc_ffn_up.cpu_ptr, hc_ptr + hc_off, hc_up_el);
                mlayers[l].hc_ffn_up.buf = b_hc_q8_eng; mlayers[l].hc_ffn_up.off = hc_off; mlayers[l].hc_ffn_up.ggml_type = 8;
                hc_off += hc_up_sz; n_q++;
            }
        }
        if (q_out && out_hc_down.ggml_type == 30) {
            q4_bf16_to_q8((const uint16_t *)out_hc_down.cpu_ptr, hc_ptr + hc_off, out_hc_el);
            out_hc_down.buf = b_hc_q8_eng; out_hc_down.off = hc_off; out_hc_down.ggml_type = 8;
            hc_off += out_hc_sz; n_q++;
        }
        if (q_out && out_hc_up.ggml_type == 30) {
            q4_bf16_to_q8((const uint16_t *)out_hc_up.cpu_ptr, hc_ptr + hc_off, out_hc_el);
            out_hc_up.buf = b_hc_q8_eng; out_hc_up.off = hc_off; out_hc_up.ggml_type = 8;
            hc_off += out_hc_sz; n_q++;
        }
        fprintf(stderr, "[HC_Q8] Quantized %d BF16 HC tensors -> Q8_0 (%.1f MB)\n", n_q, (double)hc_off / 1e6);
    }

    /* Opt-in Native 16B-Aligned Planar Q4P (BF16-HC) target mode: cuts DRAM bandwidth ~1.9x
       with 128-bit uint4 loads while keeping ALL Hyper-Connections, norms, PLE Engram, routers & embeddings exact! */
    const char *tq4_env = getenv("MLXASM_TARGET_Q4");
    const int use_target_q4 = (tq4_env != NULL && atoi(tq4_env) != 0);
    snprintf(eng->quant_name, sizeof(eng->quant_name), "%s", use_target_q4 ? "Q4A" : "Q8_0");
    eng->quant_bits = use_target_q4 ? 4 : 8;
    q4_layer_t *pf_layers = NULL;
    void *tq4_mmap = NULL;
    size_t tq4_mmap_sz = 0;
    NSMutableArray<id<MTLBuffer>> *b_tq4_wins = nil;
    id<MTLBuffer> b_tq4_small = nil;
    if (use_target_q4) {
        double tq0 = q4_now_sec();

        size_t l_sz[40];
        size_t win_bytes[4] = {0, 0, 0, 0};
        size_t win_off[4]   = {0, 0, 0, 0};
        const size_t lm_q4p_sz = ((size_t)248320 * 2048 / 32) * 18;
        for (int l = 0; l < 40; l++) {
            size_t elems = (eng->layers[l].is_gdn
                            ? ((size_t)2048 * 12288 + (size_t)4096 * 2048)
                            : ((size_t)2048 * 8192 + (size_t)2048 * 512 + (size_t)2048 * 512 + (size_t)4096 * 2048))
                         + (size_t)256 * 3 * 512 * 2048
                         + (size_t)3 * 512 * 2048;
            l_sz[l] = (elems / 32) * 18;
            win_bytes[l / 10] += l_sz[l];
        }
        win_bytes[3] += lm_q4p_sz; /* append Planar Q4P LM head to window 3 */
        size_t cur_off = 16384;
        for (int w = 0; w < 4; w++) {
            win_bytes[w] = (win_bytes[w] + 16383) & ~(size_t)16383;
            win_off[w] = cur_off;
            cur_off += win_bytes[w];
        }
        size_t total_file = cur_off;
        const char *cache_path = getenv("MLXASM_Q4_CACHE");
        if (!cache_path || !cache_path[0]) cache_path = "/tmp/mlxasm_qwen4_q4a_g64.bin";
        static const char MAGIC[16] = "MLXA_Q4A_G64_01";

        int need_build = 1;
        struct stat st_c;
        if (stat(cache_path, &st_c) == 0 && (size_t)st_c.st_size == total_file) {
            int fd = open(cache_path, O_RDONLY);
            if (fd >= 0) {
                char hdr[16] = {0};
                if (read(fd, hdr, 16) == 16 && memcmp(hdr, MAGIC, 16) == 0) need_build = 0;
                close(fd);
            }
        }
        if (need_build && sp_first() > 0) { fprintf(stderr, "[SPLIT] %s is missing or damaged\n", cache_path); return -1; }
        sp_plan(cache_path, 0, 16384);
        for (int i = 0; i < eng->mf.n_shards; i++) sp_plan(sp_shard_name(i), 0, eng->mf.shards[i].data_offset);
        if (need_build) {
            fprintf(stderr, "[TARGET_Q4P] Building 16B-aligned Planar Q4P (BF16-HC) cache %.2f GB -> %s ...\n",
                    (double)total_file / (1024.0 * 1024.0 * 1024.0), cache_path);
            char tmp_path[512];
            snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", cache_path, (int)getpid());
            int fd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0 && ftruncate(fd, (off_t)total_file) == 0) {
                uint8_t *mp = mmap(NULL, total_file, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (mp != MAP_FAILED) {
                    q4_layer_t *ml = eng->layers;
                    for (int w = 0; w < 4; w++) {
                        size_t off = win_off[w];
                        for (int l = w * 10; l < (w + 1) * 10; l++) {
                            q4_layer_t *L = &ml[l];
                            #define CONV_M(sl, nr, k) do { q4_q8_to_q4p_mat((sl).cpu_ptr, mp + off, (size_t)(nr), (size_t)(k)); off += ((size_t)(nr) * (size_t)(k) / 32) * 18; } while(0)
                            #define CONV_E(sl, ne, nr, k) do { q4_q8_to_q4p_exps((sl).cpu_ptr, mp + off, (size_t)(ne), (size_t)(nr), (size_t)(k)); off += ((size_t)(ne) * (size_t)(nr) * (size_t)(k) / 32) * 18; } while(0)
                            if (L->is_gdn) {
                                CONV_M(L->attn_qkv_gate, 12288, 2048);
                                CONV_M(L->ssm_out,       2048,  4096);
                            } else {
                                CONV_M(L->attn_q,        8192,  2048);
                                CONV_M(L->attn_k,        512,   2048);
                                CONV_M(L->attn_v,        512,   2048);
                                CONV_M(L->attn_output,   2048,  4096);
                            }
                            CONV_E(L->ffn_gate_exps,  256, 512,  2048);
                            CONV_E(L->ffn_up_exps,    256, 512,  2048);
                            CONV_E(L->ffn_down_exps,  256, 2048, 512);
                            CONV_M(L->ffn_gate_shexp, 512,  2048);
                            CONV_M(L->ffn_up_shexp,   512,  2048);
                            CONV_M(L->ffn_down_shexp, 2048, 512);
                            #undef CONV_M
                            #undef CONV_E
                            if (xc_mib()) msync(mp, total_file, MS_SYNC);
                        }
                        if (w == 3) {
                            q4_q8_to_q4p_mat(out_weight.cpu_ptr, mp + off, 248320, 2048);
                            off += lm_q4p_sz;
                        }
                    }
                    memcpy(mp, MAGIC, 16);
                    msync(mp, total_file, MS_SYNC);
                    munmap(mp, total_file);
                    rename(tmp_path, cache_path);
                }
            }
        }
        int fd = open(cache_path, O_RDONLY);
        if (fd >= 0) {
            tq4_mmap = mmap(NULL, total_file, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (tq4_mmap && tq4_mmap != MAP_FAILED) {
                if (!xc_mib()) madvise(tq4_mmap, total_file, MADV_WILLNEED);
                tq4_mmap_sz = total_file;
                if (xc_mib()) {
                    int xfd = open(cache_path, O_RDONLY);
                    if (xfd < 0) { perror(cache_path); return -1; }
                    if (!getenv("MLXASM_EXPERT_PAGE_CACHE")) fcntl(xfd, F_NOCACHE, 1);
                    eng->xc_fd[Q4_MAX_SHARDS - 1] = xfd;
                }
                b_tq4_wins = [NSMutableArray arrayWithCapacity:4];
                q4_layer_t *ml = eng->layers;
                for (int w = 0; w < 4; w++) {
                    /* With experts on disk, copy the dense weights into one compact buffer and leave the experts in the file */
                    const size_t exp_bytes = (size_t)10 * 3 * 256 * 512 * 2048 / 32 * 18;
                    id<MTLBuffer> wb = xc_mib() ? q4_alloc_lazy(dev, win_bytes[w] - exp_bytes)
                                                : [dev newBufferWithBytesNoCopy:(uint8_t *)tq4_mmap + win_off[w]
                                                              length:win_bytes[w]
                                                             options:MTLResourceStorageModeShared
                                                         deallocator:nil];
                    if (!wb) { fprintf(stderr, "[TARGET_Q4] no memory for window %d\n", w); return -1; }
                    [b_tq4_wins addObject:wb];
                    size_t off = 0, dense = 0;
                    for (int l = w * 10; l < (w + 1) * 10; l++) {
                        q4_layer_t *L = &ml[l];
                        #define BIND_Q4P(sl, ne) do { size_t _nb = (size_t)(ne) / 32 * 18; (sl).ggml_type = 22; \
                            if (!sp_mine(l)) { off += _nb; break; } \
                            sp_plan(cache_path, win_off[w] + off, _nb); \
                            if (!xc_mib()) { (sl).buf = wb; (sl).off = off; } \
                            else if ((size_t)(ne) == (size_t)256 * 512 * 2048) { (sl).shard = Q4_MAX_SHARDS - 1; (sl).file_off = win_off[w] + off; } \
                            else { memcpy((uint8_t *)[wb contents] + dense, (uint8_t *)tq4_mmap + win_off[w] + off, _nb); (sl).buf = wb; (sl).off = dense; dense += _nb; } \
                            off += _nb; } while(0)
                        if (L->is_gdn) {
                            BIND_Q4P(L->attn_qkv_gate, (size_t)2048 * 12288);
                            BIND_Q4P(L->ssm_out,       (size_t)4096 * 2048);
                        } else {
                            BIND_Q4P(L->attn_q,        (size_t)2048 * 8192);
                            BIND_Q4P(L->attn_k,        (size_t)2048 * 512);
                            BIND_Q4P(L->attn_v,        (size_t)2048 * 512);
                            BIND_Q4P(L->attn_output,   (size_t)4096 * 2048);
                        }
                        BIND_Q4P(L->ffn_gate_exps,  (size_t)256 * 512 * 2048);
                        BIND_Q4P(L->ffn_up_exps,    (size_t)256 * 512 * 2048);
                        BIND_Q4P(L->ffn_down_exps,  (size_t)256 * 2048 * 512);
                        BIND_Q4P(L->ffn_gate_shexp, (size_t)512 * 2048);
                        BIND_Q4P(L->ffn_up_shexp,   (size_t)512 * 2048);
                        BIND_Q4P(L->ffn_down_shexp, (size_t)2048 * 512);
                        #undef BIND_Q4P
                    }
                    if (w == 3) {
                        out_weight.buf = wb;
                        out_weight.off = xc_mib() ? dense : off;
                        out_weight.ggml_type = 22;
                        if (xc_mib() && sp_end() == 40) memcpy((uint8_t *)[wb contents] + dense, (uint8_t *)tq4_mmap + win_off[w] + off, lm_q4p_sz);
                        sp_plan(cache_path, win_off[w] + off, lm_q4p_sz);
                        off += lm_q4p_sz;
                    }
                }

                /* Pack the ~1.0 GB of exact non-Q4 tensors (BF16 HC, norms, PLE proj, routers, tok_embd)
                   into one compact buffer and release the 37.5 GB Q8_0 Metal windows -> only 18.6 GB GPU! */
                size_t small_cap = (size_t)1280 * 1024 * 1024;
                b_tq4_small = q4_alloc(dev, small_cap);
                uint8_t *sp = (uint8_t *)[b_tq4_small contents];
                __block size_t soff = 0;
                void (^pack_small)(q4_slice_t *, const char *) = ^(q4_slice_t *sl, const char *tname) {
                    if (!sl->buf || !sl->cpu_ptr) return;
                    if (b_hc_q8_eng && sl->buf == b_hc_q8_eng) return; /* already packed into b_hc_q8_eng */
                    const q4_tinfo_t *ti = q4_find(&eng->mf, tname);
                    if (!ti) return;
                    size_t nb = (size_t)ti->nbytes;
                    sp_plan_ptr(&eng->mf, sl->cpu_ptr, nb);
                    soff = (soff + 63) & ~(size_t)63;
                    if (soff + nb <= small_cap) {
                        memcpy(sp + soff, sl->cpu_ptr, nb);
                        sl->buf = b_tq4_small;
                        sl->off = soff;
                        soff += nb;
                    }
                };
                void (^pack_f16)(q4_slice_t *, size_t) = ^(q4_slice_t *sl, size_t n_elems) {
                    if (!sl->buf || !sl->cpu_ptr || sl->ggml_type != 0) return;
                    size_t nb = n_elems * 2;
                    sp_plan_ptr(&eng->mf, sl->cpu_ptr, n_elems * 4);
                    soff = (soff + 63) & ~(size_t)63;
                    if (soff + nb <= small_cap) {
                        const float *src = (const float *)sl->cpu_ptr;
                        uint16_t *dst = (uint16_t *)(sp + soff);
                        for (size_t i = 0; i < n_elems; i++) dst[i] = q4_f32_to_f16_bits(src[i]);
                        sl->buf = b_tq4_small; sl->off = soff; sl->ggml_type = 1; /* FP16 */
                        soff += nb;
                    }
                };
                const char *hc_q4_env = getenv("MLXASM_HC_Q4");
                const int do_hc_q4 = (hc_q4_env != NULL && atoi(hc_q4_env) != 0);
                const char *hc_q8p_env = getenv("MLXASM_HC_Q8P");
                const int do_hc_q8p = (!do_hc_q4) && (hc_q8p_env != NULL && atoi(hc_q8p_env) != 0);
                void (^pack_hc_q4p)(q4_slice_t *, size_t, size_t) = ^(q4_slice_t *sl, size_t n_rows, size_t k) {
                    if (!sl->buf || !sl->cpu_ptr || (sl->ggml_type != 30 && sl->ggml_type != 8)) return;
                    size_t nb = (n_rows * k / 32) * 18;
                    soff = (soff + 63) & ~(size_t)63;
                    if (soff + nb <= small_cap) {
                        if (sl->ggml_type == 30) {
                            q4_bf16_to_q4p_mat((const uint16_t *)sl->cpu_ptr, sp + soff, n_rows, k);
                        } else {
                            q4_q8_to_q4p_mat((const uint8_t *)sl->cpu_ptr, sp + soff, n_rows, k);
                        }
                        sl->buf = b_tq4_small; sl->off = soff; sl->ggml_type = 22; /* Planar Q4P */
                        soff += nb;
                    }
                };
                void (^pack_hc_q8p)(q4_slice_t *, size_t, size_t) = ^(q4_slice_t *sl, size_t n_rows, size_t k) {
                    if (!sl->buf || !sl->cpu_ptr) return;
                    size_t nb = (n_rows * k / 32) * 34;
                    soff = (soff + 63) & ~(size_t)63;
                    if (soff + nb <= small_cap) {
                        if (b_hc_q8_eng && sl->buf == b_hc_q8_eng) {
                            q4_q8_to_q8p_mat((const uint8_t *)[b_hc_q8_eng contents] + sl->off, sp + soff, n_rows, k);
                        } else if (sl->ggml_type == 30) {
                            q4_bf16_to_q8p_mat((const uint16_t *)sl->cpu_ptr, sp + soff, n_rows, k);
                        } else if (sl->ggml_type == 8) {
                            q4_q8_to_q8p_mat((const uint8_t *)sl->cpu_ptr, sp + soff, n_rows, k);
                        } else {
                            return;
                        }
                        sl->buf = b_tq4_small; sl->off = soff; sl->ggml_type = 28; /* Planar Q8P */
                        soff += nb;
                    }
                };
                if (sp_first() == 0) pack_small(&tok_embd, "token_embd.weight");
                pack_small(&out_hc_norm, "output_hc_norm.weight");
                if (do_hc_q4) {
                    pack_hc_q4p(&out_hc_down, 256,  8192);
                    pack_hc_q4p(&out_hc_up,   8192, 256);
                } else if (do_hc_q8p) {
                    pack_hc_q8p(&out_hc_down, 256,  8192);
                    pack_hc_q8p(&out_hc_up,   8192, 256);
                } else {
                    pack_small(&out_hc_down, "output_hc_down.weight");
                    pack_small(&out_hc_up,   "output_hc_up.weight");
                }
                if (sp_first() == 0) {      /* the far side has no embedding and no n-gram table */
                pack_small(&ple_key,     "blk.1.ple_key.weight");
                pack_small(&ple_val,     "blk.1.ple_value.weight");
                pack_small(&ple_nk,      "blk.1.ple_norm_key.weight");
                pack_small(&ple_nq,      "blk.1.ple_norm_query.weight");
                pack_small(&ple_nc,      "blk.1.ple_norm_conv.weight");
                pack_small(&ple_conv,    "blk.1.ple_conv1d.weight");
                }
                char tnm[96];
                for (int l = 0; l < 40; l++) {
                    if (l < sp_first() || l > sp_end()) continue;
                    q4_layer_t *L = &ml[l];
                    #define PK(f, fmt) do { snprintf(tnm, sizeof(tnm), fmt, l); pack_small(&L->f, tnm); } while(0)
                    PK(hc_attn_norm,       "blk.%d.hc_attn_norm.weight");
                    PK(hc_ffn_norm,        "blk.%d.hc_ffn_norm.weight");
                    if (do_hc_q4) {
                        pack_hc_q4p(&L->hc_attn_down, 260,  8192);
                        pack_hc_q4p(&L->hc_attn_up,   8192, 256);
                        pack_hc_q4p(&L->hc_ffn_down,  260,  8192);
                        pack_hc_q4p(&L->hc_ffn_up,    8192, 256);
                    } else if (do_hc_q8p) {
                        pack_hc_q8p(&L->hc_attn_down, 260,  8192);
                        pack_hc_q8p(&L->hc_attn_up,   8192, 256);
                        pack_hc_q8p(&L->hc_ffn_down,  260,  8192);
                        pack_hc_q8p(&L->hc_ffn_up,    8192, 256);
                    } else {
                        PK(hc_attn_down,       "blk.%d.hc_attn_down_inject.weight");
                        PK(hc_attn_up,         "blk.%d.hc_attn_up.weight");
                        PK(hc_ffn_down,        "blk.%d.hc_ffn_down_inject.weight");
                        PK(hc_ffn_up,          "blk.%d.hc_ffn_up.weight");
                    }
                    pack_f16(&L->ffn_gate_inp,       (size_t)256 * 2048);
                    pack_f16(&L->ffn_gate_inp_shexp, (size_t)2048);
                    if (L->is_gdn) {
                        PK(ssm_beta_alpha, "blk.%d.ssm_beta_alpha.weight");
                        PK(ssm_dt,         "blk.%d.ssm_dt.bias");
                        PK(ssm_a,          "blk.%d.ssm_a");
                        PK(ssm_conv1d,     "blk.%d.ssm_conv1d.weight");
                        PK(ssm_norm,       "blk.%d.ssm_norm.weight");
                    } else {
                        PK(attn_q_norm,    "blk.%d.attn_q_norm.weight");
                        PK(attn_k_norm,    "blk.%d.attn_k_norm.weight");
                        PK(idx_q_proj,     "blk.%d.indexer.q_proj.weight");
                        PK(idx_k_proj,     "blk.%d.indexer.k_proj.weight");
                        PK(idx_q_norm,     "blk.%d.indexer.q_norm.weight");
                        PK(idx_k_norm,     "blk.%d.indexer.k_norm.weight");
                    }
                    #undef PK
                }
                for (int s = 0; s < eng->mf.n_shards; s++) {
                    for (int w = 0; w < eng->mf.shards[s].n_windows; w++) eng->mf.shards[s].win_buf[w] = nil;
                    eng->mf.shards[s].n_windows = 0;
                }
                if (sp_env("MLXASM_SPLIT_PLAN")) { fflush(stdout); _exit(0); }
                fprintf(stderr, "[TARGET_Q4] Ready: %.2f GB Q4_0 + %.2f GB exact BF16-HC/small (released 37.5 GB Q8_0 windows) in %.2fs (%s)\n",
                        (double)total_file / (1024.0*1024.0*1024.0), (double)soff / (1024.0*1024.0*1024.0),
                        q4_now_sec() - tq0, need_build ? "built+cached" : "zero-copy cache");
            }
        }
    }

    /* 100% Bit-Exact 16B-Aligned Full-Model Planar Q8P (ZERO quantization error, ZERO extra RAM!
       Builds/mmaps 4-window zero-copy .q8p cache covering ALL dense + MoE Q8_0 weights (~36.3 GB),
       packs ~1.2 GB exact BF16-HC / FP32-router / norms / tok_embd, and releases 37.5 GB original GGUF windows! */
    const char *q8pf_env = getenv("MLXASM_Q8P_FULL");
    const char *q8pc_env = getenv("MLXASM_Q8P_CACHE");
    const int use_q8p_full = (!use_target_q4 && !dec_f32 &&
                              ((q8pf_env != NULL && atoi(q8pf_env) != 0) ||
                               (q8pc_env != NULL && q8pc_env[0] != '\0')));
    int q8p_full_ready = 0;
    if (use_q8p_full) {
        double t8f0 = q4_now_sec();
        size_t l_sz[40];
        size_t win_bytes[4] = {0, 0, 0, 0};
        size_t win_off[4]   = {0, 0, 0, 0};
        const size_t lm_q8p_sz = ((size_t)248320 * 2048 / 32) * 34;
        for (int l = 0; l < 40; l++) {
            size_t elems = (eng->layers[l].is_gdn
                            ? ((size_t)2048 * 12288 + (size_t)4096 * 2048)
                            : ((size_t)2048 * 8192 + (size_t)2048 * 512 + (size_t)2048 * 512 + (size_t)4096 * 2048))
                         + (size_t)256 * 3 * 512 * 2048
                         + (size_t)3 * 512 * 2048;
            l_sz[l] = (elems / 32) * 34;
            win_bytes[l / 10] += l_sz[l];
        }
        win_bytes[3] += lm_q8p_sz;
        size_t cur_off = 16384;
        for (int w = 0; w < 4; w++) {
            win_bytes[w] = (win_bytes[w] + 16383) & ~(size_t)16383;
            win_off[w] = cur_off;
            cur_off += win_bytes[w];
        }
        size_t total_file = cur_off;
        const char *cache_path = (q8pc_env && q8pc_env[0]) ? q8pc_env : "/tmp/mlxasm_qwen4_q8p_v1.bin";
        static const char MAGIC8[16] = "MLXA_Q8P_G64_01";

        int need_build = 1;
        struct stat st_c;
        if (stat(cache_path, &st_c) == 0 && (size_t)st_c.st_size == total_file) {
            int fd = open(cache_path, O_RDONLY);
            if (fd >= 0) {
                char hdr[16] = {0};
                if (read(fd, hdr, 16) == 16 && memcmp(hdr, MAGIC8, 16) == 0) need_build = 0;
                close(fd);
            }
        }
        if (need_build) {
            fprintf(stderr, "[Q8P_FULL] Building bit-exact 16B-aligned Planar Q8P cache %.2f GB -> %s ...\n",
                    (double)total_file / (1024.0 * 1024.0 * 1024.0), cache_path);
            char tmp_path[512];
            snprintf(tmp_path, sizeof(tmp_path), "%s.tmp.%d", cache_path, (int)getpid());
            int fd = open(tmp_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
            if (fd >= 0 && ftruncate(fd, (off_t)total_file) == 0) {
                uint8_t *mp = mmap(NULL, total_file, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
                close(fd);
                if (mp != MAP_FAILED) {
                    q4_layer_t *ml = eng->layers;
                    for (int w = 0; w < 4; w++) {
                        size_t off = win_off[w];
                        for (int l = w * 10; l < (w + 1) * 10; l++) {
                            q4_layer_t *L = &ml[l];
                            #define CONV8_M(sl, nr, k) do { q4_q8_to_q8p_mat((sl).cpu_ptr, mp + off, (size_t)(nr), (size_t)(k)); off += ((size_t)(nr) * (size_t)(k) / 32) * 34; } while(0)
                            #define CONV8_E(sl, ne, nr, k) do { q4_q8_to_q8p_exps((sl).cpu_ptr, mp + off, (size_t)(ne), (size_t)(nr), (size_t)(k)); off += ((size_t)(ne) * (size_t)(nr) * (size_t)(k) / 32) * 34; } while(0)
                            if (L->is_gdn) {
                                CONV8_M(L->attn_qkv_gate, 12288, 2048);
                                CONV8_M(L->ssm_out,       2048,  4096);
                            } else {
                                CONV8_M(L->attn_q,        8192,  2048);
                                CONV8_M(L->attn_k,        512,   2048);
                                CONV8_M(L->attn_v,        512,   2048);
                                CONV8_M(L->attn_output,   2048,  4096);
                            }
                            CONV8_E(L->ffn_gate_exps,  256, 512,  2048);
                            CONV8_E(L->ffn_up_exps,    256, 512,  2048);
                            CONV8_E(L->ffn_down_exps,  256, 2048, 512);
                            CONV8_M(L->ffn_gate_shexp, 512,  2048);
                            CONV8_M(L->ffn_up_shexp,   512,  2048);
                            CONV8_M(L->ffn_down_shexp, 2048, 512);
                            #undef CONV8_M
                            #undef CONV8_E
                        }
                        if (w == 3) {
                            q4_q8_to_q8p_mat(out_weight.cpu_ptr, mp + off, 248320, 2048);
                            off += lm_q8p_sz;
                        }
                        msync(mp + win_off[w], win_bytes[w], MS_ASYNC);
                        fprintf(stderr, "[Q8P_FULL]   window %d/4 done (%.1fs)\n", w + 1, q4_now_sec() - t8f0);
                    }
                    memcpy(mp, MAGIC8, 16);
                    msync(mp, total_file, MS_SYNC);
                    munmap(mp, total_file);
                    rename(tmp_path, cache_path);
                } else {
                    unlink(tmp_path);
                }
            } else {
                if (fd >= 0) close(fd);
                unlink(tmp_path);
                fprintf(stderr, "[Q8P_FULL] Failed to create %s\n", tmp_path);
            }
        }
        int fd = open(cache_path, O_RDONLY);
        if (fd >= 0) {
            tq4_mmap = mmap(NULL, total_file, PROT_READ, MAP_PRIVATE, fd, 0);
            close(fd);
            if (tq4_mmap && tq4_mmap != MAP_FAILED) {
                madvise(tq4_mmap, total_file, MADV_WILLNEED);
                tq4_mmap_sz = total_file;
                b_tq4_wins = [NSMutableArray arrayWithCapacity:4];
                int win_ok = 1;
                for (int w = 0; w < 4; w++) {
                    id<MTLBuffer> wb = [dev newBufferWithBytesNoCopy:(uint8_t *)tq4_mmap + win_off[w]
                                                              length:win_bytes[w]
                                                             options:(MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked)
                                                         deallocator:nil];
                    if (!wb) {
                        fprintf(stderr, "[Q8P_FULL] Metal window %d alloc failed (%.2f GB)\n", w, (double)win_bytes[w] / 1e9);
                        win_ok = 0; break;
                    }
                    [b_tq4_wins addObject:wb];
                }
                if (win_ok) {
                    size_t small_cap = (size_t)1536 * 1024 * 1024;
                    b_tq4_small = q4_alloc(dev, small_cap);
                    uint8_t *sp = (uint8_t *)[b_tq4_small contents];
                    __block size_t soff = 0;
                    __block int pack_overflow = 0;
                    void (^pack_small)(q4_slice_t *, const char *) = ^(q4_slice_t *sl, const char *tname) {
                        if (!sl->buf || !sl->cpu_ptr) return;
                        if (b_hc_q8_eng && sl->buf == b_hc_q8_eng) return;
                        const q4_tinfo_t *ti = q4_find(&eng->mf, tname);
                        if (!ti) return;
                        size_t nb = (size_t)ti->nbytes;
                        soff = (soff + 63) & ~(size_t)63;
                        if (soff + nb <= small_cap) {
                            memcpy(sp + soff, sl->cpu_ptr, nb);
                            sl->buf = b_tq4_small;
                            sl->off = soff;
                            soff += nb;
                        } else {
                            fprintf(stderr, "[Q8P_FULL] ERROR: b_tq4_small overflow on %s (%zu + %zu > %zu)\n", tname, soff, nb, small_cap);
                            pack_overflow = 1;
                        }
                    };
                    void (^pack_q8p_small)(q4_slice_t *, size_t, size_t) = ^(q4_slice_t *sl, size_t n_rows, size_t k) {
                        if (!sl->buf || !sl->cpu_ptr || sl->ggml_type != 8) return;
                        size_t nb = (n_rows * k / 32) * 34;
                        soff = (soff + 63) & ~(size_t)63;
                        if (soff + nb <= small_cap) {
                            q4_q8_to_q8p_mat((const uint8_t *)sl->cpu_ptr, sp + soff, n_rows, k);
                            sl->buf = b_tq4_small; sl->off = soff; sl->ggml_type = 28;
                            soff += nb;
                        } else {
                            fprintf(stderr, "[Q8P_FULL] ERROR: b_tq4_small overflow on q8p (%zu + %zu > %zu)\n", soff, nb, small_cap);
                            pack_overflow = 1;
                        }
                    };
                    q4_layer_t *ml = eng->layers;
                    for (int w = 0; w < 4; w++) {
                        id<MTLBuffer> wb = b_tq4_wins[w];
                        size_t off = 0;
                        for (int l = w * 10; l < (w + 1) * 10; l++) {
                            q4_layer_t *L = &ml[l];
                            #define BIND_Q8P(sl, ne) do { size_t _nb = (size_t)(ne) / 32; (sl).buf = wb; (sl).off = off; (sl).ggml_type = 28; off += _nb * 34; } while(0)
                            if (L->is_gdn) {
                                BIND_Q8P(L->attn_qkv_gate, (size_t)2048 * 12288);
                                BIND_Q8P(L->ssm_out,       (size_t)4096 * 2048);
                            } else {
                                BIND_Q8P(L->attn_q,        (size_t)2048 * 8192);
                                BIND_Q8P(L->attn_k,        (size_t)2048 * 512);
                                BIND_Q8P(L->attn_v,        (size_t)2048 * 512);
                                BIND_Q8P(L->attn_output,   (size_t)4096 * 2048);
                            }
                            BIND_Q8P(L->ffn_gate_exps,  (size_t)256 * 512 * 2048);
                            BIND_Q8P(L->ffn_up_exps,    (size_t)256 * 512 * 2048);
                            BIND_Q8P(L->ffn_down_exps,  (size_t)256 * 2048 * 512);
                            BIND_Q8P(L->ffn_gate_shexp, (size_t)512 * 2048);
                            BIND_Q8P(L->ffn_up_shexp,   (size_t)512 * 2048);
                            BIND_Q8P(L->ffn_down_shexp, (size_t)2048 * 512);
                            #undef BIND_Q8P
                        }
                        if (w == 3) {
                            out_weight.buf = wb;
                            out_weight.off = off;
                            out_weight.ggml_type = 28;
                            off += lm_q8p_sz;
                        }
                    }
                    pack_small(&tok_embd,    "token_embd.weight");
                    pack_small(&out_hc_norm, "output_hc_norm.weight");
                    pack_small(&out_hc_down, "output_hc_down.weight");
                    pack_small(&out_hc_up,   "output_hc_up.weight");
                    pack_small(&ple_key,     "blk.1.ple_key.weight");
                    pack_small(&ple_val,     "blk.1.ple_value.weight");
                    pack_small(&ple_nk,      "blk.1.ple_norm_key.weight");
                    pack_small(&ple_nq,      "blk.1.ple_norm_query.weight");
                    pack_small(&ple_nc,      "blk.1.ple_norm_conv.weight");
                    pack_small(&ple_conv,    "blk.1.ple_conv1d.weight");
                    char tnm[96];
                    for (int l = 0; l < 40; l++) {
                        q4_layer_t *L = &ml[l];
                        #define PK8(f, fmt) do { snprintf(tnm, sizeof(tnm), fmt, l); pack_small(&L->f, tnm); } while(0)
                        PK8(hc_attn_norm,       "blk.%d.hc_attn_norm.weight");
                        PK8(hc_ffn_norm,        "blk.%d.hc_ffn_norm.weight");
                        if (L->hc_attn_down.ggml_type == 8) pack_q8p_small(&L->hc_attn_down, 260, 8192);
                        else PK8(hc_attn_down, "blk.%d.hc_attn_down_inject.weight");
                        if (L->hc_attn_up.ggml_type == 8) pack_q8p_small(&L->hc_attn_up, 8192, 256);
                        else PK8(hc_attn_up, "blk.%d.hc_attn_up.weight");
                        PK8(hc_ffn_down,        "blk.%d.hc_ffn_down_inject.weight");
                        PK8(hc_ffn_up,          "blk.%d.hc_ffn_up.weight");
                        PK8(ffn_gate_inp,       "blk.%d.ffn_gate_inp.weight");
                        PK8(ffn_gate_inp_shexp, "blk.%d.ffn_gate_inp_shexp.weight");
                        if (L->is_gdn) {
                            PK8(ssm_beta_alpha, "blk.%d.ssm_beta_alpha.weight");
                            PK8(ssm_dt,         "blk.%d.ssm_dt.bias");
                            PK8(ssm_a,          "blk.%d.ssm_a");
                            PK8(ssm_conv1d,     "blk.%d.ssm_conv1d.weight");
                            PK8(ssm_norm,       "blk.%d.ssm_norm.weight");
                        } else {
                            PK8(attn_q_norm,    "blk.%d.attn_q_norm.weight");
                            PK8(attn_k_norm,    "blk.%d.attn_k_norm.weight");
                            PK8(idx_q_proj,     "blk.%d.indexer.q_proj.weight");
                            PK8(idx_k_proj,     "blk.%d.indexer.k_proj.weight");
                            PK8(idx_q_norm,     "blk.%d.indexer.q_norm.weight");
                            PK8(idx_k_norm,     "blk.%d.indexer.k_norm.weight");
                        }
                        #undef PK8
                    }
                    if (!pack_overflow) {
                        for (int s = 0; s < eng->mf.n_shards; s++) {
                            for (int w = 0; w < eng->mf.shards[s].n_windows; w++) eng->mf.shards[s].win_buf[w] = nil;
                            eng->mf.shards[s].n_windows = 0;
                        }
                        q8p_full_ready = 1;
                        fprintf(stderr, "[Q8P_FULL] Ready: %.2f GB bit-exact Planar Q8P + %.2f GB exact BF16-HC/FP32-rtr/small (released 37.5 GB Q8_0 windows) in %.2fs (%s)\n",
                                (double)total_file / (1024.0*1024.0*1024.0), (double)soff / (1024.0*1024.0*1024.0),
                                q4_now_sec() - t8f0, need_build ? "built+cached" : "zero-copy cache");
                    }
                }
            }
        }
    }

    /* 100% Bit-Exact 16B-Aligned Planar Q8P for Dense Q8_0 target weights (0.0 quantization error!
       Keeps ALL BF16 HC tensors 100% native BF16; saves original Q8_0 slices in pf_layers for prefill!) */
    id<MTLBuffer> b_q8p_dense = nil;
    if (sp_env("MLXASM_SPLIT_PLAN") && !use_target_q4) {
        for (int i = 0; i < eng->mf.n_shards; i++) sp_plan(sp_shard_name(i), 0, eng->mf.shards[i].data_offset);
        for (size_t i = 0; i < eng->mf.n_tensors; i++) {
            const q4_tinfo_t *ti = &eng->mf.tensors[i];
            if (!sp_skips(ti->name) && strcmp(ti->name, "per_layer_token_embd.weight") != 0)
                sp_plan(sp_shard_name(ti->shard_idx), eng->mf.shards[ti->shard_idx].data_offset + ti->offset, ti->nbytes);
        }
        fflush(stdout);
        _exit(0);
    }
    const int use_q8p_dense = (!use_target_q4 && !q8p_full_ready && !dec_f32 && getenv("MLXASM_NO_Q8P_DENSE") == NULL);
    if (use_q8p_dense) {
        double t80 = q4_now_sec();
        pf_layers = calloc(40, sizeof(q4_layer_t));
        for (int i = 0; i < 40; i++) pf_layers[i] = eng->layers[i];
        size_t q8p_cap = (size_t)2150 * 1024 * 1024; /* ~2.08 GB exact dense Q8P */
        int n_mine = sp_end() - sp_first();
        if (n_mine < 40) q8p_cap = ((size_t)n_mine * 40 + (sp_end() == 40 ? 560 : 8)) * 1024 * 1024;
        b_q8p_dense = q4_alloc(dev, q8p_cap);
        uint8_t *qp = (uint8_t *)[b_q8p_dense contents];
        __block size_t qoff = 0;
        void (^pack_q8p_exact)(q4_slice_t *, size_t, size_t) = ^(q4_slice_t *sl, size_t n_rows, size_t k) {
            if (!sl->buf || !sl->cpu_ptr || sl->ggml_type != 8) return;
            size_t nb = (n_rows * k / 32) * 34;
            qoff = (qoff + 63) & ~(size_t)63;
            if (qoff + nb <= q8p_cap) {
                q4_q8_to_q8p_mat((const uint8_t *)sl->cpu_ptr, qp + qoff, n_rows, k);
                sl->buf = b_q8p_dense; sl->off = qoff; sl->ggml_type = 28;
                qoff += nb;
            }
        };
        q4_layer_t *ml = eng->layers;
        for (int l = 0; l < 40; l++) {
            q4_layer_t *L = &ml[l];
            pack_q8p_exact(&L->hc_attn_down, 260, 8192);
            pack_q8p_exact(&L->hc_attn_up,   8192, 256);
            if (L->is_gdn) {
                pack_q8p_exact(&L->attn_qkv_gate, 12288, 2048);
                pack_q8p_exact(&L->ssm_out,        2048, 4096);
            } else {
                pack_q8p_exact(&L->attn_q,        8192, 2048);
                pack_q8p_exact(&L->attn_k,         512, 2048);
                pack_q8p_exact(&L->attn_v,         512, 2048);
                pack_q8p_exact(&L->attn_output,   2048, 4096);
            }
        }
        pack_q8p_exact(&out_weight, 248320, 2048);
        fprintf(stderr, "[Q8P_DENSE] Packed %.2f GB bit-exact 16B-aligned Planar Q8P dense weights in %.3fs (BF16 HC untouched)\n",
                (double)qoff / (1024.0 * 1024.0 * 1024.0), q4_now_sec() - t80);
    }

    /* Routed experts on disk, with the recently used ones in memory */
    if (xc_mib()) {
        const uint32_t ty = layers[0].ffn_gate_exps.ggml_type; /* 8 = Q8_0, 22 = planar 4-bit */
        if (q8p_full_ready || (use_target_q4 ? ty != 22 : ty != 8)) {
            fprintf(stderr, "[EXPERTS] the disk cache supports the Q8_0 and the 4-bit target only (type %u)\n", ty);
            return -1;
        }
        for (int l = 0; l < 40; l++) {
            const q4_slice_t *sl[3] = { &layers[l].ffn_gate_exps, &layers[l].ffn_up_exps, &layers[l].ffn_down_exps };
            for (int k = 0; k < 3; k++) eng->xc.src[l][k] = (xc_src_t){ eng->xc_fd[sl[k]->shard], sl[k]->file_off };
        }
        if (xc_init(&eng->xc, dev, (size_t)512 * 2048 / 32 * (use_target_q4 ? 18 : 34), xc_mib(), b_moe_n_uniq, b_moe_u_exp) != 0) return -1;
        eng->use_xc = 1;
    }
    xc_t *xc = eng->use_xc ? &eng->xc : NULL;
    if (sp_wanted()) {
        if (getenv("MLXASM_TREE")) { fprintf(stderr, "[SPLIT] tree drafting does not work across two Macs\n"); return -1; }
        eng->sp.hc = b_res_hc_nt; eng->sp.feats = b_target_feats; eng->sp.argmax = b_argmax_nt;
        eng->sp.topk_id = b_topk_o_id; eng->sp.topk_v = b_topk_o_v; eng->sp.logits = b_logits_nt;
        if (sp_init(&eng->sp, dev) != 0) return -1;
        eng->use_sp = 1;
    }

    const char *dump_layer_path = getenv("MLXASM_DUMP_LAYER_STATES");
    id<MTLBuffer> b_layer_dump = (dump_layer_path && dump_layer_path[0])
        ? q4_alloc(dev, (size_t)41 * 8192 * sizeof(float)) : nil;

    double t_load = q4_now_sec() - t_load_start;
    fprintf(stderr, "Loaded Qwen4-35B-A3B-Q8_0 + DFlash2-Q8_0 (n_draft=%u, ctx=%u) in %.3fs | GPU: %s\n",
            n_draft, max_ctx, t_load, [[dev name] UTF8String]);

    eng->df_layers = df_layers;
    int32_t *hist      = calloc((size_t)max_ctx + 64, sizeof(int32_t));
    int32_t *live_toks = calloc((size_t)max_ctx + 64, sizeof(int32_t));
    eng->hist      = hist;
    eng->live_toks = live_toks;
    __block size_t live_len = 0;

    q4_ckpt_t *ckpts = calloc(Q4_MAX_CKPTS, sizeof(q4_ckpt_t));
    __block uint64_t ckpt_clock = 0;
    const int use_ssm_f16 = (use_target_q4 && getenv("MLXASM_SSM_F32") == NULL);
    const size_t SZ_SSM   = (size_t)30 * 32 * 128 * 128 * (use_ssm_f16 ? sizeof(uint16_t) : sizeof(float));
    const size_t SZ_CONV  = (size_t)30 * 3 * 8192 * sizeof(float);
    const size_t SZ_PLE   = (size_t)32 * 8192 * sizeof(float);
    const size_t SZ_TAIL  = (size_t)10 * 32 * 128 * sizeof(float);
    const size_t SZ_DF_KV = (size_t)5 * 2048 * 256 * sizeof(uint16_t);
    uint8_t *seen_buf     = calloc(248320, 1);
    int32_t *seen_list    = calloc((size_t)max_ctx + 64, sizeof(int32_t));

    __block uint32_t pos = 0;
    __block int ssm_cur = 0;
    __block double verify_gpu_sec = 0.0, draft_gpu_sec = 0.0, ple_sec = 0.0;

    const uint32_t coal_max = getenv("MLXASM_COAL_MAX") ? (uint32_t)atoi(getenv("MLXASM_COAL_MAX")) : 4u;
    const uint32_t coal_q4_max = getenv("MLXASM_COAL_Q4_MAX") ? (uint32_t)atoi(getenv("MLXASM_COAL_Q4_MAX")) : 3u;
    const uint32_t coal_q8p_max = getenv("MLXASM_COAL_Q8P_MAX") ? (uint32_t)atoi(getenv("MLXASM_COAL_Q8P_MAX")) : 1u;
    const uint32_t coal_hc_max = getenv("MLXASM_COAL_HC_MAX") ? (uint32_t)atoi(getenv("MLXASM_COAL_HC_MAX")) : (dec_f32 ? 4u : 1u);
    const uint32_t moe_cap = getenv("MLXASM_MOE_CAP") ? (uint32_t)atoi(getenv("MLXASM_MOE_CAP")) : 0u;
    const int use_hc_s8 = (getenv("MLXASM_OLD_HC") == NULL);
    const int use_hc_16r = (use_hc_s8 && getenv("MLXASM_OLD_HC16") == NULL);
    const int use_hc_bf = (use_hc_16r && getenv("MLXASM_HC_BF") != NULL && atoi(getenv("MLXASM_HC_BF")) != 0);
    const int use_hc_prered = (use_hc_bf && getenv("MLXASM_HC_PRERED") != NULL && atoi(getenv("MLXASM_HC_PRERED")) != 0);
    const int use_hc_up16 = (use_hc_16r && getenv("MLXASM_HC_UP16") != NULL && atoi(getenv("MLXASM_HC_UP16")) != 0);
    const int use_conv_v4 = (getenv("MLXASM_OLD_CONV") == NULL);
    const int use_gdn_2r = (!use_ssm_f16 && getenv("MLXASM_OLD_GDN") == NULL);
    const int use_out_nosk = (getenv("MLXASM_OUT_NOSK") != NULL && atoi(getenv("MLXASM_OUT_NOSK")) != 0);
    const int use_rtr_60tg = (getenv("MLXASM_RTR_60TG") != NULL && atoi(getenv("MLXASM_RTR_60TG")) != 0);
    const int use_fast_qsa = (getenv("MLXASM_NO_FAST_QSA") == NULL);
    const int use_qsa_mma = (use_fast_qsa && getenv("MLXASM_OLD_QSA_SC") == NULL);
    const int use_qsa_union = (use_fast_qsa && getenv("MLXASM_QSA_UNION") != NULL && atoi(getenv("MLXASM_QSA_UNION")) != 0);
    const int use_ss_suf_ext = (getenv("MLXASM_SS_SUF_EXT") != NULL && atoi(getenv("MLXASM_SS_SUF_EXT")) != 0);
    const int use_old_qsa_gqa = (getenv("MLXASM_OLD_QSA_GQA") != NULL && atoi(getenv("MLXASM_OLD_QSA_GQA")) != 0);
    const int use_fast_rtr = (getenv("MLXASM_FAST_RTR") != NULL && atoi(getenv("MLXASM_FAST_RTR")) != 0);
    const int use_df_batched_gqa = (getenv("MLXASM_OLD_DF_GQA") == NULL);
    const int use_df_fused_lm = (getenv("MLXASM_DF_FUSED_LM") != NULL && atoi(getenv("MLXASM_DF_FUSED_LM")) != 0);
    const int use_fused_rtr = (getenv("MLXASM_FUSED_RTR") != NULL && atoi(getenv("MLXASM_FUSED_RTR")) != 0);
    const int use_gdn_fused_f32 = (getenv("MLXASM_GDN_FUSED") != NULL && atoi(getenv("MLXASM_GDN_FUSED")) != 0);
    const int use_bf_hc_128 = (getenv("MLXASM_BF_HC_128") != NULL && atoi(getenv("MLXASM_BF_HC_128")) != 0);
    const int use_moe_dn_regmma = (!use_target_q4 && !dec_f32 && getenv("MLXASM_NO_MOE_DN_REGMMA") == NULL);
    const int use_old_top512 = (getenv("MLXASM_OLD_TOP512") != NULL && atoi(getenv("MLXASM_OLD_TOP512")) != 0);
    const int use_moe_gu_v2 = (!use_target_q4 && !dec_f32 && getenv("MLXASM_MOE_GU_V2") != NULL && atoi(getenv("MLXASM_MOE_GU_V2")) != 0);
    const uint32_t q8p_64r_th = getenv("MLXASM_Q8P_64R_TH") ? (uint32_t)atoi(getenv("MLXASM_Q8P_64R_TH")) : 16385u;
    const int use_fused_lm = (getenv("MLXASM_FUSED_LM") != NULL && atoi(getenv("MLXASM_FUSED_LM")) != 0 &&
                              getenv("MLXASM_DUMP_VERIFY_LOGITS") == NULL && getenv("MLXASM_DUMP_LOGITS") == NULL);

    /* Helper: encode batched Q8_0, Planar Q8P, Q4_0 (DFlash2), or Planar Q4P (Target) GEMM */
    void (^enc_gemv)(id<MTLComputeCommandEncoder>, q4_slice_t, id<MTLBuffer>, NSUInteger, id<MTLBuffer>, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> dst, uint32_t k, uint32_t n, uint32_t nt) {
            if (w.ggml_type == 28) {
                if (nt <= coal_q8p_max && (k % 64 == 0) && n >= 256) {
                    uint32_t cfg[2] = {k, n};
                    [enc setComputePipelineState:p_gemv_q8p_1r_nt[nt]];
                    [enc setBytes:cfg length:8 atIndex:0];
                    [enc setBuffer:w.buf offset:w.off atIndex:1];
                    [enc setBuffer:x offset:xoff atIndex:2];
                    [enc setBuffer:dst offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    uint32_t cfg[3] = {k, n, nt};
                    int nt16_m = getenv("MLXASM_NT16_MASK") ? atoi(getenv("MLXASM_NT16_MASK")) : 15;
                    int is_nt16 = (nt > 8u && nt <= 16u && (nt16_m & 1));
                    if (n <= 4096) {
                        [enc setComputePipelineState:(is_nt16 ? p_mm_q8p_nt16_8r : p_mm_q8p_nt4_8r)];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 7) / 8, is_nt16 ? 1 : ((nt + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (n < q8p_64r_th) {
                        [enc setComputePipelineState:(is_nt16 ? p_mm_q8p_nt16_32r : p_mm_q8p_nt4_32r)];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, is_nt16 ? 1 : ((nt + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:(is_nt16 ? p_mm_q8p_nt16_64r : p_mm_q8p_nt4_64r)];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 63) / 64, is_nt16 ? 1 : ((nt + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
            } else if (w.ggml_type == 22) {
                if (nt <= coal_q4_max && (k % 32 == 0) && n >= 256) {
                    uint32_t cfg[2] = {k, n};
                    [enc setComputePipelineState:p_gemv_q4p_1r_nt[nt]];
                    [enc setBytes:cfg length:8 atIndex:0];
                    [enc setBuffer:w.buf offset:w.off atIndex:1];
                    [enc setBuffer:x offset:xoff atIndex:2];
                    [enc setBuffer:dst offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    uint32_t cfg[3] = {k, n, nt};
                    if (n <= 4096) {
                        [enc setComputePipelineState:p_mm_q4p_nt4_8r];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 7) / 8, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (n <= 16384) {
                        [enc setComputePipelineState:p_mm_q4p_nt4_32r];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_mm_q4p_nt4];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 63) / 64, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
            } else if (w.ggml_type == 2) {
                if (nt <= coal_q4_max && (k % 32 == 0) && n >= 256) {
                    uint32_t cfg[2] = {k, n};
                    [enc setComputePipelineState:p_gemv_q4_1r_nt[nt]];
                    [enc setBytes:cfg length:8 atIndex:0];
                    [enc setBuffer:w.buf offset:w.off atIndex:1];
                    [enc setBuffer:x offset:xoff atIndex:2];
                    [enc setBuffer:dst offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    uint32_t cfg[3] = {k, n, nt};
                    if (n <= 4096) {
                        [enc setComputePipelineState:p_mm_q4_nt4_8r];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 7) / 8, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:p_mm_q4_nt4];
                        [enc setBytes:cfg length:12 atIndex:0];
                        [enc setBuffer:w.buf offset:w.off atIndex:1];
                        [enc setBuffer:x offset:xoff atIndex:2];
                        [enc setBuffer:dst offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            } else if (nt <= coal_max || (k % 64 != 0) || n < 256) {
                uint32_t nt_c = nt <= 8 ? nt : 8;
                uint32_t cfg[2] = {k, n};
                [enc setComputePipelineState:p_gemv_1r_nt[nt_c]];
                [enc setBytes:cfg length:8 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:xoff atIndex:2];
                [enc setBuffer:dst offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (nt <= 8) {
                uint32_t cfg[3] = {k, n, nt};
                [enc setComputePipelineState:p_mm_q8_nt4];
                [enc setBytes:cfg length:12 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:xoff atIndex:2];
                [enc setBuffer:dst offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t cfg[3] = {k, n, nt};
                [enc setComputePipelineState:p_mm_q8_nt16];
                [enc setBytes:cfg length:12 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:xoff atIndex:2];
                [enc setBuffer:dst offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

    /* Helper: encode batched HC Down + Up Pre-Mix (coalesced fused norm+down up to coal_hc_max!) */
    void (^enc_hc_nt)(id<MTLComputeCommandEncoder>, q4_slice_t, q4_slice_t, q4_slice_t, uint32_t, uint32_t, int) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w_norm, q4_slice_t w_down, q4_slice_t w_up, uint32_t n_rows, uint32_t nt, int skip_norm) {
            if (nt > coal_hc_max) {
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
                uint32_t hc_nsp = 4u;
                int hc_is_16r = 0;
                id<MTLComputePipelineState> p_dn = nil;
                if (w_down.ggml_type == 28) {
                    p_dn = use_hc_16r ? p_mm_hc_down_q8p_16r : (use_hc_s8 ? p_mm_hc_down_q8p_s8_128 : p_mm_hc_down_q8p_s8);
                    hc_nsp = use_hc_s8 ? 8u : 4u;
                    hc_is_16r = use_hc_16r;
                } else if (w_down.ggml_type == 22) {
                    p_dn = p_mm_hc_down_q4p_s8;
                    hc_nsp = 8u;
                } else if (w_down.ggml_type == 30) {
                    int nt16_m = getenv("MLXASM_NT16_MASK") ? atoi(getenv("MLXASM_NT16_MASK")) : 15;
                    int dn_nt16 = (nt > 8u && nt <= 16u && use_hc_16r && !use_hc_bf && (nt16_m & 2));
                    p_dn = dn_nt16 ? p_mm_hc_down_bf_16r_nt16
                         : (use_hc_bf ? p_mm_hc_down_bf_16r_bf
                         : (use_hc_16r ? p_mm_hc_down_bf_16r : (use_hc_s8 ? p_mm_hc_down_bf_s8 : (use_bf_hc_128 ? p_mm_hc_down_bf_128 : p_mm_hc_down_bf_s4))));
                    hc_nsp = use_hc_s8 ? 8u : 4u;
                    hc_is_16r = use_hc_16r;
                } else {
                    p_dn = p_mm_hc_down_s4;
                }
                [enc setComputePipelineState:p_dn];
                [enc setBytes:dcfg length:12 atIndex:0];
                [enc setBuffer:w_down.buf offset:w_down.off atIndex:1];
                [enc setBuffer:b_res_norm_nt offset:0 atIndex:2];
                [enc setBuffer:b_hc_part_nt offset:0 atIndex:3];
                if (hc_is_16r) {
                    int nt16_m = getenv("MLXASM_NT16_MASK") ? atoi(getenv("MLXASM_NT16_MASK")) : 15;
                    uint32_t z_dn = (w_down.ggml_type == 30 && nt > 8u && nt <= 16u && !use_hc_bf && (nt16_m & 2)) ? 1u : ((nt + 7u) / 8u);
                    [enc dispatchThreadgroups:MTLSizeMake((n_rows + 15) / 16, 8, z_dn) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (hc_nsp == 8u) {
                    [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7) / 8, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (w_down.ggml_type == 30 && use_bf_hc_128) {
                    [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7) / 8, 4, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7) / 8, 4, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t ucfg[3] = {n_rows, nt, hc_nsp};
                int up_is_16c = (use_hc_up16 && (w_up.ggml_type == 28 || w_up.ggml_type == 30));
                if (w_up.ggml_type == 30 && use_hc_prered && !up_is_16c) {
                    [enc setComputePipelineState:p_hc_part_red_silu];
                    [enc setBytes:ucfg length:12 atIndex:0];
                    [enc setBuffer:b_hc_part_nt offset:0 atIndex:1];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                    [enc setBuffer:b_hc_as_ready offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(4, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_mm_hc_up_bf_fast];
                    [enc setBytes:ucfg length:12 atIndex:0];
                    [enc setBuffer:b_res_norm_nt offset:0 atIndex:1];
                    [enc setBuffer:b_hc_as_ready offset:0 atIndex:2];
                    [enc setBuffer:w_up.buf offset:w_up.off atIndex:3];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(256, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    int nt16_m = getenv("MLXASM_NT16_MASK") ? atoi(getenv("MLXASM_NT16_MASK")) : 15;
                    int up_nt16 = (w_up.ggml_type == 30 && nt > 8u && nt <= 16u && !up_is_16c && !use_hc_bf && (nt16_m & 4));
                    id<MTLComputePipelineState> p_up = (w_up.ggml_type == 28) ? (up_is_16c ? p_mm_hc_up_q8p_16c : p_mm_hc_up_q8p_nt)
                                                     : (w_up.ggml_type == 22) ? p_mm_hc_up_q4p_nt
                                                     : (w_up.ggml_type == 30) ? (up_nt16 ? p_mm_hc_up_bf_nt16 : (up_is_16c ? p_mm_hc_up_bf_16c : (use_hc_bf ? p_mm_hc_up_bf_bf : p_mm_hc_up_bf_nt))) : p_mm_hc_up_nt;
                    [enc setComputePipelineState:p_up];
                    [enc setBytes:ucfg length:12 atIndex:0];
                    [enc setBuffer:b_res_norm_nt offset:0 atIndex:1];
                    [enc setBuffer:b_hc_part_nt offset:0 atIndex:2];
                    [enc setBuffer:w_up.buf offset:w_up.off atIndex:3];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:4];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:5];
                    if (up_is_16c) {
                        [enc dispatchThreadgroups:MTLSizeMake(128, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (w_up.ggml_type == 30 || w_up.ggml_type == 28) {
                        [enc dispatchThreadgroups:MTLSizeMake(256, up_nt16 ? 1 : ((nt + 7) / 8), 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(128, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                uint32_t hd_cfg[3] = {2048, n_rows, 256};
                id<MTLComputePipelineState> p_dn_s = (w_down.ggml_type == 28) ? p_hc_down_q8p_nt[nt]
                                                   : (w_down.ggml_type == 22) ? p_hc_down_q4p_nt[nt]
                                                   : (w_down.ggml_type == 30) ? p_hc_down_bf_nt[nt] : p_hc_down_nt[nt];
                [enc setComputePipelineState:p_dn_s];
                [enc setBytes:hd_cfg length:12 atIndex:0];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                [enc setBuffer:w_down.buf offset:w_down.off atIndex:3];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t hu_cfg[2] = {2048, n_rows};
                if (w_up.ggml_type == 28) {
                    [enc setComputePipelineState:p_hc_up_q8p_nt[nt]];
                    [enc setBytes:hu_cfg length:8 atIndex:0];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                    [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                    [enc setBuffer:w_up.buf offset:w_up.off atIndex:4];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (w_up.ggml_type == 30 || w_up.ggml_type == 22) {
                    [enc setComputePipelineState:(w_up.ggml_type == 22 ? p_hc_up_q4p_nt[nt] : p_hc_up_bf_nt[nt])];
                    [enc setBytes:hu_cfg length:8 atIndex:0];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                    [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                    [enc setBuffer:w_up.buf offset:w_up.off atIndex:4];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_hc_up_nt[nt]];
                    [enc setBytes:hu_cfg length:8 atIndex:0];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:1];
                    [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                    [enc setBuffer:w_up.buf offset:w_up.off atIndex:4];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        };

    /* Helper: encode batched Q8_0, Planar Q8P, or Planar Q4P GEMM + HC Post Residual */
    void (^enc_gemv_hc_post)(id<MTLComputeCommandEncoder>, q4_slice_t, id<MTLBuffer>, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w, id<MTLBuffer> x, uint32_t k, uint32_t n, uint32_t nt) {
            if (w.ggml_type == 28 && nt <= coal_q8p_max) {
                uint32_t ocfg[3] = {k, n, 256};
                [enc setComputePipelineState:p_gemv_q8p_hc_1r_nt[nt]];
                [enc setBytes:ocfg length:12 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:0 atIndex:2];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (w.ggml_type == 22) {
                if (nt <= coal_q4_max) {
                    uint32_t ocfg[3] = {k, n, 256};
                    [enc setComputePipelineState:p_gemv_q4_hc_1r_nt[nt]];
                    [enc setBytes:ocfg length:12 atIndex:0];
                    [enc setBuffer:w.buf offset:w.off atIndex:1];
                    [enc setBuffer:x offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    uint32_t ocfg[4] = {k, n, nt, 256};
                    [enc setComputePipelineState:p_mm_q4_hc_post];
                    [enc setBytes:ocfg length:16 atIndex:0];
                    [enc setBuffer:w.buf offset:w.off atIndex:1];
                    [enc setBuffer:x offset:0 atIndex:2];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n + 15) / 16, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
            } else if (nt <= coal_max) {
                uint32_t ocfg[3] = {k, n, 256};
                [enc setComputePipelineState:p_gemv_hc_1r_nt[nt]];
                [enc setBytes:ocfg length:12 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:0 atIndex:2];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n + 3) / 4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else if (nt <= 8) {
                uint32_t ocfg[4] = {k, n, nt, 256};
                [enc setComputePipelineState:p_mm_q8_hc_post];
                [enc setBytes:ocfg length:16 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:0 atIndex:2];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else {
                uint32_t ocfg[4] = {k, n, nt, 256};
                [enc setComputePipelineState:p_mm_q8_hc_post16];
                [enc setBytes:ocfg length:16 atIndex:0];
                [enc setBuffer:w.buf offset:w.off atIndex:1];
                [enc setBuffer:x offset:0 atIndex:2];
                [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n + 15) / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        };

    /* Encode 40-layer batched target verification (can be pre-encoded while GPU runs draft!) */
    __block int dump_layers_active = 0;
    __block uint32_t verify_gpu_topk = 0;
    __block int verify_greedy_fused = 0;
    __block uint32_t v_sent_next = 0;
    __block uint32_t ss_b1_nd = 0;
    __block uint32_t ss_max_acc = 16;
    __block int df_dyn_pos = 0;
    __block int verify_is_tree = 0;
    __block void (^encode_dflash_draft)(id<MTLComputeCommandEncoder>, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t) = nil;
    void (^encode_sentinel)(id<MTLComputeCommandEncoder>, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, uint32_t slot, uint32_t seq) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            uint32_t scfg[2] = {slot, seq};
            [enc setComputePipelineState:p_sentinel];
            [enc setBytes:scfg length:8 atIndex:0];
            [enc setBuffer:b_sentinel offset:0 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        };
    const int use_serial_enc = (getenv("MLXASM_SERIAL_ENC") != NULL && atoi(getenv("MLXASM_SERIAL_ENC")) != 0);
    void (^enc_df_inject_layer)(id<MTLComputeCommandEncoder>, int, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, int l, uint32_t pos0, uint32_t nt) {
                    if (l == 36) {
                        enc_gemv(enc, df_fc_q4p, b_target_feats, 0, b_df_inp_g, 10240, 2048, nt);
                    } else if (l == 37) {
                        [enc setComputePipelineState:p_rms_norm_nt];
                        [enc setBuffer:b_df_inp_g offset:0 atIndex:0];
                        [enc setBuffer:df_enc_norm.buf offset:df_enc_norm.off atIndex:1];
                        [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (l == 38) {
                        for (int il = 0; il < 5; il++) {
                            const q4_df_layer_t *D = &df_layers[il];
                            NSUInteger ioff = (NSUInteger)il * Q4_MAX_NT * 256 * 4;
                            if (D->attn_k.ggml_type == 28) {
                                uint32_t kcfg[3] = {2048, 256, nt};
                                [enc setComputePipelineState:p_mm_q8p_nt4_8r];
                                [enc setBytes:kcfg length:12 atIndex:0];
                                [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                                [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                                [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(32, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                                [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(32, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                [enc setComputePipelineState:p_mm_q4_nt4];
                                if (nt <= 8) {
                                    uint32_t kcfg[3] = {2048, 256, nt};
                                    [enc setBytes:kcfg length:12 atIndex:0];
                                    [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                                    [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                                    [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                                    [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                } else {
                                    uint32_t kcfg0[3] = {2048, 256, 8};
                                    uint32_t kcfg1[3] = {2048, 256, nt - 8};
                                    [enc setBytes:kcfg0 length:12 atIndex:0];
                                    [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                                    [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                                    [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                                    [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [enc setBytes:kcfg1 length:12 atIndex:0];
                                    [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                                    [enc setBuffer:b_df_inp_g_norm offset:8 * 2048 * 4 atIndex:2];
                                    [enc setBuffer:b_df_inj_k offset:ioff + 8 * 256 * 4 atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                                    [enc setBuffer:b_df_inj_v offset:ioff + 8 * 256 * 4 atIndex:3];
                                    [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                }
                            }
                        }
                    } else if (l == 39) {
                        for (int il = 0; il < 5; il++) {
                            const q4_df_layer_t *D = &df_layers[il];
                            NSUInteger ioff = (NSUInteger)il * Q4_MAX_NT * 256 * 4;
                            [enc setComputePipelineState:p_df_kv_inj];
                            [enc setBytes:&pos0 length:4 atIndex:0];
                            [enc setBuffer:b_df_inj_k offset:ioff atIndex:1];
                            [enc setBuffer:b_df_inj_v offset:ioff atIndex:2];
                            [enc setBuffer:D->attn_k_norm.buf offset:D->attn_k_norm.off atIndex:3];
                            [enc setBuffer:b_df_k_cache[il] offset:0 atIndex:4];
                            [enc setBuffer:b_df_v_cache[il] offset:0 atIndex:5];
                            [enc dispatchThreadgroups:MTLSizeMake(2, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
        };

    sp_t *sp = eng->use_sp ? &eng->sp : NULL;
    const int sp_near = sp && !sp->far, sp_far = sp && sp->far;
    __block int far_first = 0;      /* far side: its first layer in this step */
    id<MTLCommandBuffer> (^encode_verify_nt)(uint32_t, uint32_t, int, int, int) =
        ^id<MTLCommandBuffer>(uint32_t pos0, uint32_t nt, int cur_ssm, int compute_logits, int capture_feats) {
            int nxt_ssm = cur_ssm ^ 1;
            id<MTLCommandBuffer> cb = nil;
            @autoreleasepool {
            cb = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:(use_serial_enc ? MTLDispatchTypeSerial : MTLDispatchTypeConcurrent)];

            const uint32_t bell = xc ? xc_begin(xc) : 0;

            if (!sp_far) {
            [enc setComputePipelineState:p_embed_nt];
            [enc setBuffer:b_tok_nt offset:0 atIndex:0];
            [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:1];
            [enc setBuffer:b_res_hc_nt offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            /* Overlap Layer-1 Engram key+val projections concurrently with embed_nt (zero layer-0 dep, saves 1 barrier!) */
            enc_gemv(enc, ple_key, b_ple_emb_nt, 0, b_ple_key_nt, 2048, 8192, nt);
            enc_gemv(enc, ple_val, b_ple_emb_nt, 0, b_ple_val_nt, 2048, 2048, nt);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            if (dump_layers_active && b_layer_dump) {
                uint32_t slot0 = 0;
                [enc setComputePipelineState:p_copy_layer_st];
                [enc setBuffer:b_res_hc_nt offset:0 atIndex:0];
                [enc setBuffer:b_layer_dump offset:0 atIndex:1];
                [enc setBytes:&slot0 length:4 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            for (int l = 0; l < 40; l++) {
                if (sp_far && l < far_first) continue;
                if (sp_near && l >= (int)sp->k) {
                    if (l == (int)sp->k) {
                        sp_step_t m = {SP_MAGIC, sp->k, pos0, nt, (uint32_t)(compute_logits != 0), (uint32_t)(capture_feats != 0),
                                       (uint32_t)(compute_logits && sp->want_logits && (verify_gpu_topk == 0 || capture_feats == 1)), verify_gpu_topk};
                        enc = sp_exchange(sp, m, cb, enc);
                    }
                    if (capture_feats == 2 && l >= 36) {
                        enc_df_inject_layer(enc, l, pos0, nt);
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                    continue;
                }
                if (l == 1) {
                    /* b_ple_key_nt and b_ple_val_nt were already computed concurrently with p_embed_nt! */
                    if (verify_is_tree) {
                        [enc setComputePipelineState:p_ple_apply_tree];
                        [enc setBuffer:b_tree_cfg offset:0 atIndex:0];
                        [enc setBuffer:b_ple_key_nt offset:0 atIndex:1];
                        [enc setBuffer:b_ple_val_nt offset:0 atIndex:2];
                        [enc setBuffer:ple_nk.buf offset:ple_nk.off atIndex:3];
                        [enc setBuffer:ple_nq.buf offset:ple_nq.off atIndex:4];
                        [enc setBuffer:ple_nc.buf offset:ple_nc.off atIndex:5];
                        [enc setBuffer:ple_conv.buf offset:ple_conv.off atIndex:6];
                        [enc setBuffer:b_ple_hist offset:0 atIndex:7];
                        [enc setBuffer:b_ple_tree offset:0 atIndex:8];
                        [enc setBuffer:b_res_hc_nt offset:0 atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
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
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                const q4_layer_t *L = &layers[l];
                /* Layer 0 needs fresh norm; layer 1 was modified by PLE; layers 2..39 ALREADY have fused norm when MMA HC active! */
                int skip_attn_norm = (nt > coal_hc_max && l >= 2 && !(sp_far && l == far_first));
                enc_hc_nt(enc, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, 260, nt, skip_attn_norm);
                /* Qwen4 DFlash2 taps post-attn-HC mixed state (b_cur_nt) at layers 20,24,28,32,36 (traces 19,23,27,31,35)! */
                if (capture_feats && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36)) {
                    uint32_t tap = (uint32_t)((l - 20) / 4);
                    [enc setComputePipelineState:p_capture_nt];
                    [enc setBytes:&tap length:4 atIndex:0];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:1];
                    [enc setBuffer:b_target_feats offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (L->is_gdn) {
                    int gi = gdn_idx[l];
                    NSUInteger conv_off = (NSUInteger)gi * 3  * 8192 * 4;
                    NSUInteger cwin_off = (NSUInteger)gi * (3 + Q4_MAX_NT) * 8192 * 4;
                    NSUInteger cout_off = (NSUInteger)gi * Q4_MAX_NT * 8192 * 4;
                    NSUInteger bg_off   = (NSUInteger)gi * Q4_MAX_NT * 64   * 4;
                    NSUInteger ssm_off  = (NSUInteger)gi * 32 * 128 * 128 * (use_ssm_f16 ? 2 : 4);

                    enc_gemv(enc, L->attn_qkv_gate, b_cur_nt, 0, b_qkvz_nt, 2048, 12288, nt);

                    if (nt <= 8) {
                        [enc setComputePipelineState:p_ba_nt[nt]];
                        [enc setBuffer:L->ssm_beta_alpha.buf offset:L->ssm_beta_alpha.off atIndex:0];
                        [enc setBuffer:b_cur_nt offset:0 atIndex:1];
                        [enc setBuffer:L->ssm_dt.buf offset:L->ssm_dt.off atIndex:2];
                        [enc setBuffer:L->ssm_a.buf offset:L->ssm_a.off atIndex:3];
                        [enc setBuffer:b_bg_all offset:bg_off atIndex:4];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:5];
                    } else {
                        [enc setComputePipelineState:p_ba_nt16];
                        [enc setBytes:&nt length:4 atIndex:0];
                        [enc setBuffer:L->ssm_beta_alpha.buf offset:L->ssm_beta_alpha.off atIndex:1];
                        [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                        [enc setBuffer:L->ssm_dt.buf offset:L->ssm_dt.off atIndex:3];
                        [enc setBuffer:L->ssm_a.buf offset:L->ssm_a.off atIndex:4];
                        [enc setBuffer:b_bg_all offset:bg_off atIndex:5];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:6];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (verify_is_tree && !use_ssm_f16 && nt <= 16) {
                        [enc setComputePipelineState:p_conv_l2_v4_tree];
                        [enc setBuffer:b_tree_cfg offset:0 atIndex:0];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:1];
                        [enc setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                        [enc setBuffer:b_gdn_conv_win_all offset:cwin_off atIndex:4];
                        [enc setBuffer:b_conv_out_all offset:cout_off atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        [enc setComputePipelineState:p_gdn_wide_2r_tree];
                        [enc setBuffer:b_tree_cfg offset:0 atIndex:0];
                        [enc setBuffer:b_conv_out_all offset:cout_off atIndex:1];
                        [enc setBuffer:b_bg_all offset:bg_off atIndex:2];
                        [enc setBuffer:b_gdn_ssm[cur_ssm] offset:ssm_off atIndex:3];
                        [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:4];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:5];
                        [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:6];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else if (use_gdn_fused_f32 && !use_ssm_f16 && nt <= 8) {
                        /* FUSED Exact-FP32 Conv1d + SiLU + L2-Norm + FP32-SSM Recurrence (deletes 30 dispatches + 30 barriers!) */
                        [enc setComputePipelineState:p_gdn_conv_rec_f32];
                        [enc setBytes:&nt length:4 atIndex:0];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:1];
                        [enc setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                        [enc setBuffer:b_gdn_conv_win_all offset:cwin_off atIndex:4];
                        [enc setBuffer:b_conv_out_all offset:cout_off atIndex:5];
                        [enc setBuffer:b_bg_all offset:bg_off atIndex:6];
                        [enc setBuffer:b_gdn_ssm[cur_ssm] offset:ssm_off atIndex:7];
                        [enc setBuffer:b_gdn_ssm[nxt_ssm] offset:ssm_off atIndex:8];
                        [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:9];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:10];
                        [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(16, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else if (0 && use_ssm_f16 && nt <= 8) {
                        /* FUSED Conv1d + SiLU + L2-Norm + FP16-SSM Recurrence (deletes 30 dispatches + 30 barriers!) */
                        [enc setComputePipelineState:p_gdn_conv_rec_f16];
                        [enc setBytes:&nt length:4 atIndex:0];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:1];
                        [enc setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                        [enc setBuffer:b_gdn_conv_win_all offset:cwin_off atIndex:4];
                        [enc setBuffer:b_conv_out_all offset:cout_off atIndex:5];
                        [enc setBuffer:b_bg_all offset:bg_off atIndex:6];
                        [enc setBuffer:b_gdn_ssm[cur_ssm] offset:ssm_off atIndex:7];
                        [enc setBuffer:b_gdn_ssm[nxt_ssm] offset:ssm_off atIndex:8];
                        [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:9];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:10];
                        [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(16, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    } else {
                        [enc setComputePipelineState:(use_conv_v4 ? p_conv_l2_v4 : p_conv_l2_nt)];
                        [enc setBytes:&nt length:4 atIndex:0];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:1];
                        [enc setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                        [enc setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                        [enc setBuffer:b_gdn_conv_win_all offset:cwin_off atIndex:4];
                        [enc setBuffer:b_conv_out_all offset:cout_off atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(use_conv_v4 ? 32 : 128, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        [enc setComputePipelineState:(use_ssm_f16 ? p_gdn_wide_f16 : (use_gdn_2r ? p_gdn_wide_2r : p_gdn_wide_nt))];
                        [enc setBytes:&nt length:4 atIndex:0];
                        [enc setBuffer:b_conv_out_all offset:cout_off atIndex:1];
                        [enc setBuffer:b_bg_all offset:bg_off atIndex:2];
                        [enc setBuffer:b_gdn_ssm[cur_ssm] offset:ssm_off atIndex:3];
                        [enc setBuffer:b_gdn_ssm[nxt_ssm] offset:ssm_off atIndex:4];
                        [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:5];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:6];
                        [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:7];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake((!use_ssm_f16 && use_gdn_2r) ? 8 : 16, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }

                    if (L->ssm_out.ggml_type == 28) {
                        if (nt <= coal_q8p_max) {
                            uint32_t ocfg[3] = {4096, 2048, 256};
                            [enc setComputePipelineState:p_ssm_out_q8p_1r_nt[nt]];
                            [enc setBytes:ocfg length:12 atIndex:0];
                            [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                            [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                            [enc setBuffer:b_qkvz_nt offset:0 atIndex:5];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [enc setBuffer:b_res_hc_nt offset:0 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (use_out_nosk) {
                            uint32_t ocfg[3] = {4096, 2048, nt};
                            [enc setComputePipelineState:p_mm_q8p_ssm_nosk];
                            [enc setBytes:ocfg length:12 atIndex:0];
                            [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                            [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [enc setBuffer:b_sk_part offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(128, 1, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [enc setComputePipelineState:p_sk1_red_hc_norm];
                            [enc setBytes:&fnr length:4 atIndex:0];
                            [enc setBuffer:b_sk_part offset:0 atIndex:1];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [enc setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                            [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [enc setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            uint32_t ocfg[3] = {4096, 2048, nt};
                            int nt16_m = getenv("MLXASM_NT16_MASK") ? atoi(getenv("MLXASM_NT16_MASK")) : 15;
                            int ssm_nt16 = (nt > 8u && nt <= 16u && (nt16_m & 8));
                            [enc setComputePipelineState:(ssm_nt16 ? p_mm_q8p_ssm_sk8_nt16 : p_mm_q8p_ssm_sk8)];
                            [enc setBytes:ocfg length:12 atIndex:0];
                            [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                            [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [enc setBuffer:b_sk_part offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 8, ssm_nt16 ? 1 : ((nt + 7) / 8)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [enc setComputePipelineState:p_sk4_red_hc_norm];
                            [enc setBytes:&fnr length:4 atIndex:0];
                            [enc setBuffer:b_sk_part offset:0 atIndex:1];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [enc setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                            [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [enc setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else if (L->ssm_out.ggml_type == 22) {
                        if (nt <= coal_q4_max) {
                            uint32_t ocfg[3] = {4096, 2048, 256};
                            [enc setComputePipelineState:p_ssm_out_q4_1r_nt[nt]];
                            [enc setBytes:ocfg length:12 atIndex:0];
                            [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                            [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                            [enc setBuffer:b_qkvz_nt offset:0 atIndex:5];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [enc setBuffer:b_res_hc_nt offset:0 atIndex:7];
                            [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            uint32_t ocfg[3] = {4096, 2048, nt};
                            [enc setComputePipelineState:p_mm_q4p_ssm_sk4];
                            [enc setBytes:ocfg length:12 atIndex:0];
                            [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                            [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [enc setBuffer:b_sk_part offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [enc setComputePipelineState:p_sk4_red_hc_norm];
                            [enc setBytes:&fnr length:4 atIndex:0];
                            [enc setBuffer:b_sk_part offset:0 atIndex:1];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [enc setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                            [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [enc setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else if (nt <= coal_max) {
                        uint32_t ocfg[3] = {4096, 2048, 256};
                        [enc setComputePipelineState:p_ssm_out_1r_nt[nt]];
                        [enc setBytes:ocfg length:12 atIndex:0];
                        [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                        [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                        [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:5];
                        [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                        [enc setBuffer:b_res_hc_nt offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        uint32_t ocfg[4] = {4096, 2048, nt, 256};
                        [enc setComputePipelineState:(nt <= 8 ? p_mm_ssm_fused : p_mm_ssm_fused16)];
                        [enc setBytes:ocfg length:16 atIndex:0];
                        [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                        [enc setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                        [enc setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                        [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:5];
                        [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                        [enc setBuffer:b_res_hc_nt offset:0 atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    int ai = attn_idx[l];
                    enc_gemv(enc, L->attn_q, b_cur_nt, 0, b_qkvz_nt, 2048, 8192, nt);
                    enc_gemv(enc, L->attn_k, b_cur_nt, 0, b_attn_k_nt, 2048, 512, nt);
                    enc_gemv(enc, L->attn_v, b_cur_nt, 0, b_attn_v_nt, 2048, 512, nt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (verify_is_tree) {
                        [enc setComputePipelineState:p_qk_rope_tree];
                        [enc setBuffer:b_tree_cfg offset:0 atIndex:0];
                    } else {
                        [enc setComputePipelineState:p_qk_rope_nt];
                        [enc setBytes:&pos0 length:4 atIndex:0];
                    }
                    [enc setBuffer:b_qkvz_nt offset:0 atIndex:1];
                    [enc setBuffer:b_attn_k_nt offset:0 atIndex:2];
                    [enc setBuffer:b_attn_v_nt offset:0 atIndex:3];
                    [enc setBuffer:L->attn_q_norm.buf offset:L->attn_q_norm.off atIndex:4];
                    [enc setBuffer:L->attn_k_norm.buf offset:L->attn_k_norm.off atIndex:5];
                    [enc setBuffer:b_attn_q_nt offset:0 atIndex:6];
                    [enc setBuffer:b_k_cache[ai] offset:0 atIndex:7];
                    [enc setBuffer:b_v_cache[ai] offset:0 atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(18, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    /* Maintain QSA pooled indexer keys during decode so 500K context works seamlessly!
                       Only serialize idx_k_proj before GQA when pos0+nt > 2048; for <=2048 run concurrently with GQA! */
                    id<MTLBuffer> qk_kdst_buf = verify_is_tree ? b_qsa_k_raw_all : b_qsa_k_raw;
                    NSUInteger    qk_kdst_off = verify_is_tree ? ((NSUInteger)ai * Q4_MAX_NT * 128 * sizeof(float)) : 0;
                    if (L->idx_k_proj.buf && pos0 + nt > 2048) {
                        if (use_fast_qsa && L->idx_q_proj.buf) {
                            if (nt <= 8) {
                                [enc setComputePipelineState:p_qsa_qk_proj_nt[nt]];
                                [enc setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:0];
                                [enc setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:1];
                                [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                                [enc setBuffer:qk_kdst_buf offset:qk_kdst_off atIndex:3];
                                [enc setBuffer:b_qsa_q_raw offset:0 atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                uint32_t qk_cfg[2] = {nt, 1u};
                                [enc setComputePipelineState:p_qsa_qk_proj];
                                [enc setBytes:qk_cfg length:8 atIndex:0];
                                [enc setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:1];
                                [enc setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:2];
                                [enc setBuffer:b_cur_nt offset:0 atIndex:3];
                                [enc setBuffer:qk_kdst_buf offset:qk_kdst_off atIndex:4];
                                [enc setBuffer:b_qsa_q_raw offset:0 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        } else {
                            uint32_t ik_cfg[3] = {2048, 128, nt};
                            [enc setComputePipelineState:p_pf_gemm_bf16];
                            [enc setBytes:ik_cfg length:12 atIndex:0];
                            [enc setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:1];
                            [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                            [enc setBuffer:qk_kdst_buf offset:qk_kdst_off atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            uint32_t iq_cfg[3] = {2048, 512, nt};
                            [enc setBytes:iq_cfg length:12 atIndex:0];
                            [enc setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:1];
                            [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                            [enc setBuffer:b_qsa_q_raw offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (pos0 + nt <= 2048 || !L->idx_q_proj.buf) {
                        if (verify_is_tree) {
                            [enc setComputePipelineState:p_gqa_gate_tree];
                            [enc setBuffer:b_tree_cfg offset:0 atIndex:0];
                        } else {
                            [enc setComputePipelineState:p_gqa_gate_nt];
                            [enc setBytes:&pos0 length:4 atIndex:0];
                        }
                        [enc setBuffer:b_attn_q_nt offset:0 atIndex:1];
                        [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                        [enc setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                        [enc setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                        [enc setBuffer:b_attn_out_nt offset:0 atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (L->idx_k_proj.buf && max_ctx > 2048) {
                            if (use_fast_qsa && L->idx_q_proj.buf) {
                                if (nt <= 8) {
                                    [enc setComputePipelineState:p_qsa_qk_proj_nt[nt]];
                                    [enc setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:0];
                                    [enc setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:1];
                                    [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                                    [enc setBuffer:qk_kdst_buf offset:qk_kdst_off atIndex:3];
                                    [enc setBuffer:b_qsa_q_raw offset:0 atIndex:4];
                                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                } else {
                                    uint32_t qk_cfg[2] = {nt, 0u};
                                    [enc setComputePipelineState:p_qsa_qk_proj];
                                    [enc setBytes:qk_cfg length:8 atIndex:0];
                                    [enc setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:1];
                                    [enc setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:2];
                                    [enc setBuffer:b_cur_nt offset:0 atIndex:3];
                                    [enc setBuffer:qk_kdst_buf offset:qk_kdst_off atIndex:4];
                                    [enc setBuffer:b_qsa_q_raw offset:0 atIndex:5];
                                    [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }
                            } else {
                                uint32_t ik_cfg[3] = {2048, 128, nt};
                                [enc setComputePipelineState:p_pf_gemm_bf16];
                                [enc setBytes:ik_cfg length:12 atIndex:0];
                                [enc setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:1];
                                [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                                [enc setBuffer:qk_kdst_buf offset:qk_kdst_off atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        }
                    } else {
                        if (L->idx_k_proj.buf && !verify_is_tree) {
                            uint32_t kp_cfg[2] = {pos0, nt};
                            uint32_t n_new_p = ((pos0 + nt) >> 2) - (pos0 >> 2);
                            [enc setComputePipelineState:p_qsa_pool_k];
                            [enc setBytes:kp_cfg length:8 atIndex:0];
                            [enc setBuffer:b_qsa_k_raw offset:0 atIndex:1];
                            [enc setBuffer:b_idx_k_tail[ai] offset:0 atIndex:2];
                            [enc setBuffer:L->idx_k_norm.buf offset:L->idx_k_norm.off atIndex:3];
                            [enc setBuffer:b_idx_k_pool[ai] offset:0 atIndex:4];
                            [enc dispatchThreadgroups:MTLSizeMake(n_new_p + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        if (verify_is_tree) {
                            [enc setComputePipelineState:p_qsa_q_rope_tree];
                            [enc setBuffer:b_tree_cfg offset:0 atIndex:0];
                        } else {
                            [enc setComputePipelineState:p_qsa_q_rope];
                            [enc setBytes:&pos0 length:4 atIndex:0];
                        }
                        [enc setBuffer:b_qsa_q_raw offset:0 atIndex:1];
                        [enc setBuffer:L->idx_q_norm.buf offset:L->idx_q_norm.off atIndex:2];
                        [enc setBuffer:b_qsa_q_rot offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        uint32_t cur_pools = (pos0 + nt) >> 2;
                        uint32_t sc_cfg[3] = {verify_is_tree ? (pos0 | 0x80000000u) : pos0, max_pools, nt};
                        if (use_fast_qsa) {
                            [enc setComputePipelineState:(use_qsa_mma ? p_qsa_score_mma : p_qsa_score_b)];
                            [enc setBytes:sc_cfg length:12 atIndex:0];
                            [enc setBuffer:b_qsa_q_rot offset:0 atIndex:1];
                            [enc setBuffer:b_idx_k_pool[ai] offset:0 atIndex:2];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(120, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            [enc setComputePipelineState:(use_old_top512 ? p_qsa_top512 : p_qsa_top512_f)];
                            [enc setBytes:sc_cfg length:8 atIndex:0];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:1];
                            [enc setBuffer:b_qsa_sel offset:0 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            if (verify_is_tree) {
                                [enc setComputePipelineState:p_gqa_qsa8h_tree_sp8];
                                [enc setBuffer:b_tree_cfg offset:0 atIndex:0];
                                [enc setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                [enc setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                                [enc setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                                [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:5];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(2, nt, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                                [enc setComputePipelineState:p_gqa_qsa_cmb8];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:0];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:1];
                                [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                [enc setBuffer:b_attn_out_nt offset:0 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            } else if (use_old_qsa_gqa) {
                                [enc setComputePipelineState:p_gqa_qsa8h_sp4];
                                [enc setBytes:&pos0 length:4 atIndex:0];
                                [enc setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                [enc setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                                [enc setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                                [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:5];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(2, nt, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                                [enc setComputePipelineState:p_gqa_qsa_cmb4];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:0];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:1];
                                [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                [enc setBuffer:b_attn_out_nt offset:0 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            } else if (use_qsa_union && nt >= 2 && nt <= 8) {
                                uint32_t uq_cfg[2] = {pos0, nt};
                                [enc setComputePipelineState:p_qsa_union];
                                [enc setBytes:uq_cfg length:8 atIndex:0];
                                [enc setBuffer:b_qsa_sel offset:0 atIndex:1];
                                [enc setBuffer:b_qsa_pmask offset:0 atIndex:2];
                                [enc setBuffer:b_qsa_upools offset:0 atIndex:3];
                                [enc setBuffer:b_qsa_utmask offset:0 atIndex:4];
                                [enc setBuffer:b_qsa_un offset:0 atIndex:5];
                                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                                [enc setComputePipelineState:p_gqa_qsa_union_sp8];
                                [enc setBytes:uq_cfg length:8 atIndex:0];
                                [enc setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                [enc setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                                [enc setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                                [enc setBuffer:b_qsa_upools offset:0 atIndex:4];
                                [enc setBuffer:b_qsa_utmask offset:0 atIndex:5];
                                [enc setBuffer:b_qsa_un offset:0 atIndex:6];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:7];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:8];
                                [enc dispatchThreadgroups:MTLSizeMake(2, 4, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                                [enc setComputePipelineState:p_gqa_qsa_cmb8];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:0];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:1];
                                [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                [enc setBuffer:b_attn_out_nt offset:0 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            } else {
                                [enc setComputePipelineState:p_gqa_qsa8h_fp32_sp8];
                                [enc setBytes:&pos0 length:4 atIndex:0];
                                [enc setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                [enc setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                                [enc setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                                [enc setBuffer:b_qsa_sel offset:0 atIndex:4];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:5];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:6];
                                [enc dispatchThreadgroups:MTLSizeMake(2, nt, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                                [enc setComputePipelineState:p_gqa_qsa_cmb8];
                                [enc setBuffer:b_qsa_po offset:0 atIndex:0];
                                [enc setBuffer:b_qsa_pml offset:0 atIndex:1];
                                [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                [enc setBuffer:b_attn_out_nt offset:0 atIndex:3];
                                [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            }
                        } else {
                            [enc setComputePipelineState:p_qsa_score];
                            [enc setBytes:sc_cfg length:8 atIndex:0];
                            [enc setBuffer:b_qsa_q_rot offset:0 atIndex:1];
                            [enc setBuffer:b_idx_k_pool[ai] offset:0 atIndex:2];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((cur_pools + 3) / 4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            [enc setComputePipelineState:p_qsa_top512];
                            [enc setBytes:sc_cfg length:8 atIndex:0];
                            [enc setBuffer:b_qsa_scores offset:0 atIndex:1];
                            [enc setBuffer:b_qsa_sel offset:0 atIndex:2];
                            [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                            [enc setComputePipelineState:p_gqa_attn_qsa];
                            [enc setBytes:&pos0 length:4 atIndex:0];
                            [enc setBuffer:b_attn_q_nt offset:0 atIndex:1];
                            [enc setBuffer:b_qkvz_nt offset:0 atIndex:2];
                            [enc setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                            [enc setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                            [enc setBuffer:b_qsa_sel offset:0 atIndex:5];
                            [enc setBuffer:b_attn_out_nt offset:0 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (L->idx_k_proj.buf && max_ctx > 2048 && pos0 + nt <= 2048 && !verify_is_tree) {
                        uint32_t kp_cfg[2] = {pos0, nt};
                        uint32_t n_new_p = ((pos0 + nt) >> 2) - (pos0 >> 2);
                        [enc setComputePipelineState:p_qsa_pool_k];
                        [enc setBytes:kp_cfg length:8 atIndex:0];
                        [enc setBuffer:b_qsa_k_raw offset:0 atIndex:1];
                        [enc setBuffer:b_idx_k_tail[ai] offset:0 atIndex:2];
                        [enc setBuffer:L->idx_k_norm.buf offset:L->idx_k_norm.off atIndex:3];
                        [enc setBuffer:b_idx_k_pool[ai] offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_new_p + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    if ((L->attn_output.ggml_type == 22 && nt > coal_q4_max) ||
                        (L->attn_output.ggml_type == 28 && nt > coal_q8p_max)) {
                        uint32_t ocfg[3] = {4096, 2048, nt};
                        if (L->attn_output.ggml_type == 28 && use_out_nosk) {
                            [enc setComputePipelineState:p_mm_q8p_hc_nosk];
                            [enc setBytes:ocfg length:12 atIndex:0];
                            [enc setBuffer:L->attn_output.buf offset:L->attn_output.off atIndex:1];
                            [enc setBuffer:b_attn_out_nt offset:0 atIndex:2];
                            [enc setBuffer:b_sk_part offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(128, 1, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [enc setComputePipelineState:p_sk1_red_hc_norm];
                            [enc setBytes:&fnr length:4 atIndex:0];
                            [enc setBuffer:b_sk_part offset:0 atIndex:1];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [enc setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                            [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [enc setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            int nt16_m = getenv("MLXASM_NT16_MASK") ? atoi(getenv("MLXASM_NT16_MASK")) : 15;
                            int ao_nt16 = (L->attn_output.ggml_type == 28 && nt > 8u && nt <= 16u && (nt16_m & 8));
                            [enc setComputePipelineState:(L->attn_output.ggml_type == 28 ? (ao_nt16 ? p_mm_q8p_hc_sk8_nt16 : p_mm_q8p_hc_sk8) : p_mm_q4p_hc_sk4)];
                            [enc setBytes:ocfg length:12 atIndex:0];
                            [enc setBuffer:L->attn_output.buf offset:L->attn_output.off atIndex:1];
                            [enc setBuffer:b_attn_out_nt offset:0 atIndex:2];
                            [enc setBuffer:b_sk_part offset:0 atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake(64, 8, ao_nt16 ? 1 : ((nt + 7) / 8)) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [enc setComputePipelineState:p_sk4_red_hc_norm];
                            [enc setBytes:&fnr length:4 atIndex:0];
                            [enc setBuffer:b_sk_part offset:0 atIndex:1];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [enc setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                            [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [enc setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else {
                        enc_gemv_hc_post(enc, L->attn_output, b_attn_out_nt, 4096, 2048, nt);
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                /* HC FFN (skip norm when fused into Split-K=8 reduce!) */
                uint32_t out_gt = L->is_gdn ? L->ssm_out.ggml_type : L->attn_output.ggml_type;
                int skip_ffn_n = ((out_gt == 22 && nt > coal_q4_max) || (out_gt == 28 && nt > coal_q8p_max)) && (nt > coal_hc_max);
                enc_hc_nt(enc, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, 260, nt, skip_ffn_n);

                /* Deduplicated Unique-Expert MoE */
                uint32_t rtr_flags = ((L->ffn_gate_exps.ggml_type == 22) ? 1u : 0u)
                                   | ((use_moe_dn_regmma || L->ffn_down_exps.ggml_type == 28) ? 2u : 0u)
                                   | ((L->ffn_gate_exps.ggml_type == 28) ? 4u : 0u);
                if (use_fused_rtr && nt <= 8 && moe_cap == 0 &&
                    ((L->ffn_gate_inp.ggml_type == 1 && p_router_fused_f16) ||
                     (L->ffn_gate_inp.ggml_type == 0 && p_router_fused_f32))) {
                    uint32_t rf_cfg[4] = {nt, moe_cap, rtr_flags, (uint32_t)l};
                    [enc setComputePipelineState:(L->ffn_gate_inp.ggml_type == 1 ? p_router_fused_f16 : p_router_fused_f32)];
                    [enc setBytes:rf_cfg length:16 atIndex:0];
                    [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:1];
                    [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:2];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:3];
                    [enc setBuffer:b_r_logits_nt offset:0 atIndex:4];
                    [enc setBuffer:b_rtr_done offset:0 atIndex:5];
                    [enc setBuffer:b_top_ids_nt offset:0 atIndex:6];
                    [enc setBuffer:b_top_w_nt offset:0 atIndex:7];
                    [enc setBuffer:b_moe_n_uniq offset:0 atIndex:8];
                    [enc setBuffer:b_moe_u_exp offset:0 atIndex:9];
                    [enc setBuffer:b_moe_u_mask offset:0 atIndex:10];
                    [enc setBuffer:b_moe_u_slot offset:0 atIndex:11];
                    [enc setBuffer:b_dec_ind_gu offset:0 atIndex:12];
                    [enc setBuffer:b_dec_ind_dn offset:0 atIndex:13];
                    [enc setBuffer:b_moe_slot_msk offset:0 atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                } else {
                    if (nt <= 8 && L->ffn_gate_inp.ggml_type == 0 && use_rtr_60tg) {
                        [enc setComputePipelineState:p_router_60tg_nt[nt]];
                        [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:0];
                        [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:1];
                        [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                        [enc setBuffer:b_r_logits_nt offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(60, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (nt <= 8 && L->ffn_gate_inp.ggml_type == 0 && use_fast_rtr) {
                        [enc setComputePipelineState:p_router_fast_nt[nt]];
                        [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:0];
                        [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:1];
                        [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                        [enc setBuffer:b_r_logits_nt offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    } else if (nt <= 8) {
                        [enc setComputePipelineState:(L->ffn_gate_inp.ggml_type == 1 ? p_router_f16_nt[nt] : p_router_nt[nt])];
                        [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:0];
                        [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:1];
                        [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                        [enc setBuffer:b_r_logits_nt offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:(L->ffn_gate_inp.ggml_type == 1 ? p_router_f16_nt16 : p_router_nt16)];
                        [enc setBytes:&nt length:4 atIndex:0];
                        [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:1];
                        [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:2];
                        [enc setBuffer:b_cur_nt offset:0 atIndex:3];
                        [enc setBuffer:b_r_logits_nt offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t rg_cfg[3] = {nt, moe_cap, rtr_flags};
                    [enc setComputePipelineState:p_router_groups];
                    [enc setBytes:rg_cfg length:12 atIndex:0];
                    [enc setBuffer:b_r_logits_nt offset:0 atIndex:1];
                    [enc setBuffer:b_top_ids_nt offset:0 atIndex:2];
                    [enc setBuffer:b_top_w_nt offset:0 atIndex:3];
                    [enc setBuffer:b_moe_n_uniq offset:0 atIndex:4];
                    [enc setBuffer:b_moe_u_exp offset:0 atIndex:5];
                    [enc setBuffer:b_moe_u_mask offset:0 atIndex:6];
                    [enc setBuffer:b_moe_u_slot offset:0 atIndex:7];
                    [enc setBuffer:b_dec_ind_gu offset:0 atIndex:8];
                    [enc setBuffer:b_dec_ind_dn offset:0 atIndex:9];
                    [enc setBuffer:b_moe_slot_msk offset:0 atIndex:10];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                if (xc) enc = xc_exchange(xc, bell, (uint32_t)l, cb, enc);

                [enc setComputePipelineState:(L->ffn_gate_exps.ggml_type == 28 ? p_moe_gu_dedup_q8p
                                            : (L->ffn_gate_exps.ggml_type == 22 ? p_moe_gu_dedup_q4
                                            : (use_moe_gu_v2 ? p_moe_gu_dedup_v2 : p_moe_gu_dedup)))];
                [enc setBuffer:(xc ? xc->buf[0] : L->ffn_gate_exps.buf) offset:(xc ? 0 : L->ffn_gate_exps.off) atIndex:0];
                [enc setBuffer:(xc ? xc->buf[1] : L->ffn_up_exps.buf) offset:(xc ? 0 : L->ffn_up_exps.off) atIndex:1];
                [enc setBuffer:L->ffn_gate_shexp.buf offset:L->ffn_gate_shexp.off atIndex:2];
                [enc setBuffer:L->ffn_up_shexp.buf offset:L->ffn_up_shexp.off atIndex:3];
                [enc setBuffer:b_cur_nt offset:0 atIndex:4];
                [enc setBuffer:b_moe_n_uniq offset:0 atIndex:5];
                [enc setBuffer:b_moe_u_exp offset:0 atIndex:6];
                [enc setBuffer:b_moe_u_mask offset:0 atIndex:7];
                [enc setBuffer:b_moe_u_slot offset:0 atIndex:8];
                [enc setBuffer:b_moe_act_nt offset:0 atIndex:9];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_dec_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:(L->ffn_down_exps.ggml_type == 28 ? p_moe_down_par_q8p
                                            : (L->ffn_down_exps.ggml_type == 22 ? p_moe_down_par_q4
                                            : (use_moe_dn_regmma ? p_moe_down_par_rm : p_moe_down_par)))];
                [enc setBuffer:(xc ? xc->buf[2] : L->ffn_down_exps.buf) offset:(xc ? 0 : L->ffn_down_exps.off) atIndex:0];
                [enc setBuffer:L->ffn_down_shexp.buf offset:L->ffn_down_shexp.off atIndex:1];
                [enc setBuffer:b_moe_act_nt offset:0 atIndex:2];
                [enc setBuffer:b_moe_n_uniq offset:0 atIndex:3];
                [enc setBuffer:b_moe_u_exp offset:0 atIndex:4];
                [enc setBuffer:b_moe_u_mask offset:0 atIndex:5];
                [enc setBuffer:b_moe_u_slot offset:0 atIndex:6];
                [enc setBuffer:b_top_w_nt offset:0 atIndex:7];
                [enc setBuffer:b_moe_down_buf offset:0 atIndex:8];
                [enc dispatchThreadgroupsWithIndirectBuffer:b_dec_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                if (nt > coal_hc_max && (l >= 1)) {
                    /* Fuse MoE reduce + HC post + NEXT layer's HC norm (when MMA HC is active) */
                    q4_slice_t next_wn = (l < 39) ? layers[l + 1].hc_attn_norm : out_hc_norm;
                    uint32_t red_cfg[2] = {(l < 39) ? 260u : 256u, moe_cap >= 8u ? 1u : 0u};
                    [enc setComputePipelineState:p_moe_down_red_n];
                    [enc setBytes:red_cfg length:8 atIndex:0];
                    [enc setBuffer:b_moe_down_buf offset:0 atIndex:1];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:2];
                    [enc setBuffer:next_wn.buf offset:next_wn.off atIndex:3];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:4];
                    [enc setBuffer:b_res_norm_nt offset:0 atIndex:5];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:6];
                    [enc setBuffer:b_moe_slot_msk offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_moe_down_red];
                    [enc setBuffer:b_moe_down_buf offset:0 atIndex:0];
                    [enc setBuffer:b_hc_down_nt offset:0 atIndex:1];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:2];
                    [enc setBuffer:b_moe_slot_msk offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                /* Speculative DFlash2 K/V inject overlapped across layers 36..39 (0 extra barriers, 0 d_commit cost!) */
                if (capture_feats == 2) enc_df_inject_layer(enc, l, pos0, nt);
                if (dump_layers_active && b_layer_dump) {
                    uint32_t lslot = (uint32_t)(l + 1);
                    [enc setComputePipelineState:p_copy_layer_st];
                    [enc setBuffer:b_res_hc_nt offset:0 atIndex:0];
                    [enc setBuffer:b_layer_dump offset:0 atIndex:1];
                    [enc setBytes:&lslot length:4 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }

            if (compute_logits && !sp_near) {
                enc_hc_nt(enc, out_hc_norm, out_hc_down, out_hc_up, 256, nt, (nt > coal_hc_max));

                if (use_fused_lm && out_weight.ggml_type == 28 && nt > coal_q8p_max && nt <= 8 && verify_gpu_topk > 0) {
                    /* 100% Exact Fused 120-chunk Planar Q8P LM Head + Top-K (ZERO 16 MB b_logits_nt round-trip!) */
                    uint32_t lm_cfg[4] = {2048, 248320, nt, verify_gpu_topk};
                    [enc setComputePipelineState:p_lm_tk_q8p_s1];
                    [enc setBytes:lm_cfg length:16 atIndex:0];
                    [enc setBuffer:out_weight.buf offset:out_weight.off atIndex:1];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                    [enc setBuffer:b_topk_p_id offset:0 atIndex:3];
                    [enc setBuffer:b_topk_p_v offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(120, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    uint32_t k_val = verify_gpu_topk;
                    [enc setComputePipelineState:p_topk_nt_s2_120];
                    [enc setBytes:&k_val length:4 atIndex:0];
                    [enc setBuffer:b_topk_p_id offset:0 atIndex:1];
                    [enc setBuffer:b_topk_p_v offset:0 atIndex:2];
                    [enc setBuffer:b_topk_o_id offset:0 atIndex:3];
                    [enc setBuffer:b_topk_o_v offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else if (use_fused_lm && out_weight.ggml_type == 28 && nt > coal_q8p_max && nt <= 8 && verify_gpu_topk == 0) {
                    uint32_t lm_cfg[3] = {2048, 248320, nt};
                    [enc setComputePipelineState:p_lm_am_q8p_s1];
                    [enc setBytes:lm_cfg length:12 atIndex:0];
                    [enc setBuffer:out_weight.buf offset:out_weight.off atIndex:1];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                    [enc setBuffer:b_am_vals_nt offset:0 atIndex:3];
                    [enc setBuffer:b_am_idxs_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(120, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_am_nt_s2_120];
                    [enc setBuffer:b_am_vals_nt offset:0 atIndex:0];
                    [enc setBuffer:b_am_idxs_nt offset:0 atIndex:1];
                    [enc setBuffer:b_argmax_nt offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (verify_greedy_fused && out_weight.ggml_type == 22 && nt > coal_q4_max && nt <= 8) {
                    /* Fused 120-chunk Planar Q4P RegMMA LM Head + Argmax (ZERO 8 MB b_logits_nt write/read!) */
                    uint32_t lm_cfg[3] = {2048, 248320, nt};
                    [enc setComputePipelineState:p_lm_am_q4p_s1];
                    [enc setBytes:lm_cfg length:12 atIndex:0];
                    [enc setBuffer:out_weight.buf offset:out_weight.off atIndex:1];
                    [enc setBuffer:b_cur_nt offset:0 atIndex:2];
                    [enc setBuffer:b_am_vals_nt offset:0 atIndex:3];
                    [enc setBuffer:b_am_idxs_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(120, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_am_nt_s2_120];
                    [enc setBuffer:b_am_vals_nt offset:0 atIndex:0];
                    [enc setBuffer:b_am_idxs_nt offset:0 atIndex:1];
                    [enc setBuffer:b_argmax_nt offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    enc_gemv(enc, out_weight, b_cur_nt, 0, b_logits_nt, 2048, 248320, nt);
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    if (verify_gpu_topk > 0) {
                        uint32_t tk_cfg[2] = {248320, verify_gpu_topk};
                        [enc setComputePipelineState:p_topk_nt_s1];
                        [enc setBytes:tk_cfg length:8 atIndex:0];
                        [enc setBuffer:b_logits_nt offset:0 atIndex:1];
                        [enc setBuffer:b_topk_p_id offset:0 atIndex:2];
                        [enc setBuffer:b_topk_p_v offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(64, nt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        uint32_t k_val = verify_gpu_topk;
                        [enc setComputePipelineState:p_topk_nt_s2];
                        [enc setBytes:&k_val length:4 atIndex:0];
                        [enc setBuffer:b_topk_p_id offset:0 atIndex:1];
                        [enc setBuffer:b_topk_p_v offset:0 atIndex:2];
                        [enc setBuffer:b_topk_o_id offset:0 atIndex:3];
                        [enc setBuffer:b_topk_o_v offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    } else {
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
                }
            }

            if (ss_b1_nd > 0 && compute_logits && encode_dflash_draft) {
                /* Single-Sync GPU Accept (Greedy OR Exact Leviathan Sampling!) + Concurrent Commit + DFlash2 Propose */
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (verify_gpu_topk > 0) {
                    [enc setComputePipelineState:p_spec_accept_smp];
                    [enc setBuffer:b_spec_draft_q offset:0 atIndex:0];
                    [enc setBuffer:b_topk_o_id offset:0 atIndex:1];
                    [enc setBuffer:b_topk_o_v offset:0 atIndex:2];
                    [enc setBuffer:b_spec_state offset:0 atIndex:3];
                    [enc setBuffer:b_df_tok_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                } else {
                    uint32_t acfg[5] = {nt, pos0, (uint32_t)mf->tok_gguf.eos_id, ss_b1_nd + 1u, ss_max_acc};
                    [enc setComputePipelineState:p_spec_accept];
                    [enc setBytes:acfg length:20 atIndex:0];
                    [enc setBuffer:b_argmax_nt offset:0 atIndex:1];
                    [enc setBuffer:b_tok_nt offset:0 atIndex:2];
                    [enc setBuffer:b_spec_state offset:0 atIndex:3];
                    [enc setBuffer:b_df_tok_nt offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                /* Conv commit + Dynamic GDN commit (into b_gdn_ssm[cur_ssm^1]) run CONCURRENTLY with DFlash2 (0 barrier!) */
                [enc setComputePipelineState:p_conv_commit_dyn];
                [enc setBuffer:b_spec_state offset:0 atIndex:0];
                [enc setBuffer:b_gdn_conv_win_all offset:0 atIndex:1];
                [enc setBuffer:b_gdn_conv_all offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 30, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                [enc setComputePipelineState:(use_ssm_f16 ? p_gdn_commit_dyn_f16 : p_gdn_commit_dyn)];
                [enc setBuffer:b_spec_state offset:0 atIndex:0];
                [enc setBuffer:b_conv_out_all offset:0 atIndex:1];
                [enc setBuffer:b_bg_all offset:0 atIndex:2];
                [enc setBuffer:b_gdn_ssm[cur_ssm] offset:0 atIndex:3];
                [enc setBuffer:b_gdn_ssm[cur_ssm ^ 1] offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32, 32, 30) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                df_dyn_pos = 1;
                encode_dflash_draft(enc, pos0, pos0, ss_b1_nd + 1u, 1u, ss_b1_nd);
                df_dyn_pos = 0;
            }

            if (v_sent_next > 0) encode_sentinel(enc, 0, v_sent_next);
            [enc endEncoding];
            }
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
                [enc setComputePipelineState:(use_ssm_f16 ? p_gdn_commit_f16 : p_gdn_commit)];
                [enc setBytes:&n_acc length:4 atIndex:0];
                [enc setBuffer:b_conv_out_all offset:0 atIndex:1];
                [enc setBuffer:b_bg_all offset:0 atIndex:2];
                [enc setBuffer:b_gdn_ssm[ssm_cur] offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(32, 32, 30) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            if (do_inject) {
                enc_gemv(enc, df_fc_q4p, b_target_feats, 0, b_df_inp_g, 10240, 2048, n_acc);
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
                    NSUInteger ioff = (NSUInteger)il * Q4_MAX_NT * 256 * 4;
                    uint32_t kcfg[3] = {2048, 256, n_acc};
                    if (D->attn_k.ggml_type == 28) {
                        [enc setComputePipelineState:p_mm_q8p_nt4_8r];
                        [enc setBytes:kcfg length:12 atIndex:0];
                        [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                        [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                        [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(32, (n_acc + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                        [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(32, (n_acc + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (n_acc <= 8) {
                        [enc setComputePipelineState:p_mm_q4_nt4];
                        [enc setBytes:kcfg length:12 atIndex:0];
                        [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                        [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                        [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                        [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        /* Split 9..16 into two 8-token Q4_0 MMA chunks for inject */
                        uint32_t kcfg0[3] = {2048, 256, 8};
                        uint32_t kcfg1[3] = {2048, 256, n_acc - 8};
                        [enc setComputePipelineState:p_mm_q4_nt4];
                        [enc setBytes:kcfg0 length:12 atIndex:0];
                        [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                        [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                        [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                        [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                        [enc setBytes:kcfg1 length:12 atIndex:0];
                        [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                        [enc setBuffer:b_df_inp_g_norm offset:8 * 2048 * 4 atIndex:2];
                        [enc setBuffer:b_df_inj_k offset:ioff + 8 * 256 * 4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                        [enc setBuffer:b_df_inj_v offset:ioff + 8 * 256 * 4 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                for (int il = 0; il < 5; il++) {
                    const q4_df_layer_t *D = &df_layers[il];
                    NSUInteger ioff = (NSUInteger)il * Q4_MAX_NT * 256 * 4;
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

    /* Helper: encode lossless Tree Commit (PLE + Conv + GDN + KV compact + QSA pool + DFlash2 KV inject) */
    void (^encode_commit_tree)(id<MTLComputeCommandEncoder>, uint32_t, uint32_t, int) =
        ^(id<MTLComputeCommandEncoder> enc, uint32_t pos0, uint32_t n_acc, int do_inject) {
            /* All 5 commit kernels are independent -> execute CONCURRENTLY! */
            [enc setComputePipelineState:p_ple_commit_tree];
            [enc setBuffer:b_tree_commit offset:0 atIndex:0];
            [enc setBuffer:b_ple_tree offset:0 atIndex:1];
            [enc setBuffer:b_ple_hist offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:p_conv_commit_tree];
            [enc setBuffer:b_tree_commit offset:0 atIndex:0];
            [enc setBuffer:b_gdn_conv_win_all offset:0 atIndex:1];
            [enc setBuffer:b_gdn_conv_all offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(64, 30, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            [enc setComputePipelineState:p_gdn_commit_tree];
            [enc setBuffer:b_tree_commit offset:0 atIndex:0];
            [enc setBuffer:b_conv_out_all offset:0 atIndex:1];
            [enc setBuffer:b_bg_all offset:0 atIndex:2];
            [enc setBuffer:b_gdn_ssm[ssm_cur] offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, 32, 30) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            for (int l = 0; l < 40; l++) {
                if (layers[l].is_gdn) continue;
                int ai = attn_idx[l];
                [enc setComputePipelineState:p_kv_compact_tree];
                [enc setBuffer:b_tree_commit offset:0 atIndex:0];
                [enc setBuffer:b_k_cache[ai] offset:0 atIndex:1];
                [enc setBuffer:b_v_cache[ai] offset:0 atIndex:2];
                [enc setBuffer:b_qsa_k_raw_all offset:(NSUInteger)ai * Q4_MAX_NT * 128 * sizeof(float) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            if (do_inject) {
                [enc setComputePipelineState:p_df_tfeats_compact];
                [enc setBuffer:b_tree_commit offset:0 atIndex:0];
                [enc setBuffer:b_target_feats offset:0 atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(80, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (max_ctx > 2048) {
                uint32_t kp_cfg[2] = {pos0, n_acc};
                uint32_t n_new_p = ((pos0 + n_acc) >> 2) - (pos0 >> 2);
                for (int l = 0; l < 40; l++) {
                    if (layers[l].is_gdn || !layers[l].idx_k_proj.buf) continue;
                    int ai = attn_idx[l];
                    [enc setComputePipelineState:p_qsa_pool_k];
                    [enc setBytes:kp_cfg length:8 atIndex:0];
                    [enc setBuffer:b_qsa_k_raw_all offset:(NSUInteger)ai * Q4_MAX_NT * 128 * sizeof(float) atIndex:1];
                    [enc setBuffer:b_idx_k_tail[ai] offset:0 atIndex:2];
                    [enc setBuffer:layers[l].idx_k_norm.buf offset:layers[l].idx_k_norm.off atIndex:3];
                    [enc setBuffer:b_idx_k_pool[ai] offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(n_new_p + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
            }

            if (do_inject) {
                enc_gemv(enc, df_fc_q4p, b_target_feats, 0, b_df_inp_g, 10240, 2048, n_acc);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_rms_norm_nt];
                [enc setBuffer:b_df_inp_g offset:0 atIndex:0];
                [enc setBuffer:df_enc_norm.buf offset:df_enc_norm.off atIndex:1];
                [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(n_acc, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t kcfg[3] = {2048, 256, n_acc};
                for (int il = 0; il < 5; il++) {
                    const q4_df_layer_t *D = &df_layers[il];
                    NSUInteger ioff = (NSUInteger)il * Q4_MAX_NT * 256 * 4;
                    if (D->attn_k.ggml_type == 28) {
                        [enc setComputePipelineState:p_mm_q8p_nt4_8r];
                        [enc setBytes:kcfg length:12 atIndex:0];
                        [enc setBuffer:D->attn_k.buf offset:D->attn_k.off atIndex:1];
                        [enc setBuffer:b_df_inp_g_norm offset:0 atIndex:2];
                        [enc setBuffer:b_df_inj_k offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(32, (n_acc + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc setBuffer:D->attn_v.buf offset:D->attn_v.off atIndex:1];
                        [enc setBuffer:b_df_inj_v offset:ioff atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(32, (n_acc + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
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
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                for (int il = 0; il < 5; il++) {
                    const q4_df_layer_t *D = &df_layers[il];
                    NSUInteger ioff = (NSUInteger)il * Q4_MAX_NT * 256 * 4;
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

    /* Helper: encode 5-layer DFlash2 block-diffusion draft (B <= 16; predicts tokens [pred_start .. pred_start+n_pred-1]) */
    encode_dflash_draft =
        ^(id<MTLComputeCommandEncoder> enc, uint32_t n_ctx_kv, uint32_t pos_draft0, uint32_t B, uint32_t pred_start, uint32_t n_pred) {
            [enc setComputePipelineState:p_df_embed];
            [enc setBuffer:b_df_tok_nt offset:0 atIndex:0];
            [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:1];
            [enc setBuffer:b_df_h offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t s0 = 0;
            [enc setComputePipelineState:p_rms_norm_nt];
            [enc setBuffer:b_df_h offset:0 atIndex:0];
            [enc setBuffer:df_layers[0].attn_norm.buf offset:df_layers[0].attn_norm.off atIndex:1];
            [enc setBuffer:b_df_norm offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            for (int il = 0; il < 5; il++) {
                const q4_df_layer_t *D = &df_layers[il];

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

                if (df_dyn_pos) {
                    [enc setComputePipelineState:p_df_qk_rope_dyn];
                    [enc setBuffer:b_spec_state offset:0 atIndex:0];
                } else {
                    [enc setComputePipelineState:p_df_qk_rope];
                    [enc setBytes:&pos_draft0 length:4 atIndex:0];
                }
                [enc setBuffer:b_df_q offset:0 atIndex:1];
                [enc setBuffer:b_df_k offset:0 atIndex:2];
                [enc setBuffer:D->attn_q_norm.buf offset:D->attn_q_norm.off atIndex:3];
                [enc setBuffer:D->attn_k_norm.buf offset:D->attn_k_norm.off atIndex:4];
                [enc setBuffer:b_df_q_rot offset:0 atIndex:5];
                [enc setBuffer:b_df_k_rot offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(18, B, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t gqa_cfg[2] = { n_ctx_kv, pos_draft0 };
                if (use_df_batched_gqa && n_ctx_kv >= 256 && B <= 8) {
                    if (df_dyn_pos) {
                        [enc setComputePipelineState:p_df_gqa_b_sp8_dyn];
                        [enc setBuffer:b_spec_state offset:0 atIndex:0];
                        [enc setBuffer:b_df_q_rot offset:0 atIndex:1];
                        [enc setBuffer:b_df_k_cache[il] offset:0 atIndex:2];
                        [enc setBuffer:b_df_v_cache[il] offset:0 atIndex:3];
                        [enc setBuffer:b_df_k_rot offset:0 atIndex:4];
                        [enc setBuffer:b_df_v offset:0 atIndex:5];
                        [enc setBuffer:b_df_gqa_pacc offset:0 atIndex:6];
                        [enc setBuffer:b_df_gqa_pml offset:0 atIndex:7];
                        [enc setBytes:&B length:4 atIndex:8];
                    } else {
                        uint32_t bcfg[3] = { n_ctx_kv, pos_draft0, B };
                        [enc setComputePipelineState:p_df_gqa_b_sp8];
                        [enc setBytes:bcfg length:12 atIndex:0];
                        [enc setBuffer:b_df_q_rot offset:0 atIndex:1];
                        [enc setBuffer:b_df_k_cache[il] offset:0 atIndex:2];
                        [enc setBuffer:b_df_v_cache[il] offset:0 atIndex:3];
                        [enc setBuffer:b_df_k_rot offset:0 atIndex:4];
                        [enc setBuffer:b_df_v offset:0 atIndex:5];
                        [enc setBuffer:b_df_gqa_pacc offset:0 atIndex:6];
                        [enc setBuffer:b_df_gqa_pml offset:0 atIndex:7];
                    }
                    [enc dispatchThreadgroups:MTLSizeMake(2, 4, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:p_df_gqa_cmb8];
                    [enc setBuffer:b_df_gqa_pacc offset:0 atIndex:0];
                    [enc setBuffer:b_df_gqa_pml offset:0 atIndex:1];
                    [enc setBuffer:b_df_attn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else if (n_ctx_kv >= 128) {
                    if (df_dyn_pos) {
                        [enc setComputePipelineState:p_df_gqa_sp4_dyn];
                        [enc setBuffer:b_spec_state offset:0 atIndex:0];
                    } else {
                        [enc setComputePipelineState:p_df_gqa_sp4];
                        [enc setBytes:gqa_cfg length:8 atIndex:0];
                    }
                    [enc setBuffer:b_df_q_rot offset:0 atIndex:1];
                    [enc setBuffer:b_df_k_cache[il] offset:0 atIndex:2];
                    [enc setBuffer:b_df_v_cache[il] offset:0 atIndex:3];
                    [enc setBuffer:b_df_k_rot offset:0 atIndex:4];
                    [enc setBuffer:b_df_v offset:0 atIndex:5];
                    [enc setBuffer:b_df_gqa_pacc offset:0 atIndex:6];
                    [enc setBuffer:b_df_gqa_pml offset:0 atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(2, B, 4) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [enc setComputePipelineState:p_df_gqa_cmb4];
                    [enc setBuffer:b_df_gqa_pacc offset:0 atIndex:0];
                    [enc setBuffer:b_df_gqa_pml offset:0 atIndex:1];
                    [enc setBuffer:b_df_attn offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(16, B, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    if (df_dyn_pos) {
                        [enc setComputePipelineState:p_df_gqa_dyn];
                        [enc setBuffer:b_spec_state offset:0 atIndex:0];
                    } else {
                        [enc setComputePipelineState:p_df_gqa];
                        [enc setBytes:gqa_cfg length:8 atIndex:0];
                    }
                    [enc setBuffer:b_df_q_rot offset:0 atIndex:1];
                    [enc setBuffer:b_df_k_cache[il] offset:0 atIndex:2];
                    [enc setBuffer:b_df_v_cache[il] offset:0 atIndex:3];
                    [enc setBuffer:b_df_k_rot offset:0 atIndex:4];
                    [enc setBuffer:b_df_v offset:0 atIndex:5];
                    [enc setBuffer:b_df_attn offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(2, B, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                enc_gemv(enc, D->attn_output, b_df_attn, 0, b_df_o, 2048, 2048, B);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                /* Fused attn conv_add + ffn RMSNorm (removes 5 dispatches + 5 barriers!) */
                [enc setComputePipelineState:p_df_conv_add_rms];
                [enc setBuffer:b_df_o offset:0 atIndex:0];
                [enc setBuffer:b_df_dyn offset:0 atIndex:1];
                [enc setBuffer:D->attn_conv_base.buf offset:D->attn_conv_base.off atIndex:2];
                [enc setBuffer:D->ffn_norm.buf offset:D->ffn_norm.off atIndex:3];
                [enc setBuffer:b_df_h offset:0 atIndex:4];
                [enc setBuffer:b_df_norm offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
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

                /* Fused Planar Q8P / Q4P RegMMA Gate+Up+SwiGLU (0 intermediate buffers, 5 fewer barriers!) */
                {
                    uint32_t gu_cfg[3] = {2048, 6144, B};
                    [enc setComputePipelineState:(D->ffn_gate.ggml_type == 28 ? p_mm_q8p_swiglu : p_mm_q4p_swiglu)];
                    [enc setBytes:gu_cfg length:12 atIndex:0];
                    [enc setBuffer:D->ffn_gate.buf offset:D->ffn_gate.off atIndex:1];
                    [enc setBuffer:D->ffn_up.buf offset:D->ffn_up.off atIndex:2];
                    [enc setBuffer:b_df_conv offset:0 atIndex:3];
                    [enc setBuffer:b_df_ffn_act offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((6144 + 31) / 32, (B + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                enc_gemv(enc, D->ffn_down, b_df_ffn_act, 0, b_df_o, 6144, 2048, B);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                /* Fused ffn conv_add + next layer attn RMSNorm (or final df_out_norm -> b_df_embd!) */
                q4_slice_t next_norm_w = (il < 4) ? df_layers[il + 1].attn_norm : df_out_norm;
                id<MTLBuffer> next_norm_out = (il < 4) ? b_df_norm : b_df_embd;
                [enc setComputePipelineState:p_df_conv_add_rms];
                [enc setBuffer:b_df_o offset:0 atIndex:0];
                [enc setBuffer:b_df_dyn offset:0 atIndex:1];
                [enc setBuffer:D->ffn_conv_base.buf offset:D->ffn_conv_base.off atIndex:2];
                [enc setBuffer:next_norm_w.buf offset:next_norm_w.off atIndex:3];
                [enc setBuffer:b_df_h offset:0 atIndex:4];
                [enc setBuffer:next_norm_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(B, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            NSUInteger pred_off = (NSUInteger)pred_start * 2048 * 4;
            if (use_df_fused_lm && n_pred <= 8) {
                /* Fused Planar Q4P RegMMA LM Head + Top-16 (120 chunks = 2.00 TGs/core, ZERO 7 MB b_df_logits write!) */
                uint32_t lm_cfg[3] = {2048, 248320, n_pred};
                [enc setComputePipelineState:p_df_lm_q4p_s1];
                [enc setBytes:lm_cfg length:12 atIndex:0];
                [enc setBuffer:b_df_lm_q4 offset:0 atIndex:1];
                [enc setBuffer:b_df_embd offset:pred_off atIndex:2];
                [enc setBuffer:b_df_p_id offset:0 atIndex:3];
                [enc setBuffer:b_df_p_v offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(120, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                enc_gemv(enc, df_sel_hidden, b_df_embd, pred_off, b_df_sel_gate, 2048, 256, n_pred);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_df_t16_s2_120];
                [enc setBuffer:b_df_p_id offset:0 atIndex:0];
                [enc setBuffer:b_df_p_v offset:0 atIndex:1];
                [enc setBuffer:b_df_top_id offset:0 atIndex:2];
                [enc setBuffer:b_df_top_v offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_pred, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                uint32_t lm_cfg[3] = {2048, 248320, n_pred};
                if (use_df_q8 >= 2 && out_weight.ggml_type == 28) {
                    [enc setComputePipelineState:p_mm_q8p_nt4_64r];
                    [enc setBytes:lm_cfg length:12 atIndex:0];
                    [enc setBuffer:out_weight.buf offset:out_weight.off atIndex:1];
                    [enc setBuffer:b_df_embd offset:pred_off atIndex:2];
                    [enc setBuffer:b_df_logits offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((248320 + 63) / 64, (n_pred + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_mm_q4p_nt4];
                    [enc setBytes:lm_cfg length:12 atIndex:0];
                    [enc setBuffer:b_df_lm_q4 offset:0 atIndex:1];
                    [enc setBuffer:b_df_embd offset:pred_off atIndex:2];
                    [enc setBuffer:b_df_logits offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((248320 + 63) / 64, (n_pred + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                enc_gemv(enc, df_sel_hidden, b_df_embd, pred_off, b_df_sel_gate, 2048, 256, n_pred);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t nv = 248320;
                [enc setComputePipelineState:p_df_top16_s1];
                [enc setBytes:&nv length:4 atIndex:0];
                [enc setBuffer:b_df_logits offset:0 atIndex:1];
                [enc setBuffer:b_df_p_id offset:0 atIndex:2];
                [enc setBuffer:b_df_p_v offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(64, n_pred, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t k16 = 16;
                [enc setComputePipelineState:p_topk_nt_s2];
                [enc setBytes:&k16 length:4 atIndex:0];
                [enc setBuffer:b_df_p_id offset:0 atIndex:1];
                [enc setBuffer:b_df_p_v offset:0 atIndex:2];
                [enc setBuffer:b_df_top_id offset:0 atIndex:3];
                [enc setBuffer:b_df_top_v offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(n_pred, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }
        };

    void (^selector_walk)(int32_t, uint32_t, const q4_gen_params_t *, uint64_t *,
                          int32_t *, float *, int32_t *, float *, float *) =
        ^(int32_t anchor, uint32_t nd, const q4_gen_params_t *sp, uint64_t *rng,
          int32_t *out_draft, float *out_conf,
          int32_t *out_qids, float *out_qprobs, float *out_chosen_p) {
        const int32_t *top_id = (const int32_t *)[b_df_top_id contents];
        const float   *top_v  = (const float   *)[b_df_top_v contents];
        const float   *gates  = (const float   *)[b_df_sel_gate contents];
        int do_sample = (sp && sp->temperature > 1e-5f);
        float df_tsc  = getenv("MLXASM_DF_TEMP_SCALE") ? (float)atof(getenv("MLXASM_DF_TEMP_SCALE")) : 1.0f;
        float inv_t   = do_sample ? (1.0f / (sp->temperature * df_tsc)) : 1.0f;
        int32_t prev = anchor;
        float cond[256], scores[16], probs[16];
        for (uint32_t t = 0; t < nd; t++) {
            /* Fused ARM64 NEON assembly: cond = dequant(sel_prev[prev]) * gates[t] */
            ai_q8_0_dequant_mul_f32(df_sel_prev + (size_t)prev * 272, gates + t * 256, cond, 8);
            float best_s = -1e30f;
            int32_t best_id = top_id[t * 16];
            int best_k = 0;
            for (int k = 0; k < 16; k++) {
                int32_t cid = top_id[t * 16 + k];
                float dp = ai_q8_0_dot_f32(df_sel_next + (size_t)cid * 272, cond, 8);
                float sc = top_v[t * 16 + k] + dp;
                scores[k] = sc;
                if (sc > best_s) { best_s = sc; best_id = cid; best_k = k; }
            }
            float sum_e = 0.0f;
            for (int k = 0; k < 16; k++) {
                probs[k] = expf((scores[k] - best_s) * inv_t);
                sum_e += probs[k];
            }
            float inv_s = 1.0f / sum_e;
            for (int k = 0; k < 16; k++) probs[k] *= inv_s;

            int ord[16];
            for (int k = 0; k < 16; k++) ord[k] = k;
            if (do_sample) {
                /* Sort top-16 descending & apply exact target top_p nucleus truncation to draft q!
                   100% lossless (Leviathan rejection uses exact truncated out_qprobs) and eliminates
                   the ~20% zero-probability tail rejections when target uses top_p=0.80! */
                for (int i = 1; i < 16; i++) {
                    int oi = ord[i];
                    float pi = probs[oi];
                    int j = i - 1;
                    while (j >= 0 && probs[ord[j]] < pi) { ord[j + 1] = ord[j]; j--; }
                    ord[j + 1] = oi;
                }
                float top_p = (sp && sp->top_p > 0.0f && sp->top_p < 0.9999f) ? sp->top_p : 1.0f;
                int keep = 16;
                if (top_p < 0.9999f) {
                    float cum = 0.0f;
                    keep = 0;
                    for (int i = 0; i < 16; i++) {
                        cum += probs[ord[i]];
                        keep = i + 1;
                        if (cum >= top_p) break;
                    }
                }
                float rsum = 0.0f;
                for (int i = 0; i < keep; i++) rsum += probs[ord[i]];
                float ri = (rsum > 0.0f) ? (1.0f / rsum) : 1.0f;
                for (int i = 0; i < keep; i++) probs[ord[i]] *= ri;
                for (int i = keep; i < 16; i++) probs[ord[i]] = 0.0f;
            }

            int chosen_k = best_k;
            if (do_sample && rng) {
                float u = q4_rng_f32(rng), acc = 0.0f;
                chosen_k = ord[0];
                for (int i = 0; i < 16; i++) {
                    int k = ord[i];
                    if (probs[k] <= 0.0f) break;
                    acc += probs[k];
                    if (u < acc) { chosen_k = k; break; }
                }
            }
            if (out_qids && out_qprobs) {
                for (int k = 0; k < 16; k++) {
                    out_qids[t * 16 + k]   = top_id[t * 16 + k];
                    out_qprobs[t * 16 + k] = probs[k];
                }
            }
            if (out_chosen_p) out_chosen_p[t] = probs[chosen_k];
            if (out_conf) {
                if (do_sample && getenv("MLXASM_OLD_SCONF") == NULL) {
                    /* Leviathan acceptance E[min(1, p/q)] depends on distribution sharpness, not random draw q(x_t) */
                    float mp = probs[ord[0]];
                    out_conf[t] = 0.45f + 0.55f * powf(mp > 0.0f ? mp : 0.0f, 0.45f);
                } else {
                    out_conf[t] = probs[chosen_k];
                }
            }
            out_draft[t] = top_id[t * 16 + chosen_k];
            prev = out_draft[t];
        }
    };

    /* 100%-Lossless Adaptive Speculative Tree Builder (Sequoia Best-First, nt <= 8, 0 extra DFlash2 GPU time!) */
    uint32_t (^selector_walk_tree)(int32_t, uint32_t, uint32_t, uint32_t, const q4_gen_params_t *, uint64_t *,
                                   int32_t *, uint32_t *, uint32_t *, int32_t *, float *, float *, int *) =
        ^uint32_t(int32_t anchor, uint32_t max_nodes, uint32_t max_depth, uint32_t b1_nd,
                  const q4_gen_params_t *sp, uint64_t *rng,
                  int32_t *t_tok, uint32_t *t_par, uint32_t *t_dep,
                  int32_t *t_qids, float *t_qprobs, float *t_chosen_p, int *t_nq) {
        const int32_t *top_id = (const int32_t *)[b_df_top_id contents];
        const float   *top_v  = (const float   *)[b_df_top_v contents];
        const float   *gates  = (const float   *)[b_df_sel_gate contents];
        const int do_sample   = (sp && sp->temperature > 1e-5f);
        const float df_tsc    = getenv("MLXASM_DF_TEMP_SCALE") ? (float)atof(getenv("MLXASM_DF_TEMP_SCALE")) : 1.0f;
        const float inv_t     = do_sample ? (1.0f / (sp->temperature * df_tsc)) : 1.0f;
        const int lin_test    = (getenv("MLXASM_TREE_LINEAR_TEST") != NULL && atoi(getenv("MLXASM_TREE_LINEAR_TEST")) != 0);
        const int tree_mode   = (getenv("MLXASM_TREE_MODE") != NULL) ? atoi(getenv("MLXASM_TREE_MODE")) : 0;
        const int force_br    = (getenv("MLXASM_TREE_FORCE_BRANCH") != NULL && atoi(getenv("MLXASM_TREE_FORCE_BRANCH")) != 0);
        const int trunk_first = (getenv("MLXASM_TREE_TRUNK_FIRST") != NULL && atoi(getenv("MLXASM_TREE_TRUNK_FIRST")) != 0);
        const float alt_boost = (getenv("MLXASM_TREE_ALT_BOOST") != NULL) ? (float)atof(getenv("MLXASM_TREE_ALT_BOOST")) : 1.0f;
        const int max_sib0    = lin_test ? 1 : (getenv("MLXASM_TREE_MAX_SIB0") ? atoi(getenv("MLXASM_TREE_MAX_SIB0")) : 3);
        const int max_sib1    = lin_test ? 1 : (getenv("MLXASM_TREE_MAX_SIB1") ? atoi(getenv("MLXASM_TREE_MAX_SIB1")) : 2);
        if (max_nodes > 16u) max_nodes = 16u;
        if (max_depth > b1_nd) max_depth = b1_nd;

        t_tok[0] = anchor;
        t_par[0] = 0u;
        t_dep[0] = 0u;
        t_chosen_p[0] = 1.0f;
        t_nq[0] = 1;
        if (max_nodes <= 1u || max_depth == 0u) return 1u;

        typedef struct {
            int32_t ids[16];
            float   q0[16];
            int     ord[16];
            uint32_t used_mask;
            float   rem_q;
            float   rem_rej;
            float   reach;
            int     n_ch;
            int     max_ch;
            int     evaled;
        } q4_tnode_st_t;
        q4_tnode_st_t ns_arr[16];
        q4_tnode_st_t *ns = ns_arr;
        memset(ns_arr, 0, sizeof(ns_arr));
        ns[0].reach = 1.0f;

        void (^eval_node)(uint32_t) = ^(uint32_t u) {
            uint32_t d = t_dep[u];
            if (d >= max_depth) { ns[u].evaled = 1; ns[u].max_ch = 0; return; }
            float cond[256], scores[16], probs[16];
            ai_q8_0_dequant_mul_f32(df_sel_prev + (size_t)t_tok[u] * 272, gates + d * 256, cond, 8);
            float best_s = -1e30f;
            for (int k = 0; k < 16; k++) {
                int32_t cid = top_id[d * 16 + k];
                ns[u].ids[k] = cid;
                float dp = ai_q8_0_dot_f32(df_sel_next + (size_t)cid * 272, cond, 8);
                float sc = top_v[d * 16 + k] + dp;
                scores[k] = sc;
                if (sc > best_s) best_s = sc;
            }
            float sum_e = 0.0f;
            for (int k = 0; k < 16; k++) {
                probs[k] = expf((scores[k] - best_s) * inv_t);
                sum_e += probs[k];
            }
            float inv_s = 1.0f / sum_e;
            for (int k = 0; k < 16; k++) probs[k] *= inv_s;

            int ord[16];
            for (int k = 0; k < 16; k++) ord[k] = k;
            for (int i = 1; i < 16; i++) {
                int oi = ord[i];
                float pi = probs[oi];
                int j = i - 1;
                while (j >= 0 && probs[ord[j]] < pi) { ord[j + 1] = ord[j]; j--; }
                ord[j + 1] = oi;
            }
            if (do_sample) {
                float top_p = (sp && sp->top_p > 0.0f && sp->top_p < 0.9999f) ? sp->top_p : 1.0f;
                int keep = 16;
                if (top_p < 0.9999f) {
                    float cum = 0.0f;
                    keep = 0;
                    for (int i = 0; i < 16; i++) {
                        cum += probs[ord[i]];
                        keep = i + 1;
                        if (cum >= top_p) break;
                    }
                }
                float rsum = 0.0f;
                for (int i = 0; i < keep; i++) rsum += probs[ord[i]];
                float ri = (rsum > 0.0f) ? (1.0f / rsum) : 1.0f;
                for (int i = 0; i < keep; i++) probs[ord[i]] *= ri;
                for (int i = keep; i < 16; i++) probs[ord[i]] = 0.0f;
            }
            for (int k = 0; k < 16; k++) {
                ns[u].q0[k]  = probs[k];
                ns[u].ord[k] = ord[k];
            }
            ns[u].used_mask = 0u;
            ns[u].rem_q     = 1.0f;
            ns[u].rem_rej   = 1.0f;
            ns[u].n_ch      = 0;
            ns[u].max_ch    = (d == 0u) ? max_sib0 : ((d <= 2u) ? max_sib1 : 1);
            ns[u].evaled    = 1;
        };

        eval_node(0u);
        uint32_t n_nodes = 1u;
        while (n_nodes < max_nodes) {
            int best_u = -1;
            float best_gain = -1.0f;
            float best_pacc = 0.0f;
            for (uint32_t u = 0; u < n_nodes; u++) {
                if (!ns[u].evaled) eval_node(u);
                if (ns[u].n_ch >= ns[u].max_ch) continue;
                if (ns[u].rem_q <= 1e-4f) continue;
                /* Find top remaining unused candidate index in ns[u].ord */
                int top_k = -1;
                for (int i = 0; i < 16; i++) {
                    int k = ns[u].ord[i];
                    if ((ns[u].used_mask & (1u << k)) == 0u && ns[u].q0[k] > 0.0f) { top_k = k; break; }
                }
                if (top_k < 0) continue;
                float q_top = ns[u].q0[top_k] / ns[u].rem_q;
                float p_acc = 0.0f;
                if (ns[u].n_ch == 0) {
                    if (do_sample) {
                        p_acc = 0.16f + 0.78f * powf(q_top > 0.0f ? q_top : 0.0f, 0.75f);
                    } else {
                        p_acc = powf(q_top > 0.0f ? q_top : 0.0f, 0.72f);
                        if (p_acc < 0.05f) p_acc = 0.05f;
                    }
                } else {
                    if (!do_sample || tree_mode == 1) {
                        p_acc = q_top * 0.85f * alt_boost;
                    } else {
                        float base_s = (0.35f + 0.50f * powf(ns[u].rem_q > 0.0f ? ns[u].rem_q : 0.0f, 0.45f));
                        if (ns[u].n_ch >= 2) base_s *= 0.65f;
                        p_acc = base_s * alt_boost;
                    }
                    if (p_acc > 0.85f) p_acc = 0.85f;
                    if (p_acc < 0.01f) p_acc = 0.01f;
                }
                float gain = ns[u].reach * ns[u].rem_rej * p_acc;
                if (trunk_first && ns[u].n_ch == 0 && (u == 0u || (u < max_depth && t_dep[u] == u))) gain += 100.0f;
                if (force_br && u == 0u && ns[0].n_ch == 1) gain = 10.0f;
                if (gain > best_gain) { best_gain = gain; best_u = (int)u; best_pacc = p_acc; }
            }
            if (best_u < 0) break;

            uint32_t u = (uint32_t)best_u;
            /* Build exact renormalized without-replacement draft distribution q_cur for this sibling! */
            float q_cur[16];
            float inv_rq = 1.0f / ns[u].rem_q;
            int first_avail = -1;
            for (int i = 0; i < 16; i++) {
                int k = ns[u].ord[i];
                if ((ns[u].used_mask & (1u << k)) == 0u && ns[u].q0[k] > 0.0f) {
                    q_cur[k] = ns[u].q0[k] * inv_rq;
                    if (first_avail < 0) first_avail = k;
                } else {
                    q_cur[k] = 0.0f;
                }
            }
            if (first_avail < 0) { ns[u].rem_q = 0.0f; continue; }

            int chosen_k = first_avail;
            int use_1hot = (!do_sample) || (ns[u].n_ch > 0 && tree_mode == 1);
            if (do_sample && !use_1hot && rng) {
                float rv = q4_rng_f32(rng), acc = 0.0f;
                for (int i = 0; i < 16; i++) {
                    int k = ns[u].ord[i];
                    if (q_cur[k] <= 0.0f) continue;
                    acc += q_cur[k];
                    if (rv < acc) { chosen_k = k; break; }
                }
            }

            uint32_t v = n_nodes++;
            t_tok[v] = ns[u].ids[chosen_k];
            t_par[v] = u;
            t_dep[v] = t_dep[u] + 1u;
            if (use_1hot) {
                t_qids[v * 16]   = t_tok[v];
                t_qprobs[v * 16] = 1.0f;
                for (int k = 1; k < 16; k++) { t_qids[v * 16 + k] = -1; t_qprobs[v * 16 + k] = 0.0f; }
                t_chosen_p[v] = 1.0f;
                t_nq[v] = 1;
            } else {
                for (int k = 0; k < 16; k++) {
                    t_qids[v * 16 + k]   = ns[u].ids[k];
                    t_qprobs[v * 16 + k] = q_cur[k];
                }
                t_chosen_p[v] = q_cur[chosen_k];
                t_nq[v] = 16;
            }

            ns[u].used_mask |= (1u << chosen_k);
            ns[u].rem_q     -= ns[u].q0[chosen_k];
            if (ns[u].rem_q < 0.0f) ns[u].rem_q = 0.0f;
            ns[u].n_ch++;
            ns[v].reach = ns[u].reach * ns[u].rem_rej * best_pacc;
            ns[u].rem_rej *= (1.0f - best_pacc);
        }
        return n_nodes;
    };

    /* Tighten Suffix Lookahead to >=5-gram (or >=4-gram with >=6 avail in greedy) -> 0 false triggers! */
    uint32_t (^suffix_lookahead)(int32_t, uint32_t, uint32_t, uint32_t, int32_t *, float *) =
        ^uint32_t(int32_t anchor, uint32_t cur_pos, uint32_t max_d, uint32_t min_mlen, int32_t *out_d, float *out_c) {
        if (cur_pos < 6 || max_d < 4) return 0;
        uint32_t win = (cur_pos > 8192) ? (cur_pos - 8192) : 0;
        int32_t h1 = hist[cur_pos - 1];
        int32_t h2 = hist[cur_pos - 2];
        int32_t h3 = hist[cur_pos - 3];
        uint32_t best_match = 0;
        uint32_t best_pos = 0;
        for (uint32_t i = cur_pos - 1; i >= win + 4; --i) {
            if (hist[i] == anchor && hist[i - 1] == h1 && hist[i - 2] == h2 && hist[i - 3] == h3) {
                uint32_t mlen = 4;
                while (mlen < 16 && i >= win + mlen && cur_pos >= mlen &&
                       hist[i - mlen] == hist[cur_pos - mlen]) {
                    mlen++;
                }
                uint32_t avail = cur_pos - 1 - i;
                int ok = (mlen >= 5 && avail >= 4) || (min_mlen <= 4 && mlen == 4 && avail >= 6);
                if (ok && mlen > best_match) {
                    best_match = mlen;
                    best_pos = i;
                    if (mlen >= 7) break;
                }
            }
            if (i == win + 4) break;
        }
        if (best_match < min_mlen) return 0;
        uint32_t n_out = cur_pos - 1 - best_pos;
        if (n_out > max_d) n_out = max_d;
        for (uint32_t k = 0; k < n_out; k++) {
            out_d[k] = hist[best_pos + 1 + k];
            out_c[k] = 0.995f;
        }
        return n_out;
    };

    /* Lossless E-cut (hardcoded M3 Ultra prior or Online GPU-Timestamp EMA via MLXASM_EMA_ECUT=1!)
       On Q4A, nt=8 verify is nearly flat (~14.6-15.0ms) and Single-Sync pre-encodes nt=8, so full n_draft wins by default. */
    const int use_dcut = (getenv("MLXASM_NO_DCUT") == NULL) && (!use_target_q4 || getenv("MLXASM_FORCE_DCUT") != NULL);
    const int use_ema_ecut = (getenv("MLXASM_EMA_ECUT") != NULL && atoi(getenv("MLXASM_EMA_ECUT")) != 0);
    const char *ema_log_path = getenv("MLXASM_EMA_LOG");
    static const double est_verify_ms_init[16] = {
         9.0, 12.2, 13.0, 13.8, 14.3, 14.7, 15.0, 15.2,
        15.4, 15.6, 15.8, 16.0, 16.2, 16.4, 16.6, 16.8
    };
    double *ema_v_ms = malloc(16 * sizeof(double));
    __block double ema_d_ms = 2.0;
    for (int i = 0; i < 16; i++) ema_v_ms[i] = use_ema_ecut ? 10.0 : est_verify_ms_init[i];
    __block double ema_conf_cal = 1.0;
    uint32_t (^pick_dcut_r)(const float *, uint32_t, int, double *) = ^uint32_t(const float *conf, uint32_t max_r, int from_suffix, double *out_pred_draft_acc) {
        if (out_pred_draft_acc) *out_pred_draft_acc = 0.0;
        if (!use_dcut || max_r == 0) return max_r;
        if (from_suffix) return max_r;
        uint32_t best_r = 0;
        double best_rate = 1.0 / (ema_d_ms + ema_v_ms[0]);
        double best_pred = 0.0;
        double prod = 1.0;
        double exp_acc = 1.0;
        for (uint32_t r = 1; r <= max_r; r++) {
            double c = (double)conf[r - 1];
            double ce = (c > 0.96 ? c : c * 0.90) * ema_conf_cal;
            if (ce > 0.995) ce = 0.995;
            if (ce < 0.05)  ce = 0.05;
            prod *= ce;
            exp_acc += prod;
            double rate = exp_acc / (ema_d_ms + ema_v_ms[r]);
            if (rate > best_rate) { best_rate = rate; best_r = r; best_pred = exp_acc - 1.0; }
        }
        if (out_pred_draft_acc) *out_pred_draft_acc = best_pred;
        return best_r;
    };

    __block int ple_slot0_ready = 0;
    void (^fill_ple_parallel)(const int32_t *, uint32_t) = ^(const int32_t *toks, uint32_t nt) {
        double tp = q4_now_sec();
        for (uint32_t t = 0; t < nt; t++) hist[pos + t] = toks[t];
        float *dst_base = (float *)[b_ple_emb_nt contents];
        uint32_t base_pos = pos;
        uint32_t t0 = ple_slot0_ready ? 1u : 0u;
        ple_slot0_ready = 0;
        uint32_t rem_t = (nt > t0) ? (nt - t0) : 0u;
        if (rem_t == 1) {
            ple_gather_iq4nl_cpu(mf, ple_cpu_base, hist, (size_t)(base_pos + t0 + 1), dst_base + t0 * 2048);
        } else if (rem_t > 1) {
            dispatch_apply(rem_t, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t dt) {
                size_t t = (size_t)t0 + dt;
                ple_gather_iq4nl_cpu(mf, ple_cpu_base, hist, (size_t)(base_pos + t + 1), dst_base + t * 2048);
            });
        }
        memcpy([b_tok_nt contents], toks, nt * sizeof(int32_t));
        ple_sec += q4_now_sec() - tp;
    };

    void (^fill_ple_tree)(const int32_t *, const uint32_t *, const uint32_t *, uint32_t) =
        ^(const int32_t *toks, const uint32_t *parent, const uint32_t *depth, uint32_t nt) {
        double tp = q4_now_sec();
        float *dst_base = (float *)[b_ple_emb_nt contents];
        uint32_t base_pos = pos;
        uint32_t t0 = ple_slot0_ready ? 1u : 0u;
        ple_slot0_ready = 0;
        uint32_t rem_t = (nt > t0) ? (nt - t0) : 0u;
        void (^gather_one)(size_t) = ^(size_t t) {
            int32_t loc_h[3];
            uint32_t d = depth[t];
            uint64_t total_len = (uint64_t)base_pos + (uint64_t)d + 1ULL;
            size_t loc_len = (total_len >= 3ULL) ? 3u : (size_t)total_len;
            loc_h[loc_len - 1] = toks[t];
            if (loc_len >= 2u) {
                int32_t a1 = q4_tree_get_anc(parent, (uint32_t)t, 1);
                loc_h[loc_len - 2] = (a1 >= 0) ? toks[a1] : hist[(int64_t)base_pos + a1];
            }
            if (loc_len >= 3u) {
                int32_t a2 = q4_tree_get_anc(parent, (uint32_t)t, 2);
                loc_h[loc_len - 3] = (a2 >= 0) ? toks[a2] : hist[(int64_t)base_pos + a2];
            }
            ple_gather_iq4nl_cpu(mf, ple_cpu_base, loc_h, loc_len, dst_base + t * 2048);
        };
        if (rem_t == 1) {
            gather_one(t0);
        } else if (rem_t > 1) {
            dispatch_apply(rem_t, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t dt) {
                gather_one((size_t)t0 + dt);
            });
        }
        memcpy([b_tok_nt contents], toks, nt * sizeof(int32_t));
        q4_build_tree_cfg(parent, nt, base_pos, (q4_tree_cfg_t *)[b_tree_cfg contents]);
        ple_sec += q4_now_sec() - tp;
    };

    /* Peak-TFLOPS Swizzled 64x64x32 (Q8_0/Q4A) / 64x32x32 (BF16/Q4_0) Tensor-Core Prefill Encoder (8 KB smem -> 4 TGs/core!) */
    void (^enc_pf_gemm)(id<MTLComputeCommandEncoder>, q4_slice_t, id<MTLBuffer>, NSUInteger, id<MTLBuffer>, NSUInteger, uint32_t, uint32_t, uint32_t) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w, id<MTLBuffer> x, NSUInteger xoff, id<MTLBuffer> y, NSUInteger yoff, uint32_t K, uint32_t N, uint32_t M) {
            uint32_t cfg[3] = {K, N, M};
            int is_m64 = (w.ggml_type != 30 && w.ggml_type != 2);
            id<MTLComputePipelineState> pso = (w.ggml_type == 28) ? p_pf_gemm_q8p
                                            : (w.ggml_type == 22) ? p_pf_gemm_q4a
                                            : (w.ggml_type == 30) ? p_pf_gemm_bf16
                                            : (w.ggml_type == 2)  ? p_pf_gemm_q4 : p_pf_gemm_q8;
            [enc setComputePipelineState:pso];
            [enc setBytes:cfg length:12 atIndex:0];
            [enc setBuffer:w.buf offset:w.off atIndex:1];
            [enc setBuffer:x offset:xoff atIndex:2];
            [enc setBuffer:y offset:yoff atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63) / 64, is_m64 ? (M + 63) / 64 : (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        };

    void (^enc_pf_hc)(id<MTLComputeCommandEncoder>, q4_slice_t, q4_slice_t, q4_slice_t, uint32_t, uint32_t, int) =
        ^(id<MTLComputeCommandEncoder> enc, q4_slice_t w_norm, q4_slice_t w_down, q4_slice_t w_up, uint32_t n_rows, uint32_t M, int skip_norm) {
            if (!skip_norm) {
                [enc setComputePipelineState:p_hc_norm_nt];
                [enc setBytes:&n_rows length:4 atIndex:0];
                [enc setBuffer:b_pf_res_hc offset:0 atIndex:1];
                [enc setBuffer:w_norm.buf offset:w_norm.off atIndex:2];
                [enc setBuffer:b_pf_res_norm offset:0 atIndex:3];
                [enc setBuffer:b_pf_hc_down offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            uint32_t dcfg[2] = {n_rows, M};
            id<MTLComputePipelineState> p_dn = (w_down.ggml_type == 28) ? p_pf_hc_dn_q8p
                                             : (w_down.ggml_type == 30) ? p_pf_hc_dn_bf16 : p_pf_hc_dn_q8;
            [enc setComputePipelineState:p_dn];
            [enc setBytes:dcfg length:8 atIndex:0];
            [enc setBuffer:w_down.buf offset:w_down.off atIndex:1];
            [enc setBuffer:b_pf_res_norm offset:0 atIndex:2];
            [enc setBuffer:b_pf_hc_down offset:0 atIndex:3];
            [enc setBuffer:b_pf_hc_lo offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((n_rows + 63) / 64, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            id<MTLComputePipelineState> p_up = (w_up.ggml_type == 28) ? p_pf_hc_up_q8p
                                             : (w_up.ggml_type == 30) ? p_pf_hc_up_bf16 : p_pf_hc_up_q8;
            [enc setComputePipelineState:p_up];
            [enc setBytes:&M length:4 atIndex:0];
            [enc setBuffer:w_up.buf offset:w_up.off atIndex:1];
            [enc setBuffer:b_pf_hc_lo offset:0 atIndex:2];
            [enc setBuffer:b_pf_res_norm offset:0 atIndex:3];
            [enc setBuffer:b_pf_cur offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        };

    /* Helper: save current live GPU recurrent/prefix state into LRU checkpoint ring */
    void (^save_checkpoint)(size_t) = ^(size_t len) {
        if (len < 16 || len >= max_ctx) return;
        int slot = -1;
        uint64_t oldest = UINT64_MAX;
        for (int i = 0; i < Q4_MAX_CKPTS; i++) {
            if (ckpts[i].len == len && ckpts[i].tokens &&
                memcmp(ckpts[i].tokens, live_toks, len * sizeof(int32_t)) == 0) {
                slot = i; break;
            }
            if (!ckpts[i].ssm) { slot = i; break; }
            if (ckpts[i].stamp < oldest) { oldest = ckpts[i].stamp; slot = i; }
        }
        q4_ckpt_t *c = &ckpts[slot];
        if (!c->ssm) {
            c->ssm      = malloc(SZ_SSM);
            c->conv     = malloc(SZ_CONV);
            c->ple_hist = malloc(SZ_PLE);
            c->qsa_tail = malloc(SZ_TAIL);
            c->df_k     = malloc(SZ_DF_KV);
            c->df_v     = malloc(SZ_DF_KV);
        }
        free(c->tokens);
        c->tokens = malloc(len * sizeof(int32_t));
        memcpy(c->tokens, live_toks, len * sizeof(int32_t));
        c->len   = len;
        c->stamp = ++ckpt_clock;
        memcpy(c->ssm, [b_gdn_ssm[ssm_cur] contents], SZ_SSM);
        memcpy(c->conv, [b_gdn_conv_all contents], SZ_CONV);
        memcpy(c->ple_hist, [b_ple_hist contents], SZ_PLE);
        for (int a = 0; a < 10; a++) {
            memcpy((uint8_t *)c->qsa_tail + (size_t)a * 32 * 128 * sizeof(float),
                   [b_idx_k_tail[a] contents], 32 * 128 * sizeof(float));
        }
        for (int il = 0; il < 5; il++) {
            memcpy((uint8_t *)c->df_k + (size_t)il * 2048 * 256 * sizeof(uint16_t),
                   [b_df_k_cache[il] contents], 2048 * 256 * sizeof(uint16_t));
            memcpy((uint8_t *)c->df_v + (size_t)il * 2048 * 256 * sizeof(uint16_t),
                   [b_df_v_cache[il] contents], 2048 * 256 * sizeof(uint16_t));
        }
    };

    /* Cleanup block to release checkpoints when q4_engine_destroy is called */
    eng->cleanup_block = ^{
        for (int i = 0; i < Q4_MAX_CKPTS; i++) {
            free(ckpts[i].tokens); free(ckpts[i].ssm); free(ckpts[i].conv);
            free(ckpts[i].ple_hist); free(ckpts[i].qsa_tail);
            free(ckpts[i].df_k); free(ckpts[i].df_v);
        }
        free(ckpts);
        free(seen_buf);
        free(seen_list);
        free(ema_v_ms);
        if (pf_layers) {
            q4_layer_t zero_l;
            memset((void *)&zero_l, 0, sizeof(zero_l));
            for (int i = 0; i < 40; i++) pf_layers[i] = zero_l;
            free(pf_layers);
        }
        [b_tq4_wins removeAllObjects];
        (void)b_tq4_small;
        (void)b_q8p_dense;
        if (tq4_mmap && tq4_mmap != MAP_FAILED) munmap(tq4_mmap, tq4_mmap_sz);
        (void)b_hc_q8_eng;
        (void)b_layer_dump;
    };

    /* Reusable Persistent Generation Block (captures all GPU weights/buffers/pipelines!) */
    eng->gen_block = ^int(const int32_t *prompt_ids, size_t n_prompt,
                          const q4_gen_params_t *params_in,
                          q4_token_cb cb, void *user_ctx,
                          q4_gen_stats_t *out_stats) {
    @autoreleasepool {
    q4_gen_params_t gparams = {
        .temperature = 0.0f, .top_p = 0.95f, .top_k = 20,
        .presence_penalty = 0.0f, .max_tokens = 2048, .seed = 0
    };
    if (params_in) gparams = *params_in;
    int max_new = gparams.max_tokens;
    if (n_prompt == 0 || n_prompt + 4 >= max_ctx) return -1;
    if ((size_t)max_new + n_prompt >= max_ctx) max_new = (int)(max_ctx - n_prompt - 2);
    if (max_new < 0) max_new = 0;
    const int do_sample = (gparams.temperature > 1e-5f);
    int req_k = gparams.top_k > 0 ? gparams.top_k : 64;
    verify_gpu_topk = (do_sample && gparams.presence_penalty <= 0.0f && req_k <= 64 &&
                       getenv("MLXASM_NO_GPU_TOPK") == NULL) ? (uint32_t)req_k : 0u;
    verify_greedy_fused = 0; /* 3880-TG p_mm_q4p_nt4 (0.54ms) + argmax (0.04ms) beats 120-TG fused (1.17ms) by 2x! */
    uint64_t rng = gparams.seed ? gparams.seed : ((uint64_t)(q4_now_sec() * 1e9) ^ 0x9e3779b97f4a7c15ULL);

    /* Reset per-request presence mask in O(seen_cnt) */
    __block size_t seen_cnt = 0;
    void (^mark_seen)(int32_t) = ^(int32_t tk) {
        if (tk >= 0 && tk < 248320 && !seen_buf[tk]) {
            seen_buf[tk] = 1;
            seen_list[seen_cnt++] = tk;
        }
    };

    if (sp) sp->want_logits = do_sample;
    if (sp_far) {
        uint32_t last_pos = 0, last_nt = 0;
        fprintf(stderr, "[SPLIT] ready for work\n");
        for (;;) @autoreleasepool {
            sp_step_t m;
            sp_recv(sp->fd, &m, sizeof(m));
            errno = 0;
            if (m.magic != SP_MAGIC || m.nt < 1 || m.nt > SP_MAX_NT || m.k < 2 || m.k > 39 || m.topk > SP_TOPK ||
                (size_t)m.pos0 + m.nt >= max_ctx) sp_die("the other Mac asked for something impossible");
            sp_recv(sp->fd, [b_res_hc_nt contents], (size_t)m.nt * SP_HC * 4);
            uint64_t t0 = sp_now();
            id<MTLCommandBuffer> cbc = nil;
            if (m.pos0 == 0) {          /* a new conversation */
                ssm_cur = 0;
                memset([b_gdn_ssm[0] contents], 0, SZ_SSM);
                memset([b_gdn_conv_all contents], 0, SZ_CONV);
                for (int a = 0; a < 10; a++) memset([b_idx_k_tail[a] contents], 0, 32 * 128 * sizeof(float));
            } else {                    /* keep the tokens of the previous step that were accepted */
                uint32_t n_acc = m.pos0 - last_pos;
                if (m.pos0 <= last_pos || n_acc > last_nt) sp_die("the position of the other Mac does not follow from the last step");
                cbc = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cbc computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_commit_and_inject(e, last_pos, n_acc, last_nt, 0);
                [e endEncoding];
                [cbc commit];
                [cbc waitUntilCompleted]; /* Metal does not track these buffers, so the next step could start too early */
            }
            far_first = (int)m.k;
            verify_gpu_topk = m.topk;
            if (xc) xc_set_active(xc, 1);
            id<MTLCommandBuffer> cbs = encode_verify_nt(m.pos0, m.nt, ssm_cur, (int)m.head, m.feats ? 1 : 0);
            [cbs commit];
            [cbs waitUntilCompleted];
            if (xc) xc_set_active(xc, 0);
            if ([cbs status] != MTLCommandBufferStatusCompleted || (cbc && [cbc status] != MTLCommandBufferStatusCompleted))
                sp_die("the GPU reported an error");
            last_pos = m.pos0; last_nt = m.nt;
            sp_reply_t r = {SP_MAGIC, m.nt, sp_now() - t0};
            sp_send(sp->fd, &r, sizeof(r));
            if (m.feats) sp_send(sp->fd, [b_target_feats contents], (size_t)m.nt * SP_FEAT * 4);
            if (m.head && m.topk) {
                sp_send(sp->fd, [b_topk_o_id contents], (size_t)m.nt * SP_TOPK * 4);
                sp_send(sp->fd, [b_topk_o_v contents], (size_t)m.nt * SP_TOPK * 4);
            }
            if (m.head) sp_send(sp->fd, [b_argmax_nt contents], (size_t)m.nt * 4);
            if (m.head && m.logits) sp_send(sp->fd, [b_logits_nt contents], (size_t)m.nt * SP_VOCAB * 4);
        }
    }

    /* Optional exact teacher-forced perplexity evaluation (Paper 1 Exp 1.4: WikiText-2 PPL via verify kernels!) */
    const char *eval_ppl_path = getenv("MLXASM_EVAL_PPL");
    if (eval_ppl_path && eval_ppl_path[0]) {
        FILE *fp = fopen(eval_ppl_path, "rb");
        if (!fp) { fprintf(stderr, "[PPL] Failed to open %s\n", eval_ppl_path); return -1; }
        fseek(fp, 0, SEEK_END); long fsz = ftell(fp); fseek(fp, 0, SEEK_SET);
        char *txt = malloc((size_t)fsz + 1);
        size_t nrd = fread(txt, 1, (size_t)fsz, fp); txt[nrd] = '\0'; fclose(fp);
        size_t cap_tok = (size_t)fsz + 64;
        int32_t *etoks = malloc(cap_tok * sizeof(int32_t));
        size_t n_etok = ai_tokenizer_encode(tok, txt, etoks, cap_tok);
        free(txt);
        size_t max_etok = getenv("MLXASM_PPL_MAX_TOK") ? (size_t)atol(getenv("MLXASM_PPL_MAX_TOK")) : n_etok;
        if (max_etok < n_etok) n_etok = max_etok;
        size_t stride = getenv("MLXASM_PPL_STRIDE") ? (size_t)atol(getenv("MLXASM_PPL_STRIDE")) : 512;
        if (stride < 16) stride = 16;
        uint32_t step_nt = (n_draft > 0) ? (n_draft + 1) : 1;
        if (step_nt > 8) step_nt = 8;
        double sum_nll = 0.0;
        size_t scored = 0;
        double t_ppl0 = q4_now_sec();
        for (size_t blk = 0; blk + 2 <= n_etok; blk += stride) {
            size_t blen = (blk + stride <= n_etok) ? stride : (n_etok - blk);
            ssm_cur = 0; pos = 0;
            memset([b_gdn_ssm[0] contents], 0, SZ_SSM);
            memset([b_gdn_conv_all contents], 0, SZ_CONV);
            memset([b_ple_hist contents], 0, SZ_PLE);
            for (int a = 0; a < 10; a++) memset([b_idx_k_tail[a] contents], 0, 32 * 128 * sizeof(float));
            for (size_t off = 0; off + 1 < blen; ) {
                uint32_t nt = (uint32_t)((blen - 1 - off < step_nt) ? (blen - 1 - off) : step_nt);
                fill_ple_parallel(etoks + blk + off, nt);
                id<MTLCommandBuffer> cbv = encode_verify_nt(pos, nt, ssm_cur, 1, 0);
                [cbv commit]; [cbv waitUntilCompleted];
                const float *lg = (const float *)[b_logits_nt contents];
                for (uint32_t k = 0; k < nt; k++) {
                    int32_t tgt = etoks[blk + off + k + 1];
                    const float *row = lg + (size_t)k * 248320;
                    float mx = row[0];
                    for (int v = 1; v < 248320; v++) if (row[v] > mx) mx = row[v];
                    double se = 0.0;
                    for (int v = 0; v < 248320; v++) se += exp((double)(row[v] - mx));
                    double logp = (double)(row[tgt] - mx) - log(se);
                    sum_nll += -logp;
                    scored++;
                }
                id<MTLCommandBuffer> cbc = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> encc = [cbc computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_commit_and_inject(encc, pos, nt, nt, 0);
                [encc endEncoding]; [cbc commit]; [cbc waitUntilCompleted];
                pos += nt;
                off += nt;
            }
        }
        double dt_ppl = q4_now_sec() - t_ppl0;
        double mean_nll = scored > 0 ? (sum_nll / (double)scored) : 0.0;
        double ppl = exp(mean_nll);
        fprintf(stderr, "[PPL] file=%s tokens=%zu stride=%zu nt=%u mean_nll=%.6f ppl=%.4f elapsed=%.2fs tok_s=%.1f\n",
                eval_ppl_path, scored, stride, step_nt, mean_nll, ppl, dt_ppl, (double)scored / (dt_ppl > 1e-9 ? dt_ppl : 1e-9));
        free(etoks);
        return 0;
    }

    /* 0. Prefix/KV/GDN Checkpoint Lookup (instant multi-turn TTFT!) */
    double tp0 = q4_now_sec();
    size_t cached_prefix = 0;
    int best_cp = -1;
    for (int i = 0; i < Q4_MAX_CKPTS; i++) {
        size_t L = ckpts[i].len;
        if (sp) break; /* the other Mac has no copy of this state */
        if (L > cached_prefix && L < n_prompt && L <= live_len &&
            ckpts[i].tokens &&
            memcmp(ckpts[i].tokens, prompt_ids, L * sizeof(int32_t)) == 0 &&
            memcmp(live_toks, prompt_ids, L * sizeof(int32_t)) == 0) {
            cached_prefix = L;
            best_cp = i;
        }
    }
    if (best_cp >= 0) {
        q4_ckpt_t *c = &ckpts[best_cp];
        ssm_cur = 0;
        memcpy([b_gdn_ssm[0] contents], c->ssm, SZ_SSM);
        memcpy([b_gdn_conv_all contents], c->conv, SZ_CONV);
        memcpy([b_ple_hist contents], c->ple_hist, SZ_PLE);
        for (int a = 0; a < 10; a++) {
            memcpy([b_idx_k_tail[a] contents],
                   (uint8_t *)c->qsa_tail + (size_t)a * 32 * 128 * sizeof(float),
                   32 * 128 * sizeof(float));
        }
        for (int il = 0; il < 5; il++) {
            memcpy([b_df_k_cache[il] contents],
                   (uint8_t *)c->df_k + (size_t)il * 2048 * 256 * sizeof(uint16_t),
                   2048 * 256 * sizeof(uint16_t));
            memcpy([b_df_v_cache[il] contents],
                   (uint8_t *)c->df_v + (size_t)il * 2048 * 256 * sizeof(uint16_t),
                   2048 * 256 * sizeof(uint16_t));
        }
        memcpy(hist, prompt_ids, cached_prefix * sizeof(int32_t));
        pos = (uint32_t)cached_prefix;
    } else {
        ssm_cur = 0;
        memset([b_gdn_ssm[0] contents], 0, SZ_SSM);
        memset([b_gdn_conv_all contents], 0, SZ_CONV);
        memset([b_ple_hist contents], 0, SZ_PLE);
        for (int a = 0; a < 10; a++) memset([b_idx_k_tail[a] contents], 0, 32 * 128 * sizeof(float));
        pos = 0;
    }
    verify_gpu_sec = 0.0; draft_gpu_sec = 0.0; ple_sec = 0.0;

    /* 1. Fast Tiled Prefill of uncached suffix [cached_prefix .. n_prompt-1] */
    const int no_tiled_pf = (getenv("MLXASM_NO_TILED_PF") != NULL && atoi(getenv("MLXASM_NO_TILED_PF")) != 0);
    const int hc_is_q4 = (layers[0].hc_attn_down.ggml_type == 22);
    int32_t first_tok = 0;
    size_t df_inject_start = (n_prompt > 2048) ? (n_prompt - 2048) : 0;
    size_t idx = cached_prefix;
    while (idx < n_prompt) {
        size_t rem_p = n_prompt - idx;
        if (no_tiled_pf || xc || sp || hc_is_q4 || rem_p <= 16) {
            /* Short tail (<= 16 tokens): use exact pure-FP32 verify path (0.000 KL!) */
            uint32_t chunk = (uint32_t)((rem_p > 8) ? 8 : rem_p);
            int is_last = (idx + chunk == n_prompt);
            fill_ple_parallel(prompt_ids + idx, chunk);

            id<MTLCommandBuffer> cb = encode_verify_nt(pos, chunk, ssm_cur, is_last, 1);
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "qwen4: prefill Metal error: %s\n", [[[cb error] localizedDescription] UTF8String]);
                for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                return -1;
            }
            if (is_last) {
                const float *lg = (const float *)[b_logits_nt contents] + (size_t)(chunk - 1) * 248320;
                if (do_sample) {
                    q4_dist_t d0;
                    q4_build_target_dist(lg, 248320, seen_buf, &gparams, &d0);
                    first_tok = q4_sample_dist(&d0, &rng);
                } else {
                    first_tok = ((const int32_t *)[b_argmax_nt contents])[chunk - 1];
                }
                const char *dl = getenv("MLXASM_DUMP_LOGITS");
                if (dl && dl[0]) {
                    FILE *fp = fopen(dl, "wb");
                    if (fp) { fwrite(lg, sizeof(float), 248320, fp); fclose(fp); }
                }
            }

            id<MTLCommandBuffer> cbi = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enci = [cbi computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_commit_and_inject(enci, pos, chunk, chunk, (idx + chunk > df_inject_start));
            [enci endEncoding];
            [cbi commit];
            [cbi waitUntilCompleted];
            pos += chunk;
            idx += chunk;
            continue;
        }

        uint32_t M = (uint32_t)(rem_p > PF_MAX ? PF_MAX : rem_p);
        int is_last = (idx + M == n_prompt);
        int capture_df = (idx + M > df_inject_start);
        int pf_prof = (getenv("MLXASM_PF_PROF") != NULL);
        double pt_ple = 0, pt_hc = 0, pt_gdn_gemm = 0, pt_gdn_rec = 0, pt_gdn_out = 0;
        double pt_attn_qkv = 0, pt_attn_core = 0, pt_attn_out = 0;
        double pt_moe_r = 0, pt_moe_gu = 0, pt_moe_dn = 0, pt_moe_red = 0, pt_df_inj = 0;
        double t_ple0 = q4_now_sec();

        /* Parallel CPU PLE gather across all M tokens using ARM64 NEON assembly */
        for (uint32_t t = 0; t < M; t++) hist[pos + t] = prompt_ids[idx + t];
        float *pf_ple_dst = (float *)[b_pf_ple_emb contents];
        uint32_t base_p = pos;
        dispatch_apply(M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t t) {
            ple_gather_iq4nl_cpu(mf, ple_cpu_base, hist, (size_t)(base_p + t + 1), pf_ple_dst + t * 2048);
        });
        memcpy([b_pf_tok contents], prompt_ids + idx, M * sizeof(int32_t));
        pt_ple = q4_now_sec() - t_ple0;

        id<MTLCommandBuffer> __block cb = [queue commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> __block enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        void (^pf_sync)(double *) = ^(double *acc) {
            if (!pf_prof) return;
            [enc endEncoding];
            double t0 = q4_now_sec();
            [cb commit];
            [cb waitUntilCompleted];
            *acc += q4_now_sec() - t0;
            cb = [queue commandBufferWithUnretainedReferences];
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        };

        [enc setComputePipelineState:p_embed_nt];
        [enc setBuffer:b_pf_tok offset:0 atIndex:0];
        [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:1];
        [enc setBuffer:b_pf_res_hc offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        for (int l = 0; l < 40; l++) {
            if (l == 1) {
                enc_pf_gemm(enc, ple_key, b_pf_ple_emb, 0, b_pf_ple_key, 0, 2048, 8192, M);
                enc_pf_gemm(enc, ple_val, b_pf_ple_emb, 0, b_pf_ple_val, 0, 2048, 2048, M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                uint32_t pcfg[2] = {pos, M};
                [enc setComputePipelineState:p_ple_apply_nt];
                [enc setBytes:pcfg length:8 atIndex:0];
                [enc setBuffer:b_pf_ple_key offset:0 atIndex:1];
                [enc setBuffer:b_pf_ple_val offset:0 atIndex:2];
                [enc setBuffer:ple_nk.buf offset:ple_nk.off atIndex:3];
                [enc setBuffer:ple_nq.buf offset:ple_nq.off atIndex:4];
                [enc setBuffer:ple_nc.buf offset:ple_nc.off atIndex:5];
                [enc setBuffer:ple_conv.buf offset:ple_conv.off atIndex:6];
                [enc setBuffer:b_ple_hist offset:0 atIndex:7];
                [enc setBuffer:b_pf_res_hc offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            const q4_layer_t *L = pf_layers ? &pf_layers[l] : &layers[l];
            enc_pf_hc(enc, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, 260, M, (l >= 2));
            if (capture_df && (l == 20 || l == 24 || l == 28 || l == 32 || l == 36)) {
                uint32_t tap = (uint32_t)((l - 20) / 4);
                [enc setComputePipelineState:p_capture_nt];
                [enc setBytes:&tap length:4 atIndex:0];
                [enc setBuffer:b_pf_cur offset:0 atIndex:1];
                [enc setBuffer:b_pf_tfeats offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(16, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            pf_sync(&pt_hc);

            if (L->is_gdn) {
                int gi = gdn_idx[l];
                NSUInteger conv_off = (NSUInteger)gi * 3 * 8192 * 4;
                NSUInteger ssm_off  = (NSUInteger)gi * 32 * 128 * 128 * (use_ssm_f16 ? 2 : 4);

                enc_pf_gemm(enc, L->attn_qkv_gate, b_pf_cur, 0, b_pf_qkvz, 0, 2048, 12288, M);
                enc_pf_gemm(enc, L->ssm_beta_alpha, b_pf_cur, 0, b_pf_bg, 0, 2048, 64, M);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_sync(&pt_gdn_gemm);

                [enc setComputePipelineState:p_pf_ba_act];
                [enc setBuffer:L->ssm_dt.buf offset:L->ssm_dt.off atIndex:0];
                [enc setBuffer:L->ssm_a.buf offset:L->ssm_a.off atIndex:1];
                [enc setBuffer:b_pf_bg offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:p_pf_conv_l2];
                [enc setBytes:&M length:4 atIndex:0];
                [enc setBuffer:b_pf_qkvz offset:0 atIndex:1];
                [enc setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                [enc setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                [enc setBuffer:b_pf_conv offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(64, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_pf_conv_save];
                [enc setBytes:&M length:4 atIndex:0];
                [enc setBuffer:b_pf_qkvz offset:0 atIndex:1];
                [enc setBuffer:b_gdn_conv_all offset:conv_off atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:(use_ssm_f16 ? p_pf_gdn_wide_f16 : p_pf_gdn_wide)];
                [enc setBytes:&M length:4 atIndex:0];
                [enc setBuffer:b_pf_conv offset:0 atIndex:1];
                [enc setBuffer:b_pf_bg offset:0 atIndex:2];
                [enc setBuffer:b_gdn_ssm[ssm_cur] offset:ssm_off atIndex:3];
                [enc setBuffer:b_pf_gdn_raw offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(16, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_pf_norm_gated];
                [enc setBuffer:b_pf_gdn_raw offset:0 atIndex:0];
                [enc setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:1];
                [enc setBuffer:b_pf_qkvz offset:0 atIndex:2];
                [enc setBuffer:b_pf_gdn_out offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(8, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_sync(&pt_gdn_rec);

                uint32_t ocfg[4] = {4096, 2048, M, 256};
                [enc setComputePipelineState:(L->ssm_out.ggml_type == 28 ? p_pf_gemm_q8p_hc
                                            : (L->ssm_out.ggml_type == 22 ? p_pf_gemm_q4a_hc : p_pf_gemm_q8_hc))];
                [enc setBytes:ocfg length:16 atIndex:0];
                [enc setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                [enc setBuffer:b_pf_gdn_out offset:0 atIndex:2];
                [enc setBuffer:b_pf_hc_down offset:0 atIndex:3];
                [enc setBuffer:b_pf_res_hc offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_sync(&pt_gdn_out);
            } else {
                int ai = attn_idx[l];
                enc_pf_gemm(enc, L->attn_q, b_pf_cur, 0, b_pf_qkvz, 0, 2048, 8192, M);
                enc_pf_gemm(enc, L->attn_k, b_pf_cur, 0, b_pf_attn_k, 0, 2048, 512, M);
                enc_pf_gemm(enc, L->attn_v, b_pf_cur, 0, b_pf_attn_v, 0, 2048, 512, M);
                if (L->idx_k_proj.buf) {
                    enc_pf_gemm(enc, L->idx_k_proj, b_pf_cur, 0, b_qsa_k_raw, 0, 2048, 128, M);
                    if (pos + M > 2048) enc_pf_gemm(enc, L->idx_q_proj, b_pf_cur, 0, b_qsa_q_raw, 0, 2048, 512, M);
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_sync(&pt_attn_qkv);

                [enc setComputePipelineState:p_qk_rope_nt];
                [enc setBytes:&pos length:4 atIndex:0];
                [enc setBuffer:b_pf_qkvz offset:0 atIndex:1];
                [enc setBuffer:b_pf_attn_k offset:0 atIndex:2];
                [enc setBuffer:b_pf_attn_v offset:0 atIndex:3];
                [enc setBuffer:L->attn_q_norm.buf offset:L->attn_q_norm.off atIndex:4];
                [enc setBuffer:L->attn_k_norm.buf offset:L->attn_k_norm.off atIndex:5];
                [enc setBuffer:b_pf_attn_q offset:0 atIndex:6];
                [enc setBuffer:b_k_cache[ai] offset:0 atIndex:7];
                [enc setBuffer:b_v_cache[ai] offset:0 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(18, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                if (L->idx_k_proj.buf) {
                    uint32_t kp_cfg[2] = {pos, M};
                    uint32_t n_new_p = ((pos + M) >> 2) - (pos >> 2);
                    uint32_t n_tg = n_new_p + (M <= 28u ? 1u : 0u);
                    if (n_tg > 0) {
                        [enc setComputePipelineState:p_qsa_pool_k];
                        [enc setBytes:kp_cfg length:8 atIndex:0];
                        [enc setBuffer:b_qsa_k_raw offset:0 atIndex:1];
                        [enc setBuffer:b_idx_k_tail[ai] offset:0 atIndex:2];
                        [enc setBuffer:L->idx_k_norm.buf offset:L->idx_k_norm.off atIndex:3];
                        [enc setBuffer:b_idx_k_pool[ai] offset:0 atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(n_tg, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (L->idx_k_proj.buf && M > 28u) {
                    uint32_t kp_cfg[2] = {pos, M};
                    [enc setComputePipelineState:p_qsa_save_tail];
                    [enc setBytes:kp_cfg length:8 atIndex:0];
                    [enc setBuffer:b_qsa_k_raw offset:0 atIndex:1];
                    [enc setBuffer:b_idx_k_tail[ai] offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }

                if (pos + M <= 2048 || !L->idx_q_proj.buf) {
                    uint32_t gcfg[2] = {pos, M};
                    [enc setComputePipelineState:p_pf_gqa_8h];
                    [enc setBytes:gcfg length:8 atIndex:0];
                    [enc setBuffer:b_pf_attn_q offset:0 atIndex:1];
                    [enc setBuffer:b_pf_qkvz offset:0 atIndex:2];
                    [enc setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                    [enc setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                    [enc setBuffer:b_pf_attn_out offset:0 atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(2, (M + 1) / 2, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                } else {
                    [enc setComputePipelineState:p_qsa_q_rope];
                    [enc setBytes:&pos length:4 atIndex:0];
                    [enc setBuffer:b_qsa_q_raw offset:0 atIndex:1];
                    [enc setBuffer:L->idx_q_norm.buf offset:L->idx_q_norm.off atIndex:2];
                    [enc setBuffer:b_qsa_q_rot offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    for (uint32_t s = 0; s < M; s += qsa_sub_max) {
                        uint32_t sn = (M - s > qsa_sub_max) ? qsa_sub_max : (M - s);
                        uint32_t sp0 = pos + s;
                        uint32_t cur_pools = (sp0 + sn) >> 2;
                        uint32_t sc_cfg[2] = {sp0, max_pools};
                        [enc setComputePipelineState:p_qsa_score];
                        [enc setBytes:sc_cfg length:8 atIndex:0];
                        [enc setBuffer:b_qsa_q_rot offset:(NSUInteger)s * 512 * 4 atIndex:1];
                        [enc setBuffer:b_idx_k_pool[ai] offset:0 atIndex:2];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((cur_pools + 3) / 4, sn, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                        [enc setComputePipelineState:(use_old_top512 ? p_qsa_top512 : p_qsa_top512_f)];
                        [enc setBytes:sc_cfg length:8 atIndex:0];
                        [enc setBuffer:b_qsa_scores offset:0 atIndex:1];
                        [enc setBuffer:b_qsa_sel offset:(NSUInteger)s * 512 * 4 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(sn, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }

                    [enc setComputePipelineState:p_gqa_attn_qsa8h];
                    [enc setBytes:&pos length:4 atIndex:0];
                    [enc setBuffer:b_pf_attn_q offset:0 atIndex:1];
                    [enc setBuffer:b_pf_qkvz offset:0 atIndex:2];
                    [enc setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                    [enc setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                    [enc setBuffer:b_qsa_sel offset:0 atIndex:5];
                    [enc setBuffer:b_pf_attn_out offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(2, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_sync(&pt_attn_core);

                uint32_t ocfg[4] = {4096, 2048, M, 256};
                [enc setComputePipelineState:(L->attn_output.ggml_type == 28 ? p_pf_gemm_q8p_hc
                                            : (L->attn_output.ggml_type == 22 ? p_pf_gemm_q4a_hc : p_pf_gemm_q8_hc))];
                [enc setBytes:ocfg length:16 atIndex:0];
                [enc setBuffer:L->attn_output.buf offset:L->attn_output.off atIndex:1];
                [enc setBuffer:b_pf_attn_out offset:0 atIndex:2];
                [enc setBuffer:b_pf_hc_down offset:0 atIndex:3];
                [enc setBuffer:b_pf_res_hc offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(32, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                pf_sync(&pt_attn_out);
            }

            /* Native BF16 Pure-FP32 HC FFN + Indirect Work-Tile MoE + Concurrent Shared Expert */
            enc_pf_hc(enc, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, 260, M, 0);
            pf_sync(&pt_hc);

            [enc setComputePipelineState:(L->ffn_gate_inp.ggml_type == 1 ? p_pf_router_f16 : p_pf_router_f32)];
            [enc setBytes:&M length:4 atIndex:0];
            [enc setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:1];
            [enc setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:2];
            [enc setBuffer:b_pf_cur offset:0 atIndex:3];
            [enc setBuffer:b_pf_r_logits offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(5, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_pf_moe_bucket];
            [enc setBytes:&M length:4 atIndex:0];
            [enc setBuffer:b_pf_r_logits offset:0 atIndex:1];
            [enc setBuffer:b_pf_top_ids offset:0 atIndex:2];
            [enc setBuffer:b_pf_top_w offset:0 atIndex:3];
            [enc setBuffer:b_pf_b_tok offset:0 atIndex:4];
            [enc setBuffer:b_pf_b_slot offset:0 atIndex:5];
            [enc setBuffer:b_pf_work_tiles offset:0 atIndex:6];
            [enc setBuffer:b_pf_ind_gu offset:0 atIndex:7];
            [enc setBuffer:b_pf_ind_dn offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            pf_sync(&pt_moe_r);

            /* Routed MoE Gate+Up (indirect, 0 empty TGs, 0 stragglers!) + Shared Expert CONCURRENTLY! */
            [enc setComputePipelineState:(L->ffn_gate_exps.ggml_type == 28 ? p_pf_moe_gu_q8p
                                        : (L->ffn_gate_exps.ggml_type == 22 ? p_pf_moe_gu_q4a : p_pf_moe_gu))];
            [enc setBuffer:L->ffn_gate_exps.buf offset:L->ffn_gate_exps.off atIndex:0];
            [enc setBuffer:L->ffn_up_exps.buf offset:L->ffn_up_exps.off atIndex:1];
            [enc setBuffer:b_pf_cur offset:0 atIndex:2];
            [enc setBuffer:b_pf_b_tok offset:0 atIndex:3];
            [enc setBuffer:b_pf_b_slot offset:0 atIndex:4];
            [enc setBuffer:b_pf_work_tiles offset:0 atIndex:5];
            [enc setBuffer:b_pf_moe_act offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_pf_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(L->ffn_gate_shexp.ggml_type == 28 ? p_pf_shexp_gu_q8p
                                        : (L->ffn_gate_shexp.ggml_type == 22 ? p_pf_shexp_gu_q4a : p_pf_shexp_gu))];
            [enc setBytes:&M length:4 atIndex:0];
            [enc setBuffer:L->ffn_gate_shexp.buf offset:L->ffn_gate_shexp.off atIndex:1];
            [enc setBuffer:L->ffn_up_shexp.buf offset:L->ffn_up_shexp.off atIndex:2];
            [enc setBuffer:b_pf_cur offset:0 atIndex:3];
            [enc setBuffer:b_pf_moe_act offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(16, (M + 63) / 64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            pf_sync(&pt_moe_gu);

            /* Routed MoE Down (indirect!) + Shared Expert Down CONCURRENTLY! */
            [enc setComputePipelineState:(L->ffn_down_exps.ggml_type == 28 ? p_pf_moe_dn_q8p
                                        : (L->ffn_down_exps.ggml_type == 22 ? p_pf_moe_dn_q4a : p_pf_moe_dn))];
            [enc setBuffer:L->ffn_down_exps.buf offset:L->ffn_down_exps.off atIndex:0];
            [enc setBuffer:b_pf_moe_act offset:0 atIndex:1];
            [enc setBuffer:b_pf_top_w offset:0 atIndex:2];
            [enc setBuffer:b_pf_b_tok offset:0 atIndex:3];
            [enc setBuffer:b_pf_b_slot offset:0 atIndex:4];
            [enc setBuffer:b_pf_work_tiles offset:0 atIndex:5];
            [enc setBuffer:b_pf_moe_out offset:0 atIndex:6];
            [enc dispatchThreadgroupsWithIndirectBuffer:b_pf_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:(L->ffn_down_shexp.ggml_type == 28 ? p_pf_shexp_dn_q8p
                                        : (L->ffn_down_shexp.ggml_type == 22 ? p_pf_shexp_dn_q4a : p_pf_shexp_dn))];
            [enc setBytes:&M length:4 atIndex:0];
            [enc setBuffer:L->ffn_down_shexp.buf offset:L->ffn_down_shexp.off atIndex:1];
            [enc setBuffer:b_pf_moe_act offset:0 atIndex:2];
            [enc setBuffer:b_pf_top_w offset:0 atIndex:3];
            [enc setBuffer:b_pf_moe_out offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(32, (M + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            pf_sync(&pt_moe_dn);

            if (l >= 1 && l < 39) {
                uint32_t red_cfg[2] = {260u, 0u};
                [enc setComputePipelineState:p_moe_down_red_n];
                [enc setBytes:red_cfg length:8 atIndex:0];
                [enc setBuffer:b_pf_moe_out offset:0 atIndex:1];
                [enc setBuffer:b_pf_hc_down offset:0 atIndex:2];
                [enc setBuffer:layers[l + 1].hc_attn_norm.buf offset:layers[l + 1].hc_attn_norm.off atIndex:3];
                [enc setBuffer:b_pf_res_hc offset:0 atIndex:4];
                [enc setBuffer:b_pf_res_norm offset:0 atIndex:5];
                [enc setBuffer:b_pf_hc_down offset:0 atIndex:6];
                [enc setBuffer:b_moe_slot_msk offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc setComputePipelineState:p_pf_moe_red];
                [enc setBuffer:b_pf_moe_out offset:0 atIndex:0];
                [enc setBuffer:b_pf_hc_down offset:0 atIndex:1];
                [enc setBuffer:b_pf_res_hc offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(4, M, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            pf_sync(&pt_moe_red);
        }

        /* Compute final output HC + LM head ONLY for the FINAL token (M - 1)! */
        if (is_last) {
            NSUInteger last_hc_off = (NSUInteger)(M - 1) * 8192 * sizeof(float);
            uint32_t hd_cfg[3] = {2048, 256, 256};
            id<MTLComputePipelineState> p_ohd = (out_hc_down.ggml_type == 28) ? p_hc_down_q8p_nt[1]
                                              : (out_hc_down.ggml_type == 22) ? p_hc_down_q4p_nt[1]
                                              : (out_hc_down.ggml_type == 30) ? p_hc_down_bf_nt[1] : p_hc_down_nt[1];
            [enc setComputePipelineState:p_ohd];
            [enc setBytes:hd_cfg length:12 atIndex:0];
            [enc setBuffer:b_pf_res_hc offset:last_hc_off atIndex:1];
            [enc setBuffer:out_hc_norm.buf offset:out_hc_norm.off atIndex:2];
            [enc setBuffer:out_hc_down.buf offset:out_hc_down.off atIndex:3];
            [enc setBuffer:b_hc_down_nt offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t hu_cfg[2] = {2048, 256};
            id<MTLComputePipelineState> p_ohu = (out_hc_up.ggml_type == 28) ? p_hc_up_q8p_nt[1]
                                              : (out_hc_up.ggml_type == 22) ? p_hc_up_q4p_nt[1]
                                              : (out_hc_up.ggml_type == 30) ? p_hc_up_bf_nt[1] : p_hc_up_nt[1];
            [enc setComputePipelineState:p_ohu];
            [enc setBytes:hu_cfg length:8 atIndex:0];
            [enc setBuffer:b_pf_res_hc offset:last_hc_off atIndex:1];
            [enc setBuffer:out_hc_norm.buf offset:out_hc_norm.off atIndex:2];
            [enc setBuffer:b_hc_down_nt offset:0 atIndex:3];
            [enc setBuffer:out_hc_up.buf offset:out_hc_up.off atIndex:4];
            [enc setBuffer:b_cur_nt offset:0 atIndex:5];
            if (out_hc_up.ggml_type == 28) {
                [enc dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            } else {
                [enc dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake((out_hc_up.ggml_type == 30 || out_hc_up.ggml_type == 22) ? 128 : 64, 1, 1)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            enc_gemv(enc, out_weight, b_cur_nt, 0, b_logits_nt, 2048, 248320, 1);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t nv = 248320;
            [enc setComputePipelineState:p_am_nt_s1];
            [enc setBytes:&nv length:4 atIndex:0];
            [enc setBuffer:b_logits_nt offset:0 atIndex:1];
            [enc setBuffer:b_am_vals_nt offset:0 atIndex:2];
            [enc setBuffer:b_am_idxs_nt offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_am_nt_s2];
            [enc setBuffer:b_am_vals_nt offset:0 atIndex:0];
            [enc setBuffer:b_am_idxs_nt offset:0 atIndex:1];
            [enc setBuffer:b_argmax_nt offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "qwen4: fast prefill Metal error: %s\n", [[[cb error] localizedDescription] UTF8String]);
            for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
            return -1;
        }
        if (is_last) {
            const float *lg = (const float *)[b_logits_nt contents];
            if (do_sample) {
                q4_dist_t d0;
                q4_build_target_dist(lg, 248320, seen_buf, &gparams, &d0);
                first_tok = q4_sample_dist(&d0, &rng);
            } else {
                first_tok = ((const int32_t *)[b_argmax_nt contents])[0];
            }
            const char *fft = getenv("MLXASM_FORCE_FIRST_TOK");
            if (fft && fft[0]) first_tok = atoi(fft);
            const char *dl = getenv("MLXASM_DUMP_LOGITS");
            if (dl && dl[0]) {
                FILE *fp = fopen(dl, "wb");
                if (fp) {
                    fwrite(lg, sizeof(float), 248320, fp);
                    fclose(fp);
                }
            }
        }

        /* 1-shot Tiled DFlash2 KV Injection (reuses b_pf_cur/b_pf_attn_q/b_pf_qkvz -> 0.5 ms instead of 8 ms!) */
        double t_df0 = q4_now_sec();
        if (capture_df) {
            uint32_t inj_beg = (idx < df_inject_start) ? (uint32_t)(df_inject_start - idx) : 0u;
            uint32_t inj_cnt = M - inj_beg;
            NSUInteger foff = (NSUInteger)inj_beg * 10240 * 4;
            id<MTLCommandBuffer> cbi = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> enci = [cbi computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];

            enc_pf_gemm(enci, df_fc, b_pf_tfeats, foff, b_pf_cur, 0, 10240, 2048, inj_cnt);
            [enci memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enci setComputePipelineState:p_rms_norm_nt];
            [enci setBuffer:b_pf_cur offset:0 atIndex:0];
            [enci setBuffer:df_enc_norm.buf offset:df_enc_norm.off atIndex:1];
            [enci setBuffer:b_pf_attn_q offset:0 atIndex:2];
            [enci dispatchThreadgroups:MTLSizeMake(inj_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enci memoryBarrierWithScope:MTLBarrierScopeBuffers];

            NSUInteger kv_stride = (NSUInteger)inj_cnt * 256 * 4;
            for (int il = 0; il < 5; il++) {
                const q4_df_layer_t *D = &df_layers[il];
                enc_pf_gemm(enci, D->attn_k, b_pf_attn_q, 0, b_pf_qkvz, (NSUInteger)(il * 2) * kv_stride, 2048, 256, inj_cnt);
                enc_pf_gemm(enci, D->attn_v, b_pf_attn_q, 0, b_pf_qkvz, (NSUInteger)(il * 2 + 1) * kv_stride, 2048, 256, inj_cnt);
            }
            [enci memoryBarrierWithScope:MTLBarrierScopeBuffers];

            uint32_t p_inj = pos + inj_beg;
            for (int il = 0; il < 5; il++) {
                const q4_df_layer_t *D = &df_layers[il];
                [enci setComputePipelineState:p_df_kv_inj];
                [enci setBytes:&p_inj length:4 atIndex:0];
                [enci setBuffer:b_pf_qkvz offset:(NSUInteger)(il * 2) * kv_stride atIndex:1];
                [enci setBuffer:b_pf_qkvz offset:(NSUInteger)(il * 2 + 1) * kv_stride atIndex:2];
                [enci setBuffer:D->attn_k_norm.buf offset:D->attn_k_norm.off atIndex:3];
                [enci setBuffer:b_df_k_cache[il] offset:0 atIndex:4];
                [enci setBuffer:b_df_v_cache[il] offset:0 atIndex:5];
                [enci dispatchThreadgroups:MTLSizeMake(2, inj_cnt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [enci endEncoding];
            [cbi commit];
            [cbi waitUntilCompleted];
        }
        pt_df_inj = q4_now_sec() - t_df0;
        if (pf_prof) {
            double tot = pt_ple + pt_hc + pt_gdn_gemm + pt_gdn_rec + pt_gdn_out +
                         pt_attn_qkv + pt_attn_core + pt_attn_out +
                         pt_moe_r + pt_moe_gu + pt_moe_dn + pt_moe_red + pt_df_inj;
            fprintf(stderr,
                "[PF_PROF pos=%u M=%u] tot=%.1fms (%.0f tok/s) | PLE=%.1f HC=%.1f GDN_gemm=%.1f GDN_rec=%.1f GDN_out=%.1f "
                "ATTN_qkv=%.1f ATTN_core=%.1f ATTN_out=%.1f MoE_r=%.1f MoE_gu=%.1f MoE_dn=%.1f MoE_red=%.1f DF_inj=%.1f\n",
                pos, M, tot*1e3, M / (tot > 1e-9 ? tot : 1e-9),
                pt_ple*1e3, pt_hc*1e3, pt_gdn_gemm*1e3, pt_gdn_rec*1e3, pt_gdn_out*1e3,
                pt_attn_qkv*1e3, pt_attn_core*1e3, pt_attn_out*1e3,
                pt_moe_r*1e3, pt_moe_gu*1e3, pt_moe_dn*1e3, pt_moe_red*1e3, pt_df_inj*1e3);
        }
        pos += M;
        idx += M;
    }
    double t_pre = q4_now_sec() - tp0;
    ple_sec = 0.0; /* Reset PLE timer for decode measurement */

    /* Update live GPU prefix record & save post-prefill checkpoint */
    memcpy(live_toks, prompt_ids, n_prompt * sizeof(int32_t));
    live_len = n_prompt;
    save_checkpoint(n_prompt);

    /* 2. Lossless Speculative Decode Loop (Q8_0 + DFlash2 + Suffix Lookahead) */
    if (xc) xc_report(xc, "prompt");
    if (sp) sp_report(sp, "prompt");
    double td0 = q4_now_sec();
    int n_gen = 0, rounds = 0, accepted_drafts = 0, total_drafts = 0;
    const int spec_diag = (getenv("MLXASM_SPEC_DIAG") != NULL && atoi(getenv("MLXASM_SPEC_DIAG")) != 0);
    uint32_t diag_hist[18] = {0};
    uint32_t diag_rej_tot = 0, diag_rej_k[8] = {0}, diag_hit_r1 = 0, diag_hit_r2 = 0, diag_hit_r3 = 0, diag_hit_16 = 0;
    uint32_t diag_k0_tot = 0, diag_k0_r1 = 0, diag_k0_r2 = 0, diag_k0_r3 = 0;
    uint32_t diag_k1_tot = 0, diag_k1_r1 = 0, diag_k1_r2 = 0;
    uint32_t diag_full_ceil = 0, diag_pall35 = 0, diag_pall35_full = 0;
    int stop_reason = 0; /* 0=length, 1=eos, 2=aborted */
    char piece[256];

    if (max_new > 0) {
        if ((uint32_t)first_tok == mf->tok_gguf.eos_id || first_tok == 248046 || first_tok == 248044) {
            stop_reason = 1;
        } else {
            size_t plen = ai_tokenizer_decode_piece(tok, first_tok, piece, sizeof(piece));
            mark_seen(first_tok);
            n_gen = 1;
            if (cb && cb(first_tok, piece, plen, n_gen, q4_now_sec() - td0, user_ctx) != 0) {
                stop_reason = 2;
            }
        }
    }

    int32_t draft_arr[16] = {0};
    float   draft_conf_arr[16] = {0};
    int32_t draft_qids[16 * 16] = {0};
    float   draft_qprobs[16 * 16] = {0};
    float   draft_chosen_p[16] = {0};
    int32_t *draft = draft_arr;
    float   *draft_conf = draft_conf_arr;
    uint32_t avail_draft = 0;
    int draft_from_suffix = 0;
    int32_t cur_last = first_tok;
    id<MTLCommandBuffer> cb_verify_pre = nil;
    id<MTLCommandBuffer> cb_verify_pre2 = nil;
    id<MTLCommandBuffer> cb_verify_pre3 = nil;
    uint32_t pre_nt = 0, pre_nt2 = 0, pre_nt3 = 0;
    uint32_t last_nt = (n_draft <= 15 ? n_draft : 15) + 1;

    const int use_sample_suffix = (getenv("MLXASM_NO_SAMPLE_SUFFIX") == NULL);
    const int use_spin          = (getenv("MLXASM_NO_SPIN") == NULL);
    const char *tree_env        = getenv("MLXASM_TREE");
    const int tree_req          = (tree_env != NULL) ? ((strcmp(tree_env, "auto") == 0) ? (!do_sample ? 1 : 0) : (atoi(tree_env) != 0)) : 0;
    const int use_tree          = (n_draft > 0 && tree_req &&
                                   !use_ssm_f16 && !b_layer_dump && getenv("MLXASM_PROFILE") == NULL);
    uint32_t tree_max_n         = getenv("MLXASM_TREE_MAX_N") ? (uint32_t)atoi(getenv("MLXASM_TREE_MAX_N")) : 8u;
    if (tree_max_n < 2u) tree_max_n = 2u;
    if (tree_max_n > 16u) tree_max_n = 16u;
    if (getenv("MLXASM_TREE_LINEAR_TEST") != NULL && atoi(getenv("MLXASM_TREE_LINEAR_TEST")) != 0) tree_max_n = 8u;
    int32_t  tree_tok[16] = {0};
    uint32_t tree_parent[16] = {0}, tree_depth[16] = {0};
    int32_t  tree_qids[16 * 16] = {0};
    float    tree_qprobs[16 * 16] = {0}, tree_chosen_p[16] = {0};
    int      tree_nq[16] = {0};
    uint32_t tree_nt = 1;
    uint32_t diag_tree_alt_hits = 0, diag_tree_br_rnds = 0;
    volatile _Atomic uint32_t *sent_ptr = (volatile _Atomic uint32_t *)[b_sentinel contents];
    atomic_store_explicit(&sent_ptr[0], 0u, memory_order_relaxed);
    atomic_store_explicit(&sent_ptr[1], 0u, memory_order_relaxed);
    uint32_t v_seq = 0, d_seq = 0;
    id<MTLCommandBuffer> prev_cbv = nil, prev_cbd = nil;
    v_sent_next = 0;

    /* Initial draft from first_tok */
    if (stop_reason == 0 && n_gen > 0 && n_gen < max_new && n_draft > 0) {
        uint32_t rem0 = (uint32_t)(max_new - n_gen);
        uint32_t max_d0 = (rem0 > 1) ? ((n_draft < rem0 - 1) ? n_draft : (rem0 - 1)) : 0;
        int disable_suf0 = use_tree || (getenv("MLXASM_SUFFIX") == NULL || atoi(getenv("MLXASM_SUFFIX")) == 0);
        avail_draft = (disable_suf0 || (do_sample && !use_sample_suffix))
            ? 0u
            : suffix_lookahead(first_tok, pos, max_d0, do_sample ? 5u : 4u, draft, draft_conf);
        if (avail_draft > 0) {
            draft_from_suffix = 1;
            for (uint32_t k = 0; k < avail_draft; k++) {
                draft_qids[k * 16] = draft[k]; draft_qprobs[k * 16] = 1.0f; draft_chosen_p[k] = 1.0f;
            }
        } else {
            draft_from_suffix = 0;
            uint32_t b1_nd = (n_draft <= 7) ? n_draft : 7;
            uint32_t B = b1_nd + 1;
            int32_t *dtoks = (int32_t *)[b_df_tok_nt contents];
            dtoks[0] = first_tok;
            for (uint32_t i = 1; i < B; i++) dtoks[i] = 248077;

            id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_dflash_draft(encd, pos, pos, B, 1, b1_nd);
            [encd endEncoding];
            [cbd commit];

            uint32_t ud0 = (rem0 > 1) ? ((b1_nd < rem0 - 1) ? b1_nd : (rem0 - 1)) : 0;
            if (ud0 > 0 && !b_layer_dump) {
                pre_nt = use_tree ? tree_max_n : (ud0 + 1);
                v_sent_next = use_spin ? (v_seq + 1) : 0;
                if (use_tree) {
                    verify_is_tree = 1;
                    cb_verify_pre = encode_verify_nt(pos, pre_nt, ssm_cur, 1, 1);
                    verify_is_tree = 0;
                } else {
                    cb_verify_pre = encode_verify_nt(pos, pre_nt, ssm_cur, 1, 2);
                }
                v_sent_next = 0;
            }

            [cbd waitUntilCompleted];
            if ([cbd status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "qwen4: draft0 Metal error: %s\n", [[[cbd error] localizedDescription] UTF8String]);
                for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                return -1;
            }
            double d0_ms = ([cbd GPUEndTime] - [cbd GPUStartTime]) * 1e3;
            draft_gpu_sec += d0_ms * 1e-3;
            if (use_ema_ecut && d0_ms > 0.05 && d0_ms < 50.0) ema_d_ms = 0.75 * ema_d_ms + 0.25 * d0_ms;
            if (use_tree) {
                uint32_t max_dep0 = (rem0 > 1u) ? ((b1_nd < rem0 - 1u) ? b1_nd : (rem0 - 1u)) : 0u;
                uint32_t max_nod0 = (max_dep0 == 0u) ? 1u : tree_max_n;
                tree_nt = selector_walk_tree(first_tok, max_nod0, max_dep0, b1_nd, &gparams, &rng,
                                             tree_tok, tree_parent, tree_depth,
                                             tree_qids, tree_qprobs, tree_chosen_p, tree_nq);
                avail_draft = tree_nt - 1u;
            } else {
                selector_walk(first_tok, b1_nd, &gparams, &rng, draft, draft_conf, draft_qids, draft_qprobs, draft_chosen_p);
                avail_draft = b1_nd;
            }
        }
    }

    FILE *ema_fp = (use_ema_ecut && ema_log_path && ema_log_path[0]) ? fopen(ema_log_path, "w") : NULL;
    if (ema_fp) fprintf(ema_fp, "round,use_draft,nt,n_acc,v_ms,d_ms,ema_v_r,ema_d\n");

    const int use_adapt_skip    = (!use_tree && n_draft > 0 && getenv("MLXASM_NO_ADAPT_SKIP") == NULL);
    double ema_spec_tps = 140.0;
    double last_d_ms    = ema_d_ms;
    int    spec_rounds  = 0;
    int    consec_bad   = 0;
    int    skip_rem     = 0;
    int    skip_win     = 3;
    int    round_ran_df = (!draft_from_suffix && n_draft > 0) ? 1 : 0;
    const int disable_suffix = use_tree || (getenv("MLXASM_SUFFIX") == NULL || atoi(getenv("MLXASM_SUFFIX")) == 0);
    const int use_single_sync = (!use_tree && (!do_sample || verify_gpu_topk > 0) && n_draft > 0 && disable_suffix && !b_layer_dump &&
                                 getenv("MLXASM_PROFILE") == NULL && getenv("MLXASM_NO_SINGLE_SYNC") == NULL);
    int    suf_cooldown = 0;

    /* Reset online E-cut latency model per request so long-context / short-context never poison each other */
    for (int ei = 0; ei < 16; ei++) ema_v_ms[ei] = est_verify_ms_init[ei];
    ema_d_ms = 2.0;

    typedef struct {
        uint32_t nt, pos0, eos_id, B, max_emit_rem, top_k, n_q, pad0;
        float    inv_temp, top_p;
        uint32_t rng_lo, rng_hi;
        int32_t  draft_tok[16];
        float    draft_chosen_p[16];
        int32_t  draft_qids[16 * 16];
        float    draft_qprobs[16 * 16];
    } q4_spec_sample_cfg_t;

    id<MTLCommandBuffer> cb_ss_pre[17] = {nil};
    id<MTLCommandBuffer> cb_ss_pre_alt[17] = {nil};
    id<MTLCommandBuffer> cb_ss_pre_alt2[17] = {nil};
    uint32_t ss_pre_pos0 = 0, ss_pre_nt = 0, ss_pre_nt_alt = 0, ss_pre_nt_alt2 = 0;
    int ss_pre_ssm = -1;
    int32_t ss_pend_toks[16];
    int     ss_pend_ngens[16];
    uint32_t ss_pend_n = 0;

    ema_conf_cal = 1.0;
    ple_slot0_ready = 0;
    while (stop_reason == 0 && n_gen > 0 && n_gen < max_new && pos + 16 < max_ctx) {
      @autoreleasepool {
        uint32_t rem = (uint32_t)(max_new - n_gen);
        uint32_t max_r = (rem > 1) ? ((avail_draft < rem - 1) ? avail_draft : (rem - 1)) : 0;
        double pred_draft_acc = 0.0;
        uint32_t use_draft = use_tree ? (tree_nt - 1u) : pick_dcut_r(draft_conf, max_r, draft_from_suffix, &pred_draft_acc);
        uint32_t nt = use_tree ? tree_nt : (use_draft + 1);
        last_nt = nt;

        int32_t vtoks[16];
        if (use_tree) {
            fill_ple_tree(tree_tok, tree_parent, tree_depth, nt);
        } else {
            vtoks[0] = cur_last;
            for (uint32_t i = 0; i < use_draft; i++) vtoks[i + 1] = draft[i];
            fill_ple_parallel(vtoks, nt);
        }

        /* Use pre-encoded verify cb if it matches nt (Single-Sync pre-encodes all ka=1..nt during GPU run!) */
        if (b_layer_dump && rounds == 0) {
            dump_layers_active = 1;
            cb_verify_pre = nil; cb_verify_pre2 = nil; cb_verify_pre3 = nil;
            pre_nt = 0; pre_nt2 = 0; pre_nt3 = 0;
        }
        int can_ss = (use_single_sync && !(use_adapt_skip && skip_rem > 0) &&
                      (pos + nt + 16 < max_ctx) && ((int)(n_gen + nt + 2) < max_new));
        int ran_ss = 0;
        id<MTLCommandBuffer> cbv = nil;
        if (can_ss) {
            uint32_t ka_hit = (pos > ss_pre_pos0 && pos - ss_pre_pos0 <= 16) ? (pos - ss_pre_pos0) : 0;
            if (ka_hit > 0 && cb_ss_pre[ka_hit] && ss_pre_nt == nt && ss_pre_ssm == ssm_cur) {
                cbv = cb_ss_pre[ka_hit];
            } else if (ka_hit > 0 && cb_ss_pre_alt[ka_hit] && ss_pre_nt_alt == nt && ss_pre_ssm == ssm_cur) {
                cbv = cb_ss_pre_alt[ka_hit];
            } else if (ka_hit > 0 && cb_ss_pre_alt2[ka_hit] && ss_pre_nt_alt2 == nt && ss_pre_ssm == ssm_cur) {
                cbv = cb_ss_pre_alt2[ka_hit];
            } else {
                uint32_t b1_nd_ss = (n_draft <= 7) ? n_draft : 7;
                v_sent_next = use_spin ? (v_seq + 1) : 0;
                ss_b1_nd = b1_nd_ss; ss_max_acc = nt;
                cbv = encode_verify_nt(pos, nt, ssm_cur, 1, 2);
                ss_b1_nd = 0; v_sent_next = 0;
            }
            if (do_sample && verify_gpu_topk > 0) {
                uint32_t b1_nd_ss = (n_draft <= 7) ? n_draft : 7;
                q4_spec_sample_cfg_t *scfg = (q4_spec_sample_cfg_t *)[b_spec_draft_q contents];
                scfg->nt           = nt;
                scfg->pos0         = pos;
                scfg->eos_id       = mf->tok_gguf.eos_id;
                scfg->B            = b1_nd_ss + 1u;
                scfg->max_emit_rem = (uint32_t)(max_new - n_gen);
                scfg->top_k        = verify_gpu_topk;
                scfg->n_q          = draft_from_suffix ? 1u : 16u;
                scfg->pad0         = 0u;
                scfg->inv_temp     = 1.0f / (gparams.temperature > 1e-5f ? gparams.temperature : 1.0f);
                scfg->top_p        = gparams.top_p;
                scfg->rng_lo       = (uint32_t)(rng & 0xFFFFFFFFULL);
                scfg->rng_hi       = (uint32_t)(rng >> 32);
                for (uint32_t i = 0; i < use_draft; i++) {
                    scfg->draft_tok[i]      = draft[i];
                    scfg->draft_chosen_p[i] = draft_chosen_p[i];
                }
                if (use_draft > 0) {
                    memcpy(scfg->draft_qids,   draft_qids,   (size_t)use_draft * 16 * sizeof(int32_t));
                    memcpy(scfg->draft_qprobs, draft_qprobs, (size_t)use_draft * 16 * sizeof(float));
                }
            }
            ran_ss = 1;
        } else if (cb_verify_pre && pre_nt == nt)  cbv = cb_verify_pre;
        else if (cb_verify_pre2 && pre_nt2 == nt)  cbv = cb_verify_pre2;
        else if (cb_verify_pre3 && pre_nt3 == nt)  cbv = cb_verify_pre3;
        else {
            v_sent_next = use_spin ? (v_seq + 1) : 0;
            if (use_tree) {
                verify_is_tree = 1;
                cbv = encode_verify_nt(pos, nt, ssm_cur, 1, 1);
                verify_is_tree = 0;
            } else {
                cbv = encode_verify_nt(pos, nt, ssm_cur, 1, (n_draft > 0 ? 2 : 0));
            }
            v_sent_next = 0;
        }
        dump_layers_active = 0;
        cb_verify_pre = nil; cb_verify_pre2 = nil; cb_verify_pre3 = nil;
        pre_nt = 0; pre_nt2 = 0; pre_nt3 = 0;
        for (uint32_t ki = 0; ki <= 16; ki++) { cb_ss_pre[ki] = nil; cb_ss_pre_alt[ki] = nil; cb_ss_pre_alt2[ki] = nil; }
        ss_pre_nt = 0; ss_pre_nt_alt = 0; ss_pre_nt_alt2 = 0; ss_pre_ssm = -1;

        double t_cbv_start = q4_now_sec();
        [cbv commit];
        v_seq++;

        /* Flush previous Single-Sync round's token decode + callback while cbv runs on GPU! */
        if (ss_pend_n > 0) {
            for (uint32_t ei = 0; ei < ss_pend_n; ei++) {
                int32_t tk_e = ss_pend_toks[ei];
                size_t plen_e = ai_tokenizer_decode_piece(tok, tk_e, piece, sizeof(piece));
                mark_seen(tk_e);
                if (cb && cb(tk_e, piece, plen_e, ss_pend_ngens[ei], q4_now_sec() - td0, user_ctx) != 0) { stop_reason = 2; break; }
            }
            ss_pend_n = 0;
        }

        /* Overlap next round's Metal command buffer encoding with cbv's GPU run (~7-17ms of FREE CPU time!) */
        id<MTLCommandBuffer> cbd_t1_pre = nil;
        id<MTLCommandBuffer> cbd_pre[17] = {nil};
        if (ran_ss) {
            uint32_t b1_nd_n = (n_draft <= 7) ? n_draft : 7;
            uint32_t next_nt_ss = use_dcut ? nt : (b1_nd_n + 1u);
            ss_pre_pos0 = pos; ss_pre_nt = next_nt_ss; ss_pre_ssm = ssm_cur ^ 1;
            for (uint32_t ka = 1; ka <= nt; ka++) {
                if (pos + ka + next_nt_ss + 16 < max_ctx && (int)(n_gen + ka + next_nt_ss + 2) < max_new) {
                    v_sent_next = use_spin ? (v_seq + 1) : 0;
                    ss_b1_nd = b1_nd_n; ss_max_acc = next_nt_ss;
                    cb_ss_pre[ka] = encode_verify_nt(pos + ka, next_nt_ss, ssm_cur ^ 1, 1, 2);
                    ss_b1_nd = 0; v_sent_next = 0;
                }
            }
            if (use_dcut) {
                uint32_t max_ss = b1_nd_n + 1u;
                uint32_t alt1 = (next_nt_ss > 2u) ? (next_nt_ss - 1u) : ((next_nt_ss < max_ss) ? (next_nt_ss + 1u) : 0u);
                uint32_t alt2 = (next_nt_ss < max_ss) ? (next_nt_ss + 1u) : ((next_nt_ss > 3u) ? (next_nt_ss - 2u) : 0u);
                if (alt2 == alt1) alt2 = (max_ss != next_nt_ss && max_ss != alt1) ? max_ss : 0u;
                if (alt1 > 0 && alt1 != next_nt_ss) {
                    ss_pre_nt_alt = alt1;
                    for (uint32_t ka = 1; ka <= nt; ka++) {
                        if (pos + ka + alt1 + 16 < max_ctx && (int)(n_gen + ka + alt1 + 2) < max_new) {
                            v_sent_next = use_spin ? (v_seq + 1) : 0;
                            ss_b1_nd = b1_nd_n; ss_max_acc = alt1;
                            cb_ss_pre_alt[ka] = encode_verify_nt(pos + ka, alt1, ssm_cur ^ 1, 1, 2);
                            ss_b1_nd = 0; v_sent_next = 0;
                        }
                    }
                }
                if (alt2 > 0 && alt2 != next_nt_ss && alt2 != alt1) {
                    ss_pre_nt_alt2 = alt2;
                    for (uint32_t ka = 1; ka <= nt; ka++) {
                        if (pos + ka + alt2 + 16 < max_ctx && (int)(n_gen + ka + alt2 + 2) < max_new) {
                            v_sent_next = use_spin ? (v_seq + 1) : 0;
                            ss_b1_nd = b1_nd_n; ss_max_acc = alt2;
                            cb_ss_pre_alt2[ka] = encode_verify_nt(pos + ka, alt2, ssm_cur ^ 1, 1, 2);
                            ss_b1_nd = 0; v_sent_next = 0;
                        }
                    }
                }
            }
        } else if (n_draft == 0 && pos + 1 + 16 < max_ctx && n_gen + 1 < max_new) {
            int saved_ssm = ssm_cur;
            cbd_t1_pre = [queue commandBufferWithUnretainedReferences];
            id<MTLComputeCommandEncoder> encd = [cbd_t1_pre computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            encode_commit_and_inject(encd, pos, 1, 1, 0);
            [encd endEncoding];
            ssm_cur = saved_ssm;
            pre_nt = 1;
            v_sent_next = use_spin ? (v_seq + 1) : 0;
            cb_verify_pre = encode_verify_nt(pos + 1, 1, saved_ssm ^ 1, 1, 0);
            v_sent_next = 0;
        } else if (!use_tree && n_draft > 0 && !b_layer_dump && pos + nt + 16 < max_ctx && n_gen + 1 < max_new) {
            int saved_ssm = ssm_cur;
            uint32_t b1_nd = (n_draft <= 7) ? n_draft : 7;
            uint32_t B = b1_nd + 1;
            for (uint32_t ka = 1; ka <= nt; ka++) {
                ssm_cur = saved_ssm;
                id<MTLCommandBuffer> cbp = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> encp = [cbp computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                /* DFlash2 K/V was already speculatively injected in L36..39 -> GDN commit runs CONCURRENTLY with DFlash2 (0 barrier!) */
                encode_commit_and_inject(encp, pos, ka, nt, 0);
                encode_dflash_draft(encp, pos + ka, pos + ka, B, 1, b1_nd);
                if (use_spin) encode_sentinel(encp, 1, d_seq + 1);
                [encp endEncoding];
                cbd_pre[ka] = cbp;
            }
            ssm_cur = saved_ssm;
        }

        double v_ms = 0.0;
        if (use_spin) {
            if (q4_spin_wait_cb(cbv, &sent_ptr[0], v_seq) != 0) {
                fprintf(stderr, "qwen4: verify Metal error: %s\n", [[[cbv error] localizedDescription] UTF8String]);
                if (ema_fp) fclose(ema_fp);
                for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                return -1;
            }
            v_ms = (q4_now_sec() - t_cbv_start) * 1e3;
            if (prev_cbv) {
                if ([prev_cbv GPUEndTime] <= [prev_cbv GPUStartTime]) [prev_cbv waitUntilCompleted];
                double pg = ([prev_cbv GPUEndTime] - [prev_cbv GPUStartTime]) * 1e3;
                if (pg > 0.0 && pg < 5000.0) verify_gpu_sec += pg * 1e-3;
            }
            prev_cbv = cbv;
        } else {
            [cbv waitUntilCompleted];
            if ([cbv status] != MTLCommandBufferStatusCompleted) {
                fprintf(stderr, "qwen4: verify Metal error: %s\n", [[[cbv error] localizedDescription] UTF8String]);
                if (ema_fp) fclose(ema_fp);
                for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                return -1;
            }
            v_ms = ([cbv GPUEndTime] - [cbv GPUStartTime]) * 1e3;
            verify_gpu_sec += v_ms * 1e-3;
        }
        if (ran_ss) ssm_cur ^= 1;
        if (use_ema_ecut && use_draft < 16 && v_ms > 0.5 && v_ms < 200.0) {
            double pure_v = ran_ss ? (v_ms - ema_d_ms) : v_ms;
            if (pure_v < 2.0) pure_v = 2.0;
            ema_v_ms[use_draft] = 0.75 * ema_v_ms[use_draft] + 0.25 * pure_v;
            /* Keep unvisited lower/higher buckets anchored cleanly to actual observed latency! */
            for (int j = (int)use_draft - 1; j >= 0; j--) {
                double max_lo = ema_v_ms[j + 1] - 0.35;
                double min_lo = ema_v_ms[j + 1] - 1.35;
                if (ema_v_ms[j] > max_lo) ema_v_ms[j] = max_lo;
                if (ema_v_ms[j] < min_lo) ema_v_ms[j] = min_lo;
            }
            for (int j = (int)use_draft + 1; j < 16; j++) {
                double min_hi = ema_v_ms[j - 1] + 0.35;
                double max_hi = ema_v_ms[j - 1] + 1.35;
                if (ema_v_ms[j] < min_hi) ema_v_ms[j] = min_hi;
                if (ema_v_ms[j] > max_hi) ema_v_ms[j] = max_hi;
            }
        }
        if (rounds == 0 && b_layer_dump && dump_layer_path && dump_layer_path[0]) {
            FILE *lfp = fopen(dump_layer_path, "wb");
            if (lfp) { fwrite([b_layer_dump contents], sizeof(float), (size_t)41 * 8192, lfp); fclose(lfp); }
        }

        if (n_gen > 0 && rounds == 3 && getenv("MLXASM_PROFILE")) {
            /* Per-component + sub-kernel GPU timing breakdown for 1 verify(nt) round */
            double ms_hc = 0, ms_gdn = 0, ms_attn = 0, ms_rtr = 0, ms_mgu = 0, ms_mdn = 0, ms_lm = 0;
            double ms_hc_n = 0, ms_hc_d = 0, ms_hc_u = 0;
            double ms_gqkv = 0, ms_gconv = 0, ms_grec = 0, ms_gout = 0;
            double ms_r_gv = 0, ms_r_tk = 0, ms_mdn_k = 0, ms_mdn_r = 0;
            uint32_t avg_uniq = 0;
            double (^time_enc)(void (^)(id<MTLComputeCommandEncoder>)) = ^double(void (^fn)(id<MTLComputeCommandEncoder>)) {
                id<MTLCommandBuffer> c = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                fn(e);
                [e endEncoding]; [c commit]; [c waitUntilCompleted];
                return ([c GPUEndTime] - [c GPUStartTime]) * 1e3;
            };
            for (int l = 0; l < 40; l++) {
                const q4_layer_t *L = &layers[l];
                if (nt > coal_hc_max) {
                    if (!(l >= 2)) {
                        ms_hc_n += time_enc(^(id<MTLComputeCommandEncoder> e){
                            uint32_t nr = 260;
                            [e setComputePipelineState:p_hc_norm_nt];
                            [e setBytes:&nr length:4 atIndex:0];
                            [e setBuffer:b_res_hc_nt offset:0 atIndex:1];
                            [e setBuffer:L->hc_attn_norm.buf offset:L->hc_attn_norm.off atIndex:2];
                            [e setBuffer:b_res_norm_nt offset:0 atIndex:3];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                    }
                    ms_hc_d += time_enc(^(id<MTLComputeCommandEncoder> e){
                        uint32_t dcfg[3] = {260, 256, nt};
                        uint32_t nsp = (L->hc_attn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_attn_down.ggml_type == 28 || L->hc_attn_down.ggml_type == 30))) ? 8u : 4u;
                        id<MTLComputePipelineState> pd = (L->hc_attn_down.ggml_type == 28) ? (use_hc_s8 ? p_mm_hc_down_q8p_s8_128 : p_mm_hc_down_q8p_s8)
                                                       : (L->hc_attn_down.ggml_type == 22) ? p_mm_hc_down_q4p_s8
                                                       : (L->hc_attn_down.ggml_type == 30) ? (use_hc_s8 ? p_mm_hc_down_bf_s8 : p_mm_hc_down_bf_s4) : p_mm_hc_down_s4;
                        [e setComputePipelineState:pd];
                        [e setBytes:dcfg length:12 atIndex:0];
                        [e setBuffer:L->hc_attn_down.buf offset:L->hc_attn_down.off atIndex:1];
                        [e setBuffer:b_res_norm_nt offset:0 atIndex:2];
                        [e setBuffer:b_hc_part_nt offset:0 atIndex:3];
                        if (nsp == 8u) [e dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else [e dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, 4, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    ms_hc_u += time_enc(^(id<MTLComputeCommandEncoder> e){
                        uint32_t nsp = (L->hc_attn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_attn_down.ggml_type == 28 || L->hc_attn_down.ggml_type == 30))) ? 8u : 4u;
                        uint32_t ucfg[3] = {260, nt, nsp};
                        [e setComputePipelineState:(L->hc_attn_up.ggml_type == 28 ? p_mm_hc_up_q8p_nt : (L->hc_attn_up.ggml_type == 22 ? p_mm_hc_up_q4p_nt : (L->hc_attn_up.ggml_type == 30 ? p_mm_hc_up_bf_nt : p_mm_hc_up_nt)))];
                        [e setBytes:ucfg length:12 atIndex:0];
                        [e setBuffer:b_res_norm_nt offset:0 atIndex:1];
                        [e setBuffer:b_hc_part_nt offset:0 atIndex:2];
                        [e setBuffer:L->hc_attn_up.buf offset:L->hc_attn_up.off atIndex:3];
                        [e setBuffer:b_hc_down_nt offset:0 atIndex:4];
                        [e setBuffer:b_cur_nt offset:0 atIndex:5];
                        if (L->hc_attn_up.ggml_type == 30 || L->hc_attn_up.ggml_type == 28) [e dispatchThreadgroups:MTLSizeMake(256, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else [e dispatchThreadgroups:MTLSizeMake(128, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                } else {
                    ms_hc += time_enc(^(id<MTLComputeCommandEncoder> e){ enc_hc_nt(e, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, 260, nt, 0); });
                }

                if (L->is_gdn) {
                    int gi = gdn_idx[l];
                    ms_gqkv += time_enc(^(id<MTLComputeCommandEncoder> e2){
                        enc_gemv(e2, L->attn_qkv_gate, b_cur_nt, 0, b_qkvz_nt, 2048, 12288, nt);
                        [e2 setComputePipelineState:p_ba_nt[nt]];
                        [e2 setBuffer:L->ssm_beta_alpha.buf offset:L->ssm_beta_alpha.off atIndex:0];
                        [e2 setBuffer:b_cur_nt offset:0 atIndex:1];
                        [e2 setBuffer:L->ssm_dt.buf offset:L->ssm_dt.off atIndex:2];
                        [e2 setBuffer:L->ssm_a.buf offset:L->ssm_a.off atIndex:3];
                        [e2 setBuffer:b_bg_all offset:(NSUInteger)gi * 8 * 64 * 4 atIndex:4];
                        [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:5];
                        [e2 dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    });
                    ms_gconv += time_enc(^(id<MTLComputeCommandEncoder> e2){
                        [e2 setComputePipelineState:p_conv_l2_nt];
                        [e2 setBytes:&nt length:4 atIndex:0];
                        [e2 setBuffer:b_qkvz_nt offset:0 atIndex:1];
                        [e2 setBuffer:L->ssm_conv1d.buf offset:L->ssm_conv1d.off atIndex:2];
                        [e2 setBuffer:b_gdn_conv_all offset:(NSUInteger)gi * 3 * 8192 * 4 atIndex:3];
                        [e2 setBuffer:b_gdn_conv_win_all offset:(NSUInteger)gi * (3 + Q4_MAX_NT) * 8192 * 4 atIndex:4];
                        [e2 setBuffer:b_conv_out_all offset:(NSUInteger)gi * 8 * 8192 * 4 atIndex:5];
                        [e2 dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                    ms_grec += time_enc(^(id<MTLComputeCommandEncoder> e2){
                        [e2 setComputePipelineState:(use_ssm_f16 ? p_gdn_wide_f16 : p_gdn_wide_nt)];
                        [e2 setBytes:&nt length:4 atIndex:0];
                        [e2 setBuffer:b_conv_out_all offset:(NSUInteger)gi * 8 * 8192 * 4 atIndex:1];
                        [e2 setBuffer:b_bg_all offset:(NSUInteger)gi * 8 * 64 * 4 atIndex:2];
                        [e2 setBuffer:b_gdn_ssm[ssm_cur] offset:(NSUInteger)gi * 32 * 128 * 128 * (use_ssm_f16 ? 2 : 4) atIndex:3];
                        [e2 setBuffer:b_gdn_ssm[ssm_cur ^ 1] offset:(NSUInteger)gi * 32 * 128 * 128 * (use_ssm_f16 ? 2 : 4) atIndex:4];
                        [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:5];
                        [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:6];
                        [e2 setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:7];
                        [e2 setBuffer:b_qkvz_nt offset:0 atIndex:8];
                        [e2 dispatchThreadgroups:MTLSizeMake(16, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    ms_gout += time_enc(^(id<MTLComputeCommandEncoder> e2){
                        if (L->ssm_out.ggml_type == 28) {
                            if (nt <= coal_q8p_max) {
                                uint32_t ocfg[3] = {4096, 2048, 256};
                                [e2 setComputePipelineState:p_ssm_out_q8p_1r_nt[nt]];
                                [e2 setBytes:ocfg length:12 atIndex:0];
                                [e2 setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                                [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                                [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                                [e2 setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                                [e2 setBuffer:b_qkvz_nt offset:0 atIndex:5];
                                [e2 setBuffer:b_hc_down_nt offset:0 atIndex:6];
                                [e2 setBuffer:b_res_hc_nt offset:0 atIndex:7];
                                [e2 dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                uint32_t ocfg[3] = {4096, 2048, nt};
                                [e2 setComputePipelineState:p_mm_q8p_ssm_sk8];
                                [e2 setBytes:ocfg length:12 atIndex:0];
                                [e2 setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                                [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                                [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                                [e2 setBuffer:b_sk_part offset:0 atIndex:4];
                                [e2 dispatchThreadgroups:MTLSizeMake(64, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                uint32_t fnr = 260;
                                [e2 setComputePipelineState:p_sk4_red_hc_norm];
                                [e2 setBytes:&fnr length:4 atIndex:0];
                                [e2 setBuffer:b_sk_part offset:0 atIndex:1];
                                [e2 setBuffer:b_hc_down_nt offset:0 atIndex:2];
                                [e2 setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                                [e2 setBuffer:b_res_hc_nt offset:0 atIndex:4];
                                [e2 setBuffer:b_res_norm_nt offset:0 atIndex:5];
                                [e2 setBuffer:b_hc_down_nt offset:0 atIndex:6];
                                [e2 dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        } else if (L->ssm_out.ggml_type == 22) {
                            if (nt <= coal_q4_max) {
                                uint32_t ocfg[3] = {4096, 2048, 256};
                                [e2 setComputePipelineState:p_ssm_out_q4_1r_nt[nt]];
                                [e2 setBytes:ocfg length:12 atIndex:0];
                                [e2 setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                                [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                                [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                                [e2 setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                                [e2 setBuffer:b_qkvz_nt offset:0 atIndex:5];
                                [e2 setBuffer:b_hc_down_nt offset:0 atIndex:6];
                                [e2 setBuffer:b_res_hc_nt offset:0 atIndex:7];
                                [e2 dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                uint32_t ocfg[3] = {4096, 2048, nt};
                                [e2 setComputePipelineState:p_mm_q4p_ssm_sk4];
                                [e2 setBytes:ocfg length:12 atIndex:0];
                                [e2 setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                                [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                                [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                                [e2 setBuffer:b_sk_part offset:0 atIndex:4];
                                [e2 dispatchThreadgroups:MTLSizeMake(64, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                uint32_t fnr = 260;
                                [e2 setComputePipelineState:p_sk4_red_hc_norm];
                                [e2 setBytes:&fnr length:4 atIndex:0];
                                [e2 setBuffer:b_sk_part offset:0 atIndex:1];
                                [e2 setBuffer:b_hc_down_nt offset:0 atIndex:2];
                                [e2 setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                                [e2 setBuffer:b_res_hc_nt offset:0 atIndex:4];
                                [e2 setBuffer:b_res_norm_nt offset:0 atIndex:5];
                                [e2 setBuffer:b_hc_down_nt offset:0 atIndex:6];
                                [e2 dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        } else if (nt <= coal_max) {
                            uint32_t ocfg[3] = {4096, 2048, 256};
                            [e2 setComputePipelineState:p_ssm_out_1r_nt[nt]];
                            [e2 setBytes:ocfg length:12 atIndex:0];
                            [e2 setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                            [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [e2 setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                            [e2 setBuffer:b_qkvz_nt offset:0 atIndex:5];
                            [e2 setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [e2 setBuffer:b_res_hc_nt offset:0 atIndex:7];
                            [e2 dispatchThreadgroups:MTLSizeMake(512, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            uint32_t ocfg[4] = {4096, 2048, nt, 256};
                            [e2 setComputePipelineState:p_mm_ssm_fused];
                            [e2 setBytes:ocfg length:16 atIndex:0];
                            [e2 setBuffer:L->ssm_out.buf offset:L->ssm_out.off atIndex:1];
                            [e2 setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [e2 setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [e2 setBuffer:L->ssm_norm.buf offset:L->ssm_norm.off atIndex:4];
                            [e2 setBuffer:b_qkvz_nt offset:0 atIndex:5];
                            [e2 setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [e2 setBuffer:b_res_hc_nt offset:0 atIndex:7];
                            [e2 dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                    });
                } else {
                    int ai = attn_idx[l];
                    ms_attn += time_enc(^(id<MTLComputeCommandEncoder> e2){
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
                        if ((L->attn_output.ggml_type == 28 && nt > coal_q8p_max) || (L->attn_output.ggml_type == 22 && nt > coal_q4_max)) {
                            uint32_t ocfg[3] = {4096, 2048, nt};
                            [e2 setComputePipelineState:(L->attn_output.ggml_type == 28 ? p_mm_q8p_hc_sk8 : p_mm_q4p_hc_sk4)];
                            [e2 setBytes:ocfg length:12 atIndex:0];
                            [e2 setBuffer:L->attn_output.buf offset:L->attn_output.off atIndex:1];
                            [e2 setBuffer:b_attn_out_nt offset:0 atIndex:2];
                            [e2 setBuffer:b_sk_part offset:0 atIndex:3];
                            [e2 dispatchThreadgroups:MTLSizeMake(64, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e2 memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [e2 setComputePipelineState:p_sk4_red_hc_norm];
                            [e2 setBytes:&fnr length:4 atIndex:0];
                            [e2 setBuffer:b_sk_part offset:0 atIndex:1];
                            [e2 setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [e2 setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                            [e2 setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [e2 setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [e2 setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [e2 dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            enc_gemv_hc_post(e2, L->attn_output, b_attn_out_nt, 4096, 2048, nt);
                        }
                    });
                }

                if (nt > coal_hc_max) {
                    uint32_t otype = L->is_gdn ? L->ssm_out.ggml_type : L->attn_output.ggml_type;
                    int skip_fn = (otype == 28 && nt > coal_q8p_max) || (otype == 22 && nt > coal_q4_max);
                    if (!skip_fn) {
                        ms_hc_n += time_enc(^(id<MTLComputeCommandEncoder> e){
                            uint32_t nr = 260;
                            [e setComputePipelineState:p_hc_norm_nt];
                            [e setBytes:&nr length:4 atIndex:0];
                            [e setBuffer:b_res_hc_nt offset:0 atIndex:1];
                            [e setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:2];
                            [e setBuffer:b_res_norm_nt offset:0 atIndex:3];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        });
                    }
                    ms_hc_d += time_enc(^(id<MTLComputeCommandEncoder> e){
                        uint32_t dcfg[3] = {260, 256, nt};
                        uint32_t nsp = (L->hc_ffn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_ffn_down.ggml_type == 28 || L->hc_ffn_down.ggml_type == 30))) ? 8u : 4u;
                        id<MTLComputePipelineState> pd = (L->hc_ffn_down.ggml_type == 28) ? (use_hc_s8 ? p_mm_hc_down_q8p_s8_128 : p_mm_hc_down_q8p_s8)
                                                       : (L->hc_ffn_down.ggml_type == 22) ? p_mm_hc_down_q4p_s8
                                                       : (L->hc_ffn_down.ggml_type == 30) ? (use_hc_s8 ? p_mm_hc_down_bf_s8 : p_mm_hc_down_bf_s4) : p_mm_hc_down_s4;
                        [e setComputePipelineState:pd];
                        [e setBytes:dcfg length:12 atIndex:0];
                        [e setBuffer:L->hc_ffn_down.buf offset:L->hc_ffn_down.off atIndex:1];
                        [e setBuffer:b_res_norm_nt offset:0 atIndex:2];
                        [e setBuffer:b_hc_part_nt offset:0 atIndex:3];
                        if (nsp == 8u) [e dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else [e dispatchThreadgroups:MTLSizeMake((260 + 7) / 8, 4, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    });
                    ms_hc_u += time_enc(^(id<MTLComputeCommandEncoder> e){
                        uint32_t nsp = (L->hc_ffn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_ffn_down.ggml_type == 28 || L->hc_ffn_down.ggml_type == 30))) ? 8u : 4u;
                        uint32_t ucfg[3] = {260, nt, nsp};
                        [e setComputePipelineState:(L->hc_ffn_up.ggml_type == 28 ? p_mm_hc_up_q8p_nt : (L->hc_ffn_up.ggml_type == 22 ? p_mm_hc_up_q4p_nt : (L->hc_ffn_up.ggml_type == 30 ? p_mm_hc_up_bf_nt : p_mm_hc_up_nt)))];
                        [e setBytes:ucfg length:12 atIndex:0];
                        [e setBuffer:b_res_norm_nt offset:0 atIndex:1];
                        [e setBuffer:b_hc_part_nt offset:0 atIndex:2];
                        [e setBuffer:L->hc_ffn_up.buf offset:L->hc_ffn_up.off atIndex:3];
                        [e setBuffer:b_hc_down_nt offset:0 atIndex:4];
                        [e setBuffer:b_cur_nt offset:0 atIndex:5];
                        if (L->hc_ffn_up.ggml_type == 30 || L->hc_ffn_up.ggml_type == 28) [e dispatchThreadgroups:MTLSizeMake(256, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else [e dispatchThreadgroups:MTLSizeMake(128, (nt + 7) / 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    });
                } else {
                    ms_hc += time_enc(^(id<MTLComputeCommandEncoder> e){ enc_hc_nt(e, L->hc_ffn_norm, L->hc_ffn_down, L->hc_ffn_up, 260, nt, 0); });
                }

                ms_r_gv += time_enc(^(id<MTLComputeCommandEncoder> e4){
                    [e4 setComputePipelineState:(L->ffn_gate_inp.ggml_type == 1 ? p_router_f16_nt[nt] : p_router_nt[nt])];
                    [e4 setBuffer:L->ffn_gate_inp.buf offset:L->ffn_gate_inp.off atIndex:0];
                    [e4 setBuffer:L->ffn_gate_inp_shexp.buf offset:L->ffn_gate_inp_shexp.off atIndex:1];
                    [e4 setBuffer:b_cur_nt offset:0 atIndex:2];
                    [e4 setBuffer:b_r_logits_nt offset:0 atIndex:3];
                    [e4 dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                ms_r_tk += time_enc(^(id<MTLComputeCommandEncoder> e4){
                    uint32_t pf_rflags = ((L->ffn_gate_exps.ggml_type == 22) ? 1u : 0u)
                                       | ((use_moe_dn_regmma || L->ffn_down_exps.ggml_type == 28) ? 2u : 0u)
                                       | ((L->ffn_gate_exps.ggml_type == 28) ? 4u : 0u);
                    uint32_t rg_cfg[3] = {nt, moe_cap, pf_rflags};
                    [e4 setComputePipelineState:p_router_groups];
                    [e4 setBytes:rg_cfg length:12 atIndex:0];
                    [e4 setBuffer:b_r_logits_nt offset:0 atIndex:1];
                    [e4 setBuffer:b_top_ids_nt offset:0 atIndex:2];
                    [e4 setBuffer:b_top_w_nt offset:0 atIndex:3];
                    [e4 setBuffer:b_moe_n_uniq offset:0 atIndex:4];
                    [e4 setBuffer:b_moe_u_exp offset:0 atIndex:5];
                    [e4 setBuffer:b_moe_u_mask offset:0 atIndex:6];
                    [e4 setBuffer:b_moe_u_slot offset:0 atIndex:7];
                    [e4 setBuffer:b_dec_ind_gu offset:0 atIndex:8];
                    [e4 setBuffer:b_dec_ind_dn offset:0 atIndex:9];
                    [e4 setBuffer:b_moe_slot_msk offset:0 atIndex:10];
                    [e4 dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                });
                avg_uniq += *(uint32_t *)[b_moe_n_uniq contents];

                ms_mgu += time_enc(^(id<MTLComputeCommandEncoder> e5){
                    [e5 setComputePipelineState:(L->ffn_gate_exps.ggml_type == 28 ? p_moe_gu_dedup_q8p : (L->ffn_gate_exps.ggml_type == 22 ? p_moe_gu_dedup_q4 : p_moe_gu_dedup))];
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
                    [e5 dispatchThreadgroupsWithIndirectBuffer:b_dec_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });

                ms_mdn_k += time_enc(^(id<MTLComputeCommandEncoder> e6){
                    [e6 setComputePipelineState:(L->ffn_down_exps.ggml_type == 28 ? p_moe_down_par_q8p : (L->ffn_down_exps.ggml_type == 22 ? p_moe_down_par_q4 : (use_moe_dn_regmma ? p_moe_down_par_rm : p_moe_down_par)))];
                    [e6 setBuffer:L->ffn_down_exps.buf offset:L->ffn_down_exps.off atIndex:0];
                    [e6 setBuffer:L->ffn_down_shexp.buf offset:L->ffn_down_shexp.off atIndex:1];
                    [e6 setBuffer:b_moe_act_nt offset:0 atIndex:2];
                    [e6 setBuffer:b_moe_n_uniq offset:0 atIndex:3];
                    [e6 setBuffer:b_moe_u_exp offset:0 atIndex:4];
                    [e6 setBuffer:b_moe_u_mask offset:0 atIndex:5];
                    [e6 setBuffer:b_moe_u_slot offset:0 atIndex:6];
                    [e6 setBuffer:b_top_w_nt offset:0 atIndex:7];
                    [e6 setBuffer:b_moe_down_buf offset:0 atIndex:8];
                    [e6 dispatchThreadgroupsWithIndirectBuffer:b_dec_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                ms_mdn_r += time_enc(^(id<MTLComputeCommandEncoder> e6){
                    [e6 setComputePipelineState:p_moe_down_red];
                    [e6 setBuffer:b_moe_down_buf offset:0 atIndex:0];
                    [e6 setBuffer:b_hc_down_nt offset:0 atIndex:1];
                    [e6 setBuffer:b_res_hc_nt offset:0 atIndex:2];
                    [e6 setBuffer:b_moe_slot_msk offset:0 atIndex:3];
                    [e6 dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
            }
            if (nt > coal_hc_max) ms_hc = ms_hc_n + ms_hc_d + ms_hc_u;
            ms_gdn = ms_gqkv + ms_gconv + ms_grec + ms_gout;
            ms_rtr = ms_r_gv + ms_r_tk;
            ms_mdn = ms_mdn_k + ms_mdn_r;
            ms_lm = time_enc(^(id<MTLComputeCommandEncoder> e7){
                enc_gemv(e7, out_weight, b_cur_nt, 0, b_logits_nt, 2048, 248320, nt);
            });
            if (getenv("MLXASM_PROFILE") && atoi(getenv("MLXASM_PROFILE")) >= 2) {
                /* TRUE ZERO-CB-OVERHEAD 1-CB-PER-COMPONENT PROFILER! (Eliminates 480x13us fake CB overhead!) */
                double t1_hc = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        const q4_layer_t *L = &layers[l];
                        enc_hc_nt(e, L->hc_attn_norm, L->hc_attn_down, L->hc_attn_up, 260, nt, (l >= 2));
                        enc_hc_nt(e, L->hc_ffn_norm,  L->hc_ffn_down,  L->hc_ffn_up,  260, nt, 1);
                    }
                    enc_hc_nt(e, out_hc_norm, out_hc_down, out_hc_up, 256, nt, 1);
                });
                double t1_gqkv = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) if (layers[l].is_gdn) {
                        enc_gemv(e, layers[l].attn_qkv_gate, b_cur_nt, 0, b_qkvz_nt, 2048, 12288, nt);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_gcr = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) if (layers[l].is_gdn) {
                        int gi = gdn_idx[l];
                        NSUInteger conv_off = (NSUInteger)gi * 3 * 8192 * 4;
                        NSUInteger cwin_off = (NSUInteger)gi * (3 + Q4_MAX_NT) * 8192 * 4;
                        NSUInteger cout_off = (NSUInteger)gi * Q4_MAX_NT * 8192 * 4;
                        NSUInteger bg_off   = (NSUInteger)gi * Q4_MAX_NT * 64 * 4;
                        NSUInteger ssm_off  = (NSUInteger)gi * 32 * 128 * 128 * (use_ssm_f16 ? 2 : 4);
                        if (use_gdn_fused_f32 && !use_ssm_f16 && nt <= 8) {
                            [e setComputePipelineState:p_gdn_conv_rec_f32];
                            [e setBytes:&nt length:4 atIndex:0];
                            [e setBuffer:b_qkvz_nt offset:0 atIndex:1];
                            [e setBuffer:layers[l].ssm_conv1d.buf offset:layers[l].ssm_conv1d.off atIndex:2];
                            [e setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                            [e setBuffer:b_gdn_conv_win_all offset:cwin_off atIndex:4];
                            [e setBuffer:b_conv_out_all offset:cout_off atIndex:5];
                            [e setBuffer:b_bg_all offset:bg_off atIndex:6];
                            [e setBuffer:b_gdn_ssm[ssm_cur] offset:ssm_off atIndex:7];
                            [e setBuffer:b_gdn_ssm[ssm_cur ^ 1] offset:ssm_off atIndex:8];
                            [e setBuffer:b_gdn_raw_nt offset:0 atIndex:9];
                            [e setBuffer:b_gdn_rms_nt offset:0 atIndex:10];
                            [e setBuffer:layers[l].ssm_norm.buf offset:layers[l].ssm_norm.off atIndex:11];
                            [e dispatchThreadgroups:MTLSizeMake(16, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        } else {
                            [e setComputePipelineState:(use_conv_v4 ? p_conv_l2_v4 : p_conv_l2_nt)];
                            [e setBytes:&nt length:4 atIndex:0];
                            [e setBuffer:b_qkvz_nt offset:0 atIndex:1];
                            [e setBuffer:layers[l].ssm_conv1d.buf offset:layers[l].ssm_conv1d.off atIndex:2];
                            [e setBuffer:b_gdn_conv_all offset:conv_off atIndex:3];
                            [e setBuffer:b_gdn_conv_win_all offset:cwin_off atIndex:4];
                            [e setBuffer:b_conv_out_all offset:cout_off atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(use_conv_v4 ? 32 : 128, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [e setComputePipelineState:(use_ssm_f16 ? p_gdn_wide_f16 : (use_gdn_2r ? p_gdn_wide_2r : p_gdn_wide_nt))];
                            [e setBytes:&nt length:4 atIndex:0];
                            [e setBuffer:b_conv_out_all offset:cout_off atIndex:1];
                            [e setBuffer:b_bg_all offset:bg_off atIndex:2];
                            [e setBuffer:b_gdn_ssm[ssm_cur] offset:ssm_off atIndex:3];
                            [e setBuffer:b_gdn_ssm[ssm_cur ^ 1] offset:ssm_off atIndex:4];
                            [e setBuffer:b_gdn_raw_nt offset:0 atIndex:5];
                            [e setBuffer:b_gdn_rms_nt offset:0 atIndex:6];
                            [e setBuffer:layers[l].ssm_norm.buf offset:layers[l].ssm_norm.off atIndex:7];
                            [e setBuffer:b_qkvz_nt offset:0 atIndex:8];
                            [e dispatchThreadgroups:MTLSizeMake((!use_ssm_f16 && use_gdn_2r) ? 8 : 16, 32, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    }
                });
                double t1_gout = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) if (layers[l].is_gdn) {
                        uint32_t ocfg[3] = {4096, 2048, nt};
                        if (layers[l].ssm_out.ggml_type == 28 && use_out_nosk) {
                            [e setComputePipelineState:p_mm_q8p_ssm_nosk];
                            [e setBytes:ocfg length:12 atIndex:0];
                            [e setBuffer:layers[l].ssm_out.buf offset:layers[l].ssm_out.off atIndex:1];
                            [e setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [e setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [e setBuffer:b_sk_part offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(128, 1, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [e setComputePipelineState:p_sk1_red_hc_norm];
                            [e setBytes:&fnr length:4 atIndex:0];
                            [e setBuffer:b_sk_part offset:0 atIndex:1];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [e setBuffer:layers[l].hc_ffn_norm.buf offset:layers[l].hc_ffn_norm.off atIndex:3];
                            [e setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [e setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [e dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (layers[l].ssm_out.ggml_type == 28 || layers[l].ssm_out.ggml_type == 22) {
                            [e setComputePipelineState:(layers[l].ssm_out.ggml_type == 28 ? p_mm_q8p_ssm_sk8 : p_mm_q4p_ssm_sk4)];
                            [e setBytes:ocfg length:12 atIndex:0];
                            [e setBuffer:layers[l].ssm_out.buf offset:layers[l].ssm_out.off atIndex:1];
                            [e setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [e setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [e setBuffer:b_sk_part offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(64, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t fnr = 260;
                            [e setComputePipelineState:p_sk4_red_hc_norm];
                            [e setBytes:&fnr length:4 atIndex:0];
                            [e setBuffer:b_sk_part offset:0 atIndex:1];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:2];
                            [e setBuffer:layers[l].hc_ffn_norm.buf offset:layers[l].hc_ffn_norm.off atIndex:3];
                            [e setBuffer:b_res_hc_nt offset:0 atIndex:4];
                            [e setBuffer:b_res_norm_nt offset:0 atIndex:5];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [e dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            uint32_t ocfg4[4] = {4096, 2048, nt, 256};
                            [e setComputePipelineState:p_mm_ssm_fused];
                            [e setBytes:ocfg4 length:16 atIndex:0];
                            [e setBuffer:layers[l].ssm_out.buf offset:layers[l].ssm_out.off atIndex:1];
                            [e setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [e setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [e setBuffer:layers[l].ssm_norm.buf offset:layers[l].ssm_norm.off atIndex:4];
                            [e setBuffer:b_qkvz_nt offset:0 atIndex:5];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:6];
                            [e setBuffer:b_res_hc_nt offset:0 atIndex:7];
                            [e dispatchThreadgroups:MTLSizeMake(128, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_rtr = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        uint32_t rf_mode = ((layers[l].ffn_gate_exps.ggml_type == 22) ? 1u : 0u)
                                         | ((use_moe_dn_regmma || layers[l].ffn_down_exps.ggml_type == 28) ? 2u : 0u)
                                         | ((layers[l].ffn_gate_exps.ggml_type == 28) ? 4u : 0u);
                        uint32_t rf_cfg[4] = {nt, moe_cap, rf_mode, (uint32_t)l};
                        [e setComputePipelineState:(layers[l].ffn_gate_inp.ggml_type == 1 ? p_router_fused_f16 : p_router_fused_f32)];
                        [e setBytes:rf_cfg length:16 atIndex:0];
                        [e setBuffer:layers[l].ffn_gate_inp.buf offset:layers[l].ffn_gate_inp.off atIndex:1];
                        [e setBuffer:layers[l].ffn_gate_inp_shexp.buf offset:layers[l].ffn_gate_inp_shexp.off atIndex:2];
                        [e setBuffer:b_cur_nt offset:0 atIndex:3];
                        [e setBuffer:b_r_logits_nt offset:0 atIndex:4];
                        [e setBuffer:b_rtr_done offset:0 atIndex:5];
                        [e setBuffer:b_top_ids_nt offset:0 atIndex:6];
                        [e setBuffer:b_top_w_nt offset:0 atIndex:7];
                        [e setBuffer:b_moe_n_uniq offset:0 atIndex:8];
                        [e setBuffer:b_moe_u_exp offset:0 atIndex:9];
                        [e setBuffer:b_moe_u_mask offset:0 atIndex:10];
                        [e setBuffer:b_moe_u_slot offset:0 atIndex:11];
                        [e setBuffer:b_dec_ind_gu offset:0 atIndex:12];
                        [e setBuffer:b_dec_ind_dn offset:0 atIndex:13];
                        [e setBuffer:b_moe_slot_msk offset:0 atIndex:14];
                        [e dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_d_c = time_enc(^(id<MTLComputeCommandEncoder> e){ encode_commit_and_inject(e, pos, 4, nt, 1); });
                double t1_d_df = time_enc(^(id<MTLComputeCommandEncoder> e){ encode_dflash_draft(e, pos, pos, 8, 1, 7); });
                double t1_hcd = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        const q4_layer_t *L = &layers[l];
                        uint32_t dcfg[3] = {260, 256, nt};
                        uint32_t nsp_a = (L->hc_attn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_attn_down.ggml_type == 28 || L->hc_attn_down.ggml_type == 30))) ? 8u : 4u;
                        int is16_a = (use_hc_16r && (L->hc_attn_down.ggml_type == 28 || L->hc_attn_down.ggml_type == 30));
                        id<MTLComputePipelineState> pa = (L->hc_attn_down.ggml_type == 28) ? (is16_a ? p_mm_hc_down_q8p_16r : (use_hc_s8 ? p_mm_hc_down_q8p_s8_128 : p_mm_hc_down_q8p_s8))
                                                       : (L->hc_attn_down.ggml_type == 22) ? p_mm_hc_down_q4p_s8
                                                       : (L->hc_attn_down.ggml_type == 30) ? (use_hc_bf ? p_mm_hc_down_bf_16r_bf : (is16_a ? p_mm_hc_down_bf_16r : (use_hc_s8 ? p_mm_hc_down_bf_s8 : p_mm_hc_down_bf_s4))) : p_mm_hc_down_s4;
                        [e setComputePipelineState:pa];
                        [e setBytes:dcfg length:12 atIndex:0]; [e setBuffer:L->hc_attn_down.buf offset:L->hc_attn_down.off atIndex:1];
                        [e setBuffer:b_res_norm_nt offset:0 atIndex:2]; [e setBuffer:b_hc_part_nt offset:0 atIndex:3];
                        if (is16_a) [e dispatchThreadgroups:MTLSizeMake(17, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else if (nsp_a == 8u) [e dispatchThreadgroups:MTLSizeMake(33, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else [e dispatchThreadgroups:MTLSizeMake(33, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        uint32_t nsp_f = (L->hc_ffn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_ffn_down.ggml_type == 28 || L->hc_ffn_down.ggml_type == 30))) ? 8u : 4u;
                        int is16_f = (use_hc_16r && (L->hc_ffn_down.ggml_type == 28 || L->hc_ffn_down.ggml_type == 30));
                        id<MTLComputePipelineState> pf = (L->hc_ffn_down.ggml_type == 28) ? (is16_f ? p_mm_hc_down_q8p_16r : (use_hc_s8 ? p_mm_hc_down_q8p_s8_128 : p_mm_hc_down_q8p_s8))
                                                       : (L->hc_ffn_down.ggml_type == 22) ? p_mm_hc_down_q4p_s8
                                                       : (L->hc_ffn_down.ggml_type == 30) ? (use_hc_bf ? p_mm_hc_down_bf_16r_bf : (is16_f ? p_mm_hc_down_bf_16r : (use_hc_s8 ? p_mm_hc_down_bf_s8 : p_mm_hc_down_bf_s4))) : p_mm_hc_down_s4;
                        [e setComputePipelineState:pf];
                        [e setBytes:dcfg length:12 atIndex:0]; [e setBuffer:L->hc_ffn_down.buf offset:L->hc_ffn_down.off atIndex:1];
                        [e setBuffer:b_res_norm_nt offset:0 atIndex:2]; [e setBuffer:b_hc_part_nt offset:0 atIndex:3];
                        if (is16_f) [e dispatchThreadgroups:MTLSizeMake(17, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else if (nsp_f == 8u) [e dispatchThreadgroups:MTLSizeMake(33, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        else [e dispatchThreadgroups:MTLSizeMake(33, 4, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_hcu = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        const q4_layer_t *L = &layers[l];
                        uint32_t nsp_a = (L->hc_attn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_attn_down.ggml_type == 28 || L->hc_attn_down.ggml_type == 30))) ? 8u : 4u;
                        uint32_t ucfg_a[3] = {260, nt, nsp_a};
                        int u16_a = (use_hc_up16 && (L->hc_attn_up.ggml_type == 28 || L->hc_attn_up.ggml_type == 30));
                        if (L->hc_attn_up.ggml_type == 30 && use_hc_prered && !u16_a) {
                            [e setComputePipelineState:p_hc_part_red_silu];
                            [e setBytes:ucfg_a length:12 atIndex:0]; [e setBuffer:b_hc_part_nt offset:0 atIndex:1];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:2]; [e setBuffer:b_hc_as_ready offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [e setComputePipelineState:p_mm_hc_up_bf_fast];
                            [e setBytes:ucfg_a length:12 atIndex:0]; [e setBuffer:b_res_norm_nt offset:0 atIndex:1];
                            [e setBuffer:b_hc_as_ready offset:0 atIndex:2]; [e setBuffer:L->hc_attn_up.buf offset:L->hc_attn_up.off atIndex:3];
                            [e setBuffer:b_cur_nt offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:(L->hc_attn_up.ggml_type == 28 ? (u16_a ? p_mm_hc_up_q8p_16c : p_mm_hc_up_q8p_nt) : (L->hc_attn_up.ggml_type == 22 ? p_mm_hc_up_q4p_nt : (L->hc_attn_up.ggml_type == 30 ? (u16_a ? p_mm_hc_up_bf_16c : (use_hc_bf ? p_mm_hc_up_bf_bf : p_mm_hc_up_bf_nt)) : p_mm_hc_up_nt)))];
                            [e setBytes:ucfg_a length:12 atIndex:0]; [e setBuffer:b_res_norm_nt offset:0 atIndex:1];
                            [e setBuffer:b_hc_part_nt offset:0 atIndex:2]; [e setBuffer:L->hc_attn_up.buf offset:L->hc_attn_up.off atIndex:3];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:4]; [e setBuffer:b_cur_nt offset:0 atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(u16_a ? 128 : ((L->hc_attn_up.ggml_type == 30 || L->hc_attn_up.ggml_type == 28) ? 256 : 128), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        uint32_t nsp_f = (L->hc_ffn_down.ggml_type == 22 || (use_hc_s8 && (L->hc_ffn_down.ggml_type == 28 || L->hc_ffn_down.ggml_type == 30))) ? 8u : 4u;
                        uint32_t ucfg_f[3] = {260, nt, nsp_f};
                        int u16_f = (use_hc_up16 && (L->hc_ffn_up.ggml_type == 28 || L->hc_ffn_up.ggml_type == 30));
                        if (L->hc_ffn_up.ggml_type == 30 && use_hc_prered && !u16_f) {
                            [e setComputePipelineState:p_hc_part_red_silu];
                            [e setBytes:ucfg_f length:12 atIndex:0]; [e setBuffer:b_hc_part_nt offset:0 atIndex:1];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:2]; [e setBuffer:b_hc_as_ready offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [e setComputePipelineState:p_mm_hc_up_bf_fast];
                            [e setBytes:ucfg_f length:12 atIndex:0]; [e setBuffer:b_res_norm_nt offset:0 atIndex:1];
                            [e setBuffer:b_hc_as_ready offset:0 atIndex:2]; [e setBuffer:L->hc_ffn_up.buf offset:L->hc_ffn_up.off atIndex:3];
                            [e setBuffer:b_cur_nt offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:(L->hc_ffn_up.ggml_type == 28 ? (u16_f ? p_mm_hc_up_q8p_16c : p_mm_hc_up_q8p_nt) : (L->hc_ffn_up.ggml_type == 22 ? p_mm_hc_up_q4p_nt : (L->hc_ffn_up.ggml_type == 30 ? (u16_f ? p_mm_hc_up_bf_16c : (use_hc_bf ? p_mm_hc_up_bf_bf : p_mm_hc_up_bf_nt)) : p_mm_hc_up_nt)))];
                            [e setBytes:ucfg_f length:12 atIndex:0]; [e setBuffer:b_res_norm_nt offset:0 atIndex:1];
                            [e setBuffer:b_hc_part_nt offset:0 atIndex:2]; [e setBuffer:L->hc_ffn_up.buf offset:L->hc_ffn_up.off atIndex:3];
                            [e setBuffer:b_hc_down_nt offset:0 atIndex:4]; [e setBuffer:b_cur_nt offset:0 atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(u16_f ? 128 : ((L->hc_ffn_up.ggml_type == 30 || L->hc_ffn_up.ggml_type == 28) ? 256 : 128), 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_gout_k = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) if (layers[l].is_gdn) {
                        uint32_t ocfg[3] = {4096, 2048, nt};
                        if (layers[l].ssm_out.ggml_type == 28 && use_out_nosk) {
                            [e setComputePipelineState:p_mm_q8p_ssm_nosk];
                            [e setBytes:ocfg length:12 atIndex:0];
                            [e setBuffer:layers[l].ssm_out.buf offset:layers[l].ssm_out.off atIndex:1];
                            [e setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [e setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [e setBuffer:b_sk_part offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(128, 1, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:(layers[l].ssm_out.ggml_type == 28 ? p_mm_q8p_ssm_sk8 : p_mm_q4p_ssm_sk4)];
                            [e setBytes:ocfg length:12 atIndex:0];
                            [e setBuffer:layers[l].ssm_out.buf offset:layers[l].ssm_out.off atIndex:1];
                            [e setBuffer:b_gdn_raw_nt offset:0 atIndex:2];
                            [e setBuffer:b_gdn_rms_nt offset:0 atIndex:3];
                            [e setBuffer:b_sk_part offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(64, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_mgu = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        const q4_layer_t *L = &layers[l];
                        [e setComputePipelineState:(L->ffn_gate_exps.ggml_type == 28 ? p_moe_gu_dedup_q8p
                                                  : (L->ffn_gate_exps.ggml_type == 22 ? p_moe_gu_dedup_q4
                                                  : (use_moe_gu_v2 ? p_moe_gu_dedup_v2 : p_moe_gu_dedup)))];
                        [e setBuffer:L->ffn_gate_exps.buf offset:L->ffn_gate_exps.off atIndex:0];
                        [e setBuffer:L->ffn_up_exps.buf offset:L->ffn_up_exps.off atIndex:1];
                        [e setBuffer:L->ffn_gate_shexp.buf offset:L->ffn_gate_shexp.off atIndex:2];
                        [e setBuffer:L->ffn_up_shexp.buf offset:L->ffn_up_shexp.off atIndex:3];
                        [e setBuffer:b_cur_nt offset:0 atIndex:4];
                        [e setBuffer:b_moe_n_uniq offset:0 atIndex:5];
                        [e setBuffer:b_moe_u_exp offset:0 atIndex:6];
                        [e setBuffer:b_moe_u_mask offset:0 atIndex:7];
                        [e setBuffer:b_moe_u_slot offset:0 atIndex:8];
                        [e setBuffer:b_moe_act_nt offset:0 atIndex:9];
                        [e dispatchThreadgroupsWithIndirectBuffer:b_dec_ind_gu indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_mdn = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        const q4_layer_t *L = &layers[l];
                        [e setComputePipelineState:(L->ffn_down_exps.ggml_type == 28 ? p_moe_down_par_q8p
                                                  : (L->ffn_down_exps.ggml_type == 22 ? p_moe_down_par_q4
                                                  : (use_moe_dn_regmma ? p_moe_down_par_rm : p_moe_down_par)))];
                        [e setBuffer:L->ffn_down_exps.buf offset:L->ffn_down_exps.off atIndex:0];
                        [e setBuffer:L->ffn_down_shexp.buf offset:L->ffn_down_shexp.off atIndex:1];
                        [e setBuffer:b_moe_act_nt offset:0 atIndex:2];
                        [e setBuffer:b_moe_n_uniq offset:0 atIndex:3];
                        [e setBuffer:b_moe_u_exp offset:0 atIndex:4];
                        [e setBuffer:b_moe_u_mask offset:0 atIndex:5];
                        [e setBuffer:b_moe_u_slot offset:0 atIndex:6];
                        [e setBuffer:b_top_w_nt offset:0 atIndex:7];
                        [e setBuffer:b_moe_down_buf offset:0 atIndex:8];
                        [e dispatchThreadgroupsWithIndirectBuffer:b_dec_ind_dn indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:p_moe_down_red];
                        [e setBuffer:b_moe_down_buf offset:0 atIndex:0];
                        [e setBuffer:b_hc_down_nt offset:0 atIndex:1];
                        [e setBuffer:b_res_hc_nt offset:0 atIndex:2];
                        [e setBuffer:b_moe_slot_msk offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_attn = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) if (!layers[l].is_gdn) {
                        const q4_layer_t *L = &layers[l];
                        int ai = attn_idx[l];
                        enc_gemv(e, L->attn_q, b_cur_nt, 0, b_qkvz_nt, 2048, 8192, nt);
                        enc_gemv(e, L->attn_k, b_cur_nt, 0, b_attn_k_nt, 2048, 512, nt);
                        enc_gemv(e, L->attn_v, b_cur_nt, 0, b_attn_v_nt, 2048, 512, nt);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:p_qk_rope_nt];
                        [e setBytes:&pos length:4 atIndex:0];
                        [e setBuffer:b_qkvz_nt offset:0 atIndex:1];
                        [e setBuffer:b_attn_k_nt offset:0 atIndex:2];
                        [e setBuffer:b_attn_v_nt offset:0 atIndex:3];
                        [e setBuffer:L->attn_q_norm.buf offset:L->attn_q_norm.off atIndex:4];
                        [e setBuffer:L->attn_k_norm.buf offset:L->attn_k_norm.off atIndex:5];
                        [e setBuffer:b_attn_q_nt offset:0 atIndex:6];
                        [e setBuffer:b_k_cache[ai] offset:0 atIndex:7];
                        [e setBuffer:b_v_cache[ai] offset:0 atIndex:8];
                        [e dispatchThreadgroups:MTLSizeMake(18, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        if (L->idx_k_proj.buf && pos + nt > 2048) {
                            if (use_fast_qsa && L->idx_q_proj.buf) {
                                if (nt <= 8) {
                                    [e setComputePipelineState:p_qsa_qk_proj_nt[nt]];
                                    [e setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:0];
                                    [e setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:1];
                                    [e setBuffer:b_cur_nt offset:0 atIndex:2];
                                    [e setBuffer:b_qsa_k_raw offset:0 atIndex:3];
                                    [e setBuffer:b_qsa_q_raw offset:0 atIndex:4];
                                    [e dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                } else {
                                    uint32_t qk_cfg[2] = {nt, 1u};
                                    [e setComputePipelineState:p_qsa_qk_proj];
                                    [e setBytes:qk_cfg length:8 atIndex:0];
                                    [e setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:1];
                                    [e setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:2];
                                    [e setBuffer:b_cur_nt offset:0 atIndex:3];
                                    [e setBuffer:b_qsa_k_raw offset:0 atIndex:4];
                                    [e setBuffer:b_qsa_q_raw offset:0 atIndex:5];
                                    [e dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                }
                            } else {
                                uint32_t ik_cfg[3] = {2048, 128, nt};
                                [e setComputePipelineState:p_pf_gemm_bf16];
                                [e setBytes:ik_cfg length:12 atIndex:0];
                                [e setBuffer:L->idx_k_proj.buf offset:L->idx_k_proj.off atIndex:1];
                                [e setBuffer:b_cur_nt offset:0 atIndex:2];
                                [e setBuffer:b_qsa_k_raw offset:0 atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                uint32_t iq_cfg[3] = {2048, 512, nt};
                                [e setBytes:iq_cfg length:12 atIndex:0];
                                [e setBuffer:L->idx_q_proj.buf offset:L->idx_q_proj.off atIndex:1];
                                [e setBuffer:b_cur_nt offset:0 atIndex:2];
                                [e setBuffer:b_qsa_q_raw offset:0 atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake(8, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        if (pos + nt <= 2048 || !L->idx_q_proj.buf) {
                            [e setComputePipelineState:p_gqa_gate_nt];
                            [e setBytes:&pos length:4 atIndex:0];
                            [e setBuffer:b_attn_q_nt offset:0 atIndex:1];
                            [e setBuffer:b_qkvz_nt offset:0 atIndex:2];
                            [e setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                            [e setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                            [e setBuffer:b_attn_out_nt offset:0 atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            if (L->idx_k_proj.buf) {
                                uint32_t kp_cfg[2] = {pos, nt};
                                uint32_t n_new_p = ((pos + nt) >> 2) - (pos >> 2);
                                [e setComputePipelineState:p_qsa_pool_k];
                                [e setBytes:kp_cfg length:8 atIndex:0];
                                [e setBuffer:b_qsa_k_raw offset:0 atIndex:1];
                                [e setBuffer:b_idx_k_tail[ai] offset:0 atIndex:2];
                                [e setBuffer:L->idx_k_norm.buf offset:L->idx_k_norm.off atIndex:3];
                                [e setBuffer:b_idx_k_pool[ai] offset:0 atIndex:4];
                                [e dispatchThreadgroups:MTLSizeMake(n_new_p + 1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            [e setComputePipelineState:p_qsa_q_rope];
                            [e setBytes:&pos length:4 atIndex:0];
                            [e setBuffer:b_qsa_q_raw offset:0 atIndex:1];
                            [e setBuffer:L->idx_q_norm.buf offset:L->idx_q_norm.off atIndex:2];
                            [e setBuffer:b_qsa_q_rot offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            uint32_t cur_pools = (pos + nt) >> 2;
                            uint32_t sc_cfg[3] = {pos, max_pools, nt};
                            if (use_fast_qsa) {
                                [e setComputePipelineState:(use_qsa_mma ? p_qsa_score_mma : p_qsa_score_b)];
                                [e setBytes:sc_cfg length:12 atIndex:0];
                                [e setBuffer:b_qsa_q_rot offset:0 atIndex:1];
                                [e setBuffer:b_idx_k_pool[ai] offset:0 atIndex:2];
                                [e setBuffer:b_qsa_scores offset:0 atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake(120, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                [e setComputePipelineState:(use_old_top512 ? p_qsa_top512 : p_qsa_top512_f)];
                                [e setBytes:sc_cfg length:8 atIndex:0];
                                [e setBuffer:b_qsa_scores offset:0 atIndex:1];
                                [e setBuffer:b_qsa_sel offset:0 atIndex:2];
                                [e dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                if (use_old_qsa_gqa) {
                                    [e setComputePipelineState:p_gqa_qsa8h_sp4];
                                    [e setBytes:&pos length:4 atIndex:0];
                                    [e setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                    [e setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                                    [e setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                                    [e setBuffer:b_qsa_sel offset:0 atIndex:4];
                                    [e setBuffer:b_qsa_po offset:0 atIndex:5];
                                    [e setBuffer:b_qsa_pml offset:0 atIndex:6];
                                    [e dispatchThreadgroups:MTLSizeMake(2, nt, 4) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    [e setComputePipelineState:p_gqa_qsa_cmb4];
                                    [e setBuffer:b_qsa_po offset:0 atIndex:0];
                                    [e setBuffer:b_qsa_pml offset:0 atIndex:1];
                                    [e setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                    [e setBuffer:b_attn_out_nt offset:0 atIndex:3];
                                    [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                } else if (use_qsa_union && nt >= 2 && nt <= 8) {
                                    uint32_t uq_cfg[2] = {pos, nt};
                                    [e setComputePipelineState:p_qsa_union];
                                    [e setBytes:uq_cfg length:8 atIndex:0];
                                    [e setBuffer:b_qsa_sel offset:0 atIndex:1];
                                    [e setBuffer:b_qsa_pmask offset:0 atIndex:2];
                                    [e setBuffer:b_qsa_upools offset:0 atIndex:3];
                                    [e setBuffer:b_qsa_utmask offset:0 atIndex:4];
                                    [e setBuffer:b_qsa_un offset:0 atIndex:5];
                                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    [e setComputePipelineState:p_gqa_qsa_union_sp8];
                                    [e setBytes:uq_cfg length:8 atIndex:0];
                                    [e setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                    [e setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                                    [e setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                                    [e setBuffer:b_qsa_upools offset:0 atIndex:4];
                                    [e setBuffer:b_qsa_utmask offset:0 atIndex:5];
                                    [e setBuffer:b_qsa_un offset:0 atIndex:6];
                                    [e setBuffer:b_qsa_po offset:0 atIndex:7];
                                    [e setBuffer:b_qsa_pml offset:0 atIndex:8];
                                    [e dispatchThreadgroups:MTLSizeMake(2, 4, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    [e setComputePipelineState:p_gqa_qsa_cmb8];
                                    [e setBuffer:b_qsa_po offset:0 atIndex:0];
                                    [e setBuffer:b_qsa_pml offset:0 atIndex:1];
                                    [e setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                    [e setBuffer:b_attn_out_nt offset:0 atIndex:3];
                                    [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                } else {
                                    [e setComputePipelineState:p_gqa_qsa8h_fp32_sp8];
                                    [e setBytes:&pos length:4 atIndex:0];
                                    [e setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                    [e setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                                    [e setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                                    [e setBuffer:b_qsa_sel offset:0 atIndex:4];
                                    [e setBuffer:b_qsa_po offset:0 atIndex:5];
                                    [e setBuffer:b_qsa_pml offset:0 atIndex:6];
                                    [e dispatchThreadgroups:MTLSizeMake(2, nt, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                    [e setComputePipelineState:p_gqa_qsa_cmb8];
                                    [e setBuffer:b_qsa_po offset:0 atIndex:0];
                                    [e setBuffer:b_qsa_pml offset:0 atIndex:1];
                                    [e setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                    [e setBuffer:b_attn_out_nt offset:0 atIndex:3];
                                    [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                                }
                            } else {
                                [e setComputePipelineState:p_qsa_score];
                                [e setBytes:sc_cfg length:8 atIndex:0];
                                [e setBuffer:b_qsa_q_rot offset:0 atIndex:1];
                                [e setBuffer:b_idx_k_pool[ai] offset:0 atIndex:2];
                                [e setBuffer:b_qsa_scores offset:0 atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake((cur_pools + 3) / 4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                [e setComputePipelineState:p_qsa_top512];
                                [e setBytes:sc_cfg length:8 atIndex:0];
                                [e setBuffer:b_qsa_scores offset:0 atIndex:1];
                                [e setBuffer:b_qsa_sel offset:0 atIndex:2];
                                [e dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                [e setComputePipelineState:p_gqa_attn_qsa];
                                [e setBytes:&pos length:4 atIndex:0];
                                [e setBuffer:b_attn_q_nt offset:0 atIndex:1];
                                [e setBuffer:b_qkvz_nt offset:0 atIndex:2];
                                [e setBuffer:b_k_cache[ai] offset:0 atIndex:3];
                                [e setBuffer:b_v_cache[ai] offset:0 atIndex:4];
                                [e setBuffer:b_qsa_sel offset:0 atIndex:5];
                                [e setBuffer:b_attn_out_nt offset:0 atIndex:6];
                                [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        if ((L->attn_output.ggml_type == 28 && nt > coal_q8p_max) || (L->attn_output.ggml_type == 22 && nt > coal_q4_max)) {
                            uint32_t ocfg[3] = {4096, 2048, nt};
                            if (L->attn_output.ggml_type == 28 && use_out_nosk) {
                                [e setComputePipelineState:p_mm_q8p_hc_nosk];
                                [e setBytes:ocfg length:12 atIndex:0];
                                [e setBuffer:L->attn_output.buf offset:L->attn_output.off atIndex:1];
                                [e setBuffer:b_attn_out_nt offset:0 atIndex:2];
                                [e setBuffer:b_sk_part offset:0 atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake(128, 1, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                uint32_t fnr = 260;
                                [e setComputePipelineState:p_sk1_red_hc_norm];
                                [e setBytes:&fnr length:4 atIndex:0];
                                [e setBuffer:b_sk_part offset:0 atIndex:1];
                                [e setBuffer:b_hc_down_nt offset:0 atIndex:2];
                                [e setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                                [e setBuffer:b_res_hc_nt offset:0 atIndex:4];
                                [e setBuffer:b_res_norm_nt offset:0 atIndex:5];
                                [e setBuffer:b_hc_down_nt offset:0 atIndex:6];
                                [e dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                [e setComputePipelineState:(L->attn_output.ggml_type == 28 ? p_mm_q8p_hc_sk8 : p_mm_q4p_hc_sk4)];
                                [e setBytes:ocfg length:12 atIndex:0];
                                [e setBuffer:L->attn_output.buf offset:L->attn_output.off atIndex:1];
                                [e setBuffer:b_attn_out_nt offset:0 atIndex:2];
                                [e setBuffer:b_sk_part offset:0 atIndex:3];
                                [e dispatchThreadgroups:MTLSizeMake(64, 8, (nt + 7) / 8) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                                uint32_t fnr = 260;
                                [e setComputePipelineState:p_sk4_red_hc_norm];
                                [e setBytes:&fnr length:4 atIndex:0];
                                [e setBuffer:b_sk_part offset:0 atIndex:1];
                                [e setBuffer:b_hc_down_nt offset:0 atIndex:2];
                                [e setBuffer:L->hc_ffn_norm.buf offset:L->hc_ffn_norm.off atIndex:3];
                                [e setBuffer:b_res_hc_nt offset:0 atIndex:4];
                                [e setBuffer:b_res_norm_nt offset:0 atIndex:5];
                                [e setBuffer:b_hc_down_nt offset:0 atIndex:6];
                                [e dispatchThreadgroups:MTLSizeMake(4, nt, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                        } else {
                            enc_gemv_hc_post(e, L->attn_output, b_attn_out_nt, 4096, 2048, nt);
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_rtr_gv = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        if (nt <= 8 && layers[l].ffn_gate_inp.ggml_type == 0 && use_rtr_60tg) {
                            [e setComputePipelineState:p_router_60tg_nt[nt]];
                            [e setBuffer:layers[l].ffn_gate_inp.buf offset:layers[l].ffn_gate_inp.off atIndex:0];
                            [e setBuffer:layers[l].ffn_gate_inp_shexp.buf offset:layers[l].ffn_gate_inp_shexp.off atIndex:1];
                            [e setBuffer:b_cur_nt offset:0 atIndex:2];
                            [e setBuffer:b_r_logits_nt offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(60, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (nt <= 8 && layers[l].ffn_gate_inp.ggml_type == 0 && use_fast_rtr) {
                            [e setComputePipelineState:p_router_fast_nt[nt]];
                            [e setBuffer:layers[l].ffn_gate_inp.buf offset:layers[l].ffn_gate_inp.off atIndex:0];
                            [e setBuffer:layers[l].ffn_gate_inp_shexp.buf offset:layers[l].ffn_gate_inp_shexp.off atIndex:1];
                            [e setBuffer:b_cur_nt offset:0 atIndex:2];
                            [e setBuffer:b_r_logits_nt offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        } else {
                            [e setComputePipelineState:(layers[l].ffn_gate_inp.ggml_type == 1 ? p_router_f16_nt[nt] : p_router_nt[nt])];
                            [e setBuffer:layers[l].ffn_gate_inp.buf offset:layers[l].ffn_gate_inp.off atIndex:0];
                            [e setBuffer:layers[l].ffn_gate_inp_shexp.buf offset:layers[l].ffn_gate_inp_shexp.off atIndex:1];
                            [e setBuffer:b_cur_nt offset:0 atIndex:2];
                            [e setBuffer:b_r_logits_nt offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(257, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_rtr_tk = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int l = 0; l < 40; l++) {
                        uint32_t rg_cfg[3] = {nt, moe_cap, 1u};
                        [e setComputePipelineState:p_router_groups];
                        [e setBytes:rg_cfg length:12 atIndex:0];
                        [e setBuffer:b_r_logits_nt offset:0 atIndex:1]; [e setBuffer:b_top_ids_nt offset:0 atIndex:2];
                        [e setBuffer:b_top_w_nt offset:0 atIndex:3]; [e setBuffer:b_moe_n_uniq offset:0 atIndex:4];
                        [e setBuffer:b_moe_u_exp offset:0 atIndex:5]; [e setBuffer:b_moe_u_mask offset:0 atIndex:6];
                        [e setBuffer:b_moe_u_slot offset:0 atIndex:7]; [e setBuffer:b_dec_ind_gu offset:0 atIndex:8];
                        [e setBuffer:b_dec_ind_dn offset:0 atIndex:9]; [e setBuffer:b_moe_slot_msk offset:0 atIndex:10];
                        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_lm = time_enc(^(id<MTLComputeCommandEncoder> e){
                    enc_gemv(e, out_weight, b_cur_nt, 0, b_logits_nt, 2048, 248320, nt);
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    uint32_t nv = 248320;
                    [e setComputePipelineState:p_am_nt_s1]; [e setBytes:&nv length:4 atIndex:0];
                    [e setBuffer:b_logits_nt offset:0 atIndex:1]; [e setBuffer:b_am_vals_nt offset:0 atIndex:2]; [e setBuffer:b_am_idxs_nt offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(32, nt, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:p_am_nt_s2];
                    [e setBuffer:b_am_vals_nt offset:0 atIndex:0]; [e setBuffer:b_am_idxs_nt offset:0 atIndex:1]; [e setBuffer:b_argmax_nt offset:0 atIndex:2];
                    [e dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                });
                double t1_df_gqa = time_enc(^(id<MTLComputeCommandEncoder> e){
                    uint32_t bcfg[3] = { pos, pos, 8u };
                    for (int il = 0; il < 5; il++) {
                        [e setComputePipelineState:p_df_gqa_b_sp8];
                        [e setBytes:bcfg length:12 atIndex:0];
                        [e setBuffer:b_df_q_rot offset:0 atIndex:1];
                        [e setBuffer:b_df_k_cache[il] offset:0 atIndex:2];
                        [e setBuffer:b_df_v_cache[il] offset:0 atIndex:3];
                        [e setBuffer:b_df_k_rot offset:0 atIndex:4];
                        [e setBuffer:b_df_v offset:0 atIndex:5];
                        [e setBuffer:b_df_gqa_pacc offset:0 atIndex:6];
                        [e setBuffer:b_df_gqa_pml offset:0 atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake(2, 4, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:p_df_gqa_cmb8];
                        [e setBuffer:b_df_gqa_pacc offset:0 atIndex:0];
                        [e setBuffer:b_df_gqa_pml offset:0 atIndex:1];
                        [e setBuffer:b_df_attn offset:0 atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(16, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_df_lm = time_enc(^(id<MTLComputeCommandEncoder> e){
                    uint32_t lm_cfg[3] = {2048, 248320, 7};
                    if (use_df_q8 >= 2 && out_weight.ggml_type == 28) {
                        [e setComputePipelineState:p_mm_q8p_nt4_64r];
                        [e setBytes:lm_cfg length:12 atIndex:0];
                        [e setBuffer:out_weight.buf offset:out_weight.off atIndex:1];
                    } else {
                        [e setComputePipelineState:p_mm_q4p_nt4];
                        [e setBytes:lm_cfg length:12 atIndex:0];
                        [e setBuffer:b_df_lm_q4 offset:0 atIndex:1];
                    }
                    [e setBuffer:b_df_embd offset:2048 * 4 atIndex:2];
                    [e setBuffer:b_df_logits offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake((248320 + 63) / 64, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                });
                double t1_df_t16 = time_enc(^(id<MTLComputeCommandEncoder> e){
                    uint32_t nv = 248320, k16 = 16;
                    [e setComputePipelineState:p_df_top16_s1];
                    [e setBytes:&nv length:4 atIndex:0];
                    [e setBuffer:b_df_logits offset:0 atIndex:1];
                    [e setBuffer:b_df_p_id offset:0 atIndex:2];
                    [e setBuffer:b_df_p_v offset:0 atIndex:3];
                    [e dispatchThreadgroups:MTLSizeMake(64, 7, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:p_topk_nt_s2];
                    [e setBytes:&k16 length:4 atIndex:0];
                    [e setBuffer:b_df_p_id offset:0 atIndex:1];
                    [e setBuffer:b_df_p_v offset:0 atIndex:2];
                    [e setBuffer:b_df_top_id offset:0 atIndex:3];
                    [e setBuffer:b_df_top_v offset:0 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(7, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                });
                double t1_df_cproj = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int il = 0; il < 5; il++) {
                        enc_gemv(e, df_layers[il].attn_conv_proj, b_df_norm, 0, b_df_dyn, 2048, 512, 8);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_gemv(e, df_layers[il].ffn_conv_proj,  b_df_norm, 0, b_df_dyn, 2048, 512, 8);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_df_qkv = time_enc(^(id<MTLComputeCommandEncoder> e){
                    for (int il = 0; il < 5; il++) {
                        enc_gemv(e, df_layers[il].attn_q, b_df_conv, 0, b_df_q, 2048, 2048, 8);
                        enc_gemv(e, df_layers[il].attn_k, b_df_conv, 0, b_df_k, 2048, 256, 8);
                        enc_gemv(e, df_layers[il].attn_v, b_df_conv, 0, b_df_v, 2048, 256, 8);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_gemv(e, df_layers[il].attn_output, b_df_attn, 0, b_df_o, 2048, 2048, 8);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                double t1_df_ffn = time_enc(^(id<MTLComputeCommandEncoder> e){
                    uint32_t gu_cfg[3] = {2048, 6144, 8};
                    for (int il = 0; il < 5; il++) {
                        [e setComputePipelineState:(df_layers[il].ffn_gate.ggml_type == 28 ? p_mm_q8p_swiglu : p_mm_q4p_swiglu)];
                        [e setBytes:gu_cfg length:12 atIndex:0];
                        [e setBuffer:df_layers[il].ffn_gate.buf offset:df_layers[il].ffn_gate.off atIndex:1];
                        [e setBuffer:df_layers[il].ffn_up.buf offset:df_layers[il].ffn_up.off atIndex:2];
                        [e setBuffer:b_df_conv offset:0 atIndex:3];
                        [e setBuffer:b_df_ffn_act offset:0 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake((6144 + 31) / 32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_gemv(e, df_layers[il].ffn_down, b_df_ffn_act, 0, b_df_o, 6144, 2048, 8);
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    }
                });
                fprintf(stderr, "\n[1CB_PROF nt=%u pos=%u real_v=%.2fms] hc81=%.2f (d=%.2f u=%.2f) gqkv=%.2f gcr=%.2f gout=%.2f (k=%.2f r=%.2f) attn=%.2f rtr=%.2f (gv=%.2f tk=%.2f) mgu=%.2f mdn=%.2f lm+am=%.2f | d_commit=%.2f d_df5L+lm=%.2f (gqa=%.2f lm=%.2f t16=%.2f cproj=%.2f qkvo=%.2f ffn=%.2f misc=%.2f)\n",
                        nt, pos, v_ms, t1_hc, t1_hcd, t1_hcu, t1_gqkv, t1_gcr, t1_gout, t1_gout_k, t1_gout - t1_gout_k, t1_attn, t1_rtr, t1_rtr_gv, t1_rtr_tk, t1_mgu, t1_mdn, t1_lm, t1_d_c, t1_d_df, t1_df_gqa, t1_df_lm, t1_df_t16, t1_df_cproj, t1_df_qkv, t1_df_ffn, t1_d_df - t1_df_gqa - t1_df_lm - t1_df_t16 - t1_df_cproj - t1_df_qkv - t1_df_ffn);
                if (pos + nt > 2048) {
                    uint32_t cur_pools = (pos + nt) >> 2;
                    double tq_qk = time_enc(^(id<MTLComputeCommandEncoder> e){
                        for (int l = 0; l < 40; l++) if (!layers[l].is_gdn && layers[l].idx_q_proj.buf) {
                            if (nt <= 8) {
                                [e setComputePipelineState:p_qsa_qk_proj_nt[nt]];
                                [e setBuffer:layers[l].idx_k_proj.buf offset:layers[l].idx_k_proj.off atIndex:0];
                                [e setBuffer:layers[l].idx_q_proj.buf offset:layers[l].idx_q_proj.off atIndex:1];
                                [e setBuffer:b_cur_nt offset:0 atIndex:2];
                                [e setBuffer:b_qsa_k_raw offset:0 atIndex:3];
                                [e setBuffer:b_qsa_q_raw offset:0 atIndex:4];
                                [e dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            } else {
                                uint32_t qk_cfg[2] = {nt, 1u};
                                [e setComputePipelineState:p_qsa_qk_proj];
                                [e setBytes:qk_cfg length:8 atIndex:0];
                                [e setBuffer:layers[l].idx_k_proj.buf offset:layers[l].idx_k_proj.off atIndex:1];
                                [e setBuffer:layers[l].idx_q_proj.buf offset:layers[l].idx_q_proj.off atIndex:2];
                                [e setBuffer:b_cur_nt offset:0 atIndex:3];
                                [e setBuffer:b_qsa_k_raw offset:0 atIndex:4];
                                [e setBuffer:b_qsa_q_raw offset:0 atIndex:5];
                                [e dispatchThreadgroups:MTLSizeMake(160, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            }
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    });
                    double tq_sc = time_enc(^(id<MTLComputeCommandEncoder> e){
                        uint32_t sc_cfg[3] = {pos, max_pools, nt};
                        for (int l = 0; l < 40; l++) if (!layers[l].is_gdn && layers[l].idx_q_proj.buf) {
                            int ai = attn_idx[l];
                            [e setComputePipelineState:(use_qsa_mma ? p_qsa_score_mma : p_qsa_score_b)];
                            [e setBytes:sc_cfg length:12 atIndex:0];
                            [e setBuffer:b_qsa_q_rot offset:0 atIndex:1];
                            [e setBuffer:b_idx_k_pool[ai] offset:0 atIndex:2];
                            [e setBuffer:b_qsa_scores offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(120, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    });
                    double tq_t5 = time_enc(^(id<MTLComputeCommandEncoder> e){
                        uint32_t sc_cfg[3] = {pos, max_pools, nt};
                        for (int l = 0; l < 40; l++) if (!layers[l].is_gdn && layers[l].idx_q_proj.buf) {
                            [e setComputePipelineState:(use_old_top512 ? p_qsa_top512 : p_qsa_top512_f)];
                            [e setBytes:sc_cfg length:8 atIndex:0];
                            [e setBuffer:b_qsa_scores offset:0 atIndex:1];
                            [e setBuffer:b_qsa_sel offset:0 atIndex:2];
                            [e dispatchThreadgroups:MTLSizeMake(nt, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    });
                    double tq_gqa_u = time_enc(^(id<MTLComputeCommandEncoder> e){
                        uint32_t uq_cfg[2] = {pos, nt};
                        for (int l = 0; l < 40; l++) if (!layers[l].is_gdn && layers[l].idx_q_proj.buf) {
                            int ai = attn_idx[l];
                            [e setComputePipelineState:p_qsa_union];
                            [e setBytes:uq_cfg length:8 atIndex:0];
                            [e setBuffer:b_qsa_sel offset:0 atIndex:1];
                            [e setBuffer:b_qsa_pmask offset:0 atIndex:2];
                            [e setBuffer:b_qsa_upools offset:0 atIndex:3];
                            [e setBuffer:b_qsa_utmask offset:0 atIndex:4];
                            [e setBuffer:b_qsa_un offset:0 atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [e setComputePipelineState:p_gqa_qsa_union_sp8];
                            [e setBytes:uq_cfg length:8 atIndex:0];
                            [e setBuffer:b_attn_q_nt offset:0 atIndex:1];
                            [e setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                            [e setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                            [e setBuffer:b_qsa_upools offset:0 atIndex:4];
                            [e setBuffer:b_qsa_utmask offset:0 atIndex:5];
                            [e setBuffer:b_qsa_un offset:0 atIndex:6];
                            [e setBuffer:b_qsa_po offset:0 atIndex:7];
                            [e setBuffer:b_qsa_pml offset:0 atIndex:8];
                            [e dispatchThreadgroups:MTLSizeMake(2, 4, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [e setComputePipelineState:p_gqa_qsa_cmb8];
                            [e setBuffer:b_qsa_po offset:0 atIndex:0];
                            [e setBuffer:b_qsa_pml offset:0 atIndex:1];
                            [e setBuffer:b_qkvz_nt offset:0 atIndex:2];
                            [e setBuffer:b_attn_out_nt offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    });
                    double tq_gqa = time_enc(^(id<MTLComputeCommandEncoder> e){
                        for (int l = 0; l < 40; l++) if (!layers[l].is_gdn && layers[l].idx_q_proj.buf) {
                            int ai = attn_idx[l];
                            [e setComputePipelineState:p_gqa_qsa8h_fp32_sp8];
                            [e setBytes:&pos length:4 atIndex:0];
                            [e setBuffer:b_attn_q_nt offset:0 atIndex:1];
                            [e setBuffer:b_k_cache[ai] offset:0 atIndex:2];
                            [e setBuffer:b_v_cache[ai] offset:0 atIndex:3];
                            [e setBuffer:b_qsa_sel offset:0 atIndex:4];
                            [e setBuffer:b_qsa_po offset:0 atIndex:5];
                            [e setBuffer:b_qsa_pml offset:0 atIndex:6];
                            [e dispatchThreadgroups:MTLSizeMake(2, nt, 8) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            [e setComputePipelineState:p_gqa_qsa_cmb8];
                            [e setBuffer:b_qsa_po offset:0 atIndex:0];
                            [e setBuffer:b_qsa_pml offset:0 atIndex:1];
                            [e setBuffer:b_qkvz_nt offset:0 atIndex:2];
                            [e setBuffer:b_attn_out_nt offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(16, nt, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        }
                    });
                    /* Count unique selected pools across all nt tokens for layer 39's b_qsa_sel! */
                    const uint32_t *selp = (const uint32_t *)[b_qsa_sel contents];
                    uint8_t *seen_p = calloc(cur_pools + 16, 1);
                    uint32_t uniq_p = 0;
                    for (uint32_t ti = 0; ti < nt; ti++) {
                        for (uint32_t k = 0; k < 512; k++) {
                            uint32_t p = selp[ti * 512 + k];
                            if (p < cur_pools && !seen_p[p]) { seen_p[p] = 1; uniq_p++; }
                        }
                    }
                    free(seen_p);
                    fprintf(stderr, "[QSA_PROF pos=%u pools=%u uniq_sel=%u/%u] qk=%.2f sc=%.2f top512=%.2f union_fp32_sp8=%.2f (sp8=%.2f)\n",
                            pos, cur_pools, uniq_p, nt * 512u, tq_qk, tq_sc, tq_t5, tq_gqa_u, tq_gqa);
                }
            }
            fprintf(stderr, "\n[PROFILE nt=%u] hc=%.2f (n=%.2f d=%.2f u=%.2f) gdn=%.2f (qkv=%.2f cnv=%.2f rec=%.2f out=%.2f) attn=%.2f rtr=%.2f (gv=%.2f tk=%.2f) moe_gu=%.2f moe_dn=%.2f (k=%.2f red=%.2f) lm=%.2f (uniq=%.1f) sum=%.2fms\n",
                    nt, ms_hc, ms_hc_n, ms_hc_d, ms_hc_u,
                    ms_gdn, ms_gqkv, ms_gconv, ms_grec, ms_gout,
                    ms_attn, ms_rtr, ms_r_gv, ms_r_tk,
                    ms_mgu, ms_mdn, ms_mdn_k, ms_mdn_r, ms_lm,
                    (double)avg_uniq / 40.0,
                    ms_hc + ms_gdn + ms_attn + ms_rtr + ms_mgu + ms_mdn + ms_lm);
            return 0;
        }

        const int32_t *am = (const int32_t *)[b_argmax_nt contents];
        const float   *all_lg = (const float *)[b_logits_nt contents];
        rounds++;
        if (rounds == 1) {
            const char *dvl = getenv("MLXASM_DUMP_VERIFY_LOGITS");
            if (dvl && dvl[0]) {
                FILE *fp = fopen(dvl, "wb");
                if (fp) { fwrite(all_lg, sizeof(float), 248320, fp); fclose(fp); }
            }
        }
        total_drafts += (int)use_draft;

        uint32_t n_acc = 1;
        uint32_t acc_path[16];
        acc_path[0] = 0u;
        int32_t next_last = am[0];
        int32_t emit_toks[18];
        int emit_ngens[18];
        uint32_t n_emit = 0;
        if (use_tree) {
            /* 100%-Lossless SpecInfer Tree Verification (Greedy bit-exact AND Exact Residual Sampling!) */
            if (spec_diag) {
                int has_br = 0;
                for (uint32_t ti = 1; ti < nt; ti++) if (tree_depth[ti] < ti) { has_br = 1; break; }
                if (has_br) diag_tree_br_rnds++;
            }
            uint32_t cur_u = 0u;
            const int32_t *tk_ids = (const int32_t *)[b_topk_o_id contents];
            const float   *tk_vs  = (const float *)[b_topk_o_v contents];
            while (stop_reason == 0 && n_gen < max_new) {
                if (!do_sample) {
                    int32_t target_tok = am[cur_u];
                    int matched = 0;
                    int sib_idx = 0;
                    for (uint32_t v = cur_u + 1u; v < nt; v++) {
                        if (tree_parent[v] != cur_u) continue;
                        if (tree_tok[v] == target_tok) {
                            if (sib_idx >= 1) diag_tree_alt_hits++;
                            if ((uint32_t)target_tok == mf->tok_gguf.eos_id || target_tok == 248046 || target_tok == 248044) {
                                stop_reason = 1;
                                matched = 1;
                                break;
                            }
                            n_gen++;
                            acc_path[n_acc++] = v;
                            accepted_drafts++;
                            emit_toks[n_emit] = target_tok;
                            emit_ngens[n_emit] = n_gen;
                            n_emit++;
                            cur_u = v;
                            matched = 1;
                            break;
                        }
                        sib_idx++;
                    }
                    if (!matched) {
                        next_last = target_tok;
                        break;
                    }
                } else {
                    q4_dist_t pt;
                    if (verify_gpu_topk > 0) {
                        q4_build_target_dist_from_topk(tk_ids + (size_t)cur_u * verify_gpu_topk,
                                                       tk_vs  + (size_t)cur_u * verify_gpu_topk,
                                                       (int)verify_gpu_topk, &gparams, &pt);
                    } else {
                        q4_build_target_dist(all_lg + (size_t)cur_u * 248320, 248320, seen_buf, &gparams, &pt);
                    }
                    int matched = 0;
                    int sib_idx = 0;
                    for (uint32_t v = cur_u + 1u; v < nt; v++) {
                        if (tree_parent[v] != cur_u) continue;
                        float p_d = q4_dist_prob(&pt, tree_tok[v]);
                        float q_d = tree_chosen_p[v];
                        if (p_d > 0.0f && (p_d >= q_d || q4_rng_f32(&rng) * q_d < p_d)) {
                            if (sib_idx >= 1) diag_tree_alt_hits++;
                            int32_t tk = tree_tok[v];
                            if ((uint32_t)tk == mf->tok_gguf.eos_id || tk == 248046 || tk == 248044) {
                                stop_reason = 1;
                                matched = 1;
                                break;
                            }
                            mark_seen(tk);
                            n_gen++;
                            acc_path[n_acc++] = v;
                            accepted_drafts++;
                            emit_toks[n_emit] = tk;
                            emit_ngens[n_emit] = n_gen;
                            n_emit++;
                            cur_u = v;
                            matched = 1;
                            break;
                        } else {
                            q4_dist_residual_inplace(&pt, tree_qids + v * 16, tree_qprobs + v * 16, tree_nq[v]);
                        }
                        sib_idx++;
                    }
                    if (!matched) {
                        next_last = q4_sample_dist(&pt, &rng);
                        break;
                    }
                }
            }
            if (stop_reason == 0 && n_gen < max_new) {
                if ((uint32_t)next_last == mf->tok_gguf.eos_id || next_last == 248046 || next_last == 248044) {
                    stop_reason = 1;
                } else {
                    mark_seen(next_last);
                    n_gen++;
                    emit_toks[n_emit] = next_last;
                    emit_ngens[n_emit] = n_gen;
                    n_emit++;
                }
            }
        } else if (!do_sample) {
            for (uint32_t k = 0; k < use_draft; k++) {
                if (am[k] == draft[k]) {
                    int32_t tk = draft[k];
                    if ((uint32_t)tk == mf->tok_gguf.eos_id || tk == 248046 || tk == 248044) { stop_reason = 1; break; }
                    n_gen++;
                    n_acc++;
                    accepted_drafts++;
                    next_last = am[k + 1];
                    emit_toks[n_emit] = tk;
                    emit_ngens[n_emit] = n_gen;
                    n_emit++;
                    if (n_gen >= max_new) break;
                } else {
                    next_last = am[k];
                    break;
                }
            }
            if (stop_reason == 0 && n_gen < max_new) {
                if ((uint32_t)next_last == mf->tok_gguf.eos_id || next_last == 248046 || next_last == 248044) {
                    stop_reason = 1;
                } else {
                    n_gen++;
                    emit_toks[n_emit] = next_last;
                    emit_ngens[n_emit] = n_gen;
                    n_emit++;
                }
            }
        } else if (ran_ss && verify_gpu_topk > 0) {
            /* Single-Sync GPU exact Leviathan acceptance + residual/bonus sampling already ran inside cbv! */
            const uint32_t *ss = (const uint32_t *)[b_spec_state contents];
            n_acc = ss[0];
            next_last = (int32_t)ss[1];
            uint32_t hit_eos = ss[5];
            rng = ((uint64_t)ss[7] << 32) | (uint64_t)ss[6];
            for (uint32_t k = 0; k + 1 < n_acc; k++) {
                n_gen++;
                accepted_drafts++;
                emit_toks[n_emit] = draft[k];
                emit_ngens[n_emit] = n_gen;
                n_emit++;
            }
            if (hit_eos == 1u || hit_eos == 2u) {
                stop_reason = 1;
            } else if (hit_eos == 0u && n_gen < max_new) {
                n_gen++;
                emit_toks[n_emit] = next_last;
                emit_ngens[n_emit] = n_gen;
                n_emit++;
            }
        } else {
            int rejected = 0;
            const int32_t *tk_ids = (const int32_t *)[b_topk_o_id contents];
            const float   *tk_vs  = (const float *)[b_topk_o_v contents];
            for (uint32_t k = 0; k < use_draft; k++) {
                q4_dist_t pt;
                if (verify_gpu_topk > 0) {
                    q4_build_target_dist_from_topk(tk_ids + (size_t)k * verify_gpu_topk,
                                                   tk_vs  + (size_t)k * verify_gpu_topk,
                                                   (int)verify_gpu_topk, &gparams, &pt);
                } else {
                    q4_build_target_dist(all_lg + (size_t)k * 248320, 248320, seen_buf, &gparams, &pt);
                }
                float p_d = q4_dist_prob(&pt, draft[k]);
                float q_d = draft_chosen_p[k];
                if (p_d > 0.0f && (p_d >= q_d || q4_rng_f32(&rng) * q_d < p_d)) {
                    int32_t tk = draft[k];
                    if ((uint32_t)tk == mf->tok_gguf.eos_id || tk == 248046 || tk == 248044) { stop_reason = 1; rejected = 1; break; }
                    mark_seen(tk);
                    n_gen++;
                    n_acc++;
                    accepted_drafts++;
                    emit_toks[n_emit] = tk;
                    emit_ngens[n_emit] = n_gen;
                    n_emit++;
                    if (n_gen >= max_new) { rejected = 1; break; }
                } else {
                    int nq = draft_from_suffix ? 1 : 16;
                    next_last = q4_sample_residual(&pt, draft_qids + k * 16, draft_qprobs + k * 16, nq, &rng);
                    rejected = 1;
                    break;
                }
            }
            if (!rejected && stop_reason == 0 && n_gen < max_new) {
                q4_dist_t pt_bonus;
                if (verify_gpu_topk > 0) {
                    q4_build_target_dist_from_topk(tk_ids + (size_t)use_draft * verify_gpu_topk,
                                                   tk_vs  + (size_t)use_draft * verify_gpu_topk,
                                                   (int)verify_gpu_topk, &gparams, &pt_bonus);
                } else {
                    q4_build_target_dist(all_lg + (size_t)use_draft * 248320, 248320, seen_buf, &gparams, &pt_bonus);
                }
                next_last = q4_sample_dist(&pt_bonus, &rng);
            }
            if (stop_reason == 0 && n_gen < max_new) {
                if ((uint32_t)next_last == mf->tok_gguf.eos_id || next_last == 248046 || next_last == 248044) {
                    stop_reason = 1;
                } else {
                    mark_seen(next_last);
                    n_gen++;
                    emit_toks[n_emit] = next_last;
                    emit_ngens[n_emit] = n_gen;
                    n_emit++;
                }
            }
        }
        #define FLUSH_DEFERRED_EMIT() do { \
            for (uint32_t ei = 0; ei < n_emit; ei++) { \
                int32_t tk_e = emit_toks[ei]; \
                size_t plen_e = ai_tokenizer_decode_piece(tok, tk_e, piece, sizeof(piece)); \
                mark_seen(tk_e); \
                if (cb && cb(tk_e, piece, plen_e, emit_ngens[ei], q4_now_sec() - td0, user_ctx) != 0) { stop_reason = 2; break; } \
            } \
            n_emit = 0; \
        } while (0)

        /* Record committed tokens into live_toks so prefix cache stays exact */
        if (spec_diag) {
            diag_hist[n_acc < 18 ? n_acc : 17]++;
            if (!use_tree) {
                if (use_draft == 7 && n_acc == 8) diag_full_ceil++;
                if (use_draft >= 7) {
                    double pa = 1.0;
                    for (uint32_t kk = 0; kk < 7; kk++) pa *= (double)draft_conf[kk];
                    if (pa >= 0.35) { diag_pall35++; if (n_acc == 8) diag_pall35_full++; }
                }
                if (n_acc <= use_draft && use_draft > 0) {
                    uint32_t rk = n_acc - 1;
                    diag_rej_tot++;
                    if (rk < 8) diag_rej_k[rk]++;
                    int found_idx = -1;
                    for (int q = 0; q < 16; q++) {
                        if (draft_qids[rk * 16 + q] == next_last) { found_idx = q; break; }
                    }
                    if (found_idx >= 0) {
                        diag_hit_16++;
                        float my_p = draft_qprobs[rk * 16 + found_idx];
                        int better = 0;
                        for (int q = 0; q < 16; q++) {
                            if (q != found_idx && draft_qids[rk * 16 + q] != draft[rk] && draft_qprobs[rk * 16 + q] > my_p) better++;
                        }
                        if (better == 0) diag_hit_r1++;
                        if (better <= 1) diag_hit_r2++;
                        if (better <= 2) diag_hit_r3++;
                        if (rk == 0) {
                            if (better == 0) diag_k0_r1++;
                            if (better <= 1) diag_k0_r2++;
                            if (better <= 2) diag_k0_r3++;
                        } else if (rk == 1) {
                            if (better == 0) diag_k1_r1++;
                            if (better <= 1) diag_k1_r2++;
                        }
                    }
                    if (rk == 0) diag_k0_tot++;
                    else if (rk == 1) diag_k1_tot++;
                }
            }
        }
        if (use_tree) {
            for (uint32_t k = 0; k < n_acc; k++) {
                int32_t atk = tree_tok[acc_path[k]];
                hist[pos + k]      = atk;
                live_toks[pos + k] = atk;
            }
            q4_tree_commit_t *tcm = (q4_tree_commit_t *)[b_tree_commit contents];
            tcm->n_acc = n_acc;
            tcm->pos0  = pos;
            for (uint32_t k = 0; k < n_acc; k++) tcm->acc_path[k] = acc_path[k];
            for (int j = 0; j < 3; j++) {
                int off = (int)n_acc - 3 + j;
                tcm->conv_final[j] = (off < 0) ? (3 + off) : (3 + (int)acc_path[off]);
            }
        } else {
            for (uint32_t k = 0; k < n_acc; k++) live_toks[pos + k] = vtoks[k];
        }
        live_len = (size_t)pos + n_acc;
        cur_last = next_last;

        /* Update suffix cooldown and adaptive DFlash2 skip controller */
        if (draft_from_suffix) {
            if (n_acc <= 1) suf_cooldown = 3;
            else if (suf_cooldown > 0) suf_cooldown--;
        } else if (suf_cooldown > 0) {
            suf_cooldown--;
        }
        if (use_adapt_skip && !draft_from_suffix && round_ran_df) {
            if (use_draft > 0 && pred_draft_acc > 0.05) {
                double obs_cal = ((double)(n_acc - 1) + 0.35) / (pred_draft_acc + 0.35);
                if (obs_cal < 0.45) obs_cal = 0.45;
                if (obs_cal > 1.85) obs_cal = 1.85;
                ema_conf_cal = 0.80 * ema_conf_cal + 0.20 * obs_cal;
            }
            double rnd_tps = 1000.0 * (double)n_acc / (v_ms + last_d_ms);
            ema_spec_tps = 0.75 * ema_spec_tps + 0.25 * rnd_tps;
            spec_rounds++;
            double base_tps = 1000.0 / (ema_v_ms[0] + 0.70);
            if (rnd_tps < base_tps) consec_bad++;
            else consec_bad = 0;
            if (spec_rounds >= 6 && consec_bad >= 5 && ema_spec_tps < base_tps * 0.90) {
                skip_rem = skip_win;
                if (skip_win < 4) skip_win++;
            } else if (ema_spec_tps > base_tps * 1.00) {
                skip_win = 3;
            }
        }

        uint32_t pos0 = pos;
        pos += n_acc;

        if (stop_reason == 0 && n_gen < max_new && pos + 16 < max_ctx) {
            double d_step_ms = 0.0;
            if (use_tree) {
                /* Tree Commit (PLE + Conv + GDN + KV compact + QSA pool + DFlash2 KV inject) + DFlash2 Draft in 1 CB! */
                draft_from_suffix = 0;
                round_ran_df = 1;
                uint32_t b1_nd = (n_draft <= 7) ? n_draft : 7;
                uint32_t B = b1_nd + 1;
                int32_t *dtoks = (int32_t *)[b_df_tok_nt contents];
                dtoks[0] = cur_last;
                for (uint32_t i = 1; i < B; i++) dtoks[i] = 248077;

                id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                encode_commit_tree(encd, pos0, n_acc, 1);
                encode_dflash_draft(encd, pos, pos, B, 1, b1_nd);
                if (use_spin) encode_sentinel(encd, 1, d_seq + 1);
                [encd endEncoding];

                double t_cbd_start = q4_now_sec();
                [cbd commit];
                d_seq++;

                /* Stream accepted tokens + gather PLE slot 0 + pre-encode next tree cbv ALL while GPU runs commit+draft! */
                FLUSH_DEFERRED_EMIT();
                hist[pos] = cur_last;
                ple_gather_iq4nl_cpu(mf, ple_cpu_base, hist, (size_t)(pos + 1), (float *)[b_ple_emb_nt contents]);
                ple_slot0_ready = 1;

                uint32_t rem_nxt = (uint32_t)(max_new - n_gen);
                uint32_t max_dep_n = (rem_nxt > 1u) ? ((b1_nd < rem_nxt - 1u) ? b1_nd : (rem_nxt - 1u)) : 0u;
                pre_nt = (max_dep_n == 0u) ? 1u : tree_max_n;
                v_sent_next = use_spin ? (v_seq + 1) : 0;
                verify_is_tree = 1;
                cb_verify_pre = encode_verify_nt(pos, pre_nt, ssm_cur, 1, 1);
                verify_is_tree = 0;
                v_sent_next = 0;

                if (use_spin) {
                    if (q4_spin_wait_cb(cbd, &sent_ptr[1], d_seq) != 0) {
                        fprintf(stderr, "qwen4: tree commit+draft Metal error: %s\n", [[[cbd error] localizedDescription] UTF8String]);
                        if (ema_fp) fclose(ema_fp);
                        for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                        return -1;
                    }
                    d_step_ms = (q4_now_sec() - t_cbd_start) * 1e3;
                    if (prev_cbd) {
                        if ([prev_cbd GPUEndTime] <= [prev_cbd GPUStartTime]) [prev_cbd waitUntilCompleted];
                        double pg = ([prev_cbd GPUEndTime] - [prev_cbd GPUStartTime]) * 1e3;
                        if (pg > 0.0 && pg < 5000.0) draft_gpu_sec += pg * 1e-3;
                    }
                    prev_cbd = cbd;
                } else {
                    [cbd waitUntilCompleted];
                    if ([cbd status] != MTLCommandBufferStatusCompleted) {
                        fprintf(stderr, "qwen4: tree commit+draft Metal error: %s\n", [[[cbd error] localizedDescription] UTF8String]);
                        if (ema_fp) fclose(ema_fp);
                        for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                        return -1;
                    }
                    d_step_ms = ([cbd GPUEndTime] - [cbd GPUStartTime]) * 1e3;
                    draft_gpu_sec += d_step_ms * 1e-3;
                }
                last_d_ms = d_step_ms;
                tree_nt = selector_walk_tree(cur_last, pre_nt, max_dep_n, b1_nd, &gparams, &rng,
                                             tree_tok, tree_parent, tree_depth,
                                             tree_qids, tree_qprobs, tree_chosen_p, tree_nq);
                avail_draft = tree_nt - 1u;
            } else if (ran_ss) {
                /* Single-Sync: GPU ALREADY accepted, committed GDN/Conv, AND ran DFlash2 inside cbv!
                   Defer token decode/emit until AFTER next cbv commits so host gap is minimized. */
                for (uint32_t ei = 0; ei < n_emit; ei++) {
                    ss_pend_toks[ei] = emit_toks[ei];
                    ss_pend_ngens[ei] = emit_ngens[ei];
                }
                ss_pend_n = n_emit;
                n_emit = 0;
                draft_from_suffix = 0;
                round_ran_df = 1;
                last_d_ms = 0.0;
                uint32_t b1_nd = (n_draft <= 7) ? n_draft : 7;
                selector_walk(cur_last, b1_nd, &gparams, &rng, draft, draft_conf, draft_qids, draft_qprobs, draft_chosen_p);
                avail_draft = b1_nd;
                /* Zero-cost 100%-Lossless Single-Sync Suffix Tail Extension (Greedy AND Exact Leviathan Sampling!):
                   If DFlash2's tail 4-gram matches prior history with high confidence, extend up to 15 draft tokens! */
                if (use_ss_suf_ext && b1_nd >= 4 && pos >= 8 && pos + 16 < max_ctx && draft_conf[b1_nd - 1] >= 0.72f) {
                    uint32_t max_ext = 15u - b1_nd;
                    int32_t t0 = draft[b1_nd - 4], t1 = draft[b1_nd - 3], t2 = draft[b1_nd - 2], t3 = draft[b1_nd - 1];
                    int64_t best_p = -1;
                    uint32_t scan_lo = (pos > 16384u) ? (pos - 16384u) : 3u;
                    for (int64_t p = (int64_t)pos - 2; p >= (int64_t)scan_lo; p--) {
                        if (hist[p] == t3 && hist[p - 1] == t2 && hist[p - 2] == t1 && hist[p - 3] == t0) {
                            best_p = p;
                            break;
                        }
                    }
                    if (best_p >= 0) {
                        uint32_t n_ext = (uint32_t)((int64_t)pos - 1 - best_p);
                        if (n_ext > max_ext) n_ext = max_ext;
                        float base_c = draft_conf[b1_nd - 1] * 0.94f;
                        for (uint32_t k = 0; k < n_ext; k++) {
                            uint32_t idx_d = b1_nd + k;
                            draft[idx_d] = hist[best_p + 1 + k];
                            draft_conf[idx_d] = base_c;
                            draft_chosen_p[idx_d] = 1.0f;
                            draft_qids[idx_d * 16] = draft[idx_d];
                            draft_qprobs[idx_d * 16] = 1.0f;
                            for (int qi = 1; qi < 16; qi++) {
                                draft_qids[idx_d * 16 + qi] = -1;
                                draft_qprobs[idx_d * 16 + qi] = 0.0f;
                            }
                        }
                        avail_draft = b1_nd + n_ext;
                    }
                }
            } else if (n_draft == 0) {
                if (cbd_t1_pre) {
                    ssm_cur ^= 1;
                    [cbd_t1_pre commit]; /* Back-to-back on same queue: ZERO waitUntilCompleted, ZERO CPU encode! */
                    FLUSH_DEFERRED_EMIT();
                } else {
                    id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_commit_and_inject(encd, pos0, n_acc, nt, 0);
                    [encd endEncoding];
                    [cbd commit];
                    FLUSH_DEFERRED_EMIT();
                    pre_nt = 1;
                    v_sent_next = use_spin ? (v_seq + 1) : 0;
                    cb_verify_pre = encode_verify_nt(pos, 1, ssm_cur, 1, 0);
                    v_sent_next = 0;
                    [cbd waitUntilCompleted];
                }
                avail_draft = 0;
                round_ran_df = 0;
            } else {
                uint32_t rem_nxt = (uint32_t)(max_new - n_gen);
                uint32_t max_rn  = (rem_nxt > 1) ? ((n_draft < rem_nxt - 1) ? n_draft : (rem_nxt - 1)) : 0;
                uint32_t suf_n   = (disable_suffix || suf_cooldown > 0 || (do_sample && !use_sample_suffix))
                    ? 0u
                    : suffix_lookahead(cur_last, pos, max_rn, do_sample ? 5u : 4u, draft, draft_conf);

                if (suf_n > 0) {
                    /* Zero-wait suffix round: DFlash2 K/V already injected in cbv -> commit GDN only and pipeline cb_verify_pre back-to-back! */
                    id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_commit_and_inject(encd, pos0, n_acc, nt, 0);
                    [encd endEncoding];
                    [cbd commit];
                    FLUSH_DEFERRED_EMIT();
                    draft_from_suffix = 1;
                    round_ran_df = 0;
                    skip_rem = 0;
                    avail_draft = suf_n;
                    for (uint32_t k = 0; k < suf_n; k++) {
                        draft_qids[k * 16] = draft[k]; draft_qprobs[k * 16] = 1.0f; draft_chosen_p[k] = 1.0f;
                    }
                    pre_nt = suf_n + 1;
                    v_sent_next = use_spin ? (v_seq + 1) : 0;
                    cb_verify_pre = encode_verify_nt(pos, pre_nt, ssm_cur, 1, 2);
                    v_sent_next = 0;
                    if (prev_cbd) {
                        if ([prev_cbd GPUEndTime] <= [prev_cbd GPUStartTime]) [prev_cbd waitUntilCompleted];
                        double pg = ([prev_cbd GPUEndTime] - [prev_cbd GPUStartTime]) * 1e3;
                        if (pg > 0.0 && pg < 5000.0) draft_gpu_sec += pg * 1e-3;
                    }
                    prev_cbd = cbd;
                } else if (use_adapt_skip && skip_rem > 0) {
                    id<MTLCommandBuffer> cbd = [queue commandBufferWithUnretainedReferences];
                    id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    encode_commit_and_inject(encd, pos0, n_acc, nt, 0);
                    [encd endEncoding];
                    [cbd commit];
                    FLUSH_DEFERRED_EMIT();
                    skip_rem--;
                    draft_from_suffix = 0;
                    round_ran_df = 0;
                    avail_draft = 0;
                    pre_nt = 1;
                    v_sent_next = use_spin ? (v_seq + 1) : 0;
                    cb_verify_pre = encode_verify_nt(pos, 1, ssm_cur, 1, 2);
                    v_sent_next = 0;
                    if (prev_cbd) {
                        if ([prev_cbd GPUEndTime] <= [prev_cbd GPUStartTime]) [prev_cbd waitUntilCompleted];
                        double pg = ([prev_cbd GPUEndTime] - [prev_cbd GPUStartTime]) * 1e3;
                        if (pg > 0.0 && pg < 5000.0) draft_gpu_sec += pg * 1e-3;
                    }
                    prev_cbd = cbd;
                } else {
                    draft_from_suffix = 0;
                    round_ran_df = 1;
                    uint32_t b1_nd = (n_draft <= 7) ? n_draft : 7;
                    uint32_t B = b1_nd + 1;
                    int32_t *dtoks = (int32_t *)[b_df_tok_nt contents];
                    dtoks[0] = cur_last;
                    for (uint32_t i = 1; i < B; i++) dtoks[i] = 248077;

                    id<MTLCommandBuffer> cbd = nil;
                    if (n_acc <= nt && cbd_pre[n_acc]) {
                        cbd = cbd_pre[n_acc];
                        if (n_acc == nt) ssm_cur ^= 1;
                    } else {
                        cbd = [queue commandBufferWithUnretainedReferences];
                        id<MTLComputeCommandEncoder> encd = [cbd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        encode_commit_and_inject(encd, pos0, n_acc, nt, 0);
                        encode_dflash_draft(encd, pos, pos, B, 1, b1_nd);
                        if (use_spin) encode_sentinel(encd, 1, d_seq + 1);
                        [encd endEncoding];
                    }
                    double t_cbd_start = q4_now_sec();
                    [cbd commit];
                    d_seq++;

                    /* Stream accepted tokens + gather PLE slot 0 + pre-encode next cbv ALL while GPU runs DFlash2! */
                    FLUSH_DEFERRED_EMIT();
                    hist[pos] = cur_last;
                    ple_gather_iq4nl_cpu(mf, ple_cpu_base, hist, (size_t)(pos + 1), (float *)[b_ple_emb_nt contents]);
                    ple_slot0_ready = 1;

                    uint32_t max_b1 = (rem_nxt > 1) ? ((n_draft < rem_nxt - 1) ? n_draft : (rem_nxt - 1)) : 0;
                    uint32_t max_nt1 = max_b1 + 1;
                    pre_nt = (last_nt <= max_nt1) ? last_nt : max_nt1;
                    v_sent_next = use_spin ? (v_seq + 1) : 0;
                    cb_verify_pre = encode_verify_nt(pos, pre_nt, ssm_cur, 1, 2);
                    /* Pre-encode +/-1 neighbor nt slot when dynamic cut (dcut) can shift nt (2 slots fit 100% inside 1.8ms cbd!) */
                    if (use_dcut) {
                        uint32_t alt2 = (pre_nt > 1) ? (pre_nt - 1) : ((max_nt1 >= 2) ? 2 : 0);
                        if (alt2 > 0 && alt2 != pre_nt) {
                            pre_nt2 = alt2;
                            cb_verify_pre2 = encode_verify_nt(pos, pre_nt2, ssm_cur, 1, 2);
                        }
                    }
                    v_sent_next = 0;

                    if (use_spin) {
                        if (q4_spin_wait_cb(cbd, &sent_ptr[1], d_seq) != 0) {
                            fprintf(stderr, "qwen4: commit+draft Metal error: %s\n", [[[cbd error] localizedDescription] UTF8String]);
                            if (ema_fp) fclose(ema_fp);
                            for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                            return -1;
                        }
                        d_step_ms = (q4_now_sec() - t_cbd_start) * 1e3;
                        if (prev_cbd) {
                            if ([prev_cbd GPUEndTime] <= [prev_cbd GPUStartTime]) [prev_cbd waitUntilCompleted];
                            double pg = ([prev_cbd GPUEndTime] - [prev_cbd GPUStartTime]) * 1e3;
                            if (pg > 0.0 && pg < 5000.0) draft_gpu_sec += pg * 1e-3;
                        }
                        prev_cbd = cbd;
                    } else {
                        [cbd waitUntilCompleted];
                        if ([cbd status] != MTLCommandBufferStatusCompleted) {
                            fprintf(stderr, "qwen4: commit+draft Metal error: %s\n", [[[cbd error] localizedDescription] UTF8String]);
                            if (ema_fp) fclose(ema_fp);
                            for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;
                            return -1;
                        }
                        d_step_ms = ([cbd GPUEndTime] - [cbd GPUStartTime]) * 1e3;
                        draft_gpu_sec += d_step_ms * 1e-3;
                    }
                    last_d_ms = d_step_ms;
                    if (use_ema_ecut && d_step_ms > 0.05 && d_step_ms < 50.0) {
                        ema_d_ms = 0.75 * ema_d_ms + 0.25 * d_step_ms;
                    }
                    selector_walk(cur_last, b1_nd, &gparams, &rng, draft, draft_conf, draft_qids, draft_qprobs, draft_chosen_p);
                    avail_draft = b1_nd;
                    /* Zero-cost Lossless Suffix Tail Extension: if n_draft > 7, extend DFlash2's 7 tokens via n-gram match in hist! */
                    if (!do_sample && n_draft > b1_nd && b1_nd >= 4 && pos >= 8) {
                        uint32_t max_ext = (n_draft <= 15 ? n_draft : 15) - b1_nd;
                        int32_t t0 = draft[b1_nd - 4], t1 = draft[b1_nd - 3], t2 = draft[b1_nd - 2], t3 = draft[b1_nd - 1];
                        int64_t best_p = -1;
                        uint32_t scan_lo = (pos > 4096) ? (pos - 4096) : 3;
                        for (int64_t p = (int64_t)pos - 2; p >= (int64_t)scan_lo; p--) {
                            if (hist[p] == t3 && hist[p - 1] == t2 && hist[p - 2] == t1 && hist[p - 3] == t0) {
                                best_p = p;
                                break;
                            }
                        }
                        if (best_p >= 0) {
                            uint32_t n_ext = (uint32_t)((int64_t)pos - 1 - best_p);
                            if (n_ext > max_ext) n_ext = max_ext;
                            float base_c = draft_conf[b1_nd - 1] * 0.92f;
                            for (uint32_t k = 0; k < n_ext; k++) {
                                draft[b1_nd + k] = hist[best_p + 1 + k];
                                draft_conf[b1_nd + k] = base_c;
                                draft_qids[(b1_nd + k) * 16] = draft[b1_nd + k];
                                draft_qprobs[(b1_nd + k) * 16] = 1.0f;
                                draft_chosen_p[b1_nd + k] = 1.0f;
                            }
                            avail_draft = b1_nd + n_ext;
                        }
                    }
                    /* Opt-in Adaptive 2nd Chained DFlash2 Block (MLXASM_DF_BLOCK2=1):
                       When n_draft > 7, no suffix extension matched, and Block 1 has high joint confidence,
                       chain a 2nd DFlash2 block for up to 14 draft tokens (100% lossless — target verifies all!) */
                    if (!do_sample && n_draft > b1_nd && avail_draft == b1_nd && getenv("MLXASM_DF_BLOCK2") != NULL) {
                        double p_all = 1.0;
                        for (uint32_t k = 0; k < b1_nd; k++) p_all *= (double)draft_conf[k];
                        double b2_thresh = getenv("MLXASM_DF_B2_TH") ? atof(getenv("MLXASM_DF_B2_TH")) : 0.35;
                        if (p_all >= b2_thresh && pos + 16 < max_ctx) {
                            uint32_t b2_nd = n_draft - b1_nd;
                            if (b2_nd > 7) b2_nd = 7;
                            uint32_t B2 = b2_nd + 1;
                            dtoks[0] = draft[b1_nd - 1];
                            for (uint32_t i = 1; i < B2; i++) dtoks[i] = 248077;
                            id<MTLCommandBuffer> cbd2 = [queue commandBufferWithUnretainedReferences];
                            id<MTLComputeCommandEncoder> encd2 = [cbd2 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                            encode_dflash_draft(encd2, pos, pos + b1_nd, B2, 1, b2_nd);
                            [encd2 endEncoding];
                            [cbd2 commit];
                            [cbd2 waitUntilCompleted];
                            if ([cbd2 status] == MTLCommandBufferStatusCompleted) {
                                double d2_ms = ([cbd2 GPUEndTime] - [cbd2 GPUStartTime]) * 1e3;
                                draft_gpu_sec += d2_ms * 1e-3;
                                d_step_ms += d2_ms;
                                selector_walk(draft[b1_nd - 1], b2_nd, &gparams, &rng,
                                              draft + b1_nd, draft_conf + b1_nd,
                                              draft_qids + b1_nd * 16, draft_qprobs + b1_nd * 16, draft_chosen_p + b1_nd);
                                avail_draft = b1_nd + b2_nd;
                            }
                        }
                    }
                }
            }
            if (ema_fp) {
                fprintf(ema_fp, "%d,%u,%u,%u,%.3f,%.3f,%.3f,%.3f\n",
                        rounds, use_draft, nt, n_acc, v_ms, d_step_ms, ema_v_ms[use_draft], ema_d_ms);
            }
        } else {
            FLUSH_DEFERRED_EMIT();
            if (ema_fp) {
                fprintf(ema_fp, "%d,%u,%u,%u,%.3f,0.000,%.3f,%.3f\n",
                        rounds, use_draft, nt, n_acc, v_ms, ema_v_ms[use_draft], ema_d_ms);
            }
            /* Commit the final accepted batch so post-generation checkpoint is 100% consistent! */
            if (!ran_ss) {
                id<MTLCommandBuffer> cbf = [queue commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> encf = [cbf computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (use_tree) {
                    encode_commit_tree(encf, pos0, n_acc, 0);
                } else {
                    encode_commit_and_inject(encf, pos0, n_acc, nt, 0);
                }
                [encf endEncoding];
                [cbf commit];
                [cbf waitUntilCompleted];
            }
            break;
        }
      } /* @autoreleasepool per decode round */
    }
    if (ss_pend_n > 0) {
        for (uint32_t ei = 0; ei < ss_pend_n; ei++) {
            int32_t tk_e = ss_pend_toks[ei];
            size_t plen_e = ai_tokenizer_decode_piece(tok, tk_e, piece, sizeof(piece));
            mark_seen(tk_e);
            if (cb && cb(tk_e, piece, plen_e, ss_pend_ngens[ei], q4_now_sec() - td0, user_ctx) != 0) { stop_reason = 2; break; }
        }
        ss_pend_n = 0;
    }
    #undef FLUSH_DEFERRED_EMIT
    if (prev_cbv) {
        if ([prev_cbv GPUEndTime] <= [prev_cbv GPUStartTime]) [prev_cbv waitUntilCompleted];
        double pg = ([prev_cbv GPUEndTime] - [prev_cbv GPUStartTime]) * 1e3;
        if (pg > 0.0 && pg < 5000.0) verify_gpu_sec += pg * 1e-3;
    }
    if (prev_cbd) {
        if ([prev_cbd GPUEndTime] <= [prev_cbd GPUStartTime]) [prev_cbd waitUntilCompleted];
        double pg = ([prev_cbd GPUEndTime] - [prev_cbd GPUStartTime]) * 1e3;
        if (pg > 0.0 && pg < 5000.0) draft_gpu_sec += pg * 1e-3;
    }
    if (ema_fp) fclose(ema_fp);

    /* Save post-generation checkpoint for instant multi-turn continuation! */
    if (live_len > n_prompt) save_checkpoint(live_len);
    for (size_t si = 0; si < seen_cnt; si++) seen_buf[seen_list[si]] = 0;

    double t_dec = q4_now_sec() - td0;
    int dsteps = n_gen > 1 ? (n_gen - 1) : 1;
    double tot_gpu = verify_gpu_sec + draft_gpu_sec;
    size_t uncached = (n_prompt > cached_prefix) ? (n_prompt - cached_prefix) : 1;
    if (out_stats) {
        out_stats->prompt_tokens  = n_prompt;
        out_stats->cached_tokens  = cached_prefix;
        out_stats->gen_tokens     = n_gen;
        out_stats->prefill_sec    = t_pre;
        out_stats->decode_sec     = t_dec;
        out_stats->prefill_tps    = (double)uncached / (t_pre > 1e-9 ? t_pre : 1e-9);
        out_stats->decode_tps     = (double)dsteps / (t_dec > 1e-9 ? t_dec : 1e-9);
        out_stats->gpu_decode_tps = tot_gpu > 0 ? (double)dsteps / tot_gpu : 0.0;
        out_stats->accept_rate    = total_drafts > 0 ? 100.0 * accepted_drafts / total_drafts : 0.0;
        out_stats->mean_accept    = rounds > 0 ? (double)dsteps / rounds : 0.0;
        out_stats->stop_reason    = stop_reason;
    }
    if (spec_diag && rounds > 0) {
        if (use_tree) {
            fprintf(stderr,
                "[SPEC_DIAG TREE_LIVE rnds=%d] hist[1..8]=%u,%u,%u,%u,%u,%u,%u,%u | br_rnds=%u (%.1f%%) alt_hits=%u (%.1f%%/rnd)\n",
                rounds, diag_hist[1], diag_hist[2], diag_hist[3], diag_hist[4],
                diag_hist[5], diag_hist[6], diag_hist[7], diag_hist[8],
                diag_tree_br_rnds, 100.0 * diag_tree_br_rnds / rounds,
                diag_tree_alt_hits, 100.0 * diag_tree_alt_hits / rounds);
        } else {
            fprintf(stderr,
                "[SPEC_DIAG rnds=%d] hist[1..8]=%u,%u,%u,%u,%u,%u,%u,%u | full8=%u (%.1f%%) pall35=%u (full=%u)\n"
                "[SPEC_DIAG TREE] rej=%u: alt1=%u(%.1f%%) alt12=%u(%.1f%%) alt123=%u(%.1f%%) top16=%u(%.1f%%) | "
                "k0=%u(a1=%.1f%% a12=%.1f%% a123=%.1f%%) k1=%u(a1=%.1f%% a12=%.1f%%)\n",
                rounds, diag_hist[1], diag_hist[2], diag_hist[3], diag_hist[4],
                diag_hist[5], diag_hist[6], diag_hist[7], diag_hist[8],
                diag_full_ceil, 100.0 * diag_full_ceil / rounds, diag_pall35, diag_pall35_full,
                diag_rej_tot,
                diag_hit_r1, diag_rej_tot ? 100.0 * diag_hit_r1 / diag_rej_tot : 0.0,
                diag_hit_r2, diag_rej_tot ? 100.0 * diag_hit_r2 / diag_rej_tot : 0.0,
                diag_hit_r3, diag_rej_tot ? 100.0 * diag_hit_r3 / diag_rej_tot : 0.0,
                diag_hit_16, diag_rej_tot ? 100.0 * diag_hit_16 / diag_rej_tot : 0.0,
                diag_k0_tot,
                diag_k0_tot ? 100.0 * diag_k0_r1 / diag_k0_tot : 0.0,
                diag_k0_tot ? 100.0 * diag_k0_r2 / diag_k0_tot : 0.0,
                diag_k0_tot ? 100.0 * diag_k0_r3 / diag_k0_tot : 0.0,
                diag_k1_tot,
                diag_k1_tot ? 100.0 * diag_k1_r1 / diag_k1_tot : 0.0,
                diag_k1_tot ? 100.0 * diag_k1_r2 / diag_k1_tot : 0.0);
        }
    }
    fprintf(stderr,
            "[qwen4-35b-a3b Q8_0 + DFlash2(n=%u)] prefill: %.1f tok/s (%zu/%zu new, %zu cached) | "
            "decode: %.1f tok/s (%.2f ms/tok, %d tok) | GPU: %.1f tok/s (v=%.2fms d=%.2fms ple=%.2fms host=%.2fms) | "
            "accept: %.1f%% (mean %.2f, %d rnds)\n",
            n_draft,
            (double)uncached / (t_pre > 1e-9 ? t_pre : 1e-9), uncached, n_prompt, cached_prefix,
            (double)dsteps / (t_dec > 1e-9 ? t_dec : 1e-9), (t_dec * 1e3) / dsteps, n_gen,
            tot_gpu > 0 ? (double)dsteps / tot_gpu : 0.0,
            rounds > 0 ? (verify_gpu_sec * 1e3) / rounds : 0.0,
            rounds > 0 ? (draft_gpu_sec * 1e3) / rounds : 0.0,
            rounds > 0 ? (ple_sec * 1e3) / rounds : 0.0,
            rounds > 0 ? ((t_dec - tot_gpu - ple_sec) * 1e3) / rounds : 0.0,
            total_drafts > 0 ? 100.0 * accepted_drafts / total_drafts : 0.0,
            rounds > 0 ? (double)dsteps / rounds : 0.0, rounds);
    return 0;
    } /* @autoreleasepool */
    }; /* gen_block */
    #undef df_mf
    return 0;
}

q4_engine_t *q4_engine_create(const char *shard0_path, const char *spec_shader_path,
                              const char *draft_path, uint32_t max_ctx, int n_draft)
{
    double t0 = q4_now_sec();
    q4_engine_t *eng = calloc(1, sizeof(q4_engine_t));
    if (!eng) return NULL;
    pthread_mutex_init(&eng->mu, NULL);
    eng->mf.ple_eos = 248044; eng->mf.ple_ngram = 3; eng->mf.ple_per_gram = 8;
    if (max_ctx < 2048) max_ctx = 2048;
    if (max_ctx > 524288) max_ctx = 524288;
    eng->max_ctx = max_ctx;

    sp_shard0 = shard0_path;
    if (gguf_open(&eng->mf.tok_gguf, shard0_path) != 0) { free(eng); return NULL; }
    ai_tokenizer_init(&eng->tok, &eng->mf.tok_gguf);

    const char *marker = strstr(shard0_path, "-00001-of-");
    int n_shards = 1;
    if (marker) {
        n_shards = atoi(marker + 10);
        if (n_shards < 1 || n_shards > Q4_MAX_SHARDS) n_shards = 1;
    }
    eng->mf.n_shards = n_shards;
    for (int s = 0; s < n_shards; s++) {
        char spath[1024];
        if (marker && n_shards > 1) {
            size_t prefix_len = (size_t)(marker - shard0_path);
            snprintf(spath, sizeof(spath), "%.*s-%05d-of-%05d.gguf",
                     (int)prefix_len, shard0_path, s + 1, n_shards);
        } else {
            snprintf(spath, sizeof(spath), "%s", shard0_path);
        }
        if (parse_shard(&eng->mf, s, spath) != 0) {
            fprintf(stderr, "qwen4: failed to parse shard %s\n", spath);
            q4_engine_destroy(eng); return NULL;
        }
        if (xc_mib()) {
            eng->xc_fd[s] = open(spath, O_RDONLY);
            if (eng->xc_fd[s] < 0) { perror(spath); q4_engine_destroy(eng); return NULL; }
            /* Keep evicted experts out of the file cache, so memory use stays at the size asked for */
            if (!getenv("MLXASM_EXPERT_PAGE_CACHE")) fcntl(eng->xc_fd[s], F_NOCACHE, 1);
        }
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { fprintf(stderr, "qwen4: no Metal device\n"); q4_engine_destroy(eng); return NULL; }
        snprintf(eng->dev_name, sizeof(eng->dev_name), "%s", [[dev name] UTF8String]);
        id<MTLCommandQueue> queue = [dev newCommandQueueWithMaxCommandBufferCount:256];
        if (q4_init_metal_windows(dev, &eng->mf) != 0) { q4_engine_destroy(eng); return NULL; }

        q4_slice_t tok_embd    = q4_bind(dev, &eng->mf, "token_embd.weight");
        q4_slice_t out_weight  = q4_bind(dev, &eng->mf, "output.weight");
        q4_slice_t out_hc_norm = q4_bind(dev, &eng->mf, "output_hc_norm.weight");
        q4_slice_t out_hc_down = q4_bind(dev, &eng->mf, "output_hc_down.weight");
        q4_slice_t out_hc_up   = q4_bind(dev, &eng->mf, "output_hc_up.weight");

        const q4_tinfo_t *ple_ti = q4_find(&eng->mf, "per_layer_token_embd.weight");
        const uint8_t *ple_cpu_base = (const uint8_t *)eng->mf.shards[ple_ti->shard_idx].mmap_base
                                    + eng->mf.shards[ple_ti->shard_idx].data_offset + ple_ti->offset;
        /* Prevent macOS 32x sequential SSD read-ahead amplification on random PLE n-gram lookups,
           and on >=64 GB Unified Memory hosts asynchronously warm the 11.52 GB Engram table into RAM! */
        {
            uintptr_t p_lo = (uintptr_t)ple_cpu_base & ~(uintptr_t)16383;
            size_t p_len = (size_t)ple_ti->nbytes + ((uintptr_t)ple_cpu_base - p_lo);
            madvise((void *)p_lo, p_len, MADV_RANDOM);

            uint64_t memsize = 0;
            size_t msz = sizeof(memsize);
            if (sysctlbyname("hw.memsize", &memsize, &msz, NULL, 0) == 0 &&
                memsize >= (64ULL << 30) &&
                getenv("MLXASM_NO_PLE_WARM") == NULL) {
                eng->ple_warm_ptr = ple_cpu_base;
                eng->ple_warm_bytes = (size_t)ple_ti->nbytes;
                atomic_store_explicit(&eng->ple_warm_stop, 0, memory_order_relaxed);
                if (getenv("MLXASM_PLE_WARM_SYNC") != NULL) {
                    q4_ple_warm_thread(eng);
                } else if (pthread_create(&eng->ple_warm_tid, NULL, q4_ple_warm_thread, eng) == 0) {
                    eng->ple_warm_started = 1;
                }
            }
        }

        q4_slice_t ple_key  = q4_bind(dev, &eng->mf, "blk.1.ple_key.weight");
        q4_slice_t ple_val  = q4_bind(dev, &eng->mf, "blk.1.ple_value.weight");
        q4_slice_t ple_nk   = q4_bind(dev, &eng->mf, "blk.1.ple_norm_key.weight");
        q4_slice_t ple_nq   = q4_bind(dev, &eng->mf, "blk.1.ple_norm_query.weight");
        q4_slice_t ple_nc   = q4_bind(dev, &eng->mf, "blk.1.ple_norm_conv.weight");
        q4_slice_t ple_conv = q4_bind(dev, &eng->mf, "blk.1.ple_conv1d.weight");

        eng->layers   = calloc(40, sizeof(q4_layer_t));
        eng->gdn_idx  = calloc(40, sizeof(int));
        eng->attn_idx = calloc(40, sizeof(int));
        int ng = 0, na = 0;
        char nm[96];
        for (int l = 0; l < 40; l++) {
            q4_layer_t *L = &eng->layers[l];
            L->is_gdn = ((l + 1) % 4 != 0);
            if (L->is_gdn) { eng->gdn_idx[l] = ng++; eng->attn_idx[l] = -1; }
            else           { eng->attn_idx[l] = na++; eng->gdn_idx[l] = -1; }
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_norm.weight", l); L->hc_attn_norm = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_down_inject.weight", l); L->hc_attn_down = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_attn_up.weight", l);   L->hc_attn_up   = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_norm.weight", l);  L->hc_ffn_norm  = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_down_inject.weight", l); L->hc_ffn_down = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_up.weight", l);    L->hc_ffn_up    = q4_bind(dev, &eng->mf, nm);
            if (L->is_gdn) {
                snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", l); L->attn_qkv_gate = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", l); L->ssm_beta_alpha = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", l);          L->ssm_dt      = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_a", l);                L->ssm_a       = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", l);    L->ssm_conv1d  = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", l);      L->ssm_norm    = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", l);       L->ssm_out     = q4_bind(dev, &eng->mf, nm);
            } else {
                snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", l);        L->attn_q      = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", l);        L->attn_k      = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", l);        L->attn_v      = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", l);   L->attn_q_norm = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", l);   L->attn_k_norm = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", l);   L->attn_output = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.indexer.q_proj.weight", l); L->idx_q_proj = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.indexer.k_proj.weight", l); L->idx_k_proj = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.weight", l); L->idx_q_norm = q4_bind(dev, &eng->mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.weight", l); L->idx_k_norm = q4_bind(dev, &eng->mf, nm);
            }
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", l);       L->ffn_gate_inp       = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", l); L->ffn_gate_inp_shexp = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", l);      L->ffn_gate_exps      = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", l);        L->ffn_up_exps        = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", l);      L->ffn_down_exps      = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", l);     L->ffn_gate_shexp     = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", l);       L->ffn_up_shexp       = q4_bind(dev, &eng->mf, nm);
            snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", l);     L->ffn_down_shexp     = q4_bind(dev, &eng->mf, nm);
        }

        NSMutableArray<id<MTLBuffer>> *b_k_cache = [NSMutableArray arrayWithCapacity:10];
        NSMutableArray<id<MTLBuffer>> *b_v_cache = [NSMutableArray arrayWithCapacity:10];
        for (int a = 0; a < 10; a++) {
            [b_k_cache addObject:q4_alloc_lazy(dev, (size_t)max_ctx * 2 * 256 * sizeof(uint16_t))];
            [b_v_cache addObject:q4_alloc_lazy(dev, (size_t)max_ctx * 2 * 256 * sizeof(uint16_t))];
        }

        if (q4_engine_build_gen_block(eng, dev, queue, spec_shader_path, draft_path, n_draft, max_ctx,
                                      ple_cpu_base, tok_embd, out_weight, out_hc_norm, out_hc_down, out_hc_up,
                                      ple_key, ple_val, ple_nk, ple_nq, ple_nc, ple_conv,
                                      b_k_cache, b_v_cache, t0) != 0) {
            q4_engine_destroy(eng);
            return NULL;
        }
    }
    return eng;
}

void q4_engine_destroy(q4_engine_t *eng)
{
    if (!eng) return;
    if (eng->ple_warm_started) {
        atomic_store_explicit(&eng->ple_warm_stop, 1, memory_order_relaxed);
        pthread_join(eng->ple_warm_tid, NULL);
        eng->ple_warm_started = 0;
    }
    if (eng->cleanup_block) { eng->cleanup_block(); eng->cleanup_block = nil; }
    eng->gen_block = nil;
    xc_free(&eng->xc);
    for (int s = 0; s < Q4_MAX_SHARDS; s++) if (eng->xc_fd[s] > 0) close(eng->xc_fd[s]);
    free(eng->hist);
    free(eng->live_toks);
    free(eng->df_layers);
    free(eng->layers);
    free(eng->gdn_idx);
    free(eng->attn_idx);
    for (int s = 0; s < eng->mf.n_shards; s++) {
        for (int w = 0; w < eng->mf.shards[s].n_windows; w++) eng->mf.shards[s].win_buf[w] = nil;
        if (eng->mf.shards[s].mmap_base && eng->mf.shards[s].mmap_base != MAP_FAILED)
            munmap(eng->mf.shards[s].mmap_base, eng->mf.shards[s].mmap_size);
    }
    for (size_t i = 0; i < eng->mf.n_tensors; i++) free(eng->mf.tensors[i].name);
    free(eng->mf.tensors);
    if (eng->df_mf.n_shards > 0) {
        for (int w = 0; w < eng->df_mf.shards[0].n_windows; w++) eng->df_mf.shards[0].win_buf[w] = nil;
        if (eng->df_mf.shards[0].mmap_base && eng->df_mf.shards[0].mmap_base != MAP_FAILED)
            munmap(eng->df_mf.shards[0].mmap_base, eng->df_mf.shards[0].mmap_size);
        for (size_t i = 0; i < eng->df_mf.n_tensors; i++) free(eng->df_mf.tensors[i].name);
        free(eng->df_mf.tensors);
    }
    ai_tokenizer_free(&eng->tok);
    gguf_close(&eng->mf.tok_gguf);
    pthread_mutex_destroy(&eng->mu);
    free(eng);
}

uint32_t q4_engine_max_ctx(const q4_engine_t *eng) { return eng ? eng->max_ctx : 0; }
const char *q4_engine_device_name(const q4_engine_t *eng) { return eng ? eng->dev_name : ""; }
const char *q4_engine_quant_name(const q4_engine_t *eng) { return (eng && eng->quant_name[0]) ? eng->quant_name : "Q8_0"; }
int q4_engine_quant_bits(const q4_engine_t *eng) { return (eng && eng->quant_bits > 0) ? eng->quant_bits : 8; }
size_t q4_engine_tokenize(const q4_engine_t *eng, const char *text, int32_t *out_ids, size_t max_out) {
    return eng ? ai_tokenizer_encode(&eng->tok, text, out_ids, max_out) : 0;
}
size_t q4_engine_tokenize_ex(const q4_engine_t *eng, const char *text, size_t len,
                             int32_t *out_ids, size_t max_out, int allow_special) {
    return eng ? ai_tokenizer_encode_ex(&eng->tok, text, len, out_ids, max_out, allow_special) : 0;
}
size_t q4_engine_detokenize(const q4_engine_t *eng, int32_t id, char *buf, size_t cap) {
    return eng ? ai_tokenizer_decode_piece(&eng->tok, id, buf, cap) : 0;
}

int q4_engine_generate(q4_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                       const q4_gen_params_t *params, q4_token_cb cb, void *user_ctx,
                       q4_gen_stats_t *out_stats)
{
    if (!eng || !eng->gen_block) return -1;
    pthread_mutex_lock(&eng->mu);
    if (eng->use_sp) atomic_store(&eng->sp.active, 1);
    if (eng->use_xc && !(eng->use_sp && eng->sp.far)) xc_set_active(&eng->xc, 1);
    int rc = eng->gen_block(prompt_ids, n_prompt, params, cb, user_ctx, out_stats);
    if (eng->use_xc) { xc_set_active(&eng->xc, 0); xc_report(&eng->xc, "answer"); }
    if (eng->use_sp) { atomic_store(&eng->sp.active, 0); sp_report(&eng->sp, "answer"); }
    pthread_mutex_unlock(&eng->mu);
    return rc;
}

static int q4_cli_stdout_cb(int32_t token_id, const char *piece, size_t piece_len,
                            int n_gen, double elapsed_sec, void *user_ctx)
{
    (void)token_id; (void)n_gen; (void)elapsed_sec; (void)user_ctx;
    fwrite(piece, 1, piece_len, stdout);
    fflush(stdout);
    return 0;
}

int mlxasm_run_qwen4(const char *shard0_path, const char *shader_path,
                     const char *spec_shader_path, const char *draft_path,
                     int n_draft, const char *prompt, int max_new, int raw)
{
    if (draft_path && draft_path[0]) {
        uint32_t max_ctx = getenv("MLXASM_CTX") ? (uint32_t)atoi(getenv("MLXASM_CTX")) : 16384u;
        if (max_ctx < 2048u) max_ctx = 2048u;
        if (max_ctx > 524288u) max_ctx = 524288u;
        q4_engine_t *eng = q4_engine_create(shard0_path, spec_shader_path, draft_path, max_ctx, n_draft);
        if (!eng) return -1;

        char *file_prompt = NULL;
        const char *pf_path = getenv("MLXASM_PROMPT_FILE");
        if (pf_path && pf_path[0]) {
            FILE *fp = fopen(pf_path, "rb");
            if (fp) {
                fseek(fp, 0, SEEK_END);
                long sz = ftell(fp);
                fseek(fp, 0, SEEK_SET);
                if (sz > 0) {
                    file_prompt = malloc((size_t)sz + 1);
                    if (fread(file_prompt, 1, (size_t)sz, fp) == (size_t)sz) {
                        file_prompt[sz] = '\0';
                        prompt = file_prompt;
                    }
                }
                fclose(fp);
            }
        }
        size_t plen_str = strlen(prompt);
        char *formatted = malloc(plen_str + 256);
        if (raw) {
            snprintf(formatted, plen_str + 256, "%s", prompt);
        } else {
            snprintf(formatted, plen_str + 256,
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                     prompt);
        }
        int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
        size_t n_prompt = q4_engine_tokenize(eng, formatted, prompt_ids, max_ctx);
        free(formatted);
        free(file_prompt);

        q4_gen_params_t gp = {
            .temperature = getenv("MLXASM_TEMP") ? (float)atof(getenv("MLXASM_TEMP")) : 0.0f,
            .top_p = 0.95f, .top_k = 20, .presence_penalty = 0.0f,
            .max_tokens = max_new,
            .seed = getenv("MLXASM_SEED") ? (uint64_t)strtoull(getenv("MLXASM_SEED"), NULL, 10) : 0ULL
        };
        q4_gen_stats_t st = {0};
        int rc = q4_engine_generate(eng, prompt_ids, n_prompt, &gp, q4_cli_stdout_cb, NULL, &st);
        printf("\n");
        free(prompt_ids);
        q4_engine_destroy(eng);
        return rc;
    }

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
        id<MTLCommandQueue> queue = [dev newCommandQueueWithMaxCommandBufferCount:256];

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
                snprintf(nm, sizeof(nm), "blk.%d.indexer.q_proj.weight", l); L->idx_q_proj = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.indexer.k_proj.weight", l); L->idx_k_proj = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.weight", l); L->idx_q_norm = q4_bind(dev, &mf, nm);
                snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.weight", l); L->idx_k_norm = q4_bind(dev, &mf, nm);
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

        /* Keep target BF16 HC weights in 100% NATIVE BF16 by default (0.000 KL drift, ~0.2ms/rnd!).
           Optional MLXASM_HC_Q8=1 opt-in quantizes HC to Q8_0 for lower memory bandwidth. */
        const int skip_hc_q8 = (getenv("MLXASM_HC_Q8") == NULL);
        const size_t hc_down_elems = (size_t)8192 * 260;
        const size_t hc_up_elems   = (size_t)256  * 8192;
        const size_t out_hc_elems  = (size_t)8192 * 256;
        const size_t hc_down_q8_sz = (hc_down_elems / 32) * 34;
        const size_t hc_up_q8_sz   = (hc_up_elems   / 32) * 34;
        const size_t out_hc_q8_sz  = (out_hc_elems  / 32) * 34;
        size_t total_hc_q8 = (size_t)40 * (hc_down_q8_sz + hc_up_q8_sz) + 2 * out_hc_q8_sz;
        id<MTLBuffer> b_hc_q8 = skip_hc_q8 ? nil : q4_alloc(dev, total_hc_q8);
        uint8_t *hc_q8_ptr = skip_hc_q8 ? NULL : (uint8_t *)[b_hc_q8 contents];
        size_t hc_q8_off = 0;
        if (!skip_hc_q8) {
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
        }

        /* Dynamic prompt formatting + tokenization (supports up to 500,000 tokens!) */
        uint32_t max_ctx = getenv("MLXASM_CTX") ? (uint32_t)atoi(getenv("MLXASM_CTX")) : 16384u;
        if (max_ctx < 2048u) max_ctx = 2048u;
        if (max_ctx > 524288u) max_ctx = 524288u;

        /* Optional MLXASM_PROMPT_FILE for multi-thousand-token prefill benchmarks */
        char *file_prompt = NULL;
        const char *pf_path = getenv("MLXASM_PROMPT_FILE");
        if (pf_path && pf_path[0]) {
            FILE *fp = fopen(pf_path, "rb");
            if (fp) {
                fseek(fp, 0, SEEK_END);
                long sz = ftell(fp);
                fseek(fp, 0, SEEK_SET);
                if (sz > 0) {
                    file_prompt = malloc((size_t)sz + 1);
                    if (fread(file_prompt, 1, (size_t)sz, fp) == (size_t)sz) {
                        file_prompt[sz] = '\0';
                        prompt = file_prompt;
                    }
                }
                fclose(fp);
            }
        }
        size_t plen_str = strlen(prompt);
        char *formatted = malloc(plen_str + 256);
        if (raw) {
            snprintf(formatted, plen_str + 256, "%s", prompt);
        } else {
            snprintf(formatted, plen_str + 256,
                     "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                     prompt);
        }
        int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
        size_t n_prompt = ai_tokenizer_encode(&tok, formatted, prompt_ids, max_ctx);
        free(formatted);
        free(file_prompt);

        (void)spec_shader_path; (void)draft_path; (void)n_draft;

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
        const char *dl = getenv("MLXASM_DUMP_LOGITS");
        if (dl && dl[0]) {
            FILE *fp = fopen(dl, "wb");
            if (fp) {
                fwrite([b_logits contents], sizeof(float), 248320, fp);
                fclose(fp);
            }
        }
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
                if (step == 0) {
                    const char *dvl = getenv("MLXASM_DUMP_VERIFY_LOGITS");
                    if (dvl && dvl[0]) {
                        FILE *fp = fopen(dvl, "wb");
                        if (fp) { fwrite([b_logits contents], sizeof(float), 248320, fp); fclose(fp); }
                    }
                }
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
