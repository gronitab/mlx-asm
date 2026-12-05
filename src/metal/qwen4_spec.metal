#include <metal_stdlib>
using namespace metal;

#define MAX_NT 16

/* Specialized batch size (1..8) compiled via MTLFunctionConstantValues -> zero loop overhead */
constant uint FC_NT [[function_constant(0)]];
/* Optional pure-FP32 decode MMA override (default false -> half8x8->float8x8 tensor cores, KL ~ 1e-4!) */
constant bool FC_DEC_F32 [[function_constant(1)]];
/* Optional FP16 MoE Down ablation (default false -> pure FP32; true ONLY for Paper 1 SwiGLU overflow test) */
constant bool FC_MOE_DN_F16 [[function_constant(2)]];

/* Native 34-byte GGUF Q8_0 block (zero-copy directly from mmap'd shards) */
struct block_q8_0 {
    half d;
    char qs[32];
};

/* Native 18-byte Q4_0 block (used ONLY for DFlash2 draft LM head proposal; target verify is 100% Q8_0!) */
struct block_q4_0 {
    half d;
    uchar qs[16];
};

/* Unpack 1 quarter (8 elements) of a Q8_0 block ONCE into two scaled float4s */
static inline void q8_unpack_quarter(device const block_q8_0 &blk, uint iq, thread float4 &w0, thread float4 &w1)
{
    device const short *qs = (device const short *)(blk.qs + iq * 8);
    char2 c0 = as_type<char2>(qs[0]);
    char2 c1 = as_type<char2>(qs[1]);
    char2 c2 = as_type<char2>(qs[2]);
    char2 c3 = as_type<char2>(qs[3]);
    float d = float(blk.d);
    w0 = float4(c0.x, c0.y, c1.x, c1.y) * d;
    w1 = float4(c2.x, c2.y, c3.x, c3.y) * d;
}

/* ============================================================================
 * 1. Batched Target Qwen4-35B-A3B-Q8_0 Verify Kernels (nt = 1..8)
 * ============================================================================ */

/* Embed nt tokens -> replicate into all 4 HC streams [nt, 8192] */
kernel void q4_embed_init_q8_nt(
    device const int        *tok_in  [[buffer(0)]],
    device const block_q8_0 *embd    [[buffer(1)]],
    device       float      *res_hc  [[buffer(2)]],
    uint2 tgpig                      [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]])
{
    uint col = tgpig.x * 128 + tid;
    uint t   = tgpig.y;
    if (col >= 2048) return;
    uint tok = (uint)tok_in[t];
    device const block_q8_0 &blk = embd[(ulong)tok * 64 + (col >> 5)];
    float v = float(blk.qs[col & 31u]) * float(blk.d);
    device float *dst = res_hc + ulong(t) * 8192;
    dst[0 * 2048 + col] = v;
    dst[1 * 2048 + col] = v;
    dst[2 * 2048 + col] = v;
    dst[3 * 2048 + col] = v;
}

/* Capture mean of 4 HC streams at DFlash2 tap layers {20, 24, 28, 32, 36} -> [nt, 5 * 2048] */
kernel void q4_capture_hc_mean_nt(
    constant     uint  &tap_idx [[buffer(0)]],
    device const float *res_hc  [[buffer(1)]],
    device       float *feats   [[buffer(2)]],
    uint2 tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]])
{
    uint col = tgpig.x * 128 + tid;
    uint t   = tgpig.y;
    if (col >= 2048) return;
    device const float *r = res_hc + ulong(t) * 8192;
    feats[ulong(t) * 10240 + ulong(tap_idx) * 2048 + col] =
        0.25f * (r[col] + r[2048 + col] + r[4096 + col] + r[6144 + col]);
}

/* Batched Layer-1 PLE gated dilated conv1d over nt sequential positions */
kernel void q4_ple_apply_nt(
    constant     uint   *cfg      [[buffer(0)]],
    device const float  *key      [[buffer(1)]],
    device const float  *val      [[buffer(2)]],
    device const float  *w_nk     [[buffer(3)]],
    device const float  *w_nq     [[buffer(4)]],
    device const float  *w_nc     [[buffer(5)]],
    device const bfloat *w_conv   [[buffer(6)]],
    device       float  *ple_hist [[buffer(7)]],
    device       float  *res_hc   [[buffer(8)]],
    uint   c                      [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort simd                   [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], nt = cfg[1];
    uint base = c * 2048;
    threadgroup float pk[4], pq[4], pv[4], ps[4];
    for (uint t = 0; t < nt; ++t) {
        uint hp = pos0 + t;
        device const float *kt = key    + ulong(t) * 8192 + base;
        device const float *vt = val    + ulong(t) * 2048;
        device       float *rt = res_hc + ulong(t) * 8192 + base;

        float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
        for (uint i = tid; i < 2048; i += 128) {
            float kv = kt[i], qv = rt[i], vv = vt[i];
            sq_k += kv * kv;
            sq_q += qv * qv;
            sq_v += vv * vv;
        }
        sq_k = simd_sum(sq_k); sq_q = simd_sum(sq_q); sq_v = simd_sum(sq_v);
        if (lane == 0) { pk[simd] = sq_k; pq[simd] = sq_q; pv[simd] = sq_v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            pk[0] = rsqrt((pk[0] + pk[1] + pk[2] + pk[3]) / 2048.0f + 1e-6f);
            pq[0] = rsqrt((pq[0] + pq[1] + pq[2] + pq[3]) / 2048.0f + 1e-6f);
            pv[0] = (pv[0] + pv[1] + pv[2] + pv[3]) / 2048.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_k = pk[0], inv_q = pq[0];

        float dot_s = 0.0f;
        for (uint i = tid; i < 2048; i += 128) {
            dot_s += (kt[i] * inv_k * w_nk[base + i]) * (rt[i] * inv_q * w_nq[base + i]);
        }
        dot_s = simd_sum(dot_s);
        if (lane == 0) ps[simd] = dot_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float s = (ps[0] + ps[1] + ps[2] + ps[3]) / sqrt(2048.0f);
            float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
            float mag = sqrt(max(abs(s), 1e-6f));
            float g = 1.0f / (1.0f + exp(-sgn * mag));
            ps[0] = g;
            pv[0] = rsqrt(pv[0] * g * g + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gate = ps[0], inv_g = pv[0];

        uint s3 = hp & 31u;
        uint s2 = (hp - 3u) & 31u;
        uint s1 = (hp - 6u) & 31u;
        uint s0 = (hp - 9u) & 31u;
        for (uint i = tid; i < 2048; i += 128) {
            uint ch = base + i;
            float gated = vt[i] * gate;
            float norm_x = gated * inv_g * w_nc[ch];
            ple_hist[ulong(s3) * 8192 + ch] = norm_x;
            float c0 = (hp >= 9) ? ple_hist[ulong(s0) * 8192 + ch] : 0.0f;
            float c1 = (hp >= 6) ? ple_hist[ulong(s1) * 8192 + ch] : 0.0f;
            float c2 = (hp >= 3) ? ple_hist[ulong(s2) * 8192 + ch] : 0.0f;
            float cv = c0 * float(w_conv[ch * 4 + 0]) + c1 * float(w_conv[ch * 4 + 1]) +
                       c2 * float(w_conv[ch * 4 + 2]) + norm_x * float(w_conv[ch * 4 + 3]);
            float co = cv / (1.0f + exp(-cv));
            rt[i] = rt[i] + gated + co;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

static inline ushort mma_fm(ushort l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
static inline ushort mma_fn(ushort l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }

static inline char4 ld_s4_u16(device const char *p) {
    device const ushort *sp = (device const ushort *)p;
    return as_type<char4>(ushort2(sp[0], sp[1]));
}

static inline void load_mb64_f(device const float *x, uint k, uint nt, uint g, ushort fm, ushort fn, thread simdgroup_float8x8 mb[8]) {
    uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
    float4 a0 = (fn     < nt) ? *(device const float4 *)(x + ulong(fn)     * k + kb)     : float4(0.0f);
    float4 a1 = (fn     < nt) ? *(device const float4 *)(x + ulong(fn)     * k + kb + 4) : float4(0.0f);
    float4 b0 = (fn + 1 < nt) ? *(device const float4 *)(x + ulong(fn + 1) * k + kb)     : float4(0.0f);
    float4 b1 = (fn + 1 < nt) ? *(device const float4 *)(x + ulong(fn + 1) * k + kb + 4) : float4(0.0f);
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        mb[s    ].thread_elements()[0] = a0[s];
        mb[s    ].thread_elements()[1] = b0[s];
        mb[s + 4].thread_elements()[0] = a1[s];
        mb[s + 4].thread_elements()[1] = b1[s];
    }
}

static inline void dequant16_q8_0_f(device const block_q8_0 *row_ptr, uint g, ushort fn, thread float w[16]) {
    uint ib   = (g << 1) + (fn >> 2);
    uint in32 = ((fn >> 1) & 1) * 16;
    device const block_q8_0 &b = row_ptr[ib];
    float d = float(b.d);
    device const char *qp = b.qs + in32;
    float4 r0 = float4(ld_s4_u16(qp))      * d;
    float4 r1 = float4(ld_s4_u16(qp + 4))  * d;
    float4 r2 = float4(ld_s4_u16(qp + 8))  * d;
    float4 r3 = float4(ld_s4_u16(qp + 12)) * d;
    w[0]=r0.x; w[1]=r0.y; w[2]=r0.z; w[3]=r0.w; w[4]=r1.x; w[5]=r1.y; w[6]=r1.z; w[7]=r1.w;
    w[8]=r2.x; w[9]=r2.y; w[10]=r2.z; w[11]=r2.w; w[12]=r3.x; w[13]=r3.y; w[14]=r3.z; w[15]=r3.w;
}

static inline void dequant16_bf16_f(device const bfloat *row_ptr, uint g, ushort fn, thread float w[16]) {
    device const bfloat4 *bp = (device const bfloat4 *)(row_ptr + g * 64 + (fn >> 1) * 16);
    float4 r0 = float4(bp[0]), r1 = float4(bp[1]), r2 = float4(bp[2]), r3 = float4(bp[3]);
    w[0]=r0.x; w[1]=r0.y; w[2]=r0.z; w[3]=r0.w; w[4]=r1.x; w[5]=r1.y; w[6]=r1.z; w[7]=r1.w;
    w[8]=r2.x; w[9]=r2.y; w[10]=r2.z; w[11]=r2.w; w[12]=r3.x; w[13]=r3.y; w[14]=r3.z; w[15]=r3.w;
}

static inline void mma16_accum_f(thread float wv[16], thread const simdgroup_float8x8 mb[8], thread simdgroup_float8x8 &mc) {
    #pragma unroll
    for (uint s = 0; s < 8; ++s) {
        simdgroup_float8x8 ma;
        ma.thread_elements()[0] = wv[s];
        ma.thread_elements()[1] = wv[s + 8];
        simdgroup_multiply_accumulate(mc, ma, mb[s], mc);
    }
}

static inline void load_mb64_h(device const float *x, uint k, uint nt, uint g, ushort fm, ushort fn, thread simdgroup_half8x8 mb[8]) {
    uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
    half4 a0 = (fn     < nt) ? half4(*(device const float4 *)(x + ulong(fn)     * k + kb))     : half4(0.0h);
    half4 a1 = (fn     < nt) ? half4(*(device const float4 *)(x + ulong(fn)     * k + kb + 4)) : half4(0.0h);
    half4 b0 = (fn + 1 < nt) ? half4(*(device const float4 *)(x + ulong(fn + 1) * k + kb))     : half4(0.0h);
    half4 b1 = (fn + 1 < nt) ? half4(*(device const float4 *)(x + ulong(fn + 1) * k + kb + 4)) : half4(0.0h);
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        mb[s    ].thread_elements()[0] = a0[s];
        mb[s    ].thread_elements()[1] = b0[s];
        mb[s + 4].thread_elements()[0] = a1[s];
        mb[s + 4].thread_elements()[1] = b1[s];
    }
}

static inline void dequant16_q8_0_h(device const block_q8_0 *row_ptr, uint g, ushort fn, thread half w[16]) {
    uint ib   = (g << 1) + (fn >> 2);
    uint in32 = ((fn >> 1) & 1) * 16;
    device const block_q8_0 &b = row_ptr[ib];
    half d = b.d;
    device const char *qp = b.qs + in32;
    half4 r0 = half4(ld_s4_u16(qp))      * d;
    half4 r1 = half4(ld_s4_u16(qp + 4))  * d;
    half4 r2 = half4(ld_s4_u16(qp + 8))  * d;
    half4 r3 = half4(ld_s4_u16(qp + 12)) * d;
    w[0]=r0.x; w[1]=r0.y; w[2]=r0.z; w[3]=r0.w; w[4]=r1.x; w[5]=r1.y; w[6]=r1.z; w[7]=r1.w;
    w[8]=r2.x; w[9]=r2.y; w[10]=r2.z; w[11]=r2.w; w[12]=r3.x; w[13]=r3.y; w[14]=r3.z; w[15]=r3.w;
}

static inline void mma16_accum(thread half wv[16], thread const simdgroup_half8x8 mb[8], thread simdgroup_float8x8 &mc) {
    #pragma unroll
    for (uint s = 0; s < 8; ++s) {
        simdgroup_half8x8 ma;
        ma.thread_elements()[0] = wv[s];
        ma.thread_elements()[1] = wv[s + 8];
        simdgroup_multiply_accumulate(mc, ma, mb[s], mc);
    }
}

/* Pre-norm 4 HC streams into contiguous [nt, 8192] + store inv_rms into down[t*268 + n_rows + c] */
kernel void q4_hc_norm_nt(
    constant     uint   &n_rows  [[buffer(0)]],
    device const float4 *x       [[buffer(1)]],
    device const float4 *w_norm  [[buffer(2)]],
    device       float4 *out_n   [[buffer(3)]],
    device       float  *down    [[buffer(4)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint c = tgpig.x, t = tgpig.y;
    device const float4 *xc = x + (ulong(t) * 4 + c) * 512;
    device const float4 *nc = w_norm + c * 512;
    device       float4 *oc = out_n + (ulong(t) * 4 + c) * 512;
    float sq = 0.0f;
    for (uint i = tid; i < 512; i += 128) { float4 v = xc[i]; sq += dot(v, v); }
    sq = simd_sum(sq);
    threadgroup float p[4];
    if (lane == 0) p[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((p[0] + p[1] + p[2] + p[3]) / 2048.0f + 1e-6f);
    if (tid == 0) down[ulong(t) * 268 + n_rows + c] = inv;
    for (uint i = tid; i < 512; i += 128) oc[i] = xc[i] * inv * nc[i];
}

/* Split-4 Tensor-Core Pure-FP32 MMA Q8_0 HC Down (supports nt=1..16, reads every weight block ONCE!)
   Grid: (ceil(n_rows/8), 4, 1) x 256 threads */
kernel void q4_mm_q8_0_hc_down_split4_nt(
    constant     uint       *cfg    [[buffer(0)]],
    device const block_q8_0 *w      [[buffer(1)]],
    device const float      *x_norm [[buffer(2)]],
    device       float      *part   [[buffer(3)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort tiisg                    [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt = cfg[2];
    uint r0 = tgpig.x * 8;
    uint c  = tgpig.y;
    const uint nb_all = 256, nb_c = 64, nch = 32;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    device const block_q8_0 *wr0 = w + ulong(min(r0 + fm, n_rows - 1)) * nb_all + c * nb_c;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool has_hi = (nt > 8);
    if (FC_DEC_F32) {
        for (uint g = sgitg; g < nch; g += 8) {
            uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
            float wv[16];
            dequant16_q8_0_f(wr0, g, fn, wv);
            {
                float4 a0 = (fn     < nt) ? *(device const float4 *)(x_norm + (ulong(fn)     * 4 + c) * 2048 + kb)     : float4(0.0f);
                float4 a1 = (fn     < nt) ? *(device const float4 *)(x_norm + (ulong(fn)     * 4 + c) * 2048 + kb + 4) : float4(0.0f);
                float4 b0 = (fn + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn + 1) * 4 + c) * 2048 + kb)     : float4(0.0f);
                float4 b1 = (fn + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn + 1) * 4 + c) * 2048 + kb + 4) : float4(0.0f);
                simdgroup_float8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                mma16_accum_f(wv, mb, mc0);
            }
            if (has_hi) {
                uint fn2 = fn + 8;
                float4 a0 = (fn2     < nt) ? *(device const float4 *)(x_norm + (ulong(fn2)     * 4 + c) * 2048 + kb)     : float4(0.0f);
                float4 a1 = (fn2     < nt) ? *(device const float4 *)(x_norm + (ulong(fn2)     * 4 + c) * 2048 + kb + 4) : float4(0.0f);
                float4 b0 = (fn2 + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn2 + 1) * 4 + c) * 2048 + kb)     : float4(0.0f);
                float4 b1 = (fn2 + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn2 + 1) * 4 + c) * 2048 + kb + 4) : float4(0.0f);
                simdgroup_float8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                mma16_accum_f(wv, mb, mc1);
            }
        }
    } else {
        for (uint g = sgitg; g < nch; g += 8) {
            uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
            half wv[16];
            dequant16_q8_0_h(wr0, g, fn, wv);
            {
                half4 a0 = (fn     < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn)     * 4 + c) * 2048 + kb))     : half4(0.0h);
                half4 a1 = (fn     < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn)     * 4 + c) * 2048 + kb + 4)) : half4(0.0h);
                half4 b0 = (fn + 1 < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn + 1) * 4 + c) * 2048 + kb))     : half4(0.0h);
                half4 b1 = (fn + 1 < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn + 1) * 4 + c) * 2048 + kb + 4)) : half4(0.0h);
                simdgroup_half8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                mma16_accum(wv, mb, mc0);
            }
            if (has_hi) {
                uint fn2 = fn + 8;
                half4 a0 = (fn2     < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn2)     * 4 + c) * 2048 + kb))     : half4(0.0h);
                half4 a1 = (fn2     < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn2)     * 4 + c) * 2048 + kb + 4)) : half4(0.0h);
                half4 b0 = (fn2 + 1 < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn2 + 1) * 4 + c) * 2048 + kb))     : half4(0.0h);
                half4 b1 = (fn2 + 1 < nt) ? half4(*(device const float4 *)(x_norm + (ulong(fn2 + 1) * 4 + c) * 2048 + kb + 4)) : half4(0.0h);
                simdgroup_half8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                mma16_accum(wv, mb, mc1);
            }
        }
    }
    threadgroup float red[8 * 2 * 64];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mc1.thread_elements()[0];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        uint tb = tid >> 6;
        if (tb == 0 || has_hi) {
            float sum = 0.0f;
            #pragma unroll
            for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 128 + tid];
            ushort l = (tid & 63) >> 1;
            ushort e = tid & 1;
            uint row = r0 + mma_fm(l);
            uint tok = tb * 8 + mma_fn(l) + e;
            if (row < n_rows && tok < nt) {
                part[(ulong(c) * MAX_NT + tok) * 268 + row] = sum;
            }
        }
    }
}

/* Fused Reduce + Pure-FP32 MMA Q8_0 HC Up + Pre-Mix (supports nt=1..16 via grid.y = ceil(nt/8)) */
kernel void q4_mm_q8_0_hc_up_pre_nt(
    constant     uint       *cfg    [[buffer(0)]],
    device const float      *x_norm [[buffer(1)]],
    device const float      *part   [[buffer(2)]],
    device const block_q8_0 *w_up   [[buffer(3)]],
    device       float      *down   [[buffer(4)]],
    device       float      *dst    [[buffer(5)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort tiisg                    [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt = cfg[1];
    const uint t_base = tgpig.y * 8;
    if (tgpig.x == 0 && tgpig.y == 0 && n_rows > 256 && tid < nt * 4) {
        uint tok = tid >> 2;
        uint j   = tid & 3u;
        uint row = 256 + j;
        float s = part[(0 * MAX_NT + tok) * 268 + row]
                + part[(1 * MAX_NT + tok) * 268 + row]
                + part[(2 * MAX_NT + tok) * 268 + row]
                + part[(3 * MAX_NT + tok) * 268 + row];
        down[ulong(tok) * 268 + row] = 0.25f * s;
    }

    const uint col0 = tgpig.x * 16;
    const ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    const uint g = sgitg;
    const uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
    const uint fn_g = t_base + fn;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
    if (fn_g < nt) {
        ulong o0 = (0 * MAX_NT + fn_g) * 268 + kb;
        ulong o1 = (1 * MAX_NT + fn_g) * 268 + kb;
        ulong o2 = (2 * MAX_NT + fn_g) * 268 + kb;
        ulong o3 = (3 * MAX_NT + fn_g) * 268 + kb;
        float4 v0 = 0.25f * (*(device const float4 *)(part + o0)     + *(device const float4 *)(part + o1)
                           + *(device const float4 *)(part + o2)     + *(device const float4 *)(part + o3));
        float4 v1 = 0.25f * (*(device const float4 *)(part + o0 + 4) + *(device const float4 *)(part + o1 + 4)
                           + *(device const float4 *)(part + o2 + 4) + *(device const float4 *)(part + o3 + 4));
        a0 = v0 / (1.0f + exp(-v0));
        a1 = v1 / (1.0f + exp(-v1));
    }
    if (fn_g + 1 < nt) {
        ulong o0 = (0 * MAX_NT + fn_g + 1) * 268 + kb;
        ulong o1 = (1 * MAX_NT + fn_g + 1) * 268 + kb;
        ulong o2 = (2 * MAX_NT + fn_g + 1) * 268 + kb;
        ulong o3 = (3 * MAX_NT + fn_g + 1) * 268 + kb;
        float4 v0 = 0.25f * (*(device const float4 *)(part + o0)     + *(device const float4 *)(part + o1)
                           + *(device const float4 *)(part + o2)     + *(device const float4 *)(part + o3));
        float4 v1 = 0.25f * (*(device const float4 *)(part + o0 + 4) + *(device const float4 *)(part + o1 + 4)
                           + *(device const float4 *)(part + o2 + 4) + *(device const float4 *)(part + o3 + 4));
        b0 = v0 / (1.0f + exp(-v0));
        b1 = v1 / (1.0f + exp(-v1));
    }
    threadgroup float red[4 * 4 * 128];
    if (FC_DEC_F32) {
        simdgroup_float8x8 mb[8];
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            mb[s    ].thread_elements()[0] = a0[s];
            mb[s    ].thread_elements()[1] = b0[s];
            mb[s + 4].thread_elements()[0] = a1[s];
            mb[s + 4].thread_elements()[1] = b1[s];
        }
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            ulong base_r = ulong(c) * 2048 + col0;
            device const block_q8_0 *wr0 = w_up + (base_r +     fm) * 8;
            device const block_q8_0 *wr1 = w_up + (base_r + 8 + fm) * 8;
            simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            float wv[16];
            dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb, mc0);
            dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb, mc1);
            uint base_o = (c * 4 + sgitg) * 128 + 2 * tiisg;
            red[base_o + 0]      = mc0.thread_elements()[0];
            red[base_o + 1]      = mc0.thread_elements()[1];
            red[base_o + 64 + 0] = mc1.thread_elements()[0];
            red[base_o + 64 + 1] = mc1.thread_elements()[1];
        }
    } else {
        half4 ha0 = half4(a0), ha1 = half4(a1), hb0 = half4(b0), hb1 = half4(b1);
        simdgroup_half8x8 mb[8];
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            mb[s    ].thread_elements()[0] = ha0[s];
            mb[s    ].thread_elements()[1] = hb0[s];
            mb[s + 4].thread_elements()[0] = ha1[s];
            mb[s + 4].thread_elements()[1] = hb1[s];
        }
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            ulong base_r = ulong(c) * 2048 + col0;
            device const block_q8_0 *wr0 = w_up + (base_r +     fm) * 8;
            device const block_q8_0 *wr1 = w_up + (base_r + 8 + fm) * 8;
            simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            half wv[16];
            dequant16_q8_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
            dequant16_q8_0_h(wr1, g, fn, wv); mma16_accum(wv, mb, mc1);
            uint base_o = (c * 4 + sgitg) * 128 + 2 * tiisg;
            red[base_o + 0]      = mc0.thread_elements()[0];
            red[base_o + 1]      = mc0.thread_elements()[1];
            red[base_o + 64 + 0] = mc1.thread_elements()[0];
            red[base_o + 64 + 1] = mc1.thread_elements()[1];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tr = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort e = tid & 1;
    uint col = col0 + tr * 8 + mma_fm(l);
    uint tok = t_base + mma_fn(l) + e;
    if (col < 2048 && tok < nt) {
        float acc_out = 0.0f;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uint cb = c * 512 + tid;
            float gv = red[cb] + red[cb + 128] + red[cb + 256] + red[cb + 384];
            float xn = x_norm[ulong(tok) * 8192 + c * 2048 + col];
            acc_out = fma(xn, 1.0f / (1.0f + exp(-gv)), acc_out);
        }
        dst[ulong(tok) * 2048 + col] = 0.25f * acc_out;
    }
}

/* Native BF16 Split-4 Pure-FP32 MMA HC Down (supports nt=1..16, reads every weight block ONCE!) */
kernel void q4_mm_bf16_hc_down_split4_nt(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt = cfg[2];
    uint r0 = tgpig.x * 8;
    uint c  = tgpig.y;
    const uint nch = 32;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    device const bfloat *wr0 = w + ulong(min(r0 + fm, n_rows - 1)) * 8192 + c * 2048;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    bool has_hi = (nt > 8);
    for (uint g = sgitg; g < nch; g += 8) {
        uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
        float wv[16];
        dequant16_bf16_f(wr0, g, fn, wv);
        {
            float4 a0 = (fn     < nt) ? *(device const float4 *)(x_norm + (ulong(fn)     * 4 + c) * 2048 + kb)     : float4(0.0f);
            float4 a1 = (fn     < nt) ? *(device const float4 *)(x_norm + (ulong(fn)     * 4 + c) * 2048 + kb + 4) : float4(0.0f);
            float4 b0 = (fn + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn + 1) * 4 + c) * 2048 + kb)     : float4(0.0f);
            float4 b1 = (fn + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn + 1) * 4 + c) * 2048 + kb + 4) : float4(0.0f);
            simdgroup_float8x8 mb[8];
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
                mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
            }
            mma16_accum_f(wv, mb, mc0);
        }
        if (has_hi) {
            uint fn2 = fn + 8;
            float4 a0 = (fn2     < nt) ? *(device const float4 *)(x_norm + (ulong(fn2)     * 4 + c) * 2048 + kb)     : float4(0.0f);
            float4 a1 = (fn2     < nt) ? *(device const float4 *)(x_norm + (ulong(fn2)     * 4 + c) * 2048 + kb + 4) : float4(0.0f);
            float4 b0 = (fn2 + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn2 + 1) * 4 + c) * 2048 + kb)     : float4(0.0f);
            float4 b1 = (fn2 + 1 < nt) ? *(device const float4 *)(x_norm + (ulong(fn2 + 1) * 4 + c) * 2048 + kb + 4) : float4(0.0f);
            simdgroup_float8x8 mb[8];
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
                mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
            }
            mma16_accum_f(wv, mb, mc1);
        }
    }
    threadgroup float red[8 * 2 * 64];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mc1.thread_elements()[0];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        uint tb = tid >> 6;
        if (tb == 0 || has_hi) {
            float sum = 0.0f;
            #pragma unroll
            for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 128 + tid];
            ushort l = (tid & 63) >> 1;
            ushort e = tid & 1;
            uint row = r0 + mma_fm(l);
            uint tok = tb * 8 + mma_fn(l) + e;
            if (row < n_rows && tok < nt) {
                part[(ulong(c) * MAX_NT + tok) * 268 + row] = sum;
            }
        }
    }
}

/* Native BF16 Fused Reduce + Pure-FP32 MMA HC Up + Pre-Mix (supports nt=1..16 via grid.y = ceil(nt/8)) */
kernel void q4_mm_bf16_hc_up_pre_nt(
    constant     uint   *cfg    [[buffer(0)]],
    device const float  *x_norm [[buffer(1)]],
    device const float  *part   [[buffer(2)]],
    device const bfloat *w_up   [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    device       float  *dst    [[buffer(5)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt = cfg[1];
    const uint t_base = tgpig.y * 8;
    if (tgpig.x == 0 && tgpig.y == 0 && n_rows > 256 && tid < nt * 4) {
        uint tok = tid >> 2;
        uint j   = tid & 3u;
        uint row = 256 + j;
        float s = part[(0 * MAX_NT + tok) * 268 + row]
                + part[(1 * MAX_NT + tok) * 268 + row]
                + part[(2 * MAX_NT + tok) * 268 + row]
                + part[(3 * MAX_NT + tok) * 268 + row];
        down[ulong(tok) * 268 + row] = 0.25f * s;
    }

    const uint col0 = tgpig.x * 16;
    const ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    const uint g = sgitg;
    const uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
    const uint fn_g = t_base + fn;

    float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
    if (fn_g < nt) {
        ulong o0 = (0 * MAX_NT + fn_g) * 268 + kb;
        ulong o1 = (1 * MAX_NT + fn_g) * 268 + kb;
        ulong o2 = (2 * MAX_NT + fn_g) * 268 + kb;
        ulong o3 = (3 * MAX_NT + fn_g) * 268 + kb;
        float4 v0 = 0.25f * (*(device const float4 *)(part + o0)     + *(device const float4 *)(part + o1)
                           + *(device const float4 *)(part + o2)     + *(device const float4 *)(part + o3));
        float4 v1 = 0.25f * (*(device const float4 *)(part + o0 + 4) + *(device const float4 *)(part + o1 + 4)
                           + *(device const float4 *)(part + o2 + 4) + *(device const float4 *)(part + o3 + 4));
        a0 = v0 / (1.0f + exp(-v0));
        a1 = v1 / (1.0f + exp(-v1));
    }
    if (fn_g + 1 < nt) {
        ulong o0 = (0 * MAX_NT + fn_g + 1) * 268 + kb;
        ulong o1 = (1 * MAX_NT + fn_g + 1) * 268 + kb;
        ulong o2 = (2 * MAX_NT + fn_g + 1) * 268 + kb;
        ulong o3 = (3 * MAX_NT + fn_g + 1) * 268 + kb;
        float4 v0 = 0.25f * (*(device const float4 *)(part + o0)     + *(device const float4 *)(part + o1)
                           + *(device const float4 *)(part + o2)     + *(device const float4 *)(part + o3));
        float4 v1 = 0.25f * (*(device const float4 *)(part + o0 + 4) + *(device const float4 *)(part + o1 + 4)
                           + *(device const float4 *)(part + o2 + 4) + *(device const float4 *)(part + o3 + 4));
        b0 = v0 / (1.0f + exp(-v0));
        b1 = v1 / (1.0f + exp(-v1));
    }
    simdgroup_float8x8 mb[8];
    #pragma unroll
    for (uint s = 0; s < 4; ++s) {
        mb[s    ].thread_elements()[0] = a0[s];
        mb[s    ].thread_elements()[1] = b0[s];
        mb[s + 4].thread_elements()[0] = a1[s];
        mb[s + 4].thread_elements()[1] = b1[s];
    }

    threadgroup float red[4 * 4 * 128];
    #pragma unroll
    for (uint c = 0; c < 4; ++c) {
        ulong base_r = ulong(c) * 2048 + col0;
        device const bfloat *wr0 = w_up + (base_r +     fm) * 256;
        device const bfloat *wr1 = w_up + (base_r + 8 + fm) * 256;
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        float wv[16];
        dequant16_bf16_f(wr0, g, fn, wv); mma16_accum_f(wv, mb, mc0);
        dequant16_bf16_f(wr1, g, fn, wv); mma16_accum_f(wv, mb, mc1);
        uint base_o = (c * 4 + sgitg) * 128 + 2 * tiisg;
        red[base_o + 0]      = mc0.thread_elements()[0];
        red[base_o + 1]      = mc0.thread_elements()[1];
        red[base_o + 64 + 0] = mc1.thread_elements()[0];
        red[base_o + 64 + 1] = mc1.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tr = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort e = tid & 1;
    uint col = col0 + tr * 8 + mma_fm(l);
    uint tok = t_base + mma_fn(l) + e;
    if (col < 2048 && tok < nt) {
        float acc_out = 0.0f;
        #pragma unroll
        for (uint c = 0; c < 4; ++c) {
            uint cb = c * 512 + tid;
            float gv = red[cb] + red[cb + 128] + red[cb + 256] + red[cb + 384];
            float xn = x_norm[ulong(tok) * 8192 + c * 2048 + col];
            acc_out = fma(xn, 1.0f / (1.0f + exp(-gv)), acc_out);
        }
        dst[ulong(tok) * 2048 + col] = 0.25f * acc_out;
    }
}

/* Native BF16 HC Down (compile-time template<NT> -> zero MAX_NT=16 register/SMEM waste!) */
template<uint NT>
kernel void q4_hc_down_bf16_t(
    constant     uint    *cfg    [[buffer(0)]],
    device const float4  *x      [[buffer(1)]],
    device const float4  *w_norm [[buffer(2)]],
    device const bfloat4 *w_down [[buffer(3)]],
    device       float   *out    [[buffer(4)]],
    uint   row                   [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint n_embd = cfg[0], n_rows = cfg[1], n_lo = cfg[2];
    if (row >= n_rows) return;
    uint n4 = n_embd / 4;
    uint c = simd;
    device const float4  *nc = w_norm + c * n4;
    device const bfloat4 *w0 = w_down + ulong(row) * (4 * n4) + c * n4;
    float sq[NT], acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) { sq[t] = 0.0f; acc[t] = 0.0f; }
    for (uint i = lane; i < n4; i += 32) {
        float4 wn = float4(w0[i]) * nc[i];
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            float4 xv = x[(ulong(t) * 4 + c) * n4 + i];
            sq[t]  += dot(xv, xv);
            acc[t] += dot(wn, xv);
        }
    }
    threadgroup float part[NT][4];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        float inv = rsqrt(simd_sum(sq[t]) / float(n_embd) + 1e-6f);
        float a   = simd_sum(acc[t]) * inv;
        if (lane == 0) {
            part[t][c] = a;
            if (row == 0) out[ulong(t) * 268 + n_rows + c] = inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < NT) {
        uint t = tid;
        float v = 0.25f * (part[t][0] + part[t][1] + part[t][2] + part[t][3]);
        out[ulong(t) * 268 + row] = (row < n_lo) ? (v / (1.0f + exp(-v))) : v;
    }
}
#define INST_HC_DOWN_BF(N) template [[host_name("q4_hc_down_bf16_nt_" #N)]] kernel void q4_hc_down_bf16_t<N>(constant uint*, device const float4*, device const float4*, device const bfloat4*, device float*, uint, ushort, ushort, ushort);
INST_HC_DOWN_BF(1) INST_HC_DOWN_BF(2) INST_HC_DOWN_BF(3) INST_HC_DOWN_BF(4)
INST_HC_DOWN_BF(5) INST_HC_DOWN_BF(6) INST_HC_DOWN_BF(7) INST_HC_DOWN_BF(8)

/* Native BF16 HC Up + Pre-Mix (compile-time template<NT> -> 9..36 regs instead of 144 regs!) */
template<uint NT>
kernel void q4_hc_up_pre_bf16_t(
    constant     uint    *cfg    [[buffer(0)]],
    device const float   *x      [[buffer(1)]],
    device const float   *w_norm [[buffer(2)]],
    device const float   *down   [[buffer(3)]],
    device const bfloat4 *w_up   [[buffer(4)]],
    device       float   *dst    [[buffer(5)]],
    uint   group                 [[threadgroup_position_in_grid]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint n_embd = cfg[0], n_rows = cfg[1];
    uint col = group * 4 + simd;
    if (col >= n_embd) return;
    float4 l0[NT], l1[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        device const float4 *lo4 = (device const float4 *)(down + ulong(t) * 268);
        l0[t] = lo4[lane * 2];
        l1[t] = lo4[lane * 2 + 1];
    }
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint c = 0; c < 4; ++c) {
        ulong r0 = ulong(c) * n_embd + col;
        device const bfloat4 *w0 = w_up + r0 * 64;
        float4 wa = float4(w0[lane * 2]);
        float4 wb = float4(w0[lane * 2 + 1]);
        float wn = w_norm[r0];
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            float g = simd_sum(dot(wa, l0[t]) + dot(wb, l1[t]));
            if (lane == 0) {
                float inv = down[ulong(t) * 268 + n_rows + c];
                acc[t] = fma(x[ulong(t) * 8192 + r0] * inv * wn, 1.0f / (1.0f + exp(-g)), acc[t]);
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (uint t = 0; t < NT; ++t) dst[ulong(t) * n_embd + col] = 0.25f * acc[t];
    }
}
#define INST_HC_UP_BF(N) template [[host_name("q4_hc_up_pre_bf16_nt_" #N)]] kernel void q4_hc_up_pre_bf16_t<N>(constant uint*, device const float*, device const float*, device const float*, device const bfloat4*, device float*, uint, ushort, ushort);
INST_HC_UP_BF(1) INST_HC_UP_BF(2) INST_HC_UP_BF(3) INST_HC_UP_BF(4)
INST_HC_UP_BF(5) INST_HC_UP_BF(6) INST_HC_UP_BF(7) INST_HC_UP_BF(8)

/* Coalesced 1-Row/Simdgroup Pure-FP32 Q8_0 GEMV (compile-time template<NT> -> zero register spill!) */
template<uint NT>
kernel void q4_gemv_q8_1row_t(
    constant     uint       *cfg [[buffer(0)]],
    device const block_q8_0 *w   [[buffer(1)]],
    device const float      *x   [[buffer(2)]],
    device       float      *dst [[buffer(3)]],
    uint   tg_id                 [[threadgroup_position_in_grid]],
    ushort sg_id                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1];
    uint row = tg_id * 4 + sg_id;
    if (row >= n) return;
    uint nb = k / 32, k4 = k / 4;
    device const block_q8_0 *w0 = w + ulong(row) * nb;
    device const float4 *x4 = (device const float4 *)x;
    uint ib = lane >> 2, iq = lane & 3u;
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        float4 wa, wb;
        q8_unpack_quarter(w0[b], iq, wa, wb);
        uint xi = b * 8 + iq * 2;
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            acc[t] += dot(wa, x4[ulong(t) * k4 + xi]) + dot(wb, x4[ulong(t) * k4 + xi + 1]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) dst[ulong(t) * n + row] = s;
    }
}
#define INST_GEMV_1R(N) template [[host_name("q4_gemv_q8_1row_nt_" #N)]] kernel void q4_gemv_q8_1row_t<N>(constant uint*, device const block_q8_0*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_1R(1) INST_GEMV_1R(2) INST_GEMV_1R(3) INST_GEMV_1R(4)
INST_GEMV_1R(5) INST_GEMV_1R(6) INST_GEMV_1R(7) INST_GEMV_1R(8)

/* Coalesced 1-Row/Simdgroup Pure-FP32 Q8_0 GEMV + 4-Stream HC Post Residual (compile-time template<NT>!) */
template<uint NT>
kernel void q4_gemv_q8_hc_post_1row_t(
    constant     uint       *cfg    [[buffer(0)]],
    device const block_q8_0 *w      [[buffer(1)]],
    device const float      *x      [[buffer(2)]],
    device const float      *down   [[buffer(3)]],
    device       float      *res_hc [[buffer(4)]],
    uint   tg_id                    [[threadgroup_position_in_grid]],
    ushort sg_id                    [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], inj_off = cfg[2];
    uint row = tg_id * 4 + sg_id;
    if (row >= n) return;
    uint nb = k / 32, k4 = k / 4;
    device const block_q8_0 *w0 = w + ulong(row) * nb;
    device const float4 *x4 = (device const float4 *)x;
    uint ib = lane >> 2, iq = lane & 3u;
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        float4 wa, wb;
        q8_unpack_quarter(w0[b], iq, wa, wb);
        uint xi = b * 8 + iq * 2;
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            acc[t] += dot(wa, x4[ulong(t) * k4 + xi]) + dot(wb, x4[ulong(t) * k4 + xi + 1]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) {
            device const float *dt = down + ulong(t) * 268 + inj_off;
            device float *rh = res_hc + ulong(t) * 8192;
            rh[0 * n + row] += s * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += s * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += s * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += s * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}
#define INST_GEMV_HC_1R(N) template [[host_name("q4_gemv_q8_hc_post_1row_nt_" #N)]] kernel void q4_gemv_q8_hc_post_1row_t<N>(constant uint*, device const block_q8_0*, device const float*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_HC_1R(1) INST_GEMV_HC_1R(2) INST_GEMV_HC_1R(3) INST_GEMV_HC_1R(4)
INST_GEMV_HC_1R(5) INST_GEMV_HC_1R(6) INST_GEMV_HC_1R(7) INST_GEMV_HC_1R(8)

/* Coalesced 1-Row/Simdgroup Q4_0 GEMV for DFlash2 Draft (compile-time template<NT>, ~720 GB/s!) */
template<uint NT>
kernel void q4_gemv_q4_1row_t(
    constant     uint       *cfg [[buffer(0)]],
    device const block_q4_0 *w   [[buffer(1)]],
    device const float      *x   [[buffer(2)]],
    device       float      *dst [[buffer(3)]],
    uint   tg_id                 [[threadgroup_position_in_grid]],
    ushort sg_id                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1];
    uint row = tg_id * 4 + sg_id;
    if (row >= n) return;
    uint nb = k / 32, k4 = k / 4;
    device const block_q4_0 *w0 = w + ulong(row) * nb;
    device const float4 *x4 = (device const float4 *)x;
    uint ib = lane >> 1, ih = lane & 1u; /* 16 blocks x 2 halves = 32 lanes */
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint b = ib; b < nb; b += 16) {
        device const block_q4_0 &blk = w0[b];
        float d = float(blk.d);
        device const ushort *sp = (device const ushort *)blk.qs;
        uchar4 c0 = as_type<uchar4>(ushort2(sp[0], sp[1]));
        uchar4 c1 = as_type<uchar4>(ushort2(sp[2], sp[3]));
        uchar4 c2 = as_type<uchar4>(ushort2(sp[4], sp[5]));
        uchar4 c3 = as_type<uchar4>(ushort2(sp[6], sp[7]));
        float4 wv0 = (ih ? (float4(c0 >> 4) - 8.0f) : (float4(c0 & 0xFu) - 8.0f)) * d;
        float4 wv1 = (ih ? (float4(c1 >> 4) - 8.0f) : (float4(c1 & 0xFu) - 8.0f)) * d;
        float4 wv2 = (ih ? (float4(c2 >> 4) - 8.0f) : (float4(c2 & 0xFu) - 8.0f)) * d;
        float4 wv3 = (ih ? (float4(c3 >> 4) - 8.0f) : (float4(c3 & 0xFu) - 8.0f)) * d;
        uint xi = b * 8 + ih * 4;
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            device const float4 *xt = x4 + ulong(t) * k4 + xi;
            acc[t] += dot(wv0, xt[0]) + dot(wv1, xt[1]) + dot(wv2, xt[2]) + dot(wv3, xt[3]);
        }
    }
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) dst[ulong(t) * n + row] = s;
    }
}
#define INST_GEMV_Q4_1R(N) template [[host_name("q4_gemv_q4_1row_nt_" #N)]] kernel void q4_gemv_q4_1row_t<N>(constant uint*, device const block_q4_0*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q4_1R(1) INST_GEMV_Q4_1R(2) INST_GEMV_Q4_1R(3) INST_GEMV_Q4_1R(4)
INST_GEMV_Q4_1R(5) INST_GEMV_Q4_1R(6) INST_GEMV_Q4_1R(7) INST_GEMV_Q4_1R(8)

/* Tensor-Core MMA F32 MoE Router GEMM [2048 -> 257] (grid = (33, 1, 1) x 256 threads, 8 rows/TG) */
kernel void q4_mm_f32_router_nt(
    constant     uint   &nt       [[buffer(0)]],
    device const float4 *w_gate   [[buffer(1)]],
    device const float4 *w_shexp  [[buffer(2)]],
    device const float  *cur      [[buffer(3)]],
    device       float  *r_logits [[buffer(4)]],
    uint   tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sgitg                  [[simdgroup_index_in_threadgroup]],
    ushort tiisg                  [[thread_index_in_simdgroup]])
{
    uint r0 = tgpig * 8;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint row = r0 + fm;
    device const float4 *wr = (row >= 256) ? w_shexp : (w_gate + ulong(row) * 512);
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sgitg; g < 32; g += 8) {
        simdgroup_float8x8 mb[8];
        load_mb64_f(cur, 2048, nt, g, fm, fn, mb);
        device const float4 *wp = wr + g * 16 + (fn >> 1) * 4;
        float4 v0 = wp[0], v1 = wp[1], v2 = wp[2], v3 = wp[3];
        float wv[16] = {
            v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w,
            v2.x, v2.y, v2.z, v2.w, v3.x, v3.y, v3.z, v3.w
        };
        mma16_accum_f(wv, mb, mc0);
    }
    threadgroup float red[8 * 64];
    red[sgitg * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[sgitg * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 64 + tid];
        ushort l = tid >> 1;
        ushort e = tid & 1;
        uint orow = r0 + mma_fm(l);
        uint tok  = mma_fn(l) + e;
        if (orow < 257 && tok < nt) r_logits[ulong(tok) * 260 + orow] = sum;
    }
}

/* Q4_0 MMA dequant helper for DFlash2 draft */

static inline void dequant16_q4_0_h(device const block_q4_0 *row_ptr, uint g, ushort fn, thread half w[16]) {
    uint ib   = (g << 1) + (fn >> 2);
    uint hi   = (fn >> 1) & 1; /* 0 -> low nibbles (elems 0..15), 1 -> high nibbles (elems 16..31) */
    device const block_q4_0 &b = row_ptr[ib];
    half d = b.d;
    device const ushort *sp = (device const ushort *)b.qs;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        uchar4 c = as_type<uchar4>(ushort2(sp[2 * i], sp[2 * i + 1]));
        half4 q = hi ? (half4(c >> 4) - 8.0h) : (half4(c & 0xFu) - 8.0h);
        q *= d;
        w[4 * i + 0] = q.x; w[4 * i + 1] = q.y; w[4 * i + 2] = q.z; w[4 * i + 3] = q.w;
    }
}

/* Tensor-Core MMA Q4_0 GEMM for DFlash2 draft (supports nt=1..16 via grid.y = ceil(nt/8)!) */
kernel void q4_mm_q4_0_nt4(
    constant     uint       *cfg [[buffer(0)]],
    device const block_q4_0 *w   [[buffer(1)]],
    device const float      *x   [[buffer(2)]],
    device       float      *y   [[buffer(3)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort tiisg                 [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig.x * 32;
    device const block_q4_0 *wr0 = w + ulong(min(r0 +      fm, n - 1)) * nb;
    device const block_q4_0 *wr1 = w + ulong(min(r0 +  8 + fm, n - 1)) * nb;
    device const block_q4_0 *wr2 = w + ulong(min(r0 + 16 + fm, n - 1)) * nb;
    device const block_q4_0 *wr3 = w + ulong(min(r0 + 24 + fm, n - 1)) * nb;
    device const float *xb = x + ulong(t_base) * k;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sgitg; g < nch; g += 8) {
        simdgroup_half8x8 mb[8];
        load_mb64_h(xb, k, nt, g, fm, fn, mb);
        half wv[16];
        dequant16_q4_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
        dequant16_q4_0_h(wr1, g, fn, wv); mma16_accum(wv, mb, mc1);
        dequant16_q4_0_h(wr2, g, fn, wv); mma16_accum(wv, mb, mc2);
        dequant16_q4_0_h(wr3, g, fn, wv); mma16_accum(wv, mb, mc3);
    }
    threadgroup float red[8 * 4 * 64];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 0] = mc1.thread_elements()[0];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 1] = mc1.thread_elements()[1];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 0] = mc2.thread_elements()[0];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 1] = mc2.thread_elements()[1];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 0] = mc3.thread_elements()[0];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 1] = mc3.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    #pragma unroll
    for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 256 + tid];
    uint tr = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort e = tid & 1;
    uint row = r0 + tr * 8 + mma_fm(l);
    uint tok = mma_fn(l) + e;
    if (row < n && tok < nt) y[ulong(t_base + tok) * n + row] = sum;
}

/* Tensor-Core MMA Q4_0 GEMM: 8 rows x nt(1..8) tokens per TG (128 thr -> 256 TGs for n=2048 on 60-core M3 Ultra!) */
kernel void q4_mm_q4_0_nt4_8r(
    constant     uint       *cfg [[buffer(0)]],
    device const block_q4_0 *w   [[buffer(1)]],
    device const float      *x   [[buffer(2)]],
    device       float      *y   [[buffer(3)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort tiisg                 [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig.x * 8;
    device const block_q4_0 *wr0 = w + ulong(min(r0 + fm, n - 1)) * nb;
    device const float *xb = x + ulong(t_base) * k;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sgitg; g < nch; g += 4) {
        simdgroup_half8x8 mb[8];
        load_mb64_h(xb, k, nt, g, fm, fn, mb);
        half wv[16];
        dequant16_q4_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
    }
    threadgroup float red[4 * 64];
    red[sgitg * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[sgitg * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float sum = red[tid] + red[64 + tid] + red[128 + tid] + red[192 + tid];
        ushort l = tid >> 1;
        ushort e = tid & 1;
        uint row = r0 + mma_fm(l);
        uint tok = mma_fn(l) + e;
        if (row < n && tok < nt) y[ulong(t_base + tok) * n + row] = sum;
    }
}

/* Tensor-Core MMA Q8_0 GEMM: 32 rows x nt(1..8) tokens per TG (256 threads = 8 simdgroups) */
kernel void q4_mm_q8_0_nt4(
    constant     uint       *cfg [[buffer(0)]],
    device const block_q8_0 *w   [[buffer(1)]],
    device const float      *x   [[buffer(2)]],
    device       float      *y   [[buffer(3)]],
    uint   tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort tiisg                 [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig * 32;
    device const block_q8_0 *wr0 = w + ulong(min(r0 +      fm, n - 1)) * nb;
    device const block_q8_0 *wr1 = w + ulong(min(r0 +  8 + fm, n - 1)) * nb;
    device const block_q8_0 *wr2 = w + ulong(min(r0 + 16 + fm, n - 1)) * nb;
    device const block_q8_0 *wr3 = w + ulong(min(r0 + 24 + fm, n - 1)) * nb;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (FC_DEC_F32) {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_float8x8 mb[8];
            load_mb64_f(x, k, nt, g, fm, fn, mb);
            float wv[16];
            dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb, mc0);
            dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb, mc1);
            dequant16_q8_0_f(wr2, g, fn, wv); mma16_accum_f(wv, mb, mc2);
            dequant16_q8_0_f(wr3, g, fn, wv); mma16_accum_f(wv, mb, mc3);
        }
    } else {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_half8x8 mb[8];
            load_mb64_h(x, k, nt, g, fm, fn, mb);
            half wv[16];
            dequant16_q8_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
            dequant16_q8_0_h(wr1, g, fn, wv); mma16_accum(wv, mb, mc1);
            dequant16_q8_0_h(wr2, g, fn, wv); mma16_accum(wv, mb, mc2);
            dequant16_q8_0_h(wr3, g, fn, wv); mma16_accum(wv, mb, mc3);
        }
    }
    threadgroup float red[8 * 4 * 64];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 0] = mc1.thread_elements()[0];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 1] = mc1.thread_elements()[1];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 0] = mc2.thread_elements()[0];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 1] = mc2.thread_elements()[1];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 0] = mc3.thread_elements()[0];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 1] = mc3.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    #pragma unroll
    for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 256 + tid];
    uint tr = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort e = tid & 1;
    uint row = r0 + tr * 8 + mma_fm(l);
    uint tok = mma_fn(l) + e;
    if (row < n && tok < nt) y[ulong(tok) * n + row] = sum;
}

/* Tensor-Core Pure-FP32 MMA Q8_0 GEMM for nt = 9..16: 16 rows x 16 tokens/TG, reads every Q8_0 block ONCE! */
kernel void q4_mm_q8_0_nt16(
    constant     uint       *cfg [[buffer(0)]],
    device const block_q8_0 *w   [[buffer(1)]],
    device const float      *x   [[buffer(2)]],
    device       float      *y   [[buffer(3)]],
    uint   tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort tiisg                 [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig * 16;
    device const block_q8_0 *wr0 = w + ulong(min(r0 +     fm, n - 1)) * nb;
    device const block_q8_0 *wr1 = w + ulong(min(r0 + 8 + fm, n - 1)) * nb;
    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (FC_DEC_F32) {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_float8x8 mb0[8], mb1[8];
            load_mb64_f(x, k, nt, g, fm, fn, mb0);
            load_mb64_f(x + ulong(8) * k, k, nt - 8, g, fm, fn, mb1);
            float wv[16];
            dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb0, mc00); mma16_accum_f(wv, mb1, mc01);
            dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb0, mc10); mma16_accum_f(wv, mb1, mc11);
        }
    } else {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_half8x8 mb0[8], mb1[8];
            load_mb64_h(x, k, nt, g, fm, fn, mb0);
            load_mb64_h(x + ulong(8) * k, k, nt - 8, g, fm, fn, mb1);
            half wv[16];
            dequant16_q8_0_h(wr0, g, fn, wv); mma16_accum(wv, mb0, mc00); mma16_accum(wv, mb1, mc01);
            dequant16_q8_0_h(wr1, g, fn, wv); mma16_accum(wv, mb0, mc10); mma16_accum(wv, mb1, mc11);
        }
    }
    threadgroup float red[8 * 4 * 64];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 0] = mc00.thread_elements()[0];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 1] = mc00.thread_elements()[1];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 0] = mc01.thread_elements()[0];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 1] = mc01.thread_elements()[1];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 0] = mc10.thread_elements()[0];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 1] = mc10.thread_elements()[1];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 0] = mc11.thread_elements()[0];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 1] = mc11.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    #pragma unroll
    for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 256 + tid];
    uint blk = tid >> 6; /* 0:r0,t0 | 1:r0,t1 | 2:r1,t0 | 3:r1,t1 */
    ushort l = (tid & 63) >> 1;
    ushort e = tid & 1;
    uint row = r0 + (blk >> 1) * 8 + mma_fm(l);
    uint tok = (blk & 1u) * 8 + mma_fn(l) + e;
    if (row < n && tok < nt) y[ulong(tok) * n + row] = sum;
}

/* Tensor-Core Pure-FP32 MMA Q8_0 GEMM + HC Post for nt = 9..16 (16 rows x 16 tokens, reads weights ONCE!) */
kernel void q4_mm_q8_0_hc_post_nt16(
    constant     uint       *cfg    [[buffer(0)]],
    device const block_q8_0 *w      [[buffer(1)]],
    device const float      *x      [[buffer(2)]],
    device const float      *down   [[buffer(3)]],
    device       float      *res_hc [[buffer(4)]],
    uint   tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort tiisg                    [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2], inj_off = cfg[3];
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig * 16;
    device const block_q8_0 *wr0 = w + ulong(min(r0 +     fm, n - 1)) * nb;
    device const block_q8_0 *wr1 = w + ulong(min(r0 + 8 + fm, n - 1)) * nb;
    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (FC_DEC_F32) {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_float8x8 mb0[8], mb1[8];
            load_mb64_f(x, k, nt, g, fm, fn, mb0);
            load_mb64_f(x + ulong(8) * k, k, nt - 8, g, fm, fn, mb1);
            float wv[16];
            dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb0, mc00); mma16_accum_f(wv, mb1, mc01);
            dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb0, mc10); mma16_accum_f(wv, mb1, mc11);
        }
    } else {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_half8x8 mb0[8], mb1[8];
            load_mb64_h(x, k, nt, g, fm, fn, mb0);
            load_mb64_h(x + ulong(8) * k, k, nt - 8, g, fm, fn, mb1);
            half wv[16];
            dequant16_q8_0_h(wr0, g, fn, wv); mma16_accum(wv, mb0, mc00); mma16_accum(wv, mb1, mc01);
            dequant16_q8_0_h(wr1, g, fn, wv); mma16_accum(wv, mb0, mc10); mma16_accum(wv, mb1, mc11);
        }
    }
    threadgroup float red[8 * 4 * 64];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 0] = mc00.thread_elements()[0];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 1] = mc00.thread_elements()[1];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 0] = mc01.thread_elements()[0];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 1] = mc01.thread_elements()[1];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 0] = mc10.thread_elements()[0];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 1] = mc10.thread_elements()[1];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 0] = mc11.thread_elements()[0];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 1] = mc11.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    #pragma unroll
    for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 256 + tid];
    uint blk = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort e = tid & 1;
    uint row = r0 + (blk >> 1) * 8 + mma_fm(l);
    uint tok = (blk & 1u) * 8 + mma_fn(l) + e;
    if (row < n && tok < nt) {
        device const float *dt = down + ulong(tok) * 268 + inj_off;
        device float *rh = res_hc + ulong(tok) * 8192;
        rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
        rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
        rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
        rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
    }
}

/* Tensor-Core MMA Q8_0 GEMM + Fused 4-Stream HC Post Residual (16 rows/TG -> 128 TGs for n=2048, avoids 60-core tail!) */
kernel void q4_mm_q8_0_hc_post_nt(
    constant     uint       *cfg    [[buffer(0)]],
    device const block_q8_0 *w      [[buffer(1)]],
    device const float      *x      [[buffer(2)]],
    device const float      *down   [[buffer(3)]],
    device       float      *res_hc [[buffer(4)]],
    uint   tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort tiisg                    [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2], inj_off = cfg[3];
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig * 16;
    device const block_q8_0 *wr0 = w + ulong(min(r0 +     fm, n - 1)) * nb;
    device const block_q8_0 *wr1 = w + ulong(min(r0 + 8 + fm, n - 1)) * nb;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (FC_DEC_F32) {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_float8x8 mb[8];
            load_mb64_f(x, k, nt, g, fm, fn, mb);
            float wv[16];
            dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb, mc0);
            dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb, mc1);
        }
    } else {
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_half8x8 mb[8];
            load_mb64_h(x, k, nt, g, fm, fn, mb);
            half wv[16];
            dequant16_q8_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
            dequant16_q8_0_h(wr1, g, fn, wv); mma16_accum(wv, mb, mc1);
        }
    }
    threadgroup float red[8 * 2 * 64];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mc1.thread_elements()[0];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 128 + tid];
        uint tr = tid >> 6;
        ushort l = (tid & 63) >> 1;
        ushort e = tid & 1;
        uint row = r0 + tr * 8 + mma_fm(l);
        uint tok = mma_fn(l) + e;
        if (row < n && tok < nt) {
            device const float *dt = down + ulong(tok) * 268 + inj_off;
            device float *rh = res_hc + ulong(tok) * 8192;
            rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}

/* Batched Hyper-Connection Down (native Q8_0, FC_NT tokens share every weight load!)
   Grid: (n_rows, 1, 1) x 128 threads (4 simdgroups = 4 streams) */
kernel void q4_hc_down_q8_nt(
    constant     uint       *cfg    [[buffer(0)]],
    device const float4     *x      [[buffer(1)]],
    device const float4     *w_norm [[buffer(2)]],
    device const block_q8_0 *w_down [[buffer(3)]],
    device       float      *out    [[buffer(4)]],
    uint   row                      [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint n_embd = cfg[0], n_rows = cfg[1], n_lo = cfg[2];
    if (row >= n_rows) return;
    uint nb_c   = n_embd / 32;  /* 64 */
    uint nb_all = nb_c * 4;     /* 256 */
    uint n4     = n_embd / 4;   /* 512 */
    uint c      = simd;

    device const float4 *nc = w_norm + c * n4;
    device const block_q8_0 *w0 = w_down + ulong(row) * nb_all + c * nb_c;

    uint ib = lane >> 2, iq = lane & 3u;
    float sq[MAX_NT];
    float acc[MAX_NT];
    for (uint t = 0; t < FC_NT; ++t) { sq[t] = 0.0f; acc[t] = 0.0f; }

    for (uint b = ib; b < nb_c; b += 8) {
        float4 wa, wb;
        q8_unpack_quarter(w0[b], iq, wa, wb);
        uint xi = b * 8 + iq * 2;
        float4 n0 = nc[xi], n1 = nc[xi + 1];
        float4 wn0 = wa * n0, wn1 = wb * n1;
        for (uint t = 0; t < FC_NT; ++t) {
            device const float4 *xc = x + (ulong(t) * 4 + c) * n4;
            float4 xv0 = xc[xi], xv1 = xc[xi + 1];
            sq[t]  += dot(xv0, xv0) + dot(xv1, xv1);
            acc[t] += dot(wn0, xv0) + dot(wn1, xv1);
        }
    }

    threadgroup float part[MAX_NT][4];
    for (uint t = 0; t < FC_NT; ++t) {
        float inv = rsqrt(simd_sum(sq[t]) / float(n_embd) + 1e-6f);
        float a   = simd_sum(acc[t]) * inv;
        if (lane == 0) {
            part[t][c] = a;
            if (row == 0) out[ulong(t) * 268 + n_rows + c] = inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_NT) {
        uint t = tid;
        float v = 0.25f * (part[t][0] + part[t][1] + part[t][2] + part[t][3]);
        out[ulong(t) * 268 + row] = (row < n_lo) ? (v / (1.0f + exp(-v))) : v;
    }
}

/* Batched Hyper-Connection Up + Pre-Mix (native Q8_0, FC_NT tokens share every weight load!)
   Grid: (512, 1, 1) x 64 threads (2 simdgroups, 2 cols/sg) */
kernel void q4_hc_up_pre_q8_nt(
    constant     uint       *cfg    [[buffer(0)]],
    device const float      *x      [[buffer(1)]],
    device const float      *w_norm [[buffer(2)]],
    device const float      *down   [[buffer(3)]],
    device const block_q8_0 *w_up   [[buffer(4)]],
    device       float      *dst    [[buffer(5)]],
    uint   group                    [[threadgroup_position_in_grid]],
    ushort simd                     [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint n_embd = cfg[0], n_rows = cfg[1];
    uint i0 = (group * 2 + simd) * 2;
    if (i0 >= n_embd) return;
    uint i1 = i0 + 1;
    uint ib = lane >> 2, iq = lane & 3u;
    uint lo_xi = ib * 8 + iq * 2;

    float4 l0[MAX_NT], l1[MAX_NT];
    for (uint t = 0; t < FC_NT; ++t) {
        device const float4 *lo4 = (device const float4 *)(down + ulong(t) * 268);
        l0[t] = lo4[lo_xi];
        l1[t] = lo4[lo_xi + 1];
    }

    float a0[MAX_NT], a1[MAX_NT];
    for (uint t = 0; t < FC_NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint c = 0; c < 4; ++c) {
        ulong r0 = ulong(c) * n_embd + i0;
        ulong r1 = r0 + 1;
        float4 w0a, w0b, w1a, w1b;
        q8_unpack_quarter(w_up[r0 * 8 + ib], iq, w0a, w0b);
        q8_unpack_quarter(w_up[r1 * 8 + ib], iq, w1a, w1b);
        float wn0 = w_norm[r0], wn1 = w_norm[r1];
        for (uint t = 0; t < FC_NT; ++t) {
            float g0 = simd_sum(dot(w0a, l0[t]) + dot(w0b, l1[t]));
            float g1 = simd_sum(dot(w1a, l0[t]) + dot(w1b, l1[t]));
            if (lane == 0) {
                float inv = down[ulong(t) * 268 + n_rows + c];
                device const float *xt = x + ulong(t) * 8192;
                a0[t] = fma(xt[r0] * inv * wn0, 1.0f / (1.0f + exp(-g0)), a0[t]);
                a1[t] = fma(xt[r1] * inv * wn1, 1.0f / (1.0f + exp(-g1)), a1[t]);
            }
        }
    }
    if (lane == 0) {
        for (uint t = 0; t < FC_NT; ++t) {
            dst[ulong(t) * n_embd + i0] = 0.25f * a0[t];
            dst[ulong(t) * n_embd + i1] = 0.25f * a1[t];
        }
    }
}

/* Batched Q8_0 GEMM for nt=1..8 (2 rows/simdgroup, unpacks each Q8 block ONCE across all FC_NT tokens!)
   Grid: (ceil(n / (2 * sg_per_tg)), 1, 1) x 128 threads (4 simdgroups -> 8 rows/TG) */
kernel void q4_gemv_q8_nt(
    constant     uint       *cfg [[buffer(0)]],
    device const block_q8_0 *w   [[buffer(1)]],
    device const float      *x   [[buffer(2)]],
    device       float      *dst [[buffer(3)]],
    uint   tg_id                 [[threadgroup_position_in_grid]],
    ushort sg_id                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]],
    ushort sg_per_tg             [[simdgroups_per_threadgroup]])
{
    uint k = cfg[0], n = cfg[1];
    uint row0 = (tg_id * sg_per_tg + sg_id) * 2;
    if (row0 >= n) return;
    bool h1 = (row0 + 1) < n;
    uint nb = k / 32;
    uint k4 = k / 4;
    device const block_q8_0 *w0 = w + ulong(row0) * nb;
    device const block_q8_0 *w1 = h1 ? (w + ulong(row0 + 1) * nb) : w0;
    device const float4 *x4 = (device const float4 *)x;

    uint ib = lane >> 2, iq = lane & 3u;
    float a0[MAX_NT], a1[MAX_NT];
    for (uint t = 0; t < FC_NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint b = ib; b < nb; b += 8) {
        float4 w0a, w0b, w1a, w1b;
        q8_unpack_quarter(w0[b], iq, w0a, w0b);
        if (h1) q8_unpack_quarter(w1[b], iq, w1a, w1b);
        uint xi = b * 8 + iq * 2;
        for (uint t = 0; t < FC_NT; ++t) {
            float4 xv0 = x4[ulong(t) * k4 + xi];
            float4 xv1 = x4[ulong(t) * k4 + xi + 1];
            a0[t] += dot(w0a, xv0) + dot(w0b, xv1);
            if (h1) a1[t] += dot(w1a, xv0) + dot(w1b, xv1);
        }
    }
    for (uint t = 0; t < FC_NT; ++t) {
        float s0 = simd_sum(a0[t]);
        float s1 = h1 ? simd_sum(a1[t]) : 0.0f;
        if (lane == 0) {
            dst[ulong(t) * n + row0] = s0;
            if (h1) dst[ulong(t) * n + row0 + 1] = s1;
        }
    }
}

/* Batched Q8_0 GEMM + 4-stream HC Post Residual (2 rows/sg, unpacks Q8 block ONCE across FC_NT tokens!)
   Grid: (512, 1, 1) x 64 threads (2 simdgroups -> 4 rows/TG -> 2048 rows) */
kernel void q4_gemv_q8_hc_post_nt(
    constant     uint       *cfg    [[buffer(0)]],
    device const block_q8_0 *w      [[buffer(1)]],
    device const float      *x      [[buffer(2)]],
    device const float      *down   [[buffer(3)]],
    device       float      *res_hc [[buffer(4)]],
    uint   tg_id                    [[threadgroup_position_in_grid]],
    ushort sg_id                    [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]],
    ushort sg_per_tg                [[simdgroups_per_threadgroup]])
{
    uint k = cfg[0], n = cfg[1], inj_off = cfg[2];
    uint row0 = (tg_id * sg_per_tg + sg_id) * 2;
    if (row0 >= n) return;
    bool h1 = (row0 + 1) < n;
    uint nb = k / 32;
    uint k4 = k / 4;
    device const block_q8_0 *w0 = w + ulong(row0) * nb;
    device const block_q8_0 *w1 = h1 ? (w + ulong(row0 + 1) * nb) : w0;
    device const float4 *x4 = (device const float4 *)x;

    uint ib = lane >> 2, iq = lane & 3u;
    float a0[MAX_NT], a1[MAX_NT];
    for (uint t = 0; t < FC_NT; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }

    for (uint b = ib; b < nb; b += 8) {
        float4 w0a, w0b, w1a, w1b;
        q8_unpack_quarter(w0[b], iq, w0a, w0b);
        if (h1) q8_unpack_quarter(w1[b], iq, w1a, w1b);
        uint xi = b * 8 + iq * 2;
        for (uint t = 0; t < FC_NT; ++t) {
            float4 xv0 = x4[ulong(t) * k4 + xi];
            float4 xv1 = x4[ulong(t) * k4 + xi + 1];
            a0[t] += dot(w0a, xv0) + dot(w0b, xv1);
            if (h1) a1[t] += dot(w1a, xv0) + dot(w1b, xv1);
        }
    }
    for (uint t = 0; t < FC_NT; ++t) {
        float s0 = simd_sum(a0[t]);
        float s1 = h1 ? simd_sum(a1[t]) : 0.0f;
        if (lane == 0) {
            device const float *dt = down + ulong(t) * 268 + inj_off;
            float p0 = 2.0f / (1.0f + exp(-dt[0]));
            float p1 = 2.0f / (1.0f + exp(-dt[1]));
            float p2 = 2.0f / (1.0f + exp(-dt[2]));
            float p3 = 2.0f / (1.0f + exp(-dt[3]));
            device float *rh = res_hc + ulong(t) * 8192;
            rh[0 * n + row0] += s0 * p0; rh[1 * n + row0] += s0 * p1;
            rh[2 * n + row0] += s0 * p2; rh[3 * n + row0] += s0 * p3;
            if (h1) {
                rh[0 * n + row0 + 1] += s1 * p0; rh[1 * n + row0 + 1] += s1 * p1;
                rh[2 * n + row0 + 1] += s1 * p2; rh[3 * n + row0 + 1] += s1 * p3;
            }
        }
    }
}

/* Batched GDN beta/alpha gates (BF16 weights read ONCE across FC_NT tokens) + zeroes gdn_rms for fused norm_gated! */
kernel void q4_gdn_ba_gates_nt(
    device const bfloat4 *w_ba    [[buffer(0)]],
    device const float4  *cur     [[buffer(1)]],
    device const float   *dt      [[buffer(2)]],
    device const float   *ssm_a   [[buffer(3)]],
    device       float   *bg      [[buffer(4)]],
    device       float   *gdn_rms [[buffer(5)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    device const bfloat4 *wr = w_ba + ulong(row) * 512;
    float acc[MAX_NT];
    for (uint t = 0; t < FC_NT; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < 512; i += 32) {
        float4 wv = float4(wr[i]);
        for (uint t = 0; t < FC_NT; ++t) acc[t] += dot(wv, cur[ulong(t) * 512 + i]);
    }
    for (uint t = 0; t < FC_NT; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0) {
            if (row < 32) {
                bg[ulong(t) * 64 + row] = 1.0f / (1.0f + exp(-a));
                gdn_rms[ulong(t) * 32 + row] = 0.0f;
            } else {
                uint h = row - 32;
                float av = a + dt[h];
                float sp = av > 20.0f ? av : log(1.0f + exp(av));
                bg[ulong(t) * 64 + row] = ssm_a[h] * sp;
            }
        }
    }
}

/* Runtime-nt GDN beta/alpha gates for nt = 9..16 (reads BF16 weights ONCE!) */
kernel void q4_gdn_ba_gates_nt16(
    constant     uint    &nt      [[buffer(0)]],
    device const bfloat4 *w_ba    [[buffer(1)]],
    device const float4  *cur     [[buffer(2)]],
    device const float   *dt      [[buffer(3)]],
    device const float   *ssm_a   [[buffer(4)]],
    device       float   *bg      [[buffer(5)]],
    device       float   *gdn_rms [[buffer(6)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    device const bfloat4 *wr = w_ba + ulong(row) * 512;
    float acc[MAX_NT];
    for (uint t = 0; t < nt; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < 512; i += 32) {
        float4 wv = float4(wr[i]);
        for (uint t = 0; t < nt; ++t) acc[t] += dot(wv, cur[ulong(t) * 512 + i]);
    }
    for (uint t = 0; t < nt; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0) {
            if (row < 32) {
                bg[ulong(t) * 64 + row] = 1.0f / (1.0f + exp(-a));
                gdn_rms[ulong(t) * 32 + row] = 0.0f;
            } else {
                uint h = row - 32;
                float av = a + dt[h];
                float sp = av > 20.0f ? av : log(1.0f + exp(av));
                bg[ulong(t) * 64 + row] = ssm_a[h] * sp;
            }
        }
    }
}

/* Fast 128-thread/TG GDN conv1d + SiLU + L2 norm (stride 3+MAX_NT=19 in conv_win) */
kernel void q4_conv_step_l2_nt(
    constant     uint   &nt         [[buffer(0)]],
    device const float  *qkvz       [[buffer(1)]],
    device const float4 *w          [[buffer(2)]],
    device const float  *conv_state [[buffer(3)]],
    device       float  *conv_win   [[buffer(4)]],
    device       float  *out        [[buffer(5)]],
    uint   head                     [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    if (head >= 64) return;
    uint c = head * 128 + tid;
    const ulong cw_stride = 3 + MAX_NT;
    float h0 = conv_state[3 * c + 0];
    float h1 = conv_state[3 * c + 1];
    float h2 = conv_state[3 * c + 2];
    float4 wc = w[c];
    conv_win[ulong(c) * cw_stride + 0] = h0;
    conv_win[ulong(c) * cw_stride + 1] = h1;
    conv_win[ulong(c) * cw_stride + 2] = h2;
    threadgroup float ps[4];
    for (uint t = 0; t < nt; ++t) {
        float cur_v = qkvz[ulong(t) * 12288 + c];
        conv_win[ulong(c) * cw_stride + 3 + t] = cur_v;
        float v = dot(float4(h0, h1, h2, cur_v), wc);
        float val = v / (1.0f + exp(-v));
        h0 = h1; h1 = h2; h2 = cur_v;
        if (head < 32) {
            float sq = simd_sum(val * val);
            if (lane == 0) ps[simd] = sq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            val *= rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) + 1e-6f);
        }
        out[ulong(t) * 8192 + c] = val;
    }
}

/* Commit exact n_acc conv states across all 30 GDN layers in 1 dispatch */
kernel void q4_conv_commit_all(
    constant     uint  &n_acc          [[buffer(0)]],
    device const float *conv_win_all   [[buffer(1)]],
    device       float *conv_state_all [[buffer(2)]],
    uint2  tgpig                       [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    uint head = tgpig.x, gi = tgpig.y;
    uint c0 = head * 128 + lane * 4;
    const ulong cw_stride = 3 + MAX_NT;
    device const float *cw = conv_win_all   + ulong(gi) * 8192 * cw_stride;
    device       float *cs = conv_state_all + ulong(gi) * 8192 * 3;
    for (uint k = 0; k < 4; ++k) {
        uint c = c0 + k;
        cs[3 * c + 0] = cw[ulong(c) * cw_stride + n_acc + 0];
        cs[3 * c + 1] = cw[ulong(c) * cw_stride + n_acc + 1];
        cs[3 * c + 2] = cw[ulong(c) * cw_stride + n_acc + 2];
    }
}

/* Batched GDN state recurrence (8 rows/TG + 9KB SMEM Q/K/g/beta + pre-fused w_snorm*sigmoid(z) -> ZERO exp() in ssm_out!)
   Grid: (16, 32, 1) x 256 threads (8 simdgroups = 8 rows/TG) */
kernel void q4_gdn_step_wide_nt(
    constant     uint         &nt       [[buffer(0)]],
    device const float        *conv_out [[buffer(1)]],
    device const float        *bg       [[buffer(2)]],
    device const float        *ssm_in   [[buffer(3)]],
    device       float        *ssm_out  [[buffer(4)]],
    device       float        *gdn_raw  [[buffer(5)]],
    device       atomic_float *gdn_rms  [[buffer(6)]],
    device const float        *w_snorm  [[buffer(7)]],
    device const float        *qkvz     [[buffer(8)]],
    uint2  tgpig                        [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort simd                         [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y;
    uint row0 = tgpig.x * 8;
    uint row  = row0 + simd;
    uint kh   = head & 15u;
    float scale = rsqrt(128.0f);
    ulong s_off = ulong(head) * 128 * 128 + row * 128;
    float4 ls = ((device const float4 *)(ssm_in + s_off))[lane];

    threadgroup float4 sq[8][32], sk[8][32];
    threadgroup float  sv[8][8], sz[8][8], sb[8], sg[8];
    threadgroup float  sy[8][8];
    uint lt = tid >> 4, li = tid & 15u;
    for (uint t0 = 0; t0 < nt; t0 += 8) {
        uint chunk = min(8u, nt - t0);
        if (lt < chunk) {
            uint gt = t0 + lt;
            device const float *ct = conv_out + ulong(gt) * 8192;
            device const float4 *q4 = (device const float4 *)(ct + kh * 128);
            device const float4 *k4 = (device const float4 *)(ct + (16 + kh) * 128);
            sq[lt][li] = q4[li]; sq[lt][li + 16] = q4[li + 16];
            sk[lt][li] = k4[li]; sk[lt][li + 16] = k4[li + 16];
            if (li < 8u) {
                sv[lt][li] = ct[(32 + head) * 128 + row0 + li];
                float zv = qkvz[ulong(gt) * 12288 + 8192 + head * 128 + row0 + li];
                sz[lt][li] = w_snorm[row0 + li] / (1.0f + exp(-zv));
            }
        }
        if (tid < chunk) {
            uint gt = t0 + tid;
            sb[tid] = bg[ulong(gt) * 64 + head];
            sg[tid] = exp(bg[ulong(gt) * 64 + 32 + head]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < chunk; ++t) {
            uint gt = t0 + t;
            float4 kv = sk[t][lane];
            float4 qv = sq[t][lane];
            ls *= sg[t];
            float s_k = simd_sum(dot(ls, kv));
            ls = fma(kv, (sv[t][simd] - s_k) * sb[t], ls);
            float y = simd_sum(dot(ls, qv)) * scale;
            if (lane == 0) {
                gdn_raw[ulong(gt) * 4096 + head * 128 + row] = y * sz[t][simd];
                sy[t][simd] = y * y;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < chunk) {
            uint gt = t0 + tid;
            float s8 = sy[tid][0] + sy[tid][1] + sy[tid][2] + sy[tid][3]
                     + sy[tid][4] + sy[tid][5] + sy[tid][6] + sy[tid][7];
            atomic_fetch_add_explicit(&gdn_rms[ulong(gt) * 32 + head], s8, memory_order_relaxed);
        }
        if (t0 + 8 < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ((device float4 *)(ssm_out + s_off))[lane] = ls;
}

/* Fused norm_gated + ssm_out Q8_0 GEMV + HC Post Residual (compile-time template<NT>, ZERO exp()!) */
template<uint NT>
kernel void q4_ssm_out_fused_1row_t(
    constant     uint       *cfg     [[buffer(0)]],
    device const block_q8_0 *w       [[buffer(1)]],
    device const float      *gdn_raw [[buffer(2)]],
    device const float      *gdn_rms [[buffer(3)]],
    device const float4     *w_snorm [[buffer(4)]],
    device const float4     *qkvz    [[buffer(5)]],
    device const float      *down    [[buffer(6)]],
    device       float      *res_hc  [[buffer(7)]],
    uint   tg_id                     [[threadgroup_position_in_grid]],
    ushort sg_id                     [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    (void)w_snorm; (void)qkvz;
    uint k = cfg[0], n = cfg[1], inj_off = cfg[2]; /* k=4096, n=2048 */
    uint row = tg_id * 4 + sg_id;
    if (row >= n) return;
    uint nb = k / 32; /* 128 */
    device const block_q8_0 *w0 = w + ulong(row) * nb;
    device const float4 *raw4 = (device const float4 *)gdn_raw;
    uint ib = lane >> 2, iq = lane & 3u;
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        float4 wa, wb;
        q8_unpack_quarter(w0[b], iq, wa, wb);
        uint xi = b * 8 + iq * 2; /* in [0..1022], float4 index in 4096 */
        uint head = xi >> 5;      /* 32 float4s per 128-dim head */
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            float inv = rsqrt(gdn_rms[ulong(t) * 32 + head] / 128.0f + 1e-6f);
            float4 r0 = raw4[ulong(t) * 1024 + xi];
            float4 r1 = raw4[ulong(t) * 1024 + xi + 1];
            acc[t] += (dot(wa, r0) + dot(wb, r1)) * inv;
        }
    }
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) {
            device const float *dt = down + ulong(t) * 268 + inj_off;
            device float *rh = res_hc + ulong(t) * 8192;
            rh[0 * n + row] += s * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += s * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += s * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += s * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}
#define INST_SSM_1R(N) template [[host_name("q4_ssm_out_fused_1row_nt_" #N)]] kernel void q4_ssm_out_fused_1row_t<N>(constant uint*, device const block_q8_0*, device const float*, device const float*, device const float4*, device const float4*, device const float*, device float*, uint, ushort, ushort);
INST_SSM_1R(1) INST_SSM_1R(2) INST_SSM_1R(3) INST_SSM_1R(4)
INST_SSM_1R(5) INST_SSM_1R(6) INST_SSM_1R(7) INST_SSM_1R(8)

/* Fused norm_gated + ssm_out Tensor-Core MMA + HC Post Residual (16 rows/TG, ZERO exp() / qkvz reads!) */
kernel void q4_mm_q8_0_ssm_out_fused_nt(
    constant     uint       *cfg     [[buffer(0)]],
    device const block_q8_0 *w       [[buffer(1)]],
    device const float      *gdn_raw [[buffer(2)]],
    device const float      *gdn_rms [[buffer(3)]],
    device const float      *w_snorm [[buffer(4)]],
    device const float      *qkvz    [[buffer(5)]],
    device const float      *down    [[buffer(6)]],
    device       float      *res_hc  [[buffer(7)]],
    uint   tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort sgitg                     [[simdgroup_index_in_threadgroup]],
    ushort tiisg                     [[thread_index_in_simdgroup]])
{
    (void)w_snorm; (void)qkvz;
    uint k = cfg[0], n = cfg[1], nt = cfg[2], inj_off = cfg[3];
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig * 16;
    device const block_q8_0 *wr0 = w + ulong(min(r0 +     fm, n - 1)) * nb;
    device const block_q8_0 *wr1 = w + ulong(min(r0 + 8 + fm, n - 1)) * nb;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sgitg; g < nch; g += 8) {
        uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
        uint head = kb >> 7;
        float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
        if (fn < nt) {
            float inv = rsqrt(gdn_rms[ulong(fn) * 32 + head] / 128.0f + 1e-6f);
            a0 = *(device const float4 *)(gdn_raw + ulong(fn) * 4096 + kb)     * inv;
            a1 = *(device const float4 *)(gdn_raw + ulong(fn) * 4096 + kb + 4) * inv;
        }
        if (fn + 1 < nt) {
            float inv = rsqrt(gdn_rms[ulong(fn + 1) * 32 + head] / 128.0f + 1e-6f);
            b0 = *(device const float4 *)(gdn_raw + ulong(fn + 1) * 4096 + kb)     * inv;
            b1 = *(device const float4 *)(gdn_raw + ulong(fn + 1) * 4096 + kb + 4) * inv;
        }
        if (FC_DEC_F32) {
            simdgroup_float8x8 mb[8];
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
                mb[s    ].thread_elements()[0] = a0[s];
                mb[s    ].thread_elements()[1] = b0[s];
                mb[s + 4].thread_elements()[0] = a1[s];
                mb[s + 4].thread_elements()[1] = b1[s];
            }
            float wv[16];
            dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb, mc0);
            dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb, mc1);
        } else {
            half4 ha0 = half4(a0), ha1 = half4(a1), hb0 = half4(b0), hb1 = half4(b1);
            simdgroup_half8x8 mb[8];
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
                mb[s    ].thread_elements()[0] = ha0[s];
                mb[s    ].thread_elements()[1] = hb0[s];
                mb[s + 4].thread_elements()[0] = ha1[s];
                mb[s + 4].thread_elements()[1] = hb1[s];
            }
            half wv[16];
            dequant16_q8_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
            dequant16_q8_0_h(wr1, g, fn, wv); mma16_accum(wv, mb, mc1);
        }
    }
    threadgroup float red[8 * 2 * 64];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
    red[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mc1.thread_elements()[0];
    red[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 128 + tid];
        uint tr = tid >> 6;
        ushort l = (tid & 63) >> 1;
        ushort e = tid & 1;
        uint row = r0 + tr * 8 + mma_fm(l);
        uint tok = mma_fn(l) + e;
        if (row < n && tok < nt) {
            device const float *dt = down + ulong(tok) * 268 + inj_off;
            device float *rh = res_hc + ulong(tok) * 8192;
            rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}

/* Runtime-nt Fused norm_gated + ssm_out Pure-FP32 MMA for nt = 9..16 (ZERO exp() / qkvz reads!) */
kernel void q4_mm_q8_0_ssm_out_fused_nt16(
    constant     uint       *cfg     [[buffer(0)]],
    device const block_q8_0 *w       [[buffer(1)]],
    device const float      *gdn_raw [[buffer(2)]],
    device const float      *gdn_rms [[buffer(3)]],
    device const float      *w_snorm [[buffer(4)]],
    device const float      *qkvz    [[buffer(5)]],
    device const float      *down    [[buffer(6)]],
    device       float      *res_hc  [[buffer(7)]],
    uint   tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort sgitg                     [[simdgroup_index_in_threadgroup]],
    ushort tiisg                     [[thread_index_in_simdgroup]])
{
    (void)w_snorm; (void)qkvz;
    uint k = cfg[0], n = cfg[1], nt = cfg[2], inj_off = cfg[3];
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig * 16;
    device const block_q8_0 *wr0 = w + ulong(min(r0 +     fm, n - 1)) * nb;
    device const block_q8_0 *wr1 = w + ulong(min(r0 + 8 + fm, n - 1)) * nb;
    simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sgitg; g < nch; g += 8) {
        uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
        uint head = kb >> 7;
        simdgroup_float8x8 mb0[8], mb1[8];
        for (uint tb = 0; tb < 2; ++tb) {
            uint fn_g = tb * 8 + fn;
            float4 a0 = float4(0.0f), a1 = float4(0.0f), b0 = float4(0.0f), b1 = float4(0.0f);
            if (fn_g < nt) {
                float inv = rsqrt(gdn_rms[ulong(fn_g) * 32 + head] / 128.0f + 1e-6f);
                a0 = *(device const float4 *)(gdn_raw + ulong(fn_g) * 4096 + kb)     * inv;
                a1 = *(device const float4 *)(gdn_raw + ulong(fn_g) * 4096 + kb + 4) * inv;
            }
            if (fn_g + 1 < nt) {
                float inv = rsqrt(gdn_rms[ulong(fn_g + 1) * 32 + head] / 128.0f + 1e-6f);
                b0 = *(device const float4 *)(gdn_raw + ulong(fn_g + 1) * 4096 + kb)     * inv;
                b1 = *(device const float4 *)(gdn_raw + ulong(fn_g + 1) * 4096 + kb + 4) * inv;
            }
            thread simdgroup_float8x8 *mb = (tb == 0) ? mb0 : mb1;
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
                mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
            }
        }
        float wv[16];
        dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb0, mc00); mma16_accum_f(wv, mb1, mc01);
        dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb0, mc10); mma16_accum_f(wv, mb1, mc11);
    }
    threadgroup float red[8 * 4 * 64];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 0] = mc00.thread_elements()[0];
    red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 1] = mc00.thread_elements()[1];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 0] = mc01.thread_elements()[0];
    red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 1] = mc01.thread_elements()[1];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 0] = mc10.thread_elements()[0];
    red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 1] = mc10.thread_elements()[1];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 0] = mc11.thread_elements()[0];
    red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 1] = mc11.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    #pragma unroll
    for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 256 + tid];
    uint blk = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort e = tid & 1;
    uint row = r0 + (blk >> 1) * 8 + mma_fm(l);
    uint tok = (blk & 1u) * 8 + mma_fn(l) + e;
    if (row < n && tok < nt) {
        device const float *dt = down + ulong(tok) * 268 + inj_off;
        device float *rh = res_hc + ulong(tok) * 8192;
        rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
        rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
        rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
        rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
    }
}

/* Partial GDN rollback-commit across all 30 GDN layers in 1 dispatch when n_acc < nt */
kernel void q4_gdn_commit_partial_all(
    constant     uint  &n_acc    [[buffer(0)]],
    device const float *conv_all [[buffer(1)]],
    device const float *bg_all   [[buffer(2)]],
    device       float *ssm_all  [[buffer(3)]],
    uint3  tgpig                 [[threadgroup_position_in_grid]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y, row = tgpig.x * 4 + simd, gi = tgpig.z;
    uint kh = head & 15u;
    ulong s_off = ulong(gi) * (32 * 128 * 128) + ulong(head) * 128 * 128 + row * 128;
    device float4 *sr4 = (device float4 *)(ssm_all + s_off);
    float4 ls = sr4[lane];
    device const float *conv_gi = conv_all + ulong(gi) * (MAX_NT * 8192);
    device const float *bg_gi   = bg_all   + ulong(gi) * (MAX_NT * 64);
    for (uint t = 0; t < n_acc; ++t) {
        device const float *ct = conv_gi + ulong(t) * 8192;
        device const float4 *k4 = (device const float4 *)(ct + (16 + kh) * 128);
        float v_r   = ct[(32 + head) * 128 + row];
        float beta  = bg_gi[ulong(t) * 64 + head];
        float g_exp = exp(bg_gi[ulong(t) * 64 + 32 + head]);
        ls *= g_exp;
        float4 kv = k4[lane];
        float s_k = simd_sum(dot(ls, kv));
        ls += kv * ((v_r - s_k) * beta);
    }
    sr4[lane] = ls;
}

kernel void q4_norm_gated_nt(
    device const float4 *x   [[buffer(0)]],
    device const float4 *w   [[buffer(1)]],
    device const float4 *z   [[buffer(2)]],
    device       float4 *dst [[buffer(3)]],
    uint2  tgpig             [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    uint head = tgpig.x, t = tgpig.y;
    if (head >= 32) return;
    ulong xi = ulong(t) * 1024 + head * 32 + lane;
    float4 xv = x[xi];
    float inv = rsqrt(simd_sum(dot(xv, xv)) / 128.0f + 1e-6f);
    float4 wv = w[lane];
    float4 zv = z[ulong(t) * 3072 + 2048 + head * 32 + lane];
    dst[xi] = (xv * inv) * wv * (1.0f / (1.0f + exp(-zv)));
}

/* Batched Full-Attention QK-Norm + Partial RoPE (dim=64) + KV Cache Write */
kernel void q4_qk_norm_rope_kv_nt(
    constant     uint  &pos0    [[buffer(0)]],
    device const float *qfull   [[buffer(1)]],
    device const float *k_in    [[buffer(2)]],
    device const float *v_in    [[buffer(3)]],
    device const float *w_qn    [[buffer(4)]],
    device const float *w_kn    [[buffer(5)]],
    device       float *q_out   [[buffer(6)]],
    device       half  *k_cache [[buffer(7)]],
    device       half  *v_cache [[buffer(8)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, t = tgpig.y;
    uint pos = pos0 + t;
    bool is_k = (h >= 16);
    uint hh = is_k ? (h - 16) : h;
    device const float *src = is_k ? (k_in + ulong(t) * 512 + hh * 256) : (qfull + ulong(t) * 8192 + hh * 512);
    device const float *wn  = is_k ? w_kn : w_qn;
    float v0 = src[tid], v1 = src[tid + 128];
    float sq = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float p[4];
    if (lane == 0) p[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((p[0] + p[1] + p[2] + p[3]) / 256.0f + 1e-6f);
    threadgroup float buf[256];
    buf[tid]       = v0 * inv * wn[tid];
    buf[tid + 128] = v1 * inv * wn[tid + 128];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float freq = pow(10000000.0f, -2.0f * float(tid) / 64.0f);
        float ang  = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 32];
        buf[tid]      = x0 * cs - x1 * sn;
        buf[tid + 32] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_k) {
        q_out[ulong(t) * 4096 + hh * 256 + tid]       = buf[tid];
        q_out[ulong(t) * 4096 + hh * 256 + tid + 128] = buf[tid + 128];
    } else {
        device half *kd = k_cache + (ulong(pos) * 2 + hh) * 256;
        device half *vd = v_cache + (ulong(pos) * 2 + hh) * 256;
        device const float *vs = v_in + ulong(t) * 512 + hh * 256;
        kd[tid]       = half(buf[tid]);
        kd[tid + 128] = half(buf[tid + 128]);
        vd[tid]       = half(vs[tid]);
        vd[tid + 128] = half(vs[tid + 128]);
    }
}

/* Batched Causal GQA Attention + Output Gate (16 heads x nt tokens) */
kernel void q4_gqa_attn_gate_nt(
    constant     uint   &pos0    [[buffer(0)]],
    device const float4 *q       [[buffer(1)]],
    device const float4 *qfull   [[buffer(2)]],
    device const half4  *k_cache [[buffer(3)]],
    device const half4  *v_cache [[buffer(4)]],
    device       float4 *out     [[buffer(5)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, tok = tgpig.y;
    uint kvh = h / 8;
    uint n_kv = pos0 + tok + 1;
    float scale = 1.0f / 16.0f;
    ulong qb = ulong(tok) * 1024 + h * 64;
    float4 q0 = q[qb + lane];
    float4 q1 = q[qb + lane + 32];
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    for (uint t = sgitg; t < n_kv; t += 4) {
        ulong base = (ulong(t) * 2 + kvh) * 64;
        float4 k0 = float4(k_cache[base + lane]);
        float4 k1 = float4(k_cache[base + lane + 32]);
        float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float p = exp(s - m_new);
        l = l * alpha + p;
        acc0 = acc0 * alpha + p * float4(v_cache[base + lane]);
        acc1 = acc1 * alpha + p * float4(v_cache[base + lane + 32]);
        m = m_new;
    }
    threadgroup float tm[4], tl[4];
    threadgroup float4 ta0[4][32], ta1[4][32];
    if (lane == 0) { tm[sgitg] = m; tl[sgitg] = l; }
    ta0[sgitg][lane] = acc0;
    ta1[sgitg][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float mg = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o0 += ta0[s][lane] * w;
            o1 += ta1[s][lane] * w;
        }
        float inv_l = 1.0f / ltot;
        ulong gb = ulong(tok) * 2048 + h * 128 + 64;
        float4 g0 = qfull[gb + lane];
        float4 g1 = qfull[gb + lane + 32];
        out[qb + lane]      = (o0 * inv_l) * (1.0f / (1.0f + exp(-g0)));
        out[qb + lane + 32] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g1)));
    }
}

/* Batched MoE Router GEMV (F32 weights read ONCE across FC_NT tokens, stride 260/tok) */
/* Batched MoE Router GEMV (4 rows/TG -> 65 TGs x 128 threads, 4x higher occupancy!) */
/* 1 row/TG MoE Router GEMV (257 TGs x 32 threads -> eliminates 65-TG wave-2 cliff on 60-core M3 Ultra!) */
kernel void q4_router_gemv_nt(
    device const float4 *w_gate   [[buffer(0)]],
    device const float4 *w_shexp  [[buffer(1)]],
    device const float4 *cur      [[buffer(2)]],
    device       float  *r_logits [[buffer(3)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    device const float4 *wr = (row == 256u) ? w_shexp : (w_gate + ulong(row) * 512);
    float acc[MAX_NT];
    for (uint t = 0; t < FC_NT; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < 512; i += 32) {
        float4 wv = wr[i];
        for (uint t = 0; t < FC_NT; ++t) acc[t] += dot(wv, cur[ulong(t) * 512 + i]);
    }
    for (uint t = 0; t < FC_NT; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0) r_logits[ulong(t) * 260 + row] = a;
    }
}

/* Runtime-nt MoE Router GEMV for nt = 9..16 (1 row/TG -> 257 TGs x 32 threads) */
kernel void q4_router_gemv_nt16(
    constant     uint   &nt       [[buffer(0)]],
    device const float4 *w_gate   [[buffer(1)]],
    device const float4 *w_shexp  [[buffer(2)]],
    device const float4 *cur      [[buffer(3)]],
    device       float  *r_logits [[buffer(4)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    device const float4 *wr = (row == 256u) ? w_shexp : (w_gate + ulong(row) * 512);
    float acc[MAX_NT];
    for (uint t = 0; t < nt; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < 512; i += 32) {
        float4 wv = wr[i];
        for (uint t = 0; t < nt; ++t) acc[t] += dot(wv, cur[ulong(t) * 512 + i]);
    }
    for (uint t = 0; t < nt; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0) r_logits[ulong(t) * 260 + row] = a;
    }
}

/* 100% Parallel Top-8 MoE Router + 256-Thread Bitmask Deduplication + Optional MoE-Spec Cap + Indirect Dispatch! */
kernel void q4_router_topk8_groups_nt(
    constant     uint    *cfg      [[buffer(0)]],
    device const float   *r_logits [[buffer(1)]],
    device       int32_t *top_ids  [[buffer(2)]],
    device       float   *top_w    [[buffer(3)]],
    device       uint    *n_uniq   [[buffer(4)]],
    device       int32_t *u_exp    [[buffer(5)]],
    device       uint    *u_mask   [[buffer(6)]],
    device       uint    *u_slot   [[buffer(7)]],
    device       uint    *ind_gu   [[buffer(8)]],
    device       uint    *ind_dn   [[buffer(9)]],
    device       uint    *slot_mask [[buffer(10)]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint nt = cfg[0], moe_cap = cfg[1];
    threadgroup int32_t tg_ids[MAX_NT][8];
    threadgroup float   tg_w[MAX_NT][8];

    for (uint t = simd; t < nt; t += 8) {
        device const float *rl = r_logits + ulong(t) * 260;
        float v[8];
        float lmx = -1e30f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            v[j] = rl[lane * 8 + j];
            lmx = max(lmx, v[j]);
        }
        float mx = simd_max(lmx);
        float lsm = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            v[j] = exp(v[j] - mx);
            lsm += v[j];
        }
        float inv_sm = 1.0f / simd_sum(lsm);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) v[j] *= inv_sm;

        float wsum = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            float bv = v[0]; uint bj = 0;
            #pragma unroll
            for (uint j = 1; j < 8; ++j) { if (v[j] > bv) { bv = v[j]; bj = j; } }
            float smx = simd_max(bv);
            uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
            if (lane == wl) {
                tg_ids[t][k] = int(lane * 8 + bj);
                tg_w[t][k]   = bv;
                v[bj] = -2.0f;
            }
            wsum += smx;
        }
        if (lane == 0) {
            float inv_w = 1.0f / wsum;
            device int32_t *ti = top_ids + ulong(t) * 8;
            device float   *tw = top_w   + ulong(t) * 9;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                float nw = tg_w[t][k] * inv_w;
                tg_w[t][k] = nw;
                ti[k] = tg_ids[t][k];
                tw[k] = nw;
            }
            tw[8] = 1.0f / (1.0f + exp(-rl[256]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 256-Thread Parallel Expert Deduplication (1 thread per expert 0..255 -> ZERO serial tid==0 loop!) */
    uint mask = 0u;
    uint8_t my_slots[MAX_NT];
    float exp_score = 0.0f;
    for (uint t = 0; t < nt; ++t) {
        #pragma unroll
        for (uint k = 0; k < 8; ++k) {
            if (tg_ids[t][k] == int(tid)) {
                mask |= (1u << t);
                my_slots[t] = (uint8_t)k;
                exp_score += (t == 0) ? (1e6f + tg_w[0][k]) : tg_w[t][k];
            }
        }
    }
    uint hit = (mask != 0u) ? 1u : 0u;
    uint sg_tot = simd_sum(hit);
    threadgroup uint sg_cnt[8], sg_base[8], tg_tot;
    if (lane == 0) sg_cnt[simd] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint acc = 0;
        for (uint s = 0; s < 8; ++s) acc += sg_cnt[s];
        tg_tot = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (moe_cap >= 8u && nt > 1u && tg_tot > moe_cap) {
        threadgroup float   pmax[8];
        threadgroup int     pidx[8];
        threadgroup int     win_e;
        threadgroup uint8_t keep_exp[256];
        keep_exp[tid] = 0;
        float sc = hit ? exp_score : -1.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < moe_cap; ++k) {
            float smx = simd_max(sc);
            if (lane == 0) { pmax[simd] = -2.0f; pidx[simd] = 0; }
            uint bmask = uint((simd_vote::vote_t)simd_ballot(sc == smx));
            uint wl = bmask ? ctz(bmask) : 0;
            if (lane == wl) { pmax[simd] = sc; pidx[simd] = int(tid); }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                int bs = 0; float bv = pmax[0];
                for (uint s = 1; s < 8; ++s) { if (pmax[s] > bv) { bv = pmax[s]; bs = s; } }
                win_e = pidx[bs];
                keep_exp[win_e] = 1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (int(tid) == win_e) sc = -1.0f;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        hit = keep_exp[tid];
        if (!hit) mask = 0u;
        sg_tot = simd_sum(hit);
        if (lane == 0) sg_cnt[simd] = sg_tot;
        if (tid < nt) {
            uint t = tid;
            uint sm = (1u << 8);
            float wsum = 0.0f;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) {
                if (keep_exp[tg_ids[t][k]]) { sm |= (1u << k); wsum += tg_w[t][k]; }
            }
            slot_mask[t] = sm;
            if (wsum > 1e-6f) {
                float inv = 1.0f / wsum;
                device float *tw = top_w + ulong(t) * 9;
                #pragma unroll
                for (uint k = 0; k < 8; ++k) tw[k] = keep_exp[tg_ids[t][k]] ? (tg_w[t][k] * inv) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid < nt) slot_mask[tid] = 0x1FFu;
    }

    uint local_off = simd_prefix_exclusive_sum(hit);
    if (tid == 0) {
        uint acc = 0;
        for (uint s = 0; s < 8; ++s) { sg_base[s] = acc; acc += sg_cnt[s]; }
        u_exp[acc] = -1;
        u_mask[acc] = (1u << nt) - 1u;
        for (uint t = 0; t < nt; ++t) u_slot[acc * MAX_NT + t] = 8;
        uint tot = acc + 1;
        n_uniq[0] = tot;
        ind_gu[0] = 32;  ind_gu[1] = tot; ind_gu[2] = 1;
        ind_dn[0] = 128; ind_dn[1] = tot; ind_dn[2] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (hit) {
        uint u = sg_base[simd] + local_off;
        u_exp[u] = int(tid);
        u_mask[u] = mask;
        uint m = mask;
        while (m) {
            uint t = ctz(m); m &= m - 1;
            u_slot[u * MAX_NT + t] = my_slots[t];
        }
    }
}

/* Hybrid Deduplicated MoE Gate+Up+SwiGLU in native Q8_0:
   - popcount(mask)==1: fast scalar Q8_0 dot (16 rows/TG, 4 simdgroups)
   - popcount(mask)>=2: Tensor-Core MMA simdgroup_half8x8 -> float8x8 (16 rows x 8 tokens/TG)
   Grid: (32, nt*8+1, 1) x 128 threads */
kernel void q4_moe_gate_up_dedup_q8(
    device const block_q8_0 *w_gate_exps  [[buffer(0)]],
    device const block_q8_0 *w_up_exps    [[buffer(1)]],
    device const block_q8_0 *w_gate_shexp [[buffer(2)]],
    device const block_q8_0 *w_up_shexp   [[buffer(3)]],
    device const float      *cur          [[buffer(4)]],
    device const uint       *n_uniq       [[buffer(5)]],
    device const int32_t    *u_exp        [[buffer(6)]],
    device const uint       *u_mask       [[buffer(7)]],
    device const uint       *u_slot       [[buffer(8)]],
    device       float      *moe_act      [[buffer(9)]],
    uint2  tgpig                          [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sgitg                          [[simdgroup_index_in_threadgroup]],
    ushort tiisg                          [[thread_index_in_simdgroup]])
{
    uint u = tgpig.y;
    if (u >= n_uniq[0]) return;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = tgpig.x * 16;
    const uint nb = 64;
    device const block_q8_0 *wg_base = (e >= 0) ? (w_gate_exps + ulong(e) * 512 * nb) : w_gate_shexp;
    device const block_q8_0 *wu_base = (e >= 0) ? (w_up_exps   + ulong(e) * 512 * nb) : w_up_shexp;

    uint cnt = popcount(mask);
    if (cnt == 1) {
        uint t = ctz(mask);
        uint row0 = r0 + sgitg * 4;
        uint ib = tiisg >> 2, iq = tiisg & 3u;
        device const float4 *x4 = (device const float4 *)(cur + ulong(t) * 2048);
        device const block_q8_0 *wg0 = wg_base + ulong(row0 + 0) * nb;
        device const block_q8_0 *wg1 = wg_base + ulong(row0 + 1) * nb;
        device const block_q8_0 *wg2 = wg_base + ulong(row0 + 2) * nb;
        device const block_q8_0 *wg3 = wg_base + ulong(row0 + 3) * nb;
        device const block_q8_0 *wu0 = wu_base + ulong(row0 + 0) * nb;
        device const block_q8_0 *wu1 = wu_base + ulong(row0 + 1) * nb;
        device const block_q8_0 *wu2 = wu_base + ulong(row0 + 2) * nb;
        device const block_q8_0 *wu3 = wu_base + ulong(row0 + 3) * nb;
        float g0=0, g1=0, g2=0, g3=0, u0=0, u1=0, u2=0, u3=0;
        for (uint b = ib; b < nb; b += 8) {
            uint xi = b * 8 + iq * 2;
            float4 xv0 = x4[xi], xv1 = x4[xi + 1];
            float4 wa, wb;
            q8_unpack_quarter(wg0[b], iq, wa, wb); g0 += dot(wa, xv0) + dot(wb, xv1);
            q8_unpack_quarter(wg1[b], iq, wa, wb); g1 += dot(wa, xv0) + dot(wb, xv1);
            q8_unpack_quarter(wg2[b], iq, wa, wb); g2 += dot(wa, xv0) + dot(wb, xv1);
            q8_unpack_quarter(wg3[b], iq, wa, wb); g3 += dot(wa, xv0) + dot(wb, xv1);
            q8_unpack_quarter(wu0[b], iq, wa, wb); u0 += dot(wa, xv0) + dot(wb, xv1);
            q8_unpack_quarter(wu1[b], iq, wa, wb); u1 += dot(wa, xv0) + dot(wb, xv1);
            q8_unpack_quarter(wu2[b], iq, wa, wb); u2 += dot(wa, xv0) + dot(wb, xv1);
            q8_unpack_quarter(wu3[b], iq, wa, wb); u3 += dot(wa, xv0) + dot(wb, xv1);
        }
        g0=simd_sum(g0); g1=simd_sum(g1); g2=simd_sum(g2); g3=simd_sum(g3);
        u0=simd_sum(u0); u1=simd_sum(u1); u2=simd_sum(u2); u3=simd_sum(u3);
        if (tiisg == 0) {
            uint slot = u_slot[u * MAX_NT + t];
            device float *mo = moe_act + (ulong(t) * 9 + slot) * 512 + row0;
            mo[0] = (g0 / (1.0f + exp(-g0))) * u0;
            mo[1] = (g1 / (1.0f + exp(-g1))) * u1;
            mo[2] = (g2 / (1.0f + exp(-g2))) * u2;
            mo[3] = (g3 / (1.0f + exp(-g3))) * u3;
        }
        return;
    }

    /* Coalesced multi-token pure-FP32 path ONLY for cnt = 2..3 (0 register spill, 0 barriers!) */
    if (cnt <= 3) {
        ushort toks[3];
        uint m = mask;
        for (uint j = 0; j < cnt; ++j) { uint t = ctz(m); toks[j] = ushort(t); m &= m - 1; }
        uint ib = tiisg >> 2, iq = tiisg & 3u;
        uint row0 = r0 + sgitg * 4;
        for (uint dr = 0; dr < 4; ++dr) {
            uint row = row0 + dr;
            device const block_q8_0 *wg = wg_base + ulong(row) * nb;
            device const block_q8_0 *wu = wu_base + ulong(row) * nb;
            float ga[3] = {0, 0, 0}, ua[3] = {0, 0, 0};
            for (uint b = ib; b < nb; b += 8) {
                float4 wga, wgb, wua, wub;
                q8_unpack_quarter(wg[b], iq, wga, wgb);
                q8_unpack_quarter(wu[b], iq, wua, wub);
                uint xi = b * 8 + iq * 2;
                for (uint j = 0; j < cnt; ++j) {
                    device const float4 *x4 = (device const float4 *)(cur + ulong(toks[j]) * 2048);
                    float4 xv0 = x4[xi], xv1 = x4[xi + 1];
                    ga[j] += dot(wga, xv0) + dot(wgb, xv1);
                    ua[j] += dot(wua, xv0) + dot(wub, xv1);
                }
            }
            for (uint j = 0; j < cnt; ++j) {
                float gv = simd_sum(ga[j]);
                float uv = simd_sum(ua[j]);
                if (tiisg == 0) {
                    uint t = toks[j];
                    uint slot = u_slot[u * MAX_NT + t];
                    moe_act[(ulong(t) * 9 + slot) * 512 + row] = (gv / (1.0f + exp(-gv))) * uv;
                }
            }
        }
        return;
    }

    /* Fast Pure-FP32 Tensor-Core MMA for cnt = 4..16 (separate lo/hi scopes -> ZERO register spill!) */
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    device const block_q8_0 *wg0 = wg_base + ulong(r0 +     fm) * nb;
    device const block_q8_0 *wg1 = wg_base + ulong(r0 + 8 + fm) * nb;
    device const block_q8_0 *wu0 = wu_base + ulong(r0 +     fm) * nb;
    device const block_q8_0 *wu1 = wu_base + ulong(r0 + 8 + fm) * nb;
    threadgroup float rg[4 * 2 * 64], ru[4 * 2 * 64];
    uint tr = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort el = tid & 1;
    uint row = r0 + tr * 8 + mma_fm(l);
    for (uint tb = 0; tb < 2; ++tb) {
        uint sub_mask = (mask >> (tb * 8)) & 0xFFu;
        if (!sub_mask) continue;
        uint t_off = tb * 8;
        simdgroup_float8x8 mcg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mcg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mcu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mcu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (FC_DEC_F32) {
            for (uint g = sgitg; g < 32; g += 4) {
                uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
                float4 a0 = (sub_mask & (1u << fn))       ? *(device const float4 *)(cur + ulong(t_off + fn)     * 2048 + kb)     : float4(0.0f);
                float4 a1 = (sub_mask & (1u << fn))       ? *(device const float4 *)(cur + ulong(t_off + fn)     * 2048 + kb + 4) : float4(0.0f);
                float4 b0 = (sub_mask & (1u << (fn + 1))) ? *(device const float4 *)(cur + ulong(t_off + fn + 1) * 2048 + kb)     : float4(0.0f);
                float4 b1 = (sub_mask & (1u << (fn + 1))) ? *(device const float4 *)(cur + ulong(t_off + fn + 1) * 2048 + kb + 4) : float4(0.0f);
                simdgroup_float8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                float wv[16];
                dequant16_q8_0_f(wg0, g, fn, wv); mma16_accum_f(wv, mb, mcg0);
                dequant16_q8_0_f(wg1, g, fn, wv); mma16_accum_f(wv, mb, mcg1);
                dequant16_q8_0_f(wu0, g, fn, wv); mma16_accum_f(wv, mb, mcu0);
                dequant16_q8_0_f(wu1, g, fn, wv); mma16_accum_f(wv, mb, mcu1);
            }
        } else {
            for (uint g = sgitg; g < 32; g += 4) {
                uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
                half4 a0 = (sub_mask & (1u << fn))       ? half4(*(device const float4 *)(cur + ulong(t_off + fn)     * 2048 + kb))     : half4(0.0h);
                half4 a1 = (sub_mask & (1u << fn))       ? half4(*(device const float4 *)(cur + ulong(t_off + fn)     * 2048 + kb + 4)) : half4(0.0h);
                half4 b0 = (sub_mask & (1u << (fn + 1))) ? half4(*(device const float4 *)(cur + ulong(t_off + fn + 1) * 2048 + kb))     : half4(0.0h);
                half4 b1 = (sub_mask & (1u << (fn + 1))) ? half4(*(device const float4 *)(cur + ulong(t_off + fn + 1) * 2048 + kb + 4)) : half4(0.0h);
                simdgroup_half8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                half wv[16];
                dequant16_q8_0_h(wg0, g, fn, wv); mma16_accum(wv, mb, mcg0);
                dequant16_q8_0_h(wg1, g, fn, wv); mma16_accum(wv, mb, mcg1);
                dequant16_q8_0_h(wu0, g, fn, wv); mma16_accum(wv, mb, mcu0);
                dequant16_q8_0_h(wu1, g, fn, wv); mma16_accum(wv, mb, mcu1);
            }
        }
        rg[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mcg0.thread_elements()[0];
        rg[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mcg0.thread_elements()[1];
        rg[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mcg1.thread_elements()[0];
        rg[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mcg1.thread_elements()[1];
        ru[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mcu0.thread_elements()[0];
        ru[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mcu0.thread_elements()[1];
        ru[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mcu1.thread_elements()[0];
        ru[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mcu1.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tok = t_off + mma_fn(l) + el;
        if (mask & (1u << tok)) {
            float gv = rg[0 * 128 + tid] + rg[1 * 128 + tid] + rg[2 * 128 + tid] + rg[3 * 128 + tid];
            float uv = ru[0 * 128 + tid] + ru[1 * 128 + tid] + ru[2 * 128 + tid] + ru[3 * 128 + tid];
            uint slot = u_slot[u * MAX_NT + tok];
            moe_act[(ulong(tok) * 9 + slot) * 512 + row] = (gv / (1.0f + exp(-gv))) * uv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Fused Parallel Unique-Expert MoE Down + Direct Atomic HC Post Residual into res_hc!
   ELIMINATES 40 q4_moe_down_reduce_hc_post_nt dispatches + 40 full-GPU barriers + 60 MB intermediate DRAM! */
kernel void q4_moe_down_dedup_atomic_q8(
    device const block_q8_0   *w_down_exps  [[buffer(0)]],
    device const block_q8_0   *w_down_shexp [[buffer(1)]],
    device const float        *moe_act      [[buffer(2)]],
    device const uint         *n_uniq       [[buffer(3)]],
    device const int32_t      *u_exp        [[buffer(4)]],
    device const uint         *u_mask       [[buffer(5)]],
    device const uint         *u_slot       [[buffer(6)]],
    device const float        *top_w        [[buffer(7)]],
    device const float        *down         [[buffer(8)]],
    device       atomic_float *res_hc       [[buffer(9)]],
    uint2  tgpig                            [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]],
    ushort sg_id                            [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]])
{
    (void)tid;
    uint u = tgpig.y;
    if (u >= n_uniq[0]) return;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = tgpig.x * 16;
    const uint nb = 16;
    device const block_q8_0 *wb = (e >= 0) ? (w_down_exps + ulong(e) * 2048 * nb) : w_down_shexp;

    uint cnt = popcount(mask);
    if (cnt == 1) {
        uint t = ctz(mask);
        uint slot = u_slot[u * 8 + t];
        float wgt = top_w[ulong(t) * 9 + slot];
        uint row0 = r0 + sg_id * 4;
        uint ib = lane >> 1;
        uint ih = lane & 1u;
        uint y_off4 = ib * 8 + ih * 4;
        device const block_q8_0 &b0 = wb[ulong(row0 + 0) * nb + ib];
        device const block_q8_0 &b1 = wb[ulong(row0 + 1) * nb + ib];
        device const block_q8_0 &b2 = wb[ulong(row0 + 2) * nb + ib];
        device const block_q8_0 &b3 = wb[ulong(row0 + 3) * nb + ib];
        device const char *p0 = b0.qs + ih * 16;
        device const char *p1 = b1.qs + ih * 16;
        device const char *p2 = b2.qs + ih * 16;
        device const char *p3 = b3.qs + ih * 16;
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(t) * 9 + slot) * 512) + y_off4;
        float4 x0 = FC_MOE_DN_F16 ? float4(half4(x4[0])) : x4[0];
        float4 x1 = FC_MOE_DN_F16 ? float4(half4(x4[1])) : x4[1];
        float4 x2 = FC_MOE_DN_F16 ? float4(half4(x4[2])) : x4[2];
        float4 x3 = FC_MOE_DN_F16 ? float4(half4(x4[3])) : x4[3];
        float s0 = simd_sum(float(b0.d) * (dot(float4(ld_s4_u16(p0)), x0) + dot(float4(ld_s4_u16(p0+4)), x1)
                                         + dot(float4(ld_s4_u16(p0+8)), x2) + dot(float4(ld_s4_u16(p0+12)), x3))) * wgt;
        float s1 = simd_sum(float(b1.d) * (dot(float4(ld_s4_u16(p1)), x0) + dot(float4(ld_s4_u16(p1+4)), x1)
                                         + dot(float4(ld_s4_u16(p1+8)), x2) + dot(float4(ld_s4_u16(p1+12)), x3))) * wgt;
        float s2 = simd_sum(float(b2.d) * (dot(float4(ld_s4_u16(p2)), x0) + dot(float4(ld_s4_u16(p2+4)), x1)
                                         + dot(float4(ld_s4_u16(p2+8)), x2) + dot(float4(ld_s4_u16(p2+12)), x3))) * wgt;
        float s3 = simd_sum(float(b3.d) * (dot(float4(ld_s4_u16(p3)), x0) + dot(float4(ld_s4_u16(p3+4)), x1)
                                         + dot(float4(ld_s4_u16(p3+8)), x2) + dot(float4(ld_s4_u16(p3+12)), x3))) * wgt;
        if (lane == 0) {
            device const float *dt = down + ulong(t) * 268 + 256;
            float g0 = 2.0f / (1.0f + exp(-dt[0]));
            float g1 = 2.0f / (1.0f + exp(-dt[1]));
            float g2 = 2.0f / (1.0f + exp(-dt[2]));
            float g3 = 2.0f / (1.0f + exp(-dt[3]));
            device atomic_float *rh = res_hc + ulong(t) * 8192 + row0;
            float sv[4] = { s0, s1, s2, s3 };
            #pragma unroll
            for (uint dr = 0; dr < 4; ++dr) {
                atomic_fetch_add_explicit(&rh[0 * 2048 + dr], sv[dr] * g0, memory_order_relaxed);
                atomic_fetch_add_explicit(&rh[1 * 2048 + dr], sv[dr] * g1, memory_order_relaxed);
                atomic_fetch_add_explicit(&rh[2 * 2048 + dr], sv[dr] * g2, memory_order_relaxed);
                atomic_fetch_add_explicit(&rh[3 * 2048 + dr], sv[dr] * g3, memory_order_relaxed);
            }
        }
        return;
    }

    ushort toks[8];
    uint slots[8];
    float wgts[8];
    uint m = mask;
    for (uint j = 0; j < cnt; ++j) {
        uint t = ctz(m); m &= m - 1;
        toks[j] = ushort(t);
        uint sl = u_slot[u * 8 + t];
        slots[j] = sl;
        wgts[j] = top_w[ulong(t) * 9 + sl];
    }
    uint row0 = r0 + sg_id * 4;
    uint ib = lane >> 1;
    uint ih = lane & 1u;
    uint y_off4 = ib * 8 + ih * 4;
    for (uint dr = 0; dr < 4; ++dr) {
        uint row = row0 + dr;
        device const block_q8_0 &bk = wb[ulong(row) * nb + ib];
        float d = float(bk.d);
        device const char *pk = bk.qs + ih * 16;
        float4 w0 = float4(ld_s4_u16(pk))      * d;
        float4 w1 = float4(ld_s4_u16(pk + 4))  * d;
        float4 w2 = float4(ld_s4_u16(pk + 8))  * d;
        float4 w3 = float4(ld_s4_u16(pk + 12)) * d;
        for (uint j = 0; j < cnt; ++j) {
            uint t = toks[j];
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(t) * 9 + slots[j]) * 512) + y_off4;
            float s = simd_sum(dot(w0, x4[0]) + dot(w1, x4[1]) + dot(w2, x4[2]) + dot(w3, x4[3])) * wgts[j];
            if (lane == 0) {
                device const float *dt = down + ulong(t) * 268 + 256;
                device atomic_float *rh = res_hc + ulong(t) * 8192 + row;
                atomic_fetch_add_explicit(&rh[0 * 2048], s * (2.0f / (1.0f + exp(-dt[0]))), memory_order_relaxed);
                atomic_fetch_add_explicit(&rh[1 * 2048], s * (2.0f / (1.0f + exp(-dt[1]))), memory_order_relaxed);
                atomic_fetch_add_explicit(&rh[2 * 2048], s * (2.0f / (1.0f + exp(-dt[2]))), memory_order_relaxed);
                atomic_fetch_add_explicit(&rh[3 * 2048], s * (2.0f / (1.0f + exp(-dt[3]))), memory_order_relaxed);
            }
        }
    }
}

/* Hybrid Parallel Unique-Expert MoE Down in native Q8_0:
   - popcount(mask)==1: fast 4-row/sg scalar FP32 (0 barriers!)
   - popcount(mask)>=2: PURE FP32 simdgroup_float8x8 Tensor-Core MMA (zero SwiGLU FP16 overflow!)
   Grid: (128, nt*8+1, 1) x 128 threads (16 rows/TG -> 2048 rows) */
kernel void q4_moe_down_dedup_par_q8(
    device const block_q8_0 *w_down_exps  [[buffer(0)]],
    device const block_q8_0 *w_down_shexp [[buffer(1)]],
    device const float      *moe_act      [[buffer(2)]],
    device const uint       *n_uniq       [[buffer(3)]],
    device const int32_t    *u_exp        [[buffer(4)]],
    device const uint       *u_mask       [[buffer(5)]],
    device const uint       *u_slot       [[buffer(6)]],
    device const float      *top_w        [[buffer(7)]],
    device       float      *moe_out      [[buffer(8)]],
    uint2  tgpig                          [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort sg_id                          [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]])
{
    uint u = tgpig.y;
    if (u >= n_uniq[0]) return;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = tgpig.x * 16;
    const uint nb = 16;
    device const block_q8_0 *wb = (e >= 0) ? (w_down_exps + ulong(e) * 2048 * nb) : w_down_shexp;

    uint cnt = popcount(mask);
    if (cnt == 1) {
        uint t = ctz(mask);
        uint slot = u_slot[u * MAX_NT + t];
        float wgt = top_w[ulong(t) * 9 + slot];
        uint row0 = r0 + sg_id * 4;
        uint ib = lane >> 1;
        uint ih = lane & 1u;
        uint y_off4 = ib * 8 + ih * 4;
        device const block_q8_0 &b0 = wb[ulong(row0 + 0) * nb + ib];
        device const block_q8_0 &b1 = wb[ulong(row0 + 1) * nb + ib];
        device const block_q8_0 &b2 = wb[ulong(row0 + 2) * nb + ib];
        device const block_q8_0 &b3 = wb[ulong(row0 + 3) * nb + ib];
        device const char *p0 = b0.qs + ih * 16;
        device const char *p1 = b1.qs + ih * 16;
        device const char *p2 = b2.qs + ih * 16;
        device const char *p3 = b3.qs + ih * 16;
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(t) * 9 + slot) * 512) + y_off4;
        float4 x0 = FC_MOE_DN_F16 ? float4(half4(x4[0])) : x4[0];
        float4 x1 = FC_MOE_DN_F16 ? float4(half4(x4[1])) : x4[1];
        float4 x2 = FC_MOE_DN_F16 ? float4(half4(x4[2])) : x4[2];
        float4 x3 = FC_MOE_DN_F16 ? float4(half4(x4[3])) : x4[3];
        float s0 = simd_sum(float(b0.d) * (dot(float4(ld_s4_u16(p0)), x0) + dot(float4(ld_s4_u16(p0+4)), x1)
                                         + dot(float4(ld_s4_u16(p0+8)), x2) + dot(float4(ld_s4_u16(p0+12)), x3)));
        float s1 = simd_sum(float(b1.d) * (dot(float4(ld_s4_u16(p1)), x0) + dot(float4(ld_s4_u16(p1+4)), x1)
                                         + dot(float4(ld_s4_u16(p1+8)), x2) + dot(float4(ld_s4_u16(p1+12)), x3)));
        float s2 = simd_sum(float(b2.d) * (dot(float4(ld_s4_u16(p2)), x0) + dot(float4(ld_s4_u16(p2+4)), x1)
                                         + dot(float4(ld_s4_u16(p2+8)), x2) + dot(float4(ld_s4_u16(p2+12)), x3)));
        float s3 = simd_sum(float(b3.d) * (dot(float4(ld_s4_u16(p3)), x0) + dot(float4(ld_s4_u16(p3+4)), x1)
                                         + dot(float4(ld_s4_u16(p3+8)), x2) + dot(float4(ld_s4_u16(p3+12)), x3)));
        if (lane == 0) {
            device float *dst = moe_out + (ulong(t) * 9 + slot) * 2048 + row0;
            dst[0] = s0 * wgt; dst[1] = s1 * wgt; dst[2] = s2 * wgt; dst[3] = s3 * wgt;
        }
        return;
    }

    /* Loop-free 544-byte coalesced burst for cnt = 2..4 (ZERO barriers, ZERO spill!) */
    if (cnt <= 4) {
        ushort toks[4];
        uint slots[4];
        float wgts[4];
        uint m = mask;
        for (uint j = 0; j < cnt; ++j) {
            uint t = ctz(m); m &= m - 1;
            toks[j] = ushort(t);
            uint sl = u_slot[u * MAX_NT + t];
            slots[j] = sl;
            wgts[j] = top_w[ulong(t) * 9 + sl];
        }
        uint row0 = r0 + sg_id * 4;
        uint ib = lane >> 1;
        uint ih = lane & 1u;
        uint y_off4 = ib * 8 + ih * 4;
        for (uint dr = 0; dr < 4; ++dr) {
            uint row = row0 + dr;
            device const block_q8_0 &bk = wb[ulong(row) * nb + ib];
            float d = float(bk.d);
            device const char *pk = bk.qs + ih * 16;
            float4 w0 = float4(ld_s4_u16(pk))      * d;
            float4 w1 = float4(ld_s4_u16(pk + 4))  * d;
            float4 w2 = float4(ld_s4_u16(pk + 8))  * d;
            float4 w3 = float4(ld_s4_u16(pk + 12)) * d;
            for (uint j = 0; j < cnt; ++j) {
                device const float4 *x4 = (device const float4 *)(moe_act + (ulong(toks[j]) * 9 + slots[j]) * 512) + y_off4;
                float4 vx0 = FC_MOE_DN_F16 ? float4(half4(x4[0])) : x4[0];
                float4 vx1 = FC_MOE_DN_F16 ? float4(half4(x4[1])) : x4[1];
                float4 vx2 = FC_MOE_DN_F16 ? float4(half4(x4[2])) : x4[2];
                float4 vx3 = FC_MOE_DN_F16 ? float4(half4(x4[3])) : x4[3];
                float s = simd_sum(dot(w0, vx0) + dot(w1, vx1) + dot(w2, vx2) + dot(w3, vx3));
                if (lane == 0) moe_out[(ulong(toks[j]) * 9 + slots[j]) * 2048 + row] = s * wgts[j];
            }
        }
        return;
    }

    /* Zero-Spill Pure-FP32 simdgroup_float8x8 MMA for cnt = 5..16 (separate tb=0..1 scopes -> ZERO register spill!) */
    ushort fm = mma_fm(lane), fn = mma_fn(lane);
    device const block_q8_0 *wr0 = wb + ulong(r0 +     fm) * nb;
    device const block_q8_0 *wr1 = wb + ulong(r0 + 8 + fm) * nb;
    threadgroup float red[4 * 2 * 64];
    uint tr = tid >> 6;
    ushort l = (tid & 63) >> 1;
    ushort el = tid & 1;
    uint row = r0 + tr * 8 + mma_fm(l);
    for (uint tb = 0; tb < 2; ++tb) {
        uint sub_mask = (mask >> (tb * 8)) & 0xFFu;
        if (!sub_mask) continue;
        uint t_off = tb * 8;
        uint sl_a = (sub_mask & (1u << fn))       ? u_slot[u * MAX_NT + t_off + fn]       : 0u;
        uint sl_b = (sub_mask & (1u << (fn + 1))) ? u_slot[u * MAX_NT + t_off + fn + 1]   : 0u;
        device const float *xa = moe_act + (ulong(t_off + fn)     * 9 + sl_a) * 512;
        device const float *xb = moe_act + (ulong(t_off + fn + 1) * 9 + sl_b) * 512;
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = sg_id; g < 8; g += 4) {
            uint kb = g * 64 + 16 * (fm >> 1) + 8 * (fm & 1);
            if (FC_MOE_DN_F16) {
                half4 a0 = (sub_mask & (1u << fn))       ? half4(*(device const float4 *)(xa + kb))     : half4(0.0h);
                half4 a1 = (sub_mask & (1u << fn))       ? half4(*(device const float4 *)(xa + kb + 4)) : half4(0.0h);
                half4 b0 = (sub_mask & (1u << (fn + 1))) ? half4(*(device const float4 *)(xb + kb))     : half4(0.0h);
                half4 b1 = (sub_mask & (1u << (fn + 1))) ? half4(*(device const float4 *)(xb + kb + 4)) : half4(0.0h);
                simdgroup_half8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                half wv[16];
                dequant16_q8_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
                dequant16_q8_0_h(wr1, g, fn, wv); mma16_accum(wv, mb, mc1);
            } else {
                float4 a0 = (sub_mask & (1u << fn))       ? *(device const float4 *)(xa + kb)     : float4(0.0f);
                float4 a1 = (sub_mask & (1u << fn))       ? *(device const float4 *)(xa + kb + 4) : float4(0.0f);
                float4 b0 = (sub_mask & (1u << (fn + 1))) ? *(device const float4 *)(xb + kb)     : float4(0.0f);
                float4 b1 = (sub_mask & (1u << (fn + 1))) ? *(device const float4 *)(xb + kb + 4) : float4(0.0f);
                simdgroup_float8x8 mb[8];
                #pragma unroll
                for (uint s = 0; s < 4; ++s) {
                    mb[s    ].thread_elements()[0] = a0[s]; mb[s    ].thread_elements()[1] = b0[s];
                    mb[s + 4].thread_elements()[0] = a1[s]; mb[s + 4].thread_elements()[1] = b1[s];
                }
                float wv[16];
                dequant16_q8_0_f(wr0, g, fn, wv); mma16_accum_f(wv, mb, mc0);
                dequant16_q8_0_f(wr1, g, fn, wv); mma16_accum_f(wv, mb, mc1);
            }
        }
        red[(sg_id * 2 + 0) * 64 + 2 * lane + 0] = mc0.thread_elements()[0];
        red[(sg_id * 2 + 0) * 64 + 2 * lane + 1] = mc0.thread_elements()[1];
        red[(sg_id * 2 + 1) * 64 + 2 * lane + 0] = mc1.thread_elements()[0];
        red[(sg_id * 2 + 1) * 64 + 2 * lane + 1] = mc1.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tok = t_off + mma_fn(l) + el;
        if (mask & (1u << tok)) {
            float sum = red[0 * 128 + tid] + red[1 * 128 + tid] + red[2 * 128 + tid] + red[3 * 128 + tid];
            uint slot = u_slot[u * MAX_NT + tok];
            moe_out[(ulong(tok) * 9 + slot) * 2048 + row] = sum * top_w[ulong(tok) * 9 + slot];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Fused L2 Reduce of 9 MoE slots + 4-Stream HC Post Residual + Next-Layer HC RMSNorm!
   Eliminates 40 q4_hc_norm_nt dispatches + 40 serial barriers + 40 full res_hc memory passes!
   Grid: (4, nt, 1) x 128 threads (1 TG per (stream c, token t)) */
kernel void q4_moe_down_reduce_hc_post_norm_nt(
    constant     uint   *cfg         [[buffer(0)]],
    device const float4 *moe_out     [[buffer(1)]],
    device const float  *down        [[buffer(2)]],
    device const float4 *next_w_norm [[buffer(3)]],
    device       float4 *res_hc      [[buffer(4)]],
    device       float4 *out_norm    [[buffer(5)]],
    device       float  *next_down   [[buffer(6)]],
    device const uint   *slot_mask   [[buffer(7)]],
    uint2  tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort simd                      [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    uint next_n_rows = cfg[0], use_sm = cfg[1];
    uint c = tgpig.x, t = tgpig.y;
    uint sm = use_sm ? slot_mask[t] : 0x1FFu;
    float p = 2.0f / (1.0f + exp(-down[ulong(t) * 268 + 256 + c]));
    device const float4 *mb = moe_out + ulong(t) * 9 * 512;
    device       float4 *rh = res_hc  + (ulong(t) * 4 + c) * 512;
    device const float4 *nw = next_w_norm + c * 512;
    device       float4 *on = out_norm + (ulong(t) * 4 + c) * 512;

    float sq = 0.0f;
    float4 vals[4];
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        uint i = k * 128 + tid;
        float4 s;
        if (sm == 0x1FFu) {
            s = mb[0 * 512 + i] + mb[1 * 512 + i] + mb[2 * 512 + i]
              + mb[3 * 512 + i] + mb[4 * 512 + i] + mb[5 * 512 + i]
              + mb[6 * 512 + i] + mb[7 * 512 + i] + mb[8 * 512 + i];
        } else {
            s = float4(0.0f);
            #pragma unroll
            for (uint j = 0; j < 9; ++j) if (sm & (1u << j)) s += mb[j * 512 + i];
        }
        float4 v = rh[i] + s * p;
        rh[i] = v;
        vals[k] = v;
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    threadgroup float ps[4];
    if (lane == 0) ps[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) / 2048.0f + 1e-6f);
    if (tid == 0) next_down[ulong(t) * 268 + next_n_rows + c] = inv;
    #pragma unroll
    for (uint k = 0; k < 4; ++k) {
        uint i = k * 128 + tid;
        on[i] = vals[k] * inv * nw[i];
    }
}

/* Tensor-Core MMA Q4_0 Fused Gate+Up+SwiGLU for DFlash2 5-layer FFN (eliminates 5 barriers + ffn_g/u buffers!)
   Grid: (ceil(n/16), 1, 1) x 256 threads (16 rows of gate + 16 rows of up per TG) */
kernel void q4_mm_q4_0_gate_up_swiglu_nt(
    constant     uint       *cfg    [[buffer(0)]],
    device const block_q4_0 *w_gate [[buffer(1)]],
    device const block_q4_0 *w_up   [[buffer(2)]],
    device const float      *x      [[buffer(3)]],
    device       float      *y      [[buffer(4)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort tiisg                    [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k / 32, nch = k / 64;
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    uint r0 = tgpig.x * 16;
    device const block_q4_0 *wg0 = w_gate + ulong(min(r0 +     fm, n - 1)) * nb;
    device const block_q4_0 *wg1 = w_gate + ulong(min(r0 + 8 + fm, n - 1)) * nb;
    device const block_q4_0 *wu0 = w_up   + ulong(min(r0 +     fm, n - 1)) * nb;
    device const block_q4_0 *wu1 = w_up   + ulong(min(r0 + 8 + fm, n - 1)) * nb;
    device const float *xb = x + ulong(t_base) * k;
    simdgroup_float8x8 mcg0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcg1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint g = sgitg; g < nch; g += 8) {
        simdgroup_half8x8 mb[8];
        load_mb64_h(xb, k, nt, g, fm, fn, mb);
        half wv[16];
        dequant16_q4_0_h(wg0, g, fn, wv); mma16_accum(wv, mb, mcg0);
        dequant16_q4_0_h(wg1, g, fn, wv); mma16_accum(wv, mb, mcg1);
        dequant16_q4_0_h(wu0, g, fn, wv); mma16_accum(wv, mb, mcu0);
        dequant16_q4_0_h(wu1, g, fn, wv); mma16_accum(wv, mb, mcu1);
    }
    threadgroup float rg[8 * 128], ru[8 * 128];
    rg[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mcg0.thread_elements()[0];
    rg[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mcg0.thread_elements()[1];
    rg[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mcg1.thread_elements()[0];
    rg[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mcg1.thread_elements()[1];
    ru[(sgitg * 2 + 0) * 64 + 2 * tiisg + 0] = mcu0.thread_elements()[0];
    ru[(sgitg * 2 + 0) * 64 + 2 * tiisg + 1] = mcu0.thread_elements()[1];
    ru[(sgitg * 2 + 1) * 64 + 2 * tiisg + 0] = mcu1.thread_elements()[0];
    ru[(sgitg * 2 + 1) * 64 + 2 * tiisg + 1] = mcu1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128) {
        float gv = 0.0f, uv = 0.0f;
        #pragma unroll
        for (uint sg = 0; sg < 8; ++sg) { gv += rg[sg * 128 + tid]; uv += ru[sg * 128 + tid]; }
        uint tr = tid >> 6;
        ushort l = (tid & 63) >> 1;
        ushort e = tid & 1;
        uint row = r0 + tr * 8 + mma_fm(l);
        uint tok = mma_fn(l) + e;
        if (row < n && tok < nt) y[ulong(t_base + tok) * n + row] = (gv / (1.0f + exp(-gv))) * uv;
    }
}

/* L2 Reduce of 9 MoE slots + Fused 4-Stream HC Post Residual (grid = (16, nt, 1) x 128 threads) */
kernel void q4_moe_down_reduce_hc_post_nt(
    device const float *moe_out   [[buffer(0)]],
    device const float *down      [[buffer(1)]],
    device       float *res_hc    [[buffer(2)]],
    device const uint  *slot_mask [[buffer(3)]],
    uint2  tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]])
{
    uint col = tgpig.x * 128 + tid;
    uint t   = tgpig.y;
    if (col >= 2048) return;
    uint sm = slot_mask[t];
    device const float *base = moe_out + ulong(t) * 9 * 2048 + col;
    float sum;
    if (sm == 0x1FFu) {
        sum = base[0 * 2048] + base[1 * 2048] + base[2 * 2048]
            + base[3 * 2048] + base[4 * 2048] + base[5 * 2048]
            + base[6 * 2048] + base[7 * 2048] + base[8 * 2048];
    } else {
        sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 9; ++j) if (sm & (1u << j)) sum += base[j * 2048];
    }
    device const float *dt = down + ulong(t) * 268 + 256;
    device float *rh = res_hc + ulong(t) * 8192 + col;
    rh[0 * 2048] += sum * (2.0f / (1.0f + exp(-dt[0])));
    rh[1 * 2048] += sum * (2.0f / (1.0f + exp(-dt[1])));
    rh[2 * 2048] += sum * (2.0f / (1.0f + exp(-dt[2])));
    rh[3 * 2048] += sum * (2.0f / (1.0f + exp(-dt[3])));
}

/* 2-Stage Parallel Batched Argmax over [nt, 248320] logits */
kernel void q4_argmax_nt_s1(
    constant     uint  &n      [[buffer(0)]],
    device const float *logits [[buffer(1)]],
    device       float *p_vals [[buffer(2)]],
    device       int   *p_idxs [[buffer(3)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort simd                [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint chunk = tgpig.x, t = tgpig.y;
    const uint n_chunks = 32;
    uint csz = (n + n_chunks - 1) / n_chunks;
    uint beg = chunk * csz;
    uint end = min(n, beg + csz);
    device const float *lt = logits + ulong(t) * n;
    float bv = -INFINITY; int bi = 0;
    for (uint i = beg + tid; i < end; i += 256) {
        float v = lt[i];
        if (v > bv) { bv = v; bi = (int)i; }
    }
    threadgroup float sv[8];
    threadgroup int   si[8];
    float sm = simd_max(bv);
    int sid = simd_min((bv == sm) ? bi : 0x7fffffff);
    if (lane == 0) { sv[simd] = sm; si[simd] = sid; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float v = (lane < 8) ? sv[lane] : -INFINITY;
        int idx = (lane < 8) ? si[lane] : 0x7fffffff;
        float gm = simd_max(v);
        int gi = simd_min((v == gm) ? idx : 0x7fffffff);
        if (lane == 0) {
            p_vals[ulong(t) * n_chunks + chunk] = gm;
            p_idxs[ulong(t) * n_chunks + chunk] = gi;
        }
    }
}

kernel void q4_argmax_nt_s2(
    device const float *p_vals [[buffer(0)]],
    device const int   *p_idxs [[buffer(1)]],
    device       int   *out_id [[buffer(2)]],
    uint   t                   [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    float v = p_vals[ulong(t) * 32 + lane];
    int idx = p_idxs[ulong(t) * 32 + lane];
    float gm = simd_max(v);
    int gi = simd_min((v == gm) ? idx : 0x7fffffff);
    if (lane == 0) out_id[t] = gi;
}

/* ============================================================================
 * 2. DFlash2 Block-Diffusion Draft Kernels (5 layers, native Q8_0 + F32)
 * ============================================================================ */

kernel void q4_df_embed_q8_nt(
    device const int        *tok_in [[buffer(0)]],
    device const block_q8_0 *embd   [[buffer(1)]],
    device       float      *dst    [[buffer(2)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]])
{
    uint col = tgpig.x * 128 + tid;
    uint t   = tgpig.y;
    if (col >= 2048) return;
    uint tok = (uint)tok_in[t];
    device const block_q8_0 &blk = embd[(ulong)tok * 64 + (col >> 5)];
    dst[ulong(t) * 2048 + col] = float(blk.qs[col & 31u]) * float(blk.d);
}

kernel void q4_rms_norm_nt(
    device const float *x   [[buffer(0)]],
    device const float *w   [[buffer(1)]],
    device       float *dst [[buffer(2)]],
    uint   t                [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort simd             [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    device const float *xt = x   + ulong(t) * 2048;
    device       float *ot = dst + ulong(t) * 2048;
    float sq = 0.0f;
    for (uint i = tid; i < 2048; i += 128) { float v = xt[i]; sq += v * v; }
    sq = simd_sum(sq);
    threadgroup float p[4];
    if (lane == 0) p[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((p[0] + p[1] + p[2] + p[3]) / 2048.0f + 1e-6f);
    for (uint i = tid; i < 2048; i += 128) ot[i] = xt[i] * inv * w[i];
}

kernel void q4_df_conv_nt(
    constant     uint  &side [[buffer(0)]],
    device const float *inp  [[buffer(1)]],
    device const float *dyn  [[buffer(2)]],
    device const float *base [[buffer(3)]],
    device       float *dst  [[buffer(4)]],
    uint2  tgpig             [[threadgroup_position_in_grid]],
    ushort tid               [[thread_index_in_threadgroup]])
{
    uint c = tgpig.x * 128 + tid;
    uint t = tgpig.y;
    if (c >= 2048) return;
    uint g = c >> 4;
    float w0 = dyn[ulong(t) * 512 + side * 256 + g]       + base[side * 4096 + c];
    float w1 = dyn[ulong(t) * 512 + side * 256 + 128 + g] + base[side * 4096 + 2048 + c];
    float v0 = inp[ulong(t) * 2048 + c];
    float v1 = (t > 0) ? inp[ulong(t - 1) * 2048 + c] : 0.0f;
    dst[ulong(t) * 2048 + c] = w0 * v0 + w1 * v1;
}

/* Fused side=1 DFlash2 conv + residual add into dst (eliminates 10 serial barriers in draft!) */
kernel void q4_df_conv_add_nt(
    device const float *inp  [[buffer(0)]],
    device const float *dyn  [[buffer(1)]],
    device const float *base [[buffer(2)]],
    device       float *dst  [[buffer(3)]],
    uint2  tgpig             [[threadgroup_position_in_grid]],
    ushort tid               [[thread_index_in_threadgroup]])
{
    uint c = tgpig.x * 128 + tid;
    uint t = tgpig.y;
    if (c >= 2048) return;
    uint g = c >> 4;
    float w0 = dyn[ulong(t) * 512 + 256 + g]       + base[4096 + c];
    float w1 = dyn[ulong(t) * 512 + 256 + 128 + g] + base[4096 + 2048 + c];
    float v0 = inp[ulong(t) * 2048 + c];
    float v1 = (t > 0) ? inp[ulong(t - 1) * 2048 + c] : 0.0f;
    dst[ulong(t) * 2048 + c] += w0 * v0 + w1 * v1;
}

/* Fused DFlash2 conv_add + next RMSNorm (eliminates 10 dispatches + 10 UltraFusion barriers + 10 DRAM passes!)
   Grid: (B, 1, 1) x 256 threads (8 floats/thread across 2048 dim) */
kernel void q4_df_conv_add_rms_nt(
    device const float *inp      [[buffer(0)]],
    device const float *dyn      [[buffer(1)]],
    device const float *base     [[buffer(2)]],
    device const float *w_norm   [[buffer(3)]],
    device       float *dst      [[buffer(4)]],
    device       float *out_norm [[buffer(5)]],
    uint   t                     [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    device const float *dyn_t = dyn + ulong(t) * 512 + 256;
    device const float *in0   = inp + ulong(t) * 2048;
    device const float *in1   = (t > 0) ? (inp + ulong(t - 1) * 2048) : in0;
    device       float *dt    = dst + ulong(t) * 2048;
    device       float *on    = out_norm + ulong(t) * 2048;

    float vals[8];
    float sq = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uint c = j * 256 + tid;
        uint g = c >> 4;
        float w0 = dyn_t[g]       + base[4096 + c];
        float w1 = dyn_t[128 + g] + base[4096 + 2048 + c];
        float v0 = in0[c];
        float v1 = (t > 0) ? in1[c] : 0.0f;
        float h  = dt[c] + w0 * v0 + w1 * v1;
        dt[c] = h;
        vals[j] = h;
        sq += h * h;
    }
    sq = simd_sum(sq);
    threadgroup float ps[8];
    if (lane == 0) ps[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = ps[0] + ps[1] + ps[2] + ps[3] + ps[4] + ps[5] + ps[6] + ps[7];
    float inv = rsqrt(tot / 2048.0f + 1e-6f);
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        uint c = j * 256 + tid;
        on[c] = vals[j] * inv * w_norm[c];
    }
}

kernel void q4_df_kv_inject_nt(
    constant     uint  &pos0    [[buffer(0)]],
    device const float *k_in    [[buffer(1)]],
    device const float *v_in    [[buffer(2)]],
    device const float *w_kn    [[buffer(3)]],
    device       half  *k_cache [[buffer(4)]],
    device       half  *v_cache [[buffer(5)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint hh = tgpig.x, t = tgpig.y;
    uint pos = pos0 + t;
    uint slot = pos & 2047u;
    device const float *ks = k_in + ulong(t) * 256 + hh * 128;
    device const float *vs = v_in + ulong(t) * 256 + hh * 128;
    float kv = ks[tid];
    float sq = simd_sum(kv * kv);
    threadgroup float p[4];
    if (lane == 0) p[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((p[0] + p[1] + p[2] + p[3]) / 128.0f + 1e-6f);
    threadgroup float buf[128];
    buf[tid] = kv * inv * w_kn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float freq = pow(10000000.0f, -2.0f * float(tid) / 128.0f);
        float ang  = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 64];
        buf[tid]      = x0 * cs - x1 * sn;
        buf[tid + 64] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong off = (ulong(slot) * 2 + hh) * 128 + tid;
    k_cache[off] = half(buf[tid]);
    v_cache[off] = half(vs[tid]);
}

kernel void q4_df_qk_norm_rope_nt(
    constant     uint  &pos0  [[buffer(0)]],
    device const float *q_in  [[buffer(1)]],
    device const float *k_in  [[buffer(2)]],
    device const float *w_qn  [[buffer(3)]],
    device const float *w_kn  [[buffer(4)]],
    device       float *q_out [[buffer(5)]],
    device       float *k_out [[buffer(6)]],
    uint2  tgpig              [[threadgroup_position_in_grid]],
    ushort tid                [[thread_index_in_threadgroup]],
    ushort simd               [[simdgroup_index_in_threadgroup]],
    ushort lane               [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, t = tgpig.y;
    uint pos = pos0 + t;
    bool is_k = (h >= 16);
    uint hh = is_k ? (h - 16) : h;
    device const float *src = is_k ? (k_in + ulong(t) * 256 + hh * 128) : (q_in + ulong(t) * 2048 + hh * 128);
    device const float *wn  = is_k ? w_kn : w_qn;
    float v = src[tid];
    float sq = simd_sum(v * v);
    threadgroup float p[4];
    if (lane == 0) p[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((p[0] + p[1] + p[2] + p[3]) / 128.0f + 1e-6f);
    threadgroup float buf[128];
    buf[tid] = v * inv * wn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float freq = pow(10000000.0f, -2.0f * float(tid) / 128.0f);
        float ang  = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 64];
        buf[tid]      = x0 * cs - x1 * sn;
        buf[tid + 64] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_k) q_out[ulong(t) * 2048 + hh * 128 + tid] = buf[tid];
    else       k_out[ulong(t) * 256  + hh * 128 + tid] = buf[tid];
}

/* 4-Way Split-KV 8-Head-Shared SMEM Flash-GQA for DFlash2 at 512..2048 ctx (64 TGs -> saturates all 60 cores!)
   Grid: (2, B, 4) x 256 threads -> writes partials [4, B, 16, 128] + [4, B, 16] m/l */
kernel void q4_df_gqa_8h_split4(
    constant     uint   *cfg    [[buffer(0)]], /* [n_ctx_kv, pos_draft0] */
    device const float4 *q      [[buffer(1)]],
    device const half4  *k_ctx  [[buffer(2)]],
    device const half4  *v_ctx  [[buffer(3)]],
    device const float4 *k_blk  [[buffer(4)]],
    device const float4 *v_blk  [[buffer(5)]],
    device       float4 *p_acc  [[buffer(6)]], /* [4, B, 16, 32] float4 */
    device       float  *p_ml   [[buffer(7)]], /* [4, B, 16, 2] float (m, l) */
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_ctx = cfg[0], pos0 = cfg[1];
    uint kvh = tgpig.x, tok = tgpig.y, sp = tgpig.z;
    uint h = kvh * 8 + sgitg;
    float scale = rsqrt(128.0f);
    float4 qv = q[(ulong(tok) * 16 + h) * 32 + lane];
    float4 acc = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    uint pos_tok = pos0 + tok;
    uint p_start = (pos_tok >= 2047) ? (pos_tok - 2047) : 0;
    uint total_kv = (n_ctx > p_start) ? (n_ctx - p_start) : 0;
    uint chunk = (total_kv + 3u) >> 2;
    uint beg = p_start + sp * chunk;
    uint end = min(n_ctx, beg + chunk);

    threadgroup half4 sk[16][32];
    threadgroup half4 sv[16][32];
    for (uint p0 = beg; p0 < end; p0 += 16) {
        uint tn = min(16u, end - p0);
        if (sgitg < tn) {
            uint slot = (p0 + sgitg) & 2047u;
            ulong base = (ulong(slot) * 2 + kvh) * 32 + lane;
            sk[sgitg][lane] = k_ctx[base];
            sv[sgitg][lane] = v_ctx[base];
        }
        if (sgitg + 8u < tn) {
            uint slot = (p0 + sgitg + 8u) & 2047u;
            ulong base = (ulong(slot) * 2 + kvh) * 32 + lane;
            sk[sgitg + 8u][lane] = k_ctx[base];
            sv[sgitg + 8u][lane] = v_ctx[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0; dt < tn; ++dt) {
            float s = simd_sum(dot(qv, float4(sk[dt][lane]))) * scale;
            float m_new = max(m, s);
            float alpha = exp(m - m_new);
            float pr = exp(s - m_new);
            l = l * alpha + pr;
            acc = fma(float4(sv[dt][lane]), pr, acc * alpha);
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sp == 3u) {
        for (uint j = 0; j <= tok; ++j) {
            ulong base = (ulong(j) * 2 + kvh) * 32 + lane;
            float s = simd_sum(dot(qv, k_blk[base])) * scale;
            float m_new = max(m, s);
            float alpha = exp(m - m_new);
            float pr = exp(s - m_new);
            l = l * alpha + pr;
            acc = fma(v_blk[base], pr, acc * alpha);
            m = m_new;
        }
    }
    ulong idx = (ulong(sp) * 16 + tok) * 16 + h;
    p_acc[idx * 32 + lane] = acc;
    if (lane == 0) { p_ml[idx * 2 + 0] = m; p_ml[idx * 2 + 1] = l; }
}

/* Combine 4 KV splits -> final output [B, 16, 128] (Grid: (16, B, 1) x 32 threads) */
kernel void q4_df_gqa_combine4(
    device const float4 *p_acc [[buffer(0)]],
    device const float  *p_ml  [[buffer(1)]],
    device       float4 *out   [[buffer(2)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, tok = tgpig.y;
    float ms[4], ls[4];
    float mg = -1e30f;
    #pragma unroll
    for (uint sp = 0; sp < 4; ++sp) {
        ulong idx = (ulong(sp) * 16 + tok) * 16 + h;
        ms[sp] = p_ml[idx * 2 + 0];
        ls[sp] = p_ml[idx * 2 + 1];
        if (ls[sp] > 0.0f) mg = max(mg, ms[sp]);
    }
    float ltot = 0.0f;
    float4 o = float4(0.0f);
    #pragma unroll
    for (uint sp = 0; sp < 4; ++sp) {
        if (ls[sp] > 0.0f) {
            ulong idx = (ulong(sp) * 16 + tok) * 16 + h;
            float w = exp(ms[sp] - mg);
            ltot += ls[sp] * w;
            o = fma(p_acc[idx * 32 + lane], w, o);
        }
    }
    out[(ulong(tok) * 16 + h) * 32 + lane] = o / ltot;
}

/* 8-Head-Shared SMEM Flash-GQA for DFlash2 (8x fewer KV DRAM reads at 2K+ ctx -> 0.1ms instead of 1.5ms!)
   Grid: (2, B, 1) x 256 threads (8 simdgroups = 8 Q-heads sharing 1 KV-head kvh) */
kernel void q4_df_gqa_8h(
    constant     uint   *cfg   [[buffer(0)]], /* [n_ctx_kv, pos_draft0] */
    device const float4 *q     [[buffer(1)]],
    device const half4  *k_ctx [[buffer(2)]],
    device const half4  *v_ctx [[buffer(3)]],
    device const float4 *k_blk [[buffer(4)]],
    device const float4 *v_blk [[buffer(5)]],
    device       float4 *out   [[buffer(6)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_ctx = cfg[0], pos0 = cfg[1];
    uint kvh = tgpig.x, tok = tgpig.y;
    uint h = kvh * 8 + sgitg;
    float scale = rsqrt(128.0f);
    float4 qv = q[(ulong(tok) * 16 + h) * 32 + lane];
    float4 acc = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    uint pos_tok = pos0 + tok;
    uint p_start = (pos_tok >= 2047) ? (pos_tok - 2047) : 0;

    threadgroup half4 sk[16][32];
    threadgroup half4 sv[16][32];
    for (uint p0 = p_start; p0 < n_ctx; p0 += 16) {
        uint tn = min(16u, n_ctx - p0);
        if (sgitg < tn) {
            uint slot = (p0 + sgitg) & 2047u;
            ulong base = (ulong(slot) * 2 + kvh) * 32 + lane;
            sk[sgitg][lane] = k_ctx[base];
            sv[sgitg][lane] = v_ctx[base];
        }
        if (sgitg + 8u < tn) {
            uint slot = (p0 + sgitg + 8u) & 2047u;
            ulong base = (ulong(slot) * 2 + kvh) * 32 + lane;
            sk[sgitg + 8u][lane] = k_ctx[base];
            sv[sgitg + 8u][lane] = v_ctx[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0; dt < tn; ++dt) {
            float s = simd_sum(dot(qv, float4(sk[dt][lane]))) * scale;
            float m_new = max(m, s);
            float alpha = exp(m - m_new);
            float pr = exp(s - m_new);
            l = l * alpha + pr;
            acc = fma(float4(sv[dt][lane]), pr, acc * alpha);
            m = m_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint j = 0; j <= tok; ++j) {
        ulong base = (ulong(j) * 2 + kvh) * 32 + lane;
        float s = simd_sum(dot(qv, k_blk[base])) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float pr = exp(s - m_new);
        l = l * alpha + pr;
        acc = fma(v_blk[base], pr, acc * alpha);
        m = m_new;
    }
    out[(ulong(tok) * 16 + h) * 32 + lane] = acc / l;
}

kernel void q4_df_gqa_attn_causal(
    constant     uint   *cfg   [[buffer(0)]], /* [n_ctx_kv, pos_draft0] */
    device const float4 *q     [[buffer(1)]],
    device const half4  *k_ctx [[buffer(2)]],
    device const half4  *v_ctx [[buffer(3)]],
    device const float4 *k_blk [[buffer(4)]],
    device const float4 *v_blk [[buffer(5)]],
    device       float4 *out   [[buffer(6)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_ctx = cfg[0], pos0 = cfg[1];
    uint h = tgpig.x, tok = tgpig.y;
    uint kvh = h / 8;
    float scale = rsqrt(128.0f);
    float4 qv = q[(ulong(tok) * 16 + h) * 32 + lane];
    float4 acc = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    uint pos_tok = pos0 + tok;
    uint p_start = (pos_tok >= 2047) ? (pos_tok - 2047) : 0;
    for (uint p = p_start + sgitg; p < n_ctx; p += 4) {
        uint slot = p & 2047u;
        ulong base = (ulong(slot) * 2 + kvh) * 32 + lane;
        float s = simd_sum(dot(qv, float4(k_ctx[base]))) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float pr = exp(s - m_new);
        l = l * alpha + pr;
        acc = acc * alpha + pr * float4(v_ctx[base]);
        m = m_new;
    }
    for (uint j = sgitg; j <= tok; j += 4) {
        ulong base = (ulong(j) * 2 + kvh) * 32 + lane;
        float s = simd_sum(dot(qv, k_blk[base])) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float pr = exp(s - m_new);
        l = l * alpha + pr;
        acc = acc * alpha + pr * v_blk[base];
        m = m_new;
    }
    threadgroup float tm[4], tl[4];
    threadgroup float4 ta[4][32];
    if (lane == 0) { tm[sgitg] = m; tl[sgitg] = l; }
    ta[sgitg][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float mg = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float ltot = 0.0f;
        float4 o = float4(0.0f);
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o += ta[s][lane] * w;
        }
        out[(ulong(tok) * 16 + h) * 32 + lane] = o / ltot;
    }
}

kernel void q4_df_swiglu_nt(
    device const float4 *gate [[buffer(0)]],
    device const float4 *up   [[buffer(1)]],
    device       float4 *dst  [[buffer(2)]],
    uint2  tgpig              [[threadgroup_position_in_grid]],
    ushort tid                [[thread_index_in_threadgroup]])
{
    uint i = tgpig.x * 128 + tid;
    uint t = tgpig.y;
    if (i >= 1536) return; /* 6144 / 4 */
    ulong off = ulong(t) * 1536 + i;
    float4 g = gate[off];
    dst[off] = (g / (1.0f + exp(-g))) * up[off];
}

kernel void q4_add_nt(
    constant     uint   &dim [[buffer(0)]],
    device const float4 *a   [[buffer(1)]],
    device const float4 *b   [[buffer(2)]],
    device       float4 *dst [[buffer(3)]],
    uint2  tgpig             [[threadgroup_position_in_grid]],
    ushort tid               [[thread_index_in_threadgroup]])
{
    uint d4 = dim / 4;
    uint i = tgpig.x * 128 + tid;
    uint t = tgpig.y;
    if (i >= d4) return;
    ulong off = ulong(t) * d4 + i;
    dst[off] = a[off] + b[off];
}

/* 1-Pass Fused DFlash2 Q4_0 LM Head + Top-16 Stage 1 for n_pred = 1..16 (Block-16 native!)
   Reads 286 MB b_df_lm_q4 ONCE across ALL 15 draft tokens; ZERO b_df_logits DRAM traffic!
   Grid: (64, 1, 1) x 256 threads (8 simdgroups). */
kernel void q4_mm_q4_0_lm_top16_nt16_s1(
    constant     uint       *cfg  [[buffer(0)]], /* [k=2048, n_vocab=248320, n_pred=1..16] */
    device const block_q4_0 *w    [[buffer(1)]],
    device const float      *x    [[buffer(2)]],
    device       int32_t    *p_id [[buffer(3)]],
    device       float      *p_v  [[buffer(4)]],
    uint   chunk                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sgitg                  [[simdgroup_index_in_threadgroup]],
    ushort tiisg                  [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n_vocab = cfg[1], n_pred = cfg[2];
    uint nb = k / 32, nch = k / 64;
    const uint n_chunks = 64;
    uint rows_per_chunk = ((n_vocab + n_chunks - 1) / n_chunks + 15u) & ~15u; /* 3888 (multiple of 16) */
    uint r_beg = chunk * rows_per_chunk;
    uint r_end = min(n_vocab, r_beg + rows_per_chunk);
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);
    bool has_hi = (n_pred > 8);

    uint blk = tid >> 6; /* 0:r0,t0 | 1:r0,t1 | 2:r1,t0 | 3:r1,t1 */
    ushort l_id = (tid & 63) >> 1;
    ushort e_id = tid & 1;
    uint my_r_off = (blk >> 1) * 8 + mma_fm(l_id); /* 0..15 */
    uint my_tok   = (blk & 1u) * 8 + mma_fn(l_id) + e_id; /* 0..15 */

    float tb[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    int   ti[4] = { -1, -1, -1, -1 };

    threadgroup float red[8 * 4 * 64];

    for (uint r0 = r_beg; r0 < r_end; r0 += 16) {
        device const block_q4_0 *wr0 = w + ulong(min(r0 +     fm, n_vocab - 1)) * nb;
        device const block_q4_0 *wr1 = w + ulong(min(r0 + 8 + fm, n_vocab - 1)) * nb;
        simdgroup_float8x8 mc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_half8x8 mb0[8], mb1[8];
            load_mb64_h(x, k, n_pred, g, fm, fn, mb0);
            if (has_hi) load_mb64_h(x + ulong(8) * k, k, n_pred - 8, g, fm, fn, mb1);
            half wv[16];
            dequant16_q4_0_h(wr0, g, fn, wv); mma16_accum(wv, mb0, mc00); if (has_hi) mma16_accum(wv, mb1, mc01);
            dequant16_q4_0_h(wr1, g, fn, wv); mma16_accum(wv, mb0, mc10); if (has_hi) mma16_accum(wv, mb1, mc11);
        }
        red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 0] = mc00.thread_elements()[0];
        red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 1] = mc00.thread_elements()[1];
        red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 0] = mc01.thread_elements()[0];
        red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 1] = mc01.thread_elements()[1];
        red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 0] = mc10.thread_elements()[0];
        red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 1] = mc10.thread_elements()[1];
        red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 0] = mc11.thread_elements()[0];
        red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 1] = mc11.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 256 + tid];
        uint row = r0 + my_r_off;
        if (row < r_end && my_tok < n_pred) {
            if (sum > tb[3]) {
                if (sum > tb[0]) {
                    tb[3] = tb[2]; ti[3] = ti[2];
                    tb[2] = tb[1]; ti[2] = ti[1];
                    tb[1] = tb[0]; ti[1] = ti[0];
                    tb[0] = sum;   ti[0] = (int)row;
                } else if (sum > tb[1]) {
                    tb[3] = tb[2]; ti[3] = ti[2];
                    tb[2] = tb[1]; ti[2] = ti[1];
                    tb[1] = sum;   ti[1] = (int)row;
                } else if (sum > tb[2]) {
                    tb[3] = tb[2]; ti[3] = ti[2];
                    tb[2] = sum;   ti[2] = (int)row;
                } else {
                    tb[3] = sum;   ti[3] = (int)row;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Scatter each thread's 4 candidates into [16][64] -> 2 passes of 8 simdgroups reduce all 16 tokens! */
    threadgroup float sv[16][64];
    threadgroup int   si[16][64];
    sv[my_tok][my_r_off * 4 + 0] = tb[0]; si[my_tok][my_r_off * 4 + 0] = ti[0];
    sv[my_tok][my_r_off * 4 + 1] = tb[1]; si[my_tok][my_r_off * 4 + 1] = ti[1];
    sv[my_tok][my_r_off * 4 + 2] = tb[2]; si[my_tok][my_r_off * 4 + 2] = ti[2];
    sv[my_tok][my_r_off * 4 + 3] = tb[3]; si[my_tok][my_r_off * 4 + 3] = ti[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0; pass < 2; ++pass) {
        uint t = pass * 8 + sgitg;
        if (t < n_pred) {
            float v0 = sv[t][tiisg],      v1 = sv[t][tiisg + 32];
            int   d0 = si[t][tiisg],      d1 = si[t][tiisg + 32];
            for (uint kk = 0; kk < 16; ++kk) {
                float bv = (v0 >= v1) ? v0 : v1;
                uint  bj = (v0 >= v1) ? 0u : 1u;
                float smx = simd_max(bv);
                uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
                if (tiisg == wl) {
                    ulong o = (ulong(t) * n_chunks + chunk) * 16 + kk;
                    p_v[o]  = bv;
                    p_id[o] = bj ? d1 : d0;
                    if (bj) v1 = -1e30f; else v0 = -1e30f;
                }
            }
        }
    }
}

/* Fused DFlash2 Q4_0 LM Head + Top-16 Stage 1 (ZERO 7 MB b_df_logits DRAM write/read, ZERO s1 barrier!)
   Grid: (64, 1, 1) x 256 threads (8 simdgroups). Each TG scans 1/64 of vocab (3,880 rows) in 32-row MMA tiles
   and tracks top-2 per thread per token in registers, then extracts Top-16 straight to p_id/p_v! */
kernel void q4_mm_q4_0_lm_top16_s1(
    constant     uint       *cfg  [[buffer(0)]], /* [k=2048, n_vocab=248320, n_pred=7] */
    device const block_q4_0 *w    [[buffer(1)]],
    device const float      *x    [[buffer(2)]],
    device       int32_t    *p_id [[buffer(3)]],
    device       float      *p_v  [[buffer(4)]],
    uint   chunk                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sgitg                  [[simdgroup_index_in_threadgroup]],
    ushort tiisg                  [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n_vocab = cfg[1], n_pred = cfg[2];
    uint nb = k / 32, nch = k / 64;
    const uint n_chunks = 64;
    uint rows_per_chunk = ((n_vocab + n_chunks - 1) / n_chunks + 31u) & ~31u; /* 3904 (multiple of 32!) */
    uint r_beg = chunk * rows_per_chunk;
    uint r_end = min(n_vocab, r_beg + rows_per_chunk);
    ushort fm = mma_fm(tiisg), fn = mma_fn(tiisg);

    /* Each thread tid (0..255) maps uniquely to (row_in_32 = tr*8+mma_fm(l), tok = mma_fn(l)+e)!
       WAIT: tid maps to 1 fixed (row_in_32, tok)! So across all 32-row tiles, ONLY the 32 threads with
       tok == t track rows for token t (32 threads x 122 tiles = 3,904 rows for token t)!
       Keep top-16 per token? With 32 threads per token, keeping top-4 per thread = 128 candidates/token! */
    uint tr = tid >> 6;
    ushort l_id = (tid & 63) >> 1;
    ushort e_id = tid & 1;
    uint my_r_off = tr * 8 + mma_fm(l_id); /* 0..31 */
    uint my_tok   = mma_fn(l_id) + e_id;   /* 0..7 */

    float tb[4] = { -1e30f, -1e30f, -1e30f, -1e30f };
    int   ti[4] = { -1, -1, -1, -1 };

    threadgroup float red[8 * 4 * 64];

    for (uint r0 = r_beg; r0 < r_end; r0 += 32) {
        device const block_q4_0 *wr0 = w + ulong(min(r0 +      fm, n_vocab - 1)) * nb;
        device const block_q4_0 *wr1 = w + ulong(min(r0 +  8 + fm, n_vocab - 1)) * nb;
        device const block_q4_0 *wr2 = w + ulong(min(r0 + 16 + fm, n_vocab - 1)) * nb;
        device const block_q4_0 *wr3 = w + ulong(min(r0 + 24 + fm, n_vocab - 1)) * nb;
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint g = sgitg; g < nch; g += 8) {
            simdgroup_half8x8 mb[8];
            load_mb64_h(x, k, n_pred, g, fm, fn, mb);
            half wv[16];
            dequant16_q4_0_h(wr0, g, fn, wv); mma16_accum(wv, mb, mc0);
            dequant16_q4_0_h(wr1, g, fn, wv); mma16_accum(wv, mb, mc1);
            dequant16_q4_0_h(wr2, g, fn, wv); mma16_accum(wv, mb, mc2);
            dequant16_q4_0_h(wr3, g, fn, wv); mma16_accum(wv, mb, mc3);
        }
        red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 0] = mc0.thread_elements()[0];
        red[(sgitg * 4 + 0) * 64 + 2 * tiisg + 1] = mc0.thread_elements()[1];
        red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 0] = mc1.thread_elements()[0];
        red[(sgitg * 4 + 1) * 64 + 2 * tiisg + 1] = mc1.thread_elements()[1];
        red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 0] = mc2.thread_elements()[0];
        red[(sgitg * 4 + 2) * 64 + 2 * tiisg + 1] = mc2.thread_elements()[1];
        red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 0] = mc3.thread_elements()[0];
        red[(sgitg * 4 + 3) * 64 + 2 * tiisg + 1] = mc3.thread_elements()[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float sum = 0.0f;
        #pragma unroll
        for (uint sg = 0; sg < 8; ++sg) sum += red[sg * 256 + tid];
        uint row = r0 + my_r_off;
        if (row < r_end && my_tok < n_pred) {
            if (sum > tb[3]) {
                if (sum > tb[0]) {
                    tb[3] = tb[2]; ti[3] = ti[2];
                    tb[2] = tb[1]; ti[2] = ti[1];
                    tb[1] = tb[0]; ti[1] = ti[0];
                    tb[0] = sum;   ti[0] = (int)row;
                } else if (sum > tb[1]) {
                    tb[3] = tb[2]; ti[3] = ti[2];
                    tb[2] = tb[1]; ti[2] = ti[1];
                    tb[1] = sum;   ti[1] = (int)row;
                } else if (sum > tb[2]) {
                    tb[3] = tb[2]; ti[3] = ti[2];
                    tb[2] = sum;   ti[2] = (int)row;
                } else {
                    tb[3] = sum;   ti[3] = (int)row;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Scatter each thread's 4 candidates into per-token shared buffer [8][128] -> 8 simdgroups reduce 8 tokens IN PARALLEL! */
    threadgroup float sv[8][128];
    threadgroup int   si[8][128];
    if (my_tok < 8) {
        sv[my_tok][my_r_off * 4 + 0] = tb[0]; si[my_tok][my_r_off * 4 + 0] = ti[0];
        sv[my_tok][my_r_off * 4 + 1] = tb[1]; si[my_tok][my_r_off * 4 + 1] = ti[1];
        sv[my_tok][my_r_off * 4 + 2] = tb[2]; si[my_tok][my_r_off * 4 + 2] = ti[2];
        sv[my_tok][my_r_off * 4 + 3] = tb[3]; si[my_tok][my_r_off * 4 + 3] = ti[3];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Simdgroup sgitg reduces token sgitg (32 lanes x 4 candidates = 128 candidates -> Top-16 in pure simd shuffles!) */
    if (sgitg < n_pred) {
        uint t = sgitg;
        float v[4] = { sv[t][tiisg], sv[t][tiisg + 32], sv[t][tiisg + 64], sv[t][tiisg + 96] };
        int   d[4] = { si[t][tiisg], si[t][tiisg + 32], si[t][tiisg + 64], si[t][tiisg + 96] };
        for (uint kk = 0; kk < 16; ++kk) {
            float bv = v[0]; uint bj = 0;
            if (v[1] > bv) { bv = v[1]; bj = 1; }
            if (v[2] > bv) { bv = v[2]; bj = 2; }
            if (v[3] > bv) { bv = v[3]; bj = 3; }
            float smx = simd_max(bv);
            uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
            if (tiisg == wl) {
                ulong o = (ulong(t) * n_chunks + chunk) * 16 + kk;
                p_v[o]  = bv;
                p_id[o] = d[bj];
                v[bj]   = -1e30f;
            }
        }
    }
}

/* Single-Pass Register Top-2/Thread + 64-Chunk Top-16 Stage 1 (eliminates 16x DRAM rescans!)
   Grid: (64, n_pred, 1) x 256 threads -> writes [n_pred, 64 * 16 = 1024] candidates */
kernel void q4_df_top16_s1(
    constant     uint    &n_vocab [[buffer(0)]],
    device const float   *logits  [[buffer(1)]],
    device       int32_t *p_id    [[buffer(2)]],
    device       float   *p_v     [[buffer(3)]],
    uint2  tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort simd                   [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint chunk = tgpig.x, t = tgpig.y;
    const uint n_chunks = 64;
    uint csz = (n_vocab + n_chunks - 1) / n_chunks;
    uint beg = chunk * csz;
    uint end = min(n_vocab, beg + csz);
    device const float *lt = logits + ulong(t) * n_vocab;

    /* ONE SINGLE DRAM PASS -> keep top-2 per thread in registers! */
    float b0 = -1e30f, b1 = -1e30f;
    int   i0 = -1,     i1 = -1;
    for (uint i = beg + tid; i < end; i += 256) {
        float v = lt[i];
        if (v > b0) { b1 = b0; i1 = i0; b0 = v; i0 = (int)i; }
        else if (v > b1) { b1 = v; i1 = (int)i; }
    }
    threadgroup float tv[256];
    threadgroup int   ti[256];
    tv[tid] = b0; ti[tid] = i0;
    uint popped = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float pm[8];
    threadgroup int   pi[8];
    threadgroup int   win_tid;
    for (uint k = 0; k < 16; ++k) {
        float val = tv[tid];
        float smx = simd_max(val);
        if (lane == 0) { pm[simd] = -1e30f; pi[simd] = int(simd * 32); }
        uint mask = uint((simd_vote::vote_t)simd_ballot(val == smx));
        uint wl = mask ? ctz(mask) : 0;
        if (lane == wl) { pm[simd] = val; pi[simd] = int(tid); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best_s = 0; float best_v = pm[0];
            for (uint s = 1; s < 8; ++s) { if (pm[s] > best_v) { best_v = pm[s]; best_s = s; } }
            win_tid = pi[best_s];
            ulong o = (ulong(t) * n_chunks + chunk) * 16 + k;
            p_v[o]  = tv[win_tid];
            p_id[o] = ti[win_tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == win_tid) {
            popped++;
            if (popped == 1) {
                tv[tid] = b1; ti[tid] = i1;
            } else {
                int prev_id = ti[tid];
                float prev_v = tv[tid];
                float nv = -1e30f; int ni = -1;
                for (uint i = beg + tid; i < end; i += 256) {
                    float v = lt[i];
                    if ((v < prev_v || (v == prev_v && (int)i > prev_id)) && v > nv) { nv = v; ni = (int)i; }
                }
                tv[tid] = nv; ti[tid] = ni;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Reduce 64 * 16 = 1024 candidates -> Top 16 (4 items/thread across 256 threads) */
kernel void q4_df_top16_s2(
    device const int32_t *p_id [[buffer(0)]],
    device const float   *p_v  [[buffer(1)]],
    device       int32_t *o_id [[buffer(2)]],
    device       float   *o_v  [[buffer(3)]],
    uint   t                   [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort simd                [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    device const int32_t *ids = p_id + ulong(t) * 1024;
    device const float   *vs  = p_v  + ulong(t) * 1024;
    float v[4] = { vs[tid], vs[tid + 256], vs[tid + 512], vs[tid + 768] };
    int   id[4] = { ids[tid], ids[tid + 256], ids[tid + 512], ids[tid + 768] };
    threadgroup float pm[8];
    threadgroup int   pi[8];
    threadgroup int   win_idx;
    for (uint k = 0; k < 16; ++k) {
        float bv = v[0]; int bj = 0;
        #pragma unroll
        for (int j = 1; j < 4; ++j) { if (v[j] > bv) { bv = v[j]; bj = j; } }
        int idx = bj * 256 + int(tid);
        float smx = simd_max(bv);
        if (lane == 0) { pm[simd] = -1e30f; pi[simd] = int(simd * 32); }
        uint mask = uint((simd_vote::vote_t)simd_ballot(bv == smx));
        uint wl = mask ? ctz(mask) : 0;
        if (lane == wl) { pm[simd] = bv; pi[simd] = idx; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best_s = 0; float best_v = pm[0];
            for (uint s = 1; s < 8; ++s) { if (pm[s] > best_v) { best_v = pm[s]; best_s = s; } }
            win_idx = pi[best_s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if ((win_idx & 255) == int(tid)) {
            int j = win_idx >> 8;
            o_id[ulong(t) * 16 + k] = id[j];
            o_v[ulong(t) * 16 + k]  = v[j];
            v[j] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* 2-Stage GPU Target Top-K (K <= 64) for Lossless Sampling without CPU 248K Logit Scans!
   Stage 1 Grid: (64, nt, 1) x 256 threads -> writes [nt, 64, K] sorted descending per chunk */
kernel void q4_target_topk_s1(
    constant     uint    *cfg    [[buffer(0)]],
    device const float   *logits [[buffer(1)]],
    device       int32_t *p_id   [[buffer(2)]],
    device       float   *p_v    [[buffer(3)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint n_vocab = cfg[0], K = cfg[1];
    uint chunk = tgpig.x, t = tgpig.y;
    const uint n_chunks = 64;
    uint csz = (n_vocab + n_chunks - 1) / n_chunks;
    uint beg = chunk * csz;
    uint end = min(n_vocab, beg + csz);
    device const float *lt = logits + ulong(t) * n_vocab;

    float b0 = -1e30f, b1 = -1e30f;
    int   i0 = -1,     i1 = -1;
    for (uint i = beg + tid; i < end; i += 256) {
        float v = lt[i];
        if (v > b0) { b1 = b0; i1 = i0; b0 = v; i0 = (int)i; }
        else if (v > b1) { b1 = v; i1 = (int)i; }
    }
    threadgroup float tv[256];
    threadgroup int   ti[256];
    tv[tid] = b0; ti[tid] = i0;
    uint popped = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float pm[8];
    threadgroup int   pi[8];
    threadgroup int   win_tid;
    for (uint k = 0; k < K; ++k) {
        float val = tv[tid];
        float smx = simd_max(val);
        if (lane == 0) { pm[simd] = -1e30f; pi[simd] = int(simd * 32); }
        uint mask = uint((simd_vote::vote_t)simd_ballot(val == smx));
        uint wl = mask ? ctz(mask) : 0;
        if (lane == wl) { pm[simd] = val; pi[simd] = int(tid); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int best_s = 0; float best_v = pm[0];
            for (uint s = 1; s < 8; ++s) { if (pm[s] > best_v) { best_v = pm[s]; best_s = s; } }
            win_tid = pi[best_s];
            ulong o = (ulong(t) * n_chunks + chunk) * K + k;
            p_v[o]  = tv[win_tid];
            p_id[o] = ti[win_tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == win_tid) {
            popped++;
            if (popped == 1) {
                tv[tid] = b1; ti[tid] = i1;
            } else {
                int prev_id = ti[tid];
                float prev_v = tv[tid];
                float nv = -1e30f; int ni = -1;
                for (uint i = beg + tid; i < end; i += 256) {
                    float v = lt[i];
                    if ((v < prev_v || (v == prev_v && (int)i > prev_id)) && v > nv) { nv = v; ni = (int)i; }
                }
                tv[tid] = nv; ti[tid] = ni;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Stage 2: 64-Way K-Merge over sorted chunk Top-K -> global Top-K (2 simdgroups = 64 threads, ~2 us!)
   Grid: (nt, 1, 1) x 64 threads */
kernel void q4_target_topk_s2(
    constant     uint    &K    [[buffer(0)]],
    device const int32_t *p_id [[buffer(1)]],
    device const float   *p_v  [[buffer(2)]],
    device       int32_t *o_id [[buffer(3)]],
    device       float   *o_v  [[buffer(4)]],
    uint   t                   [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort simd                [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    ulong base = (ulong(t) * 64 + tid) * K;
    uint  ptr  = 0;
    float val  = p_v[base];
    int   id   = p_id[base];

    threadgroup float pm[2];
    threadgroup int   pi[2];
    threadgroup int   win_c;
    for (uint k = 0; k < K; ++k) {
        float smx = simd_max(val);
        if (lane == 0) { pm[simd] = -1e30f; pi[simd] = int(simd * 32); }
        uint mask = uint((simd_vote::vote_t)simd_ballot(val == smx));
        uint wl = mask ? ctz(mask) : 0;
        if (lane == wl) { pm[simd] = val; pi[simd] = int(tid); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            win_c = (pm[1] > pm[0]) ? pi[1] : pi[0];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == win_c) {
            o_id[ulong(t) * K + k] = id;
            o_v[ulong(t) * K + k]  = val;
            ptr++;
            if (ptr < K) {
                val = p_v[base + ptr];
                id  = p_id[base + ptr];
            } else {
                val = -1e30f;
                id  = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* Opt-in per-layer 8192-float hidden-state snapshot (Paper 1 Exp 1.2b; zero overhead when unused) */
kernel void q4_copy_f32_8192(
    device const float4 *src  [[buffer(0)]],
    device       float4 *dst  [[buffer(1)]],
    constant     uint   &slot [[buffer(2)]],
    uint gid                  [[thread_position_in_grid]])
{
    if (gid < 2048) dst[ulong(slot) * 2048 + gid] = src[gid];
}
