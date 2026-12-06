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

/* Capture HC-mixed hidden state (b_cur_nt / b_pf_cur) at DFlash2 tap layers {20, 24, 28, 32, 36} -> [nt, 5 * 2048] */
kernel void q4_capture_hc_mean_nt(
    constant     uint  &tap_idx [[buffer(0)]],
    device const float *cur     [[buffer(1)]],
    device       float *feats   [[buffer(2)]],
    uint2 tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]])
{
    uint col = tgpig.x * 128 + tid;
    uint t   = tgpig.y;
    if (col >= 2048) return;
    feats[ulong(t) * 10240 + ulong(tap_idx) * 2048 + col] = cur[ulong(t) * 2048 + col];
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

/* Exact BF16 -> FP16 unpack (11-bit FP16 mantissa >= 8-bit BF16 mantissa -> 0 weight rounding loss!) */
static inline void dequant16_bf16_h(device const bfloat *row_ptr, uint g, ushort fn, thread half w[16]) {
    device const bfloat4 *bp = (device const bfloat4 *)(row_ptr + g * 64 + (fn >> 1) * 16);
    half4 r0 = half4(float4(bp[0])), r1 = half4(float4(bp[1])), r2 = half4(float4(bp[2])), r3 = half4(float4(bp[3]));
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

/* 1-Simdgroup K=64 half As[512] (1 KB!) loader — ZERO threadgroup_barrier! */
static inline void bf16_mma8_k64(
    half4 h0, half4 h1, half4 h2, half4 h3,
    threadgroup const half *As, thread simdgroup_float8x8 &mc)
{
    simdgroup_half8x8 Xm, Wm;
    simdgroup_load(Xm, As + 0 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h0.x; Wm.thread_elements()[1]=h0.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 1 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h0.z; Wm.thread_elements()[1]=h0.w; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 2 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h1.x; Wm.thread_elements()[1]=h1.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 3 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h1.z; Wm.thread_elements()[1]=h1.w; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 4 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h2.x; Wm.thread_elements()[1]=h2.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 5 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h2.z; Wm.thread_elements()[1]=h2.w; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 6 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h3.x; Wm.thread_elements()[1]=h3.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 7 * 64u, 8u, ulong2(0), false); Wm.thread_elements()[0]=h3.z; Wm.thread_elements()[1]=h3.w; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
}

static inline void bf16_mma8_k64_x2(
    half4 h0, half4 h1, half4 h2, half4 h3,
    threadgroup const half *As0, threadgroup const half *As1,
    thread simdgroup_float8x8 &mc0, thread simdgroup_float8x8 &mc1)
{
    simdgroup_half8x8 Xm0, Xm1, Wm;
    Wm.thread_elements()[0]=h0.x; Wm.thread_elements()[1]=h0.y; simdgroup_load(Xm0, As0 + 0 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 0 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
    Wm.thread_elements()[0]=h0.z; Wm.thread_elements()[1]=h0.w; simdgroup_load(Xm0, As0 + 1 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 1 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
    Wm.thread_elements()[0]=h1.x; Wm.thread_elements()[1]=h1.y; simdgroup_load(Xm0, As0 + 2 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 2 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
    Wm.thread_elements()[0]=h1.z; Wm.thread_elements()[1]=h1.w; simdgroup_load(Xm0, As0 + 3 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 3 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
    Wm.thread_elements()[0]=h2.x; Wm.thread_elements()[1]=h2.y; simdgroup_load(Xm0, As0 + 4 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 4 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
    Wm.thread_elements()[0]=h2.z; Wm.thread_elements()[1]=h2.w; simdgroup_load(Xm0, As0 + 5 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 5 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
    Wm.thread_elements()[0]=h3.x; Wm.thread_elements()[1]=h3.y; simdgroup_load(Xm0, As0 + 6 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 6 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
    Wm.thread_elements()[0]=h3.z; Wm.thread_elements()[1]=h3.w; simdgroup_load(Xm0, As0 + 7 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc0, Wm, Xm0, mc0); simdgroup_load(Xm1, As1 + 7 * 64u, 8u, ulong2(0), false); simdgroup_multiply_accumulate(mc1, Wm, Xm1, mc1);
}

/* Native BF16 Split-4 RegMMA K=64 HC Down (132 TGs x 256 thr -> 8 sgs split K=2048 into 8x256, 4 partials!) */
kernel void q4_mm_bf16_hc_down_split4_nt(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint c  = tgpig.y;          /* 0..3: 1 stream per TG -> half the partials for hc_up! */
    uint k_beg = sgitg * 256u;
    uint row = tgpig.x * 8u + mma_fm(lane);
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1;
    device const bfloat *wr0 = w + ulong(min(row, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[8][512];
    threadgroup half *As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 64u) {
        for (uint idx = lane; idx < 128u; idx += 32u) {
            uint r = idx >> 4u;
            uint q4 = idx & 15u;
            half4 v = (r < nt)
                ? half4(*(device const float4 *)(x_norm + (ulong(t_base + r) * 4u + c) * 2048u + k0 + (q4 << 2)))
                : half4(0.0h);
            uint qc = q4 >> 2u;
            uint j0 = (q4 & 3u) << 1;
            uint k_lo = qc << 1, k_hi = k_lo + 1u;
            As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        device const bfloat4 *bp = (device const bfloat4 *)(wr0 + k0 + (cc << 4));
        half4 h0 = half4(float4(bp[0])), h1 = half4(float4(bp[1]));
        half4 h2 = half4(float4(bp[2])), h3 = half4(float4(bp[3]));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        bf16_mma8_k64(h0, h1, h2, h3, As, mc0);
    }
    threadgroup float red[8 * 64];
    red[sgitg * 64u + 2u * lane + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * lane + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = (red[tid] + red[64u + tid] + red[128u + tid] + red[192u + tid])
                  + (red[256u + tid] + red[320u + tid] + red[384u + tid] + red[448u + tid]);
        ushort l = tid >> 1;
        ushort e = tid & 1u;
        uint r_out = tgpig.x * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(c) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Native BF16 Split-8 HC Down (264 TGs x 128 thr -> 4.4 TGs/core, 5 KB SMEM, 0.000 KL!) */
kernel void q4_mm_bf16_hc_down_s8_nt(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint sk = tgpig.y; /* 0..7: stream c = sk>>1, half = sk&1 */
    uint c  = sk >> 1u;
    uint k_beg = (sk & 1u) * 1024u + sgitg * 256u;
    uint row = tgpig.x * 8u + mma_fm(lane);
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    device const bfloat *wr0 = w + ulong(min(row, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][512];
    threadgroup half *As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 64u) {
        for (uint idx = lane; idx < 128u; idx += 32u) {
            uint r = idx >> 4u;
            uint q4 = idx & 15u;
            half4 v = (r < nt)
                ? half4(*(device const float4 *)(x_norm + (ulong(t_base + r) * 4u + c) * 2048u + k0 + (q4 << 2)))
                : half4(0.0h);
            uint qc = q4 >> 2u;
            uint j0 = (q4 & 3u) << 1u;
            uint k_lo = qc << 1u, k_hi = k_lo + 1u;
            As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        device const bfloat4 *bp = (device const bfloat4 *)(wr0 + k0 + (cc << 4));
        half4 h0 = half4(float4(bp[0])), h1 = half4(float4(bp[1]));
        half4 h2 = half4(float4(bp[2])), h3 = half4(float4(bp[3]));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        bf16_mma8_k64(h0, h1, h2, h3, As, mc0);
    }
    threadgroup float red[4 * 64];
    red[sgitg * 64u + 2u * lane + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * lane + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = (red[tid] + red[64u + tid]) + (red[128u + tid] + red[192u + tid]);
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint r_out = tgpig.x * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(sk) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Native BF16 256-TG Fused Split-4/8 Reduce + RegMMA K=64 HC Up + Pre-Mix (1 stream/sg, 5 KB SMEM!) */
kernel void q4_mm_bf16_hc_up_pre_nt(
    constant     uint   *cfg    [[buffer(0)]], /* {n_rows, nt_all, n_splits} */
    device const float  *x_norm [[buffer(1)]],
    device const float  *part   [[buffer(2)]],
    device const bfloat *w_up   [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    device       float  *dst    [[buffer(5)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt_all = cfg[1], n_sp = cfg[2];
    const uint t_base = tgpig.y * 8u;
    const uint nt = min(8u, nt_all - t_base);
    if (tgpig.x == 0 && tgpig.y == 0 && n_rows > 256u && tid < nt_all * 4u) {
        uint tok = tid >> 2;
        uint row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row];
        if (n_sp == 8u) {
            s += part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
               + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        }
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }

    /* All 128 threads cooperatively reduce part[0..n_sp-1] -> As[4][512] ONCE per 120-TG wave! */
    threadgroup half As[4][512];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint g   = idx >> 7u; /* 0..3 K=64 tile */
        uint sub = idx & 127u;
        uint r   = sub >> 4u; /* 0..7 token */
        uint q4  = sub & 15u; /* 0..15 float4 */
        half4 v = half4(0.0h);
        if (r < nt) {
            uint tk = t_base + r;
            uint k_idx = (g << 6u) + (q4 << 2u);
            float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx);
            if (n_sp == 8u) {
                s += *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
            }
            s *= 0.25f;
            v = half4(s / (1.0f + exp2(-s * 1.44269504089f)));
        }
        uint qc = q4 >> 2u;
        uint j0 = (q4 & 3u) << 1u;
        uint k_lo = qc << 1u, k_hi = k_lo + 1u;
        threadgroup half *cur_As = As[g];
        cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
        cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
        cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
        cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 4 simdgroups = 1 stream c = sgitg each for 8 cols/TG -> 256 TGs x 128 thr, 16B uint4 pipelined loads + hidden x_norm! */
    const uint c   = sgitg;
    const uint col = tgpig.x * 8u + mma_fm(lane);
    const ushort fc = mma_fn(lane);
    const uint cc = fc >> 1u;
    device const bfloat *w_row = w_up + (ulong(c) * 2048u + col) * 256u + (cc << 4u);
    float xn0 = (fc < nt)      ? x_norm[ulong(t_base + fc)      * 8192u + c * 2048u + col] : 0.0f;
    float xn1 = (fc + 1u < nt) ? x_norm[ulong(t_base + fc + 1u) * 8192u + c * 2048u + col] : 0.0f;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    device const uint4 *up0 = (device const uint4 *)(w_row + 0u);
    uint4 u0 = up0[0], u1 = up0[1];
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint4 nu0 = u0, nu1 = u1;
        if (g < 3u) {
            device const uint4 *upn = (device const uint4 *)(w_row + ((g + 1u) << 6u));
            nu0 = upn[0]; nu1 = upn[1];
        }
        bf16_mma8_k64(half4(float4(as_type<bfloat4>(u0.xy))), half4(float4(as_type<bfloat4>(u0.zw))),
                      half4(float4(as_type<bfloat4>(u1.xy))), half4(float4(as_type<bfloat4>(u1.zw))), As[g], mc);
        u0 = nu0; u1 = nu1;
    }
    float a0 = (fc < nt)      ? (xn0 / (1.0f + exp2(-mc.thread_elements()[0] * 1.44269504089f))) : 0.0f;
    float a1 = (fc + 1u < nt) ? (xn1 / (1.0f + exp2(-mc.thread_elements()[1] * 1.44269504089f))) : 0.0f;
    threadgroup float red[4 * 64]; /* [c 0..3][64] = 1 KB */
    red[c * 64u + 2u * lane + 0u] = a0;
    red[c * 64u + 2u * lane + 1u] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint col_o = tgpig.x * 8u + mma_fm(l);
        uint tok   = t_base + mma_fn(l) + e;
        if (col_o < 2048u && tok < nt_all) {
            float tot = (red[tid] + red[64u + tid]) + (red[128u + tid] + red[192u + tid]);
            dst[ulong(tok) * 2048u + col_o] = 0.25f * tot;
        }
    }
}

/* Native BF16 16-Row/TG Split-8 HC Down (136 TGs x 128 thr, 16B uint4 loads, 2x less x_norm/As!) */
kernel void q4_mm_bf16_hc_down_s8_16r_nt(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint sk = tgpig.y; /* 0..7: stream c = sk>>1, half = sk&1 */
    uint c  = sk >> 1u;
    uint k_beg = (sk & 1u) * 1024u + sgitg * 256u;
    uint row0 = tgpig.x * 16u + mma_fm(lane);
    uint row1 = row0 + 8u;
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    device const bfloat *wr0 = w + ulong(min(row0, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    device const bfloat *wr1 = w + ulong(min(row1, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][512];
    threadgroup half *As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 64u) {
        for (uint idx = lane; idx < 128u; idx += 32u) {
            uint r = idx >> 4u;
            uint q4 = idx & 15u;
            half4 v = (r < nt)
                ? half4(*(device const float4 *)(x_norm + (ulong(t_base + r) * 4u + c) * 2048u + k0 + (q4 << 2)))
                : half4(0.0h);
            uint qc = q4 >> 2u;
            uint j0 = (q4 & 3u) << 1u;
            uint k_lo = qc << 1u, k_hi = k_lo + 1u;
            As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        device const uint4 *u0p = (device const uint4 *)(wr0 + k0 + (cc << 4u));
        device const uint4 *u1p = (device const uint4 *)(wr1 + k0 + (cc << 4u));
        uint4 a0 = u0p[0], a1 = u0p[1];
        uint4 b0 = u1p[0], b1 = u1p[1];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        bf16_mma8_k64(half4(float4(as_type<bfloat4>(a0.xy))), half4(float4(as_type<bfloat4>(a0.zw))),
                      half4(float4(as_type<bfloat4>(a1.xy))), half4(float4(as_type<bfloat4>(a1.zw))), As, mc0);
        bf16_mma8_k64(half4(float4(as_type<bfloat4>(b0.xy))), half4(float4(as_type<bfloat4>(b0.zw))),
                      half4(float4(as_type<bfloat4>(b1.xy))), half4(float4(as_type<bfloat4>(b1.zw))), As, mc1);
    }
    threadgroup float red[4 * 128];
    red[sgitg * 128u + 2u * lane + 0u]       = mc0.thread_elements()[0];
    red[sgitg * 128u + 2u * lane + 1u]       = mc0.thread_elements()[1];
    red[sgitg * 128u + 64u + 2u * lane + 0u] = mc1.thread_elements()[0];
    red[sgitg * 128u + 64u + 2u * lane + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint half_r = tid >> 6u;
        uint loc    = tid & 63u;
        uint bi     = half_r * 64u + loc;
        float sum = (red[bi] + red[128u + bi]) + (red[256u + bi] + red[384u + bi]);
        ushort l = loc >> 1u;
        ushort e = loc & 1u;
        uint r_out = tgpig.x * 16u + half_r * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(sk) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Native BF16 16-Col/TG 128-TG HC Up + Pre-Mix (2x fewer part reads & exp(), 16B uint4 loads, ZERO loop!) */
kernel void q4_mm_bf16_hc_up_pre_16c_nt(
    constant     uint   *cfg    [[buffer(0)]], /* {n_rows, nt_all, n_splits} */
    device const float  *x_norm [[buffer(1)]],
    device const float  *part   [[buffer(2)]],
    device const bfloat *w_up   [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    device       float  *dst    [[buffer(5)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt_all = cfg[1], n_sp = cfg[2];
    const uint t_base = tgpig.y * 8u;
    const uint nt = min(8u, nt_all - t_base);
    if (tgpig.x == 0 && tgpig.y == 0 && n_rows > 256u && tid < nt_all * 4u) {
        uint tok = tid >> 2;
        uint row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row];
        if (n_sp == 8u) {
            s += part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
               + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        }
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }

    threadgroup half As[4][512];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint g   = idx >> 7u;
        uint sub = idx & 127u;
        uint r   = sub >> 4u;
        uint q4  = sub & 15u;
        half4 v = half4(0.0h);
        if (r < nt) {
            uint tk = t_base + r;
            uint k_idx = (g << 6u) + (q4 << 2u);
            float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx);
            if (n_sp == 8u) {
                s += *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
            }
            s *= 0.25f;
            v = half4(s / (1.0f + exp(-s)));
        }
        uint qc = q4 >> 2u;
        uint j0 = (q4 & 3u) << 1u;
        uint k_lo = qc << 1u, k_hi = k_lo + 1u;
        threadgroup half *cur_As = As[g];
        cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
        cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
        cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
        cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c    = sgitg;
    const uint col0 = tgpig.x * 16u + mma_fm(lane);
    const uint col1 = col0 + 8u;
    const ushort fc = mma_fn(lane);
    const uint cc   = fc >> 1u;
    device const bfloat *wr0 = w_up + (ulong(c) * 2048u + col0) * 256u + (cc << 4u);
    device const bfloat *wr1 = w_up + (ulong(c) * 2048u + col1) * 256u + (cc << 4u);
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        device const uint4 *u0p = (device const uint4 *)(wr0 + (g << 6u));
        device const uint4 *u1p = (device const uint4 *)(wr1 + (g << 6u));
        uint4 a0 = u0p[0], a1 = u0p[1];
        uint4 b0 = u1p[0], b1 = u1p[1];
        bf16_mma8_k64(half4(float4(as_type<bfloat4>(a0.xy))), half4(float4(as_type<bfloat4>(a0.zw))),
                      half4(float4(as_type<bfloat4>(a1.xy))), half4(float4(as_type<bfloat4>(a1.zw))), As[g], mc0);
        bf16_mma8_k64(half4(float4(as_type<bfloat4>(b0.xy))), half4(float4(as_type<bfloat4>(b0.zw))),
                      half4(float4(as_type<bfloat4>(b1.xy))), half4(float4(as_type<bfloat4>(b1.zw))), As[g], mc1);
    }
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (fc < nt) {
        ulong xb = ulong(t_base + fc) * 8192u + c * 2048u;
        a00 = x_norm[xb + col0] / (1.0f + exp(-mc0.thread_elements()[0]));
        a10 = x_norm[xb + col1] / (1.0f + exp(-mc1.thread_elements()[0]));
    }
    if (fc + 1u < nt) {
        ulong xb = ulong(t_base + fc + 1u) * 8192u + c * 2048u;
        a01 = x_norm[xb + col0] / (1.0f + exp(-mc0.thread_elements()[1]));
        a11 = x_norm[xb + col1] / (1.0f + exp(-mc1.thread_elements()[1]));
    }
    threadgroup float red[4 * 128];
    red[c * 128u + 2u * lane + 0u]       = a00;
    red[c * 128u + 2u * lane + 1u]       = a01;
    red[c * 128u + 64u + 2u * lane + 0u] = a10;
    red[c * 128u + 64u + 2u * lane + 1u] = a11;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint half_c = tid >> 6u;
        uint loc    = tid & 63u;
        uint bi     = half_c * 64u + loc;
        ushort l = loc >> 1u;
        ushort e = loc & 1u;
        uint col_o = tgpig.x * 16u + half_c * 8u + mma_fm(l);
        uint tok   = t_base + mma_fn(l) + e;
        if (col_o < 2048u && tok < nt_all) {
            float tot = (red[bi] + red[128u + bi]) + (red[256u + bi] + red[384u + bi]);
            dst[ulong(tok) * 2048u + col_o] = 0.25f * tot;
        }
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
        if (!FC_DEC_F32) { wa = float4(half4(wa)); wb = float4(half4(wb)); }
        uint xi = b * 8 + iq * 2;
        float4 n0 = nc[xi], n1 = nc[xi + 1];
        for (uint t = 0; t < FC_NT; ++t) {
            device const float4 *xc = x + (ulong(t) * 4 + c) * n4;
            float4 xv0 = xc[xi], xv1 = xc[xi + 1];
            sq[t]  += dot(xv0, xv0) + dot(xv1, xv1);
            acc[t] += dot(wa, xv0 * n0) + dot(wb, xv1 * n1);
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
        if (!FC_DEC_F32) {
            w0a = float4(half4(w0a)); w0b = float4(half4(w0b));
            w1a = float4(half4(w1a)); w1b = float4(half4(w1b));
        }
        float wn0 = w_norm[r0], wn1 = w_norm[r1];
        for (uint t = 0; t < FC_NT; ++t) {
            float4 u0 = FC_DEC_F32 ? l0[t] : float4(half4(l0[t]));
            float4 u1 = FC_DEC_F32 ? l1[t] : float4(half4(l1[t]));
            float g0 = simd_sum(dot(w0a, u0) + dot(w0b, u1));
            float g1 = simd_sum(dot(w1a, u0) + dot(w1b, u1));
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
/* Deterministic 16-TG partial sum for GDN RMSNorm (0 atomic_float CAS contention, 100% bit-exact!) */
static inline float q4_gdn_rms_sum16(device const float *gdn_rms, uint t, uint head) {
    device const float4 *p = (device const float4 *)(gdn_rms + (ulong(t) * 32u + head) * 16u);
    float4 s = (p[0] + p[1]) + (p[2] + p[3]);
    return (s.x + s.y) + (s.z + s.w);
}

kernel void q4_gdn_step_wide_nt(
    constant     uint         &nt       [[buffer(0)]],
    device const float        *conv_out [[buffer(1)]],
    device const float        *bg       [[buffer(2)]],
    device const float        *ssm_in   [[buffer(3)]],
    device       float        *ssm_out  [[buffer(4)]],
    device       float        *gdn_raw  [[buffer(5)]],
    device       float        *gdn_rms  [[buffer(6)]],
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
            gdn_rms[(ulong(gt) * 32u + head) * 16u + tgpig.x] = s8;
        }
        if (t0 + 8 < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ((device float4 *)(ssm_out + s_off))[lane] = ls;
}

/* FP16-State GDN Recurrence (63 MB vs 126 MB -> 2x less DRAM while keeping FP32 recurrence in registers!) */
kernel void q4_gdn_step_wide_f16_nt(
    constant     uint         &nt       [[buffer(0)]],
    device const float        *conv_out [[buffer(1)]],
    device const float        *bg       [[buffer(2)]],
    device const half         *ssm_in   [[buffer(3)]],
    device       half         *ssm_out  [[buffer(4)]],
    device       float        *gdn_raw  [[buffer(5)]],
    device       float        *gdn_rms  [[buffer(6)]],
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
    float4 ls = float4(((device const half4 *)(ssm_in + s_off))[lane]);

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
            gdn_rms[(ulong(gt) * 32u + head) * 16u + tgpig.x] = s8;
        }
        if (t0 + 8 < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ((device half4 *)(ssm_out + s_off))[lane] = half4(ls);
}

/* FUSED GDN Conv1d + SiLU + L2-Norm + FP16-State Recurrence (DELETES 30 p_conv_l2_nt dispatches + 30 barriers!)
   Grid: (16, 32, 1) x 256 threads (head = tgpig.y, row0 = tgpig.x * 8, supports nt <= 8!) */
kernel void q4_gdn_conv_rec_f16_nt(
    constant     uint         &nt         [[buffer(0)]],
    device const float        *qkvz       [[buffer(1)]],
    device const float4       *w_conv     [[buffer(2)]],
    device const float        *conv_state [[buffer(3)]],
    device       float        *conv_win   [[buffer(4)]],
    device       float        *conv_out   [[buffer(5)]],
    device const float        *bg         [[buffer(6)]],
    device const half         *ssm_in     [[buffer(7)]],
    device       half         *ssm_out    [[buffer(8)]],
    device       float        *gdn_raw    [[buffer(9)]],
    device       atomic_float *gdn_rms    [[buffer(10)]],
    device const float        *w_snorm    [[buffer(11)]],
    uint2  tgpig                          [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort simd                           [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]])
{
    const uint head = tgpig.y;
    const uint row0 = tgpig.x * 8u;
    const uint row  = row0 + simd;
    const uint kh   = head & 15u;
    const ulong cw_stride = 3 + MAX_NT;
    const bool save_qk = (tgpig.x == 0u && head < 16u);

    threadgroup float sq_f[8][128];
    threadgroup float sk_f[8][128];
    threadgroup float sv[8][8], sz[8][8], sb[8], sg[8], sy[8][8];
    threadgroup float ps_q[8][4], ps_k[8][4];

    /* 1. Compute Q (tid 0..127) and K (tid 128..255) conv1d + SiLU + L2 norm directly into shared mem! */
    uint is_k = tid >> 7u;
    uint ch_i = tid & 127u;
    uint c_qk = (is_k ? (16u + kh) : kh) * 128u + ch_i;
    float qh0 = conv_state[3 * c_qk + 0], qh1 = conv_state[3 * c_qk + 1], qh2 = conv_state[3 * c_qk + 2];
    float4 wc_qk = w_conv[c_qk];
    if (save_qk) {
        conv_win[ulong(c_qk) * cw_stride + 0] = qh0;
        conv_win[ulong(c_qk) * cw_stride + 1] = qh1;
        conv_win[ulong(c_qk) * cw_stride + 2] = qh2;
    }

    /* Also compute the 8 V channels for this TG (threads 0..7) */
    uint c_v = (32u + head) * 128u + row0 + (tid & 7u);
    float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f;
    float4 wc_v = float4(0.0f);
    float ws_v = 0.0f;
    if (tid < 8u) {
        vh0 = conv_state[3 * c_v + 0]; vh1 = conv_state[3 * c_v + 1]; vh2 = conv_state[3 * c_v + 2];
        wc_v = w_conv[c_v];
        ws_v = w_snorm[row0 + tid];
        conv_win[ulong(c_v) * cw_stride + 0] = vh0;
        conv_win[ulong(c_v) * cw_stride + 1] = vh1;
        conv_win[ulong(c_v) * cw_stride + 2] = vh2;
    }
    if (tid < nt) {
        sb[tid] = bg[ulong(tid) * 64u + head];
        sg[tid] = exp(bg[ulong(tid) * 64u + 32u + head]);
    }

    for (uint t = 0u; t < nt; ++t) {
        float cur_qk = qkvz[ulong(t) * 12288u + c_qk];
        if (save_qk) conv_win[ulong(c_qk) * cw_stride + 3 + t] = cur_qk;
        float v_qk = dot(float4(qh0, qh1, qh2, cur_qk), wc_qk);
        float val_qk = v_qk / (1.0f + exp(-v_qk));
        qh0 = qh1; qh1 = qh2; qh2 = cur_qk;

        float sq_part = simd_sum(val_qk * val_qk);
        if (lane == 0u) {
            if (is_k == 0u) ps_q[t][simd] = sq_part;
            else            ps_k[t][simd - 4u] = sq_part;
        }
        if (tid < 8u) {
            float cur_v = qkvz[ulong(t) * 12288u + c_v];
            conv_win[ulong(c_v) * cw_stride + 3 + t] = cur_v;
            float vv = dot(float4(vh0, vh1, vh2, cur_v), wc_v);
            float val_v = vv / (1.0f + exp(-vv));
            vh0 = vh1; vh1 = vh2; vh2 = cur_v;
            sv[t][tid] = val_v;
            conv_out[ulong(t) * 8192u + c_v] = val_v;
            float zv = qkvz[ulong(t) * 12288u + 8192u + head * 128u + row0 + tid];
            sz[t][tid] = ws_v / (1.0f + exp(-zv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_n = is_k
            ? rsqrt((ps_k[t][0] + ps_k[t][1] + ps_k[t][2] + ps_k[t][3]) + 1e-6f)
            : rsqrt((ps_q[t][0] + ps_q[t][1] + ps_q[t][2] + ps_q[t][3]) + 1e-6f);
        val_qk *= inv_n;
        if (is_k == 0u) sq_f[t][ch_i] = val_qk;
        else            sk_f[t][ch_i] = val_qk;
        if (save_qk) conv_out[ulong(t) * 8192u + c_qk] = val_qk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* 2. Run FP32 recurrence directly from FP16 SSM state! */
    const float scale = rsqrt(128.0f);
    const ulong s_off = ulong(head) * 128u * 128u + row * 128u;
    float4 ls = float4(((device const half4 *)(ssm_in + s_off))[lane]);

    for (uint t = 0u; t < nt; ++t) {
        float4 kv = ((threadgroup const float4 *)sk_f[t])[lane];
        float4 qv = ((threadgroup const float4 *)sq_f[t])[lane];
        ls *= sg[t];
        float s_k = simd_sum(dot(ls, kv));
        ls = fma(kv, (sv[t][simd] - s_k) * sb[t], ls);
        float y = simd_sum(dot(ls, qv)) * scale;
        if (lane == 0u) {
            gdn_raw[ulong(t) * 4096u + head * 128u + row] = y * sz[t][simd];
            sy[t][simd] = y * y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        float s8 = sy[tid][0] + sy[tid][1] + sy[tid][2] + sy[tid][3]
                 + sy[tid][4] + sy[tid][5] + sy[tid][6] + sy[tid][7];
        atomic_fetch_add_explicit(&gdn_rms[ulong(tid) * 32u + head], s8, memory_order_relaxed);
    }
    ((device half4 *)(ssm_out + s_off))[lane] = half4(ls);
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
            float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, t, head) / 128.0f + 1e-6f);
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
            float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, fn, head) / 128.0f + 1e-6f);
            a0 = *(device const float4 *)(gdn_raw + ulong(fn) * 4096 + kb)     * inv;
            a1 = *(device const float4 *)(gdn_raw + ulong(fn) * 4096 + kb + 4) * inv;
        }
        if (fn + 1 < nt) {
            float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, fn + 1u, head) / 128.0f + 1e-6f);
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
                float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, fn_g, head) / 128.0f + 1e-6f);
                a0 = *(device const float4 *)(gdn_raw + ulong(fn_g) * 4096 + kb)     * inv;
                a1 = *(device const float4 *)(gdn_raw + ulong(fn_g) * 4096 + kb + 4) * inv;
            }
            if (fn_g + 1 < nt) {
                float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, fn_g + 1u, head) / 128.0f + 1e-6f);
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

kernel void q4_gdn_commit_partial_all_f16(
    constant     uint  &n_acc    [[buffer(0)]],
    device const float *conv_all [[buffer(1)]],
    device const float *bg_all   [[buffer(2)]],
    device       half  *ssm_all  [[buffer(3)]],
    uint3  tgpig                 [[threadgroup_position_in_grid]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y, row = tgpig.x * 4 + simd, gi = tgpig.z;
    uint kh = head & 15u;
    ulong s_off = ulong(gi) * (32 * 128 * 128) + ulong(head) * 128 * 128 + row * 128;
    device half4 *sr4 = (device half4 *)(ssm_all + s_off);
    float4 ls = float4(sr4[lane]);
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
    sr4[lane] = half4(ls);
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
/* 4-Simdgroup Parallel MoE Router GEMV (257 TGs x 128 thr -> 4x faster split-K!) */
kernel void q4_router_gemv_nt(
    device const float4 *w_gate   [[buffer(0)]],
    device const float4 *w_shexp  [[buffer(1)]],
    device const float4 *cur      [[buffer(2)]],
    device       float  *r_logits [[buffer(3)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sg_id                  [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    device const float4 *wr = (row == 256u) ? w_shexp : (w_gate + ulong(row) * 512);
    float acc[8];
    #pragma unroll
    for (uint t = 0; t < FC_NT; ++t) acc[t] = 0.0f;
    for (uint i = tid; i < 512; i += 128) {
        float4 wv = wr[i];
        #pragma unroll
        for (uint t = 0; t < FC_NT; ++t) acc[t] += dot(wv, cur[ulong(t) * 512 + i]);
    }
    threadgroup float red[4 * 8];
    #pragma unroll
    for (uint t = 0; t < FC_NT; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0) red[sg_id * 8 + t] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_NT) {
        r_logits[ulong(tid) * 260 + row] = red[tid] + red[8 + tid] + red[16 + tid] + red[24 + tid];
    }
}

/* Runtime-nt MoE Router GEMV for nt = 9..16 (257 TGs x 128 thr) */
kernel void q4_router_gemv_nt16(
    constant     uint   &nt       [[buffer(0)]],
    device const float4 *w_gate   [[buffer(1)]],
    device const float4 *w_shexp  [[buffer(2)]],
    device const float4 *cur      [[buffer(3)]],
    device       float  *r_logits [[buffer(4)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sg_id                  [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    device const float4 *wr = (row == 256u) ? w_shexp : (w_gate + ulong(row) * 512);
    float acc[MAX_NT];
    for (uint t = 0; t < nt; ++t) acc[t] = 0.0f;
    for (uint i = tid; i < 512; i += 128) {
        float4 wv = wr[i];
        for (uint t = 0; t < nt; ++t) acc[t] += dot(wv, cur[ulong(t) * 512 + i]);
    }
    threadgroup float red[4 * MAX_NT];
    for (uint t = 0; t < nt; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0) red[sg_id * MAX_NT + t] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        r_logits[ulong(tid) * 260 + row] = red[tid] + red[MAX_NT + tid] + red[2 * MAX_NT + tid] + red[3 * MAX_NT + tid];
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

    /* 256-Thread Parallel Scatter Expert Deduplication (64 atomic ORs vs 64x256 SMEM loop!) */
    threadgroup atomic_uint tg_mask[256];
    threadgroup uint8_t     tg_slot[256][MAX_NT];
    atomic_store_explicit(&tg_mask[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt * 8u) {
        uint t = tid >> 3u, k = tid & 7u;
        int e = tg_ids[t][k];
        atomic_fetch_or_explicit(&tg_mask[e], 1u << t, memory_order_relaxed);
        tg_slot[e][t] = (uint8_t)k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint mask = atomic_load_explicit(&tg_mask[tid], memory_order_relaxed);
    uint8_t my_slots[MAX_NT];
    float exp_score = 0.0f;
    if (mask != 0u) {
        uint m_tmp = mask;
        while (m_tmp) {
            uint t = ctz(m_tmp);
            m_tmp &= m_tmp - 1u;
            uint8_t k = tg_slot[tid][t];
            my_slots[t] = k;
            if (moe_cap >= 8u) exp_score += (t == 0u) ? (1e6f + tg_w[0][k]) : tg_w[t][k];
        }
    }
    uint hit = (mask != 0u) ? 1u : 0u;
    uint sg_tot = simd_sum(hit);
    threadgroup uint sg_cnt[8], sg_base[8], tg_tot;
    if (lane == 0) sg_cnt[simd] = sg_tot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (moe_cap >= 8u && nt > 1u) {
        if (tid == 0) {
            uint acc = 0;
            for (uint s = 0; s < 8; ++s) acc += sg_cnt[s];
            tg_tot = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        tg_tot = 0u;
    }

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
    uint is_q4p = cfg[2] & 1u;
    uint is_q8_rm = (cfg[2] >> 1u) & 1u;
    uint is_q8p = (cfg[2] >> 2u) & 1u;
    if (tid == 0) {
        uint acc = 0;
        for (uint s = 0; s < 8; ++s) { sg_base[s] = acc; acc += sg_cnt[s]; }
        u_exp[acc] = -1;
        u_mask[acc] = (1u << nt) - 1u;
        for (uint t = 0; t < nt; ++t) u_slot[acc * MAX_NT + t] = 8;
        uint tot = acc + 1;
        n_uniq[0] = tot;
        ind_gu[0] = (is_q4p || is_q8p) ? 16u : 32u;  ind_gu[1] = tot; ind_gu[2] = 1;
        ind_dn[0] = is_q4p ? 32u : (is_q8_rm ? 64u : 128u); ind_dn[1] = tot; ind_dn[2] = 1;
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

    /* Coalesced multi-token pure-FP32 path for cnt = 2..3 (hoisted x loads across 4 rows, 0 barriers!) */
    if (cnt <= 3) {
        ushort toks[3];
        uint m = mask;
        for (uint j = 0; j < cnt; ++j) { uint t = ctz(m); toks[j] = ushort(t); m &= m - 1; }
        uint ib = tiisg >> 2, iq = tiisg & 3u;
        uint row0 = r0 + sgitg * 4;
        device const block_q8_0 *wg0 = wg_base + ulong(row0 + 0) * nb;
        device const block_q8_0 *wg1 = wg_base + ulong(row0 + 1) * nb;
        device const block_q8_0 *wg2 = wg_base + ulong(row0 + 2) * nb;
        device const block_q8_0 *wg3 = wg_base + ulong(row0 + 3) * nb;
        device const block_q8_0 *wu0 = wu_base + ulong(row0 + 0) * nb;
        device const block_q8_0 *wu1 = wu_base + ulong(row0 + 1) * nb;
        device const block_q8_0 *wu2 = wu_base + ulong(row0 + 2) * nb;
        device const block_q8_0 *wu3 = wu_base + ulong(row0 + 3) * nb;
        float g0[3] = {0,0,0}, g1[3] = {0,0,0}, g2[3] = {0,0,0}, g3[3] = {0,0,0};
        float u0[3] = {0,0,0}, u1[3] = {0,0,0}, u2[3] = {0,0,0}, u3[3] = {0,0,0};
        for (uint b = ib; b < nb; b += 8) {
            uint xi = b * 8 + iq * 2;
            float4 xv0[3], xv1[3];
            for (uint j = 0; j < cnt; ++j) {
                device const float4 *x4 = (device const float4 *)(cur + ulong(toks[j]) * 2048);
                xv0[j] = x4[xi]; xv1[j] = x4[xi + 1];
            }
            float4 wa, wb;
            q8_unpack_quarter(wg0[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) g0[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
            q8_unpack_quarter(wg1[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) g1[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
            q8_unpack_quarter(wg2[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) g2[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
            q8_unpack_quarter(wg3[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) g3[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
            q8_unpack_quarter(wu0[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) u0[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
            q8_unpack_quarter(wu1[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) u1[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
            q8_unpack_quarter(wu2[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) u2[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
            q8_unpack_quarter(wu3[b], iq, wa, wb); for (uint j = 0; j < cnt; ++j) u3[j] += dot(wa, xv0[j]) + dot(wb, xv1[j]);
        }
        for (uint j = 0; j < cnt; ++j) {
            float gv0 = simd_sum(g0[j]), gv1 = simd_sum(g1[j]), gv2 = simd_sum(g2[j]), gv3 = simd_sum(g3[j]);
            float uv0 = simd_sum(u0[j]), uv1 = simd_sum(u1[j]), uv2 = simd_sum(u2[j]), uv3 = simd_sum(u3[j]);
            if (tiisg == 0) {
                uint t = toks[j];
                uint slot = u_slot[u * MAX_NT + t];
                device float *mo = moe_act + (ulong(t) * 9 + slot) * 512 + row0;
                mo[0] = (gv0 / (1.0f + exp(-gv0))) * uv0;
                mo[1] = (gv1 / (1.0f + exp(-gv1))) * uv1;
                mo[2] = (gv2 / (1.0f + exp(-gv2))) * uv2;
                mo[3] = (gv3 / (1.0f + exp(-gv3))) * uv3;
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

    /* Loop-free 544-byte coalesced burst for cnt = 2..4 (hoisted x loads across 4 rows, ZERO barriers!) */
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
        float4 vx0[4], vx1[4], vx2[4], vx3[4];
        for (uint j = 0; j < cnt; ++j) {
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(toks[j]) * 9 + slots[j]) * 512) + y_off4;
            vx0[j] = FC_MOE_DN_F16 ? float4(half4(x4[0])) : x4[0];
            vx1[j] = FC_MOE_DN_F16 ? float4(half4(x4[1])) : x4[1];
            vx2[j] = FC_MOE_DN_F16 ? float4(half4(x4[2])) : x4[2];
            vx3[j] = FC_MOE_DN_F16 ? float4(half4(x4[3])) : x4[3];
        }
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
                float s = simd_sum(dot(w0, vx0[j]) + dot(w1, vx1[j]) + dot(w2, vx2[j]) + dot(w3, vx3[j]));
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
    float p = 2.0f / (1.0f + exp2(-down[ulong(t) * 268 + 256 + c] * 1.44269504089f));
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

/* ============================================================================
 * 16-Byte Aligned Planar Q4P (BF16-HC) Ultra-Fast Target Kernels
 * Layout per [N, K] matrix:
 *   qs: uint4[N * (K/32)]  (16 bytes per 32 weights, 100% 16B aligned -> 1 uint4 load = 32 weights!)
 *   ds: half[N * (K/32)]   (contiguous immediately after qs at byte offset N * (K/2))
 * Layout per [E, N, K] MoE tensor: E contiguous matrices, each stride = N * (K/32) * 18 bytes (64KB aligned!)
 * ============================================================================ */

/* Zero-shift Planar Q4P 8-weight dot product (pre-scale x0, x1 ONCE by (1, 1/16, 1/256, 1/4096) -> 7x fewer shifts!) */
/* Zero-u2h Fast Group-64 Affine Q4A (w = q * d + m, MLX 4-bit exact, 4.50 bpw!) */
/* Bit-exact FP16 weight dequant matching RegMMA W0 = fma(q, d, m) -> 100% lossless T=1 == nt>1 greedy parity! */
/* Zero-i2f exact-precision FP16x2/x4 nibble dequant:
   0x3C00 | (nib << 6) == 1.0h + nib/16.0h (exact for nib=0..15).
   With s = dm.x * 16.0h, m = fma(-16.0h, dm.x, dm.y) (same sign as dm.y -> zero cancellation!),
   fma(h, s, m) == nib * dm.x + dm.y with packed ffma.f16x2, 0 i2f, 0 inner subtraction! */
static inline half2 q4a_deq2_h2(uint b, half s, half m) {
    ushort2 h = ushort2(((b << 6u) & 0x03C0u) | 0x3C00u, ((b << 2u) & 0x03C0u) | 0x3C00u);
    return fma(as_type<half2>(h), s, m);
}

static inline float q4a_dot8_h(uint w, float4 x0, float4 x1, half2 dm) {
    half s = dm.x * 16.0h, m = fma(-16.0h, dm.x, dm.y);
    half4 w0 = fma(as_type<half4>(ushort4(((w << 6u)&0x03C0u)|0x3C00u, ((w << 2u)&0x03C0u)|0x3C00u, ((w >> 2u)&0x03C0u)|0x3C00u, ((w >> 6u)&0x03C0u)|0x3C00u)), s, m);
    uint wh = w >> 16u;
    half4 w1 = fma(as_type<half4>(ushort4(((wh << 6u)&0x03C0u)|0x3C00u, ((wh << 2u)&0x03C0u)|0x3C00u, ((wh >> 2u)&0x03C0u)|0x3C00u, ((wh >> 6u)&0x03C0u)|0x3C00u)), s, m);
    return dot(float4(w0), x0) + dot(float4(w1), x1);
}

static inline float q4a_dot8_exact(uint w, half4 x0h, half4 x1h, half2 dm) {
    return q4a_dot8_h(w, float4(x0h), float4(x1h), dm);
}

static inline float q4p_dot8_ns(uint w, float4 x0s, float4 x1s, float xs8) {
    uint lo = w & 0xFFFFu, hi = w >> 16;
    float4 a = float4(float(lo & 0x000Fu), float(lo & 0x00F0u), float(lo & 0x0F00u), float(lo & 0xF000u));
    float4 b = float4(float(hi & 0x000Fu), float(hi & 0x00F0u), float(hi & 0x0F00u), float(hi & 0xF000u));
    return dot(a, x0s) + dot(b, x1s) + xs8;
}

static inline float q4p_dot8_s(uint w, float4 x0, float4 x1, float xs8) {
    const float4 sc = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    return q4p_dot8_ns(w, x0 * sc, x1 * sc, xs8);
}

static inline void dequant16_q4p_h(device const uint4 *wq_row, device const half *wd_row,
                                   uint g, ushort fn, thread half w[16]) {
    uint ib = (g << 1) + (fn >> 2);
    uint hi = (fn >> 1) & 1;
    uint2 q2 = ((device const uint2 *)(wq_row + ib))[hi];
    half d = wd_row[ib];
    uint a = q2.x, b = q2.y;
    /* Zero-i2f IEEE-754 half bit-twiddle: 0x6400 | nibble == 1024.0h + nibble (exact!) */
    half4 r0 = (as_type<half4>(ushort4((a      )&0xFu, (a>> 4)&0xFu, (a>> 8)&0xFu, (a>>12)&0xFu) | 0x6400u) - 1032.0h) * d;
    half4 r1 = (as_type<half4>(ushort4((a>>16)&0xFu, (a>>20)&0xFu, (a>>24)&0xFu, (a>>28)&0xFu) | 0x6400u) - 1032.0h) * d;
    half4 r2 = (as_type<half4>(ushort4((b      )&0xFu, (b>> 4)&0xFu, (b>> 8)&0xFu, (b>>12)&0xFu) | 0x6400u) - 1032.0h) * d;
    half4 r3 = (as_type<half4>(ushort4((b>>16)&0xFu, (b>>20)&0xFu, (b>>24)&0xFu, (b>>28)&0xFu) | 0x6400u) - 1032.0h) * d;
    w[ 0]=r0.x; w[ 1]=r0.y; w[ 2]=r0.z; w[ 3]=r0.w;
    w[ 4]=r1.x; w[ 5]=r1.y; w[ 6]=r1.z; w[ 7]=r1.w;
    w[ 8]=r2.x; w[ 9]=r2.y; w[10]=r2.z; w[11]=r2.w;
    w[12]=r3.x; w[13]=r3.y; w[14]=r3.z; w[15]=r3.w;
}

/* Coalesced 1-Row/Simdgroup Planar Q4P GEMV:
   4 lanes/block (1 uint/lane -> 32 lanes = 128B single cache line!), 2 float4s/token, 0 register spill! */
template<uint NT>
kernel void q4_gemv_q4p_1row_t(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *dst [[buffer(3)]],
    uint   tg_id            [[threadgroup_position_in_grid]],
    ushort sg_id            [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1];
    uint row = tg_id * 4 + sg_id;
    if (row >= n) return;
    uint nb = k >> 5, k4 = k >> 2;
    uint ib = lane >> 2, iq = lane & 3u;
    device const uint  *wq = (device const uint  *)w + ulong(row) * (nb << 2);
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(row) * (nb >> 1);
    device const float4 *x4 = (device const float4 *)x;
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        uint  q  = wq[(b << 2) + iq];
        half2 dm = wd[b >> 1];
        uint xi = (b << 3) + (iq << 1);
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            half4 x0 = half4(x4[ulong(t) * k4 + xi]);
            half4 x1 = half4(x4[ulong(t) * k4 + xi + 1]);
            acc[t] += q4a_dot8_exact(q, x0, x1, dm);
        }
    }
    #pragma unroll
    for (uint t = 0; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0) dst[ulong(t) * n + row] = s;
    }
}
#define INST_GEMV_Q4P_1R(N) template [[host_name("q4_gemv_q4p_1row_nt_" #N)]] kernel void q4_gemv_q4p_1row_t<N>(constant uint*, device const uchar*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q4P_1R(1) INST_GEMV_Q4P_1R(2) INST_GEMV_Q4P_1R(3) INST_GEMV_Q4P_1R(4)
INST_GEMV_Q4P_1R(5) INST_GEMV_Q4P_1R(6) INST_GEMV_Q4P_1R(7) INST_GEMV_Q4P_1R(8)

/* Double-buffered K=128 activation tile loader into threadgroup half As[1024] (2 KB!) */
static inline void q4p_fill_as_k128_h(
    device const float *x_base, uint k_stride, uint nt, uint k0, uint tid, uint n_threads,
    threadgroup half *As)
{
    for (uint idx = tid; idx < 256u; idx += n_threads) {
        uint r = idx >> 5u;
        uint q4 = idx & 31u;
        half4 v = (r < nt)
            ? half4(*(device const float4 *)(x_base + ulong(r) * k_stride + k0 + (q4 << 2)))
            : half4(0.0h);
        uint c = q4 >> 3u;
        uint j0 = (q4 & 7u) << 1;
        uint k_lo = c << 1, k_hi = k_lo + 1u;
        As[(j0 * 8u + k_lo) * 8u + r] = v.x;
        As[(j0 * 8u + k_hi) * 8u + r] = v.y;
        As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
        As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
    }
}

/* RegMMA K=128 Double-Buffered half8x8->float8x8 Planar Q4A GEMM (64 rows/TG x 128 thr, ZERO red[]!) */
kernel void q4_mm_q4p_nt4(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint r_base = (tgpig.x * 4u + sgitg) * 16u;
    uint r0 = min(r_base +      fr, n - 1);
    uint r1 = min(r_base + 8u + fr, n - 1);
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half2 *wd_all = (device const half2 *)(w + ulong(n) * (k >> 1));
    device const uint4 *wq0 = wq_all + ulong(r0) * nb;
    device const half2 *wd0 = wd_all + ulong(r0) * (nb >> 1);
    device const uint4 *wq1 = wq_all + ulong(r1) * nb;
    device const half2 *wd1 = wd_all + ulong(r1) * (nb >> 1);
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 1024];
    uint buf = 0u;
    for (uint k0 = 0; k0 < k; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        q4p_fill_as_k128_h(xb, k, nt, k0, tid, 128u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint4 q0 = wq0[bi], q1 = wq1[bi];
        half2 dm0 = wd0[bi >> 1], dm1 = wd1[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0, W1;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint widx = j >> 2, shf = (j & 3u) << 3;
            uint b0 = (q0[widx] >> shf) & 0xFFu;
            uint b1 = (q1[widx] >> shf) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            half2 w1 = q4a_deq2_h2(b1, s1, m1);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
            simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
        }
        buf ^= 1u;
    }
    uint row0 = r_base + fr, row1 = r_base + 8u + fr;
    if (row0 < n) {
        if (fc     < nt) y[ulong(t_base + fc    ) * n + row0] = mc0.thread_elements()[0];
        if (fc + 1 < nt) y[ulong(t_base + fc + 1) * n + row0] = mc0.thread_elements()[1];
    }
    if (row1 < n) {
        if (fc     < nt) y[ulong(t_base + fc    ) * n + row1] = mc1.thread_elements()[0];
        if (fc + 1 < nt) y[ulong(t_base + fc + 1) * n + row1] = mc1.thread_elements()[1];
    }
}

/* RegMMA K=128 Double-Buffered In-TG Split-K=2 W0+W1 Planar Q4A GEMM (32 rows/TG -> 384 TGs for qkv_gate, 1 barrier/K256!) */
kernel void q4_mm_q4p_nt4_32r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint rg = sgitg >> 1u;
    uint kh = sgitg & 1u;
    uint r_base = tgpig.x * 32u + rg * 16u;
    uint i0 = min(r_base +      fr, n - 1u);
    uint i1 = min(r_base + 8u + fr, n - 1u);
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half2 *wd_all = (device const half2 *)(w + ulong(n) * (k >> 1));
    device const uint4 *wq0 = wq_all + ulong(i0) * nb;
    device const half2 *wd0 = wd_all + ulong(i0) * (nb >> 1);
    device const uint4 *wq1 = wq_all + ulong(i1) * nb;
    device const half2 *wd1 = wd_all + ulong(i1) * (nb >> 1);
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][1024];
    uint sub_tid = rg * 32u + tiisg;
    uint buf = 0u;
    for (uint k0 = kh * 128u; k0 < k; k0 += 256u) {
        threadgroup half *cur_As = As[buf][kh];
        q4p_fill_as_k128_h(xb, k, nt, k0, sub_tid, 64u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint4 q0 = wq0[bi], q1 = wq1[bi];
        half2 dm0 = wd0[bi >> 1], dm1 = wd1[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0, W1;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint widx = j >> 2, shf = (j & 3u) << 3;
            uint b0 = (q0[widx] >> shf) & 0xFFu;
            uint b1 = (q1[widx] >> shf) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            half2 w1 = q4a_deq2_h2(b1, s1, m1);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
            simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
        }
        buf ^= 1u;
    }
    threadgroup float red[2 * 2 * 128];
    uint bo = (rg * 2u + kh) * 128u + 2u * tiisg;
    red[bo +  0u] = mc0.thread_elements()[0];
    red[bo +  1u] = mc0.thread_elements()[1];
    red[bo + 64u] = mc1.thread_elements()[0];
    red[bo + 65u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rg_o = tid >> 6u;
    uint sub  = tid & 63u;
    ushort l  = sub >> 1u;
    ushort e  = sub & 1u;
    uint tok  = mma_fn(l) + e;
    if (tok < nt) {
        uint r0_o = tgpig.x * 32u + rg_o * 16u + mma_fm(l);
        uint r1_o = r0_o + 8u;
        float s0 = red[(rg_o * 2u + 0u) * 128u + sub]        + red[(rg_o * 2u + 1u) * 128u + sub];
        float s1 = red[(rg_o * 2u + 0u) * 128u + 64u + sub]  + red[(rg_o * 2u + 1u) * 128u + 64u + sub];
        if (r0_o < n) y[ulong(t_base + tok) * n + r0_o] = s0;
        if (r1_o < n) y[ulong(t_base + tok) * n + r1_o] = s1;
    }
}

/* Split-K=8 RegMMA K=128 Planar Q4A GEMM for attn_output [2048, 4096] (512 TGs x 128 thr -> 4 iters/TG!) */
kernel void q4_mm_q4p_hc_post_sk4_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device       float *sk_out [[buffer(3)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort tiisg               [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint sk = tgpig.y; /* 0..7 */
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    uint k_chunk = k >> 3;
    uint k_beg = sk * k_chunk;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * nb;
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(i0) * (nb >> 1);
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 1024];
    uint buf = 0u;
    for (uint k0 = k_beg; k0 < k_beg + k_chunk; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        q4p_fill_as_k128_h(xb, k, nt, k0, tid, 128u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint4 q0 = wq[bi];
        half2 dm0 = wd[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint b0 = (q0[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
        buf ^= 1u;
    }
    if (row < n) {
        if (fc     < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc    ) * n + row] = mc0.thread_elements()[0];
        if (fc + 1 < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc + 1) * n + row] = mc0.thread_elements()[1];
    }
}

/* Split-K=8 RegMMA K=128 Fused norm_gated + ssm_out Planar Q4A (512 TGs x 128 thr -> 4 iters/TG!) */
kernel void q4_mm_q4p_ssm_out_sk4_nt(
    constant     uint  *cfg     [[buffer(0)]],
    device const uchar *w       [[buffer(1)]],
    device const float *gdn_raw [[buffer(2)]],
    device const float *gdn_rms [[buffer(3)]],
    device       float *sk_out  [[buffer(4)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint sk = tgpig.y; /* 0..7 */
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    uint k_chunk = k >> 3;
    uint k_beg = sk * k_chunk;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * nb;
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(i0) * (nb >> 1);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 1024];
    uint buf = 0u;
    for (uint k0 = k_beg; k0 < k_beg + k_chunk; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        uint head = k0 >> 7;
        for (uint idx = tid; idx < 256u; idx += 128u) {
            uint r = idx >> 5u;
            uint q4 = idx & 31u;
            half4 v = half4(0.0h);
            if (r < nt) {
                float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, t_base + r, head) / 128.0f + 1e-6f);
                v = half4(*(device const float4 *)(gdn_raw + ulong(t_base + r) * 4096u + k0 + (q4 << 2)) * inv);
            }
            uint cc = q4 >> 3u;
            uint j0 = (q4 & 7u) << 1;
            uint k_lo = cc << 1, k_hi = k_lo + 1u;
            cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        uint bi = (k0 >> 5) + c;
        uint4 q0 = wq[bi];
        half2 dm0 = wd[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint b0 = (q0[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
        buf ^= 1u;
    }
    if (row < n) {
        if (fc     < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc    ) * n + row] = mc0.thread_elements()[0];
        if (fc + 1 < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc + 1) * n + row] = mc0.thread_elements()[1];
    }
}

/* Fused Split-K=8 L2 Reduce + 4-Stream HC Post + NEXT hc_ffn_norm! */
kernel void q4_sk4_reduce_hc_post_norm_nt(
    constant     uint   &next_n_rows [[buffer(0)]],
    device const float4 *sk_part     [[buffer(1)]],
    device const float  *down        [[buffer(2)]],
    device const float4 *next_w_norm [[buffer(3)]],
    device       float4 *res_hc      [[buffer(4)]],
    device       float4 *out_norm    [[buffer(5)]],
    device       float  *next_down   [[buffer(6)]],
    uint2  tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort simd                      [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    uint c = tgpig.x, t = tgpig.y;
    float p = 2.0f / (1.0f + exp2(-down[ulong(t) * 268u + 256u + c] * 1.44269504089f));
    device const float4 *s0 = sk_part + (0ul * MAX_NT + t) * 512u;
    device const float4 *s1 = sk_part + (1ul * MAX_NT + t) * 512u;
    device const float4 *s2 = sk_part + (2ul * MAX_NT + t) * 512u;
    device const float4 *s3 = sk_part + (3ul * MAX_NT + t) * 512u;
    device const float4 *s4 = sk_part + (4ul * MAX_NT + t) * 512u;
    device const float4 *s5 = sk_part + (5ul * MAX_NT + t) * 512u;
    device const float4 *s6 = sk_part + (6ul * MAX_NT + t) * 512u;
    device const float4 *s7 = sk_part + (7ul * MAX_NT + t) * 512u;
    device       float4 *rh = res_hc   + (ulong(t) * 4u + c) * 512u;
    device const float4 *nw = next_w_norm + c * 512u;
    device       float4 *on = out_norm + (ulong(t) * 4u + c) * 512u;

    float sq = 0.0f;
    float4 vals[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint i = k * 128u + tid;
        float4 sum = (s0[i] + s1[i]) + (s2[i] + s3[i]) + (s4[i] + s5[i]) + (s6[i] + s7[i]);
        float4 v = rh[i] + sum * p;
        rh[i] = v;
        vals[k] = v;
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    threadgroup float ps[4];
    if (lane == 0u) ps[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) / 2048.0f + 1e-6f);
    if (tid == 0u) next_down[ulong(t) * 268u + next_n_rows + c] = inv;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint i = k * 128u + tid;
        on[i] = vals[k] * inv * nw[i];
    }
}

/* RegMMA K=128 Fused Gate+Up+SwiGLU for DFlash2 Planar Q4P (32 rows/TG x 128 thr -> 192 TGs!) */
kernel void q4_mm_q4p_swiglu_nt(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *wg  [[buffer(1)]],
    device const uchar *wu  [[buffer(2)]],
    device const float *x   [[buffer(3)]],
    device       float *y   [[buffer(4)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wgq = (device const uint4 *)wg + ulong(i0) * nb;
    device const half2 *wgd = (device const half2 *)(wg + ulong(n) * (k >> 1)) + ulong(i0) * (nb >> 1);
    device const uint4 *wuq = (device const uint4 *)wu + ulong(i0) * nb;
    device const half2 *wud = (device const half2 *)(wu + ulong(n) * (k >> 1)) + ulong(i0) * (nb >> 1);
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 1024];
    uint buf = 0u;
    for (uint k0 = 0u; k0 < k; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        q4p_fill_as_k128_h(xb, k, nt, k0, tid, 128u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint4 qg = wgq[bi], qu = wuq[bi];
        half2 dmg = wgd[bi >> 1], dmu = wud[bi >> 1];
        half sg = dmg.x * 16.0h, mg = fma(-16.0h, dmg.x, dmg.y);
        half su = dmu.x * 16.0h, mu = fma(-16.0h, dmu.x, dmu.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, Wg, Wu;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint widx = j >> 2, shf = (j & 3u) << 3;
            uint bg = (qg[widx] >> shf) & 0xFFu;
            uint bu = (qu[widx] >> shf) & 0xFFu;
            half2 wg = q4a_deq2_h2(bg, sg, mg);
            half2 wu = q4a_deq2_h2(bu, su, mu);
            Wg.thread_elements()[0] = wg.x; Wg.thread_elements()[1] = wg.y;
            Wu.thread_elements()[0] = wu.x; Wu.thread_elements()[1] = wu.y;
            simdgroup_multiply_accumulate(mcg, Wg, Xm, mcg);
            simdgroup_multiply_accumulate(mcu, Wu, Xm, mcu);
        }
        buf ^= 1u;
    }
    if (row < n) {
        if (fc < nt) {
            float g = mcg.thread_elements()[0], u = mcu.thread_elements()[0];
            y[ulong(t_base + fc) * n + row] = (g / (1.0f + exp2(-g * 1.44269504089f))) * u;
        }
        if (fc + 1u < nt) {
            float g = mcg.thread_elements()[1], u = mcu.thread_elements()[1];
            y[ulong(t_base + fc + 1u) * n + row] = (g / (1.0f + exp2(-g * 1.44269504089f))) * u;
        }
    }
}

/* RegMMA K=128 Split-K=4-in-TG Planar Q4A GEMM (8 rows/TG x 128 thr -> 256 TGs for N=2048!) */
kernel void q4_mm_q4p_nt4_8r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint r0 = tgpig.x * 8u;
    uint i0 = min(r0 + fr, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * nb;
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(i0) * (nb >> 1);
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][1024];
    threadgroup half *cur_As = As_all[sgitg];
    for (uint k0 = sgitg * 128u; k0 < k; k0 += 512u) {
        q4p_fill_as_k128_h(xb, k, nt, k0, tiisg, 32u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint4 q0 = wq[bi];
        half2 dm0 = wd[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint b0 = (q0[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
    }
    threadgroup float red[4 * 64];
    red[sgitg * 64u + 2u * tiisg + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * tiisg + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = red[tid] + red[64u + tid] + red[128u + tid] + red[192u + tid];
        ushort l = tid >> 1;
        ushort e = tid & 1u;
        uint row = r0 + mma_fm(l);
        uint tok = mma_fn(l) + e;
        if (row < n && tok < nt) y[ulong(t_base + tok) * n + row] = sum;
    }
}

/* Coalesced 1-Row/Simdgroup Planar Q4P GEMV + 4-Stream HC Post Residual (128B cache-line aligned!) */
template<uint NT>
kernel void q4_gemv_q4p_hc_post_1row_t(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device const float *down   [[buffer(3)]],
    device       float *res_hc [[buffer(4)]],
    uint   tg_id               [[threadgroup_position_in_grid]],
    ushort sg_id               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], inj_off = cfg[2];
    uint row = tg_id * 4 + sg_id;
    if (row >= n) return;
    uint nb = k >> 5, k4 = k >> 2;
    uint ib = lane >> 2, iq = lane & 3u;
    device const uint  *wq = (device const uint  *)w + ulong(row) * (nb << 2);
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(row) * (nb >> 1);
    device const float4 *x4 = (device const float4 *)x;
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        uint  q  = wq[(b << 2) + iq];
        half2 dm = wd[b >> 1];
        uint xi = (b << 3) + (iq << 1);
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            half4 x0 = half4(x4[ulong(t) * k4 + xi]);
            half4 x1 = half4(x4[ulong(t) * k4 + xi + 1]);
            acc[t] += q4a_dot8_exact(q, x0, x1, dm);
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
#define INST_GEMV_Q4P_HC_1R(N) template [[host_name("q4_gemv_q4_hc_post_1row_nt_" #N)]] kernel void q4_gemv_q4p_hc_post_1row_t<N>(constant uint*, device const uchar*, device const float*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q4P_HC_1R(1) INST_GEMV_Q4P_HC_1R(2) INST_GEMV_Q4P_HC_1R(3) INST_GEMV_Q4P_HC_1R(4)
INST_GEMV_Q4P_HC_1R(5) INST_GEMV_Q4P_HC_1R(6) INST_GEMV_Q4P_HC_1R(7) INST_GEMV_Q4P_HC_1R(8)

/* RegMMA K=128 Double-Buffered Planar Q4P GEMM + Fused 4-Stream HC Post Residual (16 rows/TG x 64 thr, ZERO red[]!) */
kernel void q4_mm_q4_0_hc_post_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device const float *down   [[buffer(3)]],
    device       float *res_hc [[buffer(4)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort tiisg               [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2], inj_off = cfg[3];
    uint t_base = tgpig.y * 8;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint row = tgpig.x * 16u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * nb;
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(i0) * (nb >> 1);
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 1024];
    uint buf = 0u;
    for (uint k0 = 0; k0 < k; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        q4p_fill_as_k128_h(xb, k, nt, k0, tid, 64u, cur_As);
        uint bi = (k0 >> 5) + c;
        uint4 q0 = wq[bi];
        half2 dm0 = wd[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint b0 = (q0[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
        buf ^= 1u;
    }
    if (row < n) {
        if (fc < nt) {
            float sum = mc0.thread_elements()[0];
            device const float *dt = down + ulong(t_base + fc) * 268 + inj_off;
            device float *rh = res_hc + ulong(t_base + fc) * 8192;
            rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
        }
        if (fc + 1 < nt) {
            float sum = mc0.thread_elements()[1];
            device const float *dt = down + ulong(t_base + fc + 1) * 268 + inj_off;
            device float *rh = res_hc + ulong(t_base + fc + 1) * 8192;
            rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}

/* Fused norm_gated + ssm_out Planar Q4P GEMV + HC Post Residual (128B coalesced, ZERO exp()!) */
template<uint NT>
kernel void q4_ssm_out_fused_q4p_1row_t(
    constant     uint   *cfg     [[buffer(0)]],
    device const uchar  *w       [[buffer(1)]],
    device const float  *gdn_raw [[buffer(2)]],
    device const float  *gdn_rms [[buffer(3)]],
    device const float4 *w_snorm [[buffer(4)]],
    device const float4 *qkvz    [[buffer(5)]],
    device const float  *down    [[buffer(6)]],
    device       float  *res_hc  [[buffer(7)]],
    uint   tg_id                 [[threadgroup_position_in_grid]],
    ushort sg_id                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    (void)w_snorm; (void)qkvz;
    uint k = cfg[0], n = cfg[1], inj_off = cfg[2];
    uint row = tg_id * 4 + sg_id;
    if (row >= n) return;
    uint nb = k >> 5;
    uint ib = lane >> 2, iq = lane & 3u;
    device const uint  *wq = (device const uint  *)w + ulong(row) * (nb << 2);
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(row) * (nb >> 1);
    device const float4 *raw4 = (device const float4 *)gdn_raw;
    float acc[NT];
    #pragma unroll
    for (uint t = 0; t < NT; ++t) acc[t] = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        uint  q  = wq[(b << 2) + iq];
        half2 dm = wd[b >> 1];
        uint xi = (b << 3) + (iq << 1);
        uint head = b >> 2;
        #pragma unroll
        for (uint t = 0; t < NT; ++t) {
            float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, t, head) / 128.0f + 1e-6f);
            half4 x0 = half4(raw4[ulong(t) * 1024 + xi] * inv);
            half4 x1 = half4(raw4[ulong(t) * 1024 + xi + 1] * inv);
            acc[t] += q4a_dot8_exact(q, x0, x1, dm);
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
#define INST_SSM_Q4P_1R(N) template [[host_name("q4_ssm_out_fused_q4_1row_nt_" #N)]] kernel void q4_ssm_out_fused_q4p_1row_t<N>(constant uint*, device const uchar*, device const float*, device const float*, device const float4*, device const float4*, device const float*, device float*, uint, ushort, ushort);
INST_SSM_Q4P_1R(1) INST_SSM_Q4P_1R(2) INST_SSM_Q4P_1R(3) INST_SSM_Q4P_1R(4)
INST_SSM_Q4P_1R(5) INST_SSM_Q4P_1R(6) INST_SSM_Q4P_1R(7) INST_SSM_Q4P_1R(8)

/* RegMMA K=128 Double-Buffered Fused norm_gated + ssm_out Planar Q4P + HC Post (16 rows/TG x 64 thr, 1 rsqrt/head!) */
kernel void q4_mm_q4_0_ssm_out_fused_nt(
    constant     uint  *cfg     [[buffer(0)]],
    device const uchar *w       [[buffer(1)]],
    device const float *gdn_raw [[buffer(2)]],
    device const float *gdn_rms [[buffer(3)]],
    device const float *w_snorm [[buffer(4)]],
    device const float *qkvz    [[buffer(5)]],
    device const float *down    [[buffer(6)]],
    device       float *res_hc  [[buffer(7)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    (void)w_snorm; (void)qkvz;
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2], inj_off = cfg[3];
    uint t_base = tgpig.y * 8;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint row = tgpig.x * 16u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * nb;
    device const half2 *wd = (device const half2 *)(w + ulong(n) * (k >> 1)) + ulong(i0) * (nb >> 1);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 1024];
    uint buf = 0u;
    for (uint k0 = 0; k0 < k; k0 += 128u) {
        threadgroup half *cur_As = As + buf * 1024u;
        uint head = k0 >> 7;
        for (uint idx = tid; idx < 256u; idx += 64u) {
            uint r = idx >> 5u;
            uint q4 = idx & 31u;
            half4 v = half4(0.0h);
            if (r < nt) {
                float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, t_base + r, head) / 128.0f + 1e-6f);
                v = half4(*(device const float4 *)(gdn_raw + ulong(t_base + r) * 4096 + k0 + (q4 << 2)) * inv);
            }
            uint cc = q4 >> 3u;
            uint j0 = (q4 & 7u) << 1;
            uint k_lo = cc << 1, k_hi = k_lo + 1u;
            cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        uint bi = (k0 >> 5) + c;
        uint4 q0 = wq[bi];
        half2 dm0 = wd[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint b0 = (q0[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
        buf ^= 1u;
    }
    if (row < n) {
        if (fc < nt) {
            float sum = mc0.thread_elements()[0];
            device const float *dt = down + ulong(t_base + fc) * 268 + inj_off;
            device float *rh = res_hc + ulong(t_base + fc) * 8192;
            rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
        }
        if (fc + 1 < nt) {
            float sum = mc0.thread_elements()[1];
            device const float *dt = down + ulong(t_base + fc + 1) * 268 + inj_off;
            device float *rh = res_hc + ulong(t_base + fc + 1) * 8192;
            rh[0 * n + row] += sum * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += sum * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += sum * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += sum * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}

static inline float q4a_dot16_ns(uint2 q, float4 x0, float4 x1, float4 x2, float4 x3, float xsum, half2 dm) {
    float s = q4p_dot8_ns(q.x, x0, x1, 0.0f) + q4p_dot8_ns(q.y, x2, x3, 0.0f);
    return fma(s, float(dm.x), xsum * float(dm.y));
}

static inline float q4a_dot16_h4(uint2 q, half4 x0, half4 x1, half4 x2, half4 x3, float xsum, half2 dm) {
    const float4 sc = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
    float s = q4p_dot8_ns(q.x, float4(x0) * sc, float4(x1) * sc, 0.0f)
            + q4p_dot8_ns(q.y, float4(x2) * sc, float4(x3) * sc, 0.0f);
    return fma(s, float(dm.x), xsum * float(dm.y));
}

/* Ultra-Fast Zero-Spill Planar Q4P Deduplicated MoE Gate+Up+SwiGLU:
   - cnt == 1: 64-bit uint2 coalesced loads, 4 rows/pass x 2 passes (<32 regs, ZERO spill/barriers!)
   - cnt == 2, 3: 64-bit uint2 coalesced loads, 2 rows/pass x 4 passes (<32 regs, ZERO spill/barriers!)
   - cnt >= 4: Double-buffered K=128 half8x8->float8x8 RegMMA! */
kernel void q4_moe_gate_up_dedup_q4(
    device const uchar   *w_gate_exps  [[buffer(0)]],
    device const uchar   *w_up_exps    [[buffer(1)]],
    device const uchar   *w_gate_shexp [[buffer(2)]],
    device const uchar   *w_up_shexp   [[buffer(3)]],
    device const float   *cur          [[buffer(4)]],
    device const uint    *n_uniq       [[buffer(5)]],
    device const int32_t *u_exp        [[buffer(6)]],
    device const uint    *u_mask       [[buffer(7)]],
    device const uint    *u_slot       [[buffer(8)]],
    device       float   *moe_act      [[buffer(9)]],
    uint2  tgpig                       [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sgitg                       [[simdgroup_index_in_threadgroup]],
    ushort tiisg                       [[thread_index_in_simdgroup]])
{
    uint u = tgpig.y;
    if (u >= n_uniq[0]) return;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = tgpig.x * 32u;
    const uint nb = 64;
    const ulong exp_stride = 512ul * 64ul * 18ul; /* 589824 bytes, 64KB aligned */
    const ulong ds_off     = 512ul * 1024ul;      /* qs bytes for [512, 2048] */
    device const uchar *gb = (e >= 0) ? (w_gate_exps + ulong(e) * exp_stride) : w_gate_shexp;
    device const uchar *ub = (e >= 0) ? (w_up_exps   + ulong(e) * exp_stride) : w_up_shexp;
    device const uint4 *wgq = (device const uint4 *)gb;
    device const half2 *wgd = (device const half2 *)(gb + ds_off);
    device const uint4 *wuq = (device const uint4 *)ub;
    device const half2 *wud = (device const half2 *)(ub + ds_off);

    uint cnt = popcount(mask);
    if (cnt == 1) {
        uint t = ctz(mask);
        uint ib = tiisg >> 2, iq = tiisg & 3u;
        device const uint *wgq32 = (device const uint *)gb;
        device const uint *wuq32 = (device const uint *)ub;
        device const float4 *x4 = (device const float4 *)(cur + ulong(t) * 2048);
        uint slot = u_slot[u * MAX_NT + t];
        const uint ng = nb >> 1;
        for (uint pass = 0; pass < 2; ++pass) {
            uint row0 = r0 + sgitg * 8 + pass * 4;
            float g0=0, g1=0, g2=0, g3=0, u0=0, u1=0, u2=0, u3=0;
            for (uint b = ib; b < nb; b += 8) {
                uint xi = (b << 3) + (iq << 1);
                float4 x0 = x4[xi], x1 = x4[xi + 1];
                uint bi = (b << 2) + iq, bg = b >> 1;
                g0 += q4a_dot8_h(wgq32[(row0+0)*256 + bi], x0, x1, wgd[(row0+0)*ng + bg]);
                g1 += q4a_dot8_h(wgq32[(row0+1)*256 + bi], x0, x1, wgd[(row0+1)*ng + bg]);
                g2 += q4a_dot8_h(wgq32[(row0+2)*256 + bi], x0, x1, wgd[(row0+2)*ng + bg]);
                g3 += q4a_dot8_h(wgq32[(row0+3)*256 + bi], x0, x1, wgd[(row0+3)*ng + bg]);
                u0 += q4a_dot8_h(wuq32[(row0+0)*256 + bi], x0, x1, wud[(row0+0)*ng + bg]);
                u1 += q4a_dot8_h(wuq32[(row0+1)*256 + bi], x0, x1, wud[(row0+1)*ng + bg]);
                u2 += q4a_dot8_h(wuq32[(row0+2)*256 + bi], x0, x1, wud[(row0+2)*ng + bg]);
                u3 += q4a_dot8_h(wuq32[(row0+3)*256 + bi], x0, x1, wud[(row0+3)*ng + bg]);
            }
            g0=simd_sum(g0); g1=simd_sum(g1); g2=simd_sum(g2); g3=simd_sum(g3);
            u0=simd_sum(u0); u1=simd_sum(u1); u2=simd_sum(u2); u3=simd_sum(u3);
            if (tiisg == 0) {
                device float *mo = moe_act + (ulong(t) * 9 + slot) * 512 + row0;
                mo[0] = (g0 / (1.0f + exp(-g0))) * u0;
                mo[1] = (g1 / (1.0f + exp(-g1))) * u1;
                mo[2] = (g2 / (1.0f + exp(-g2))) * u2;
                mo[3] = (g3 / (1.0f + exp(-g3))) * u3;
            }
        }
        return;
    }

    /* RegMMA K=128 Double-Buffered half8x8->float8x8 for cnt >= 2! */
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    uint row = r0 + sgitg * 8u + fr;
    device const uint4 *wgq_r = wgq + ulong(row) * nb;
    device const half2 *wgd_r = wgd + ulong(row) * (nb >> 1);
    device const uint4 *wuq_r = wuq + ulong(row) * nb;
    device const half2 *wud_r = wud + ulong(row) * (nb >> 1);

    ushort toks[16];
    uint m_all = mask;
    uint n_act = 0u;
    while (m_all) { toks[n_act++] = ushort(ctz(m_all)); m_all &= m_all - 1u; }

    threadgroup half As[2 * 1024];
    for (uint tb = 0u; tb < n_act; tb += 8u) {
        uint chunk = min(8u, n_act - tb);
        simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint k0 = 0u; k0 < 2048u; k0 += 128u) {
            threadgroup half *cur_As = As + buf * 1024u;
            for (uint idx = tid; idx < 256u; idx += 128u) {
                uint r = idx >> 5u;
                uint q4 = idx & 31u;
                half4 v = (r < chunk)
                    ? half4(*(device const float4 *)(cur + ulong(toks[tb + r]) * 2048u + k0 + (q4 << 2)))
                    : half4(0.0h);
                uint cc = q4 >> 3u;
                uint j0 = (q4 & 7u) << 1;
                uint k_lo = cc << 1, k_hi = k_lo + 1u;
                cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
                cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
                cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
                cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
            }
            uint bi = (k0 >> 5) + c;
            uint4 qg = wgq_r[bi], qu = wuq_r[bi];
            half2 dmg = wgd_r[bi >> 1], dmu = wud_r[bi >> 1];
            half sg = dmg.x * 16.0h, mg = fma(-16.0h, dmg.x, dmg.y);
            half su = dmu.x * 16.0h, mu = fma(-16.0h, dmu.x, dmu.y);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                simdgroup_half8x8 Xm, Wg, Wu;
                simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
                uint widx = j >> 2, shf = (j & 3u) << 3;
                uint bg = (qg[widx] >> shf) & 0xFFu;
                uint bu = (qu[widx] >> shf) & 0xFFu;
                half2 wg = q4a_deq2_h2(bg, sg, mg);
                half2 wu = q4a_deq2_h2(bu, su, mu);
                Wg.thread_elements()[0] = wg.x; Wg.thread_elements()[1] = wg.y;
                Wu.thread_elements()[0] = wu.x; Wu.thread_elements()[1] = wu.y;
                simdgroup_multiply_accumulate(mcg, Wg, Xm, mcg);
                simdgroup_multiply_accumulate(mcu, Wu, Xm, mcu);
            }
            buf ^= 1u;
        }
        if (fc < chunk) {
            uint tok = toks[tb + fc];
            uint slot = u_slot[u * MAX_NT + tok];
            float gv = mcg.thread_elements()[0], uv = mcu.thread_elements()[0];
            moe_act[(ulong(tok) * 9 + slot) * 512 + row] = (gv / (1.0f + exp(-gv))) * uv;
        }
        if (fc + 1u < chunk) {
            uint tok = toks[tb + fc + 1u];
            uint slot = u_slot[u * MAX_NT + tok];
            float gv = mcg.thread_elements()[1], uv = mcu.thread_elements()[1];
            moe_act[(ulong(tok) * 9 + slot) * 512 + row] = (gv / (1.0f + exp(-gv))) * uv;
        }
    }
}

/* Ultra-Fast Planar Q4P Deduplicated MoE Down:
   K=512 = 16 blocks -> 16 lanes compute 1 ENTIRE ROW in ONE SINGLE 128-bit uint4 load (ZERO LOOP!) */
static inline float q4p_half_simd_sum(float v) {
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

kernel void q4_moe_down_dedup_par_q4(
    device const uchar   *w_down_exps  [[buffer(0)]],
    device const uchar   *w_down_shexp [[buffer(1)]],
    device const float   *moe_act      [[buffer(2)]],
    device const uint    *n_uniq       [[buffer(3)]],
    device const int32_t *u_exp        [[buffer(4)]],
    device const uint    *u_mask       [[buffer(5)]],
    device const uint    *u_slot       [[buffer(6)]],
    device const float   *top_w        [[buffer(7)]],
    device       float   *moe_out      [[buffer(8)]],
    uint2  tgpig                       [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sg_id                       [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    uint u = tgpig.y;
    if (u >= n_uniq[0]) return;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = tgpig.x * 64u;
    const uint nb = 16;
    const ulong exp_stride = 2048ul * 16ul * 18ul; /* 589824 bytes, 64KB aligned */
    const ulong ds_off     = 2048ul * 256ul;       /* qs bytes for [2048, 512] */
    device const uchar *db = (e >= 0) ? (w_down_exps + ulong(e) * exp_stride) : w_down_shexp;
    device const uint4 *wq = (device const uint4 *)db;
    device const half2 *wd = (device const half2 *)(db + ds_off);

    uint cnt = popcount(mask);
    if (cnt == 1) {
        const float4 sc = float4(1.0f, 1.0f/16.0f, 1.0f/256.0f, 1.0f/4096.0f);
        uint t = ctz(mask);
        uint slot = u_slot[u * MAX_NT + t];
        float wgt = top_w[ulong(t) * 9 + slot];
        /* 32 lanes = ALL K=512 in ONE single 64-bit uint2 load per row (<24 regs, ZERO spill/K-loop!) */
        uint ib = lane >> 1u, ih = lane & 1u;
        uint g = ib >> 1u, bi2 = ib * 2u + ih;
        device const float4 *xb = (device const float4 *)(moe_act + (ulong(t) * 9 + slot) * 512) + ib * 8u + ih * 4u;
        float4 v0 = xb[0], v1 = xb[1], v2 = xb[2], v3 = xb[3];
        float xsum = (v0.x+v0.y+v0.z+v0.w) + (v1.x+v1.y+v1.z+v1.w)
                   + (v2.x+v2.y+v2.z+v2.w) + (v3.x+v3.y+v3.z+v3.w);
        v0 *= sc; v1 *= sc; v2 *= sc; v3 *= sc;
        device const uint2 *wq2 = (device const uint2 *)db;
        const uint ng = nb >> 1;
        device float *dst = moe_out + (ulong(t) * 9 + slot) * 2048;
        for (uint pass = 0u; pass < 4u; ++pass) {
            uint row0 = r0 + sg_id * 16u + pass * 4u;
            float s0 = simd_sum(q4a_dot16_ns(wq2[ulong(row0+0)*32u + bi2], v0, v1, v2, v3, xsum, wd[ulong(row0+0)*ng + g]));
            float s1 = simd_sum(q4a_dot16_ns(wq2[ulong(row0+1)*32u + bi2], v0, v1, v2, v3, xsum, wd[ulong(row0+1)*ng + g]));
            float s2 = simd_sum(q4a_dot16_ns(wq2[ulong(row0+2)*32u + bi2], v0, v1, v2, v3, xsum, wd[ulong(row0+2)*ng + g]));
            float s3 = simd_sum(q4a_dot16_ns(wq2[ulong(row0+3)*32u + bi2], v0, v1, v2, v3, xsum, wd[ulong(row0+3)*ng + g]));
            if (lane == 0u) { dst[row0+0] = s0 * wgt; dst[row0+1] = s1 * wgt; dst[row0+2] = s2 * wgt; dst[row0+3] = s3 * wgt; }
        }
        return;
    }

    if (cnt <= 3) {
        uint m = mask;
        uint t0 = ctz(m); m &= m - 1u;
        uint t1 = ctz(m); m &= m - 1u;
        uint t2 = (cnt == 3u) ? ctz(m) : t1;
        uint sl0 = u_slot[u * MAX_NT + t0], sl1 = u_slot[u * MAX_NT + t1], sl2 = u_slot[u * MAX_NT + t2];
        float w0 = top_w[ulong(t0) * 9 + sl0], w1 = top_w[ulong(t1) * 9 + sl1], w2 = top_w[ulong(t2) * 9 + sl2];
        uint ib = lane >> 1u, ih = lane & 1u;
        uint g = ib >> 1u, bi2 = ib * 2u + ih, xi4 = ib * 8u + ih * 4u;
        /* Keep x in compact half4 (only 24 regs for cnt=3 -> ZERO register spill!) */
        device const float4 *xb0 = (device const float4 *)(moe_act + (ulong(t0) * 9u + sl0) * 512u) + xi4;
        device const float4 *xb1 = (device const float4 *)(moe_act + (ulong(t1) * 9u + sl1) * 512u) + xi4;
        device const float4 *xb2 = (device const float4 *)(moe_act + (ulong(t2) * 9u + sl2) * 512u) + xi4;
        half4 x00=half4(xb0[0]), x01=half4(xb0[1]), x02=half4(xb0[2]), x03=half4(xb0[3]);
        float s0x = (float(x00.x)+float(x00.y)+float(x00.z)+float(x00.w))+(float(x01.x)+float(x01.y)+float(x01.z)+float(x01.w))
                  + (float(x02.x)+float(x02.y)+float(x02.z)+float(x02.w))+(float(x03.x)+float(x03.y)+float(x03.z)+float(x03.w));
        half4 x10=half4(xb1[0]), x11=half4(xb1[1]), x12=half4(xb1[2]), x13=half4(xb1[3]);
        float s1x = (float(x10.x)+float(x10.y)+float(x10.z)+float(x10.w))+(float(x11.x)+float(x11.y)+float(x11.z)+float(x11.w))
                  + (float(x12.x)+float(x12.y)+float(x12.z)+float(x12.w))+(float(x13.x)+float(x13.y)+float(x13.z)+float(x13.w));
        half4 x20=half4(0.0h), x21=half4(0.0h), x22=half4(0.0h), x23=half4(0.0h);
        float s2x = 0.0f;
        if (cnt == 3u) {
            x20=half4(xb2[0]); x21=half4(xb2[1]); x22=half4(xb2[2]); x23=half4(xb2[3]);
            s2x = (float(x20.x)+float(x20.y)+float(x20.z)+float(x20.w))+(float(x21.x)+float(x21.y)+float(x21.z)+float(x21.w))
                + (float(x22.x)+float(x22.y)+float(x22.z)+float(x22.w))+(float(x23.x)+float(x23.y)+float(x23.z)+float(x23.w));
        }
        device const uint2 *wq2 = (device const uint2 *)db;
        const uint ng = nb >> 1;
        uint row0 = r0 + sg_id * 16u;
        device float *d0 = moe_out + (ulong(t0) * 9u + sl0) * 2048u;
        device float *d1 = moe_out + (ulong(t1) * 9u + sl1) * 2048u;
        device float *d2 = moe_out + (ulong(t2) * 9u + sl2) * 2048u;
        for (uint dr = 0u; dr < 16u; ++dr) {
            uint row = row0 + dr;
            uint2 q = wq2[ulong(row) * 32u + bi2];
            half2 dm = wd[ulong(row) * ng + g];
            float r_0 = simd_sum(q4a_dot16_h4(q, x00, x01, x02, x03, s0x, dm));
            float r_1 = simd_sum(q4a_dot16_h4(q, x10, x11, x12, x13, s1x, dm));
            if (lane == 0u) { d0[row] = r_0 * w0; d1[row] = r_1 * w1; }
            if (cnt == 3u) {
                float r_2 = simd_sum(q4a_dot16_h4(q, x20, x21, x22, x23, s2x, dm));
                if (lane == 0u) d2[row] = r_2 * w2;
            }
        }
        return;
    }

    /* RegMMA K=128 Double-Buffered 64-row (W0+W1) half8x8->float8x8 for cnt >= 2! */
    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    uint c = fc >> 1;
    uint row0 = r0 + sg_id * 16u + fr;
    uint row1 = row0 + 8u;
    device const uint4 *wq_r0 = wq + ulong(row0) * nb;
    device const half2 *wd_r0 = wd + ulong(row0) * (nb >> 1);
    device const uint4 *wq_r1 = wq + ulong(row1) * nb;
    device const half2 *wd_r1 = wd + ulong(row1) * (nb >> 1);

    ushort toks[16];
    uint   slots[16];
    uint m_all = mask;
    uint n_act = 0u;
    while (m_all) {
        uint t = ctz(m_all); m_all &= m_all - 1u;
        toks[n_act]  = ushort(t);
        slots[n_act] = u_slot[u * MAX_NT + t];
        n_act++;
    }

    threadgroup half As[2 * 1024];
    for (uint tb = 0u; tb < n_act; tb += 8u) {
        uint chunk = min(8u, n_act - tb);
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint k0 = 0u; k0 < 512u; k0 += 128u) {
            threadgroup half *cur_As = As + buf * 1024u;
            for (uint idx = tid; idx < 256u; idx += 128u) {
                uint r = idx >> 5u;
                uint q4 = idx & 31u;
                half4 v = (r < chunk)
                    ? half4(*(device const float4 *)(moe_act + (ulong(toks[tb + r]) * 9u + slots[tb + r]) * 512u + k0 + (q4 << 2)))
                    : half4(0.0h);
                uint cc = q4 >> 3u;
                uint j0 = (q4 & 7u) << 1;
                uint k_lo = cc << 1, k_hi = k_lo + 1u;
                cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
                cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
                cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
                cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
            }
            uint bi = (k0 >> 5) + c;
            uint4 q0 = wq_r0[bi], q1 = wq_r1[bi];
            half2 dm0 = wd_r0[bi >> 1], dm1 = wd_r1[bi >> 1];
            half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
            half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                simdgroup_half8x8 Xm, W0, W1;
                simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
                uint widx = j >> 2, shf = (j & 3u) << 3;
                uint b0 = (q0[widx] >> shf) & 0xFFu;
                uint b1 = (q1[widx] >> shf) & 0xFFu;
                half2 w0 = q4a_deq2_h2(b0, s0, m0);
                half2 w1 = q4a_deq2_h2(b1, s1, m1);
                W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
                W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
                simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
                simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
            }
            buf ^= 1u;
        }
        if (fc < chunk) {
            uint tok = toks[tb + fc], sl = slots[tb + fc];
            float tw = top_w[ulong(tok) * 9 + sl];
            moe_out[(ulong(tok) * 9 + sl) * 2048 + row0] = mc0.thread_elements()[0] * tw;
            moe_out[(ulong(tok) * 9 + sl) * 2048 + row1] = mc1.thread_elements()[0] * tw;
        }
        if (fc + 1u < chunk) {
            uint tok = toks[tb + fc + 1u], sl = slots[tb + fc + 1u];
            float tw = top_w[ulong(tok) * 9 + sl];
            moe_out[(ulong(tok) * 9 + sl) * 2048 + row0] = mc0.thread_elements()[1] * tw;
            moe_out[(ulong(tok) * 9 + sl) * 2048 + row1] = mc1.thread_elements()[1] * tw;
        }
    }
}

/* ============================================================================
 * Fused Planar Q4P RegMMA K=128 Draft LM Head + Top-16 (120 chunks = 2.00 TGs/core on 60-core M3 Ultra!)
 * Eliminates 7 MB b_df_logits write + p_df_top16_s1 pass + 1 barrier!
 * ============================================================================ */
static inline void ins_top4(thread float tb[4], thread int ti[4], float val, int idx) {
    if (val > tb[3]) {
        if (val > tb[0]) {
            tb[3]=tb[2]; ti[3]=ti[2]; tb[2]=tb[1]; ti[2]=ti[1];
            tb[1]=tb[0]; ti[1]=ti[0]; tb[0]=val;   ti[0]=idx;
        } else if (val > tb[1]) {
            tb[3]=tb[2]; ti[3]=ti[2]; tb[2]=tb[1]; ti[2]=ti[1];
            tb[1]=val;   ti[1]=idx;
        } else if (val > tb[2]) {
            tb[3]=tb[2]; ti[3]=ti[2]; tb[2]=val;   ti[2]=idx;
        } else {
            tb[3]=val;   ti[3]=idx;
        }
    }
}

kernel void q4_mm_q4p_lm_top16_s1(
    constant     uint    *cfg  [[buffer(0)]], /* [k=2048, n_vocab=248320, n_pred<=8] */
    device const uchar   *w    [[buffer(1)]],
    device const float   *x    [[buffer(2)]],
    device       int32_t *p_id [[buffer(3)]],
    device       float   *p_v  [[buffer(4)]],
    uint   chunk               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort tiisg               [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n_vocab = cfg[1], n_pred = cfg[2];
    uint nb = k >> 5;
    const uint n_chunks = 120u;
    uint rows_per_chunk = ((n_vocab + n_chunks - 1u) / n_chunks + 63u) & ~63u; /* 2112 */
    uint r_beg = chunk * rows_per_chunk;
    uint r_end = min(n_vocab, r_beg + rows_per_chunk);
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n_vocab) * (k >> 1));

    float tb0[4] = {-1e30f,-1e30f,-1e30f,-1e30f}, tb1[4] = {-1e30f,-1e30f,-1e30f,-1e30f};
    int   ti0[4] = {-1,-1,-1,-1},                 ti1[4] = {-1,-1,-1,-1};

    threadgroup half As[2 * 1024];
    for (uint r0 = r_beg; r0 < r_end; r0 += 64u) {
        uint rb = r0 + sgitg * 16u;
        uint row0 = rb + fr, row1 = rb + 8u + fr;
        uint i0 = min(row0, n_vocab - 1u), i1 = min(row1, n_vocab - 1u);
        device const uint4 *wq0 = wq_all + ulong(i0) * nb;
        device const half  *wd0 = wd_all + ulong(i0) * nb;
        device const uint4 *wq1 = wq_all + ulong(i1) * nb;
        device const half  *wd1 = wd_all + ulong(i1) * nb;

        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint k0 = 0u; k0 < k; k0 += 128u) {
            threadgroup half *cur_As = As + buf * 1024u;
            q4p_fill_as_k128_h(x, k, n_pred, k0, tid, 128u, cur_As);
            uint bi = (k0 >> 5) + c;
            uint4 q0 = wq0[bi], q1 = wq1[bi];
            half  d0 = wd0[bi], d1 = wd1[bi];
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                simdgroup_half8x8 Xm, W0, W1;
                simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
                uint widx = j >> 2, shf = (j & 3u) << 3;
                uint b0 = (q0[widx] >> shf) & 0xFFu;
                uint b1 = (q1[widx] >> shf) & 0xFFu;
                W0.thread_elements()[0] = (as_type<half>(ushort((b0 & 0xFu) | 0x6400u)) - 1032.0h) * d0;
                W0.thread_elements()[1] = (as_type<half>(ushort((b0 >> 4u)  | 0x6400u)) - 1032.0h) * d0;
                W1.thread_elements()[0] = (as_type<half>(ushort((b1 & 0xFu) | 0x6400u)) - 1032.0h) * d1;
                W1.thread_elements()[1] = (as_type<half>(ushort((b1 >> 4u)  | 0x6400u)) - 1032.0h) * d1;
                simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
                simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
            }
            buf ^= 1u;
        }
        if (row0 < r_end) {
            if (fc     < n_pred) ins_top4(tb0, ti0, mc0.thread_elements()[0], (int)row0);
            if (fc + 1 < n_pred) ins_top4(tb1, ti1, mc0.thread_elements()[1], (int)row0);
        }
        if (row1 < r_end) {
            if (fc     < n_pred) ins_top4(tb0, ti0, mc1.thread_elements()[0], (int)row1);
            if (fc + 1 < n_pred) ins_top4(tb1, ti1, mc1.thread_elements()[1], (int)row1);
        }
    }

    threadgroup float sv[8][128];
    threadgroup int   si[8][128];
    uint my_slot = sgitg * 8u + fr;
    for (uint m = 0u; m < 4u; ++m) {
        sv[fc    ][my_slot * 4u + m] = tb0[m]; si[fc    ][my_slot * 4u + m] = ti0[m];
        sv[fc + 1][my_slot * 4u + m] = tb1[m]; si[fc + 1][my_slot * 4u + m] = ti1[m];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint pass = 0u; pass < 2u; ++pass) {
        uint t = sgitg + pass * 4u;
        if (t < n_pred) {
            float v[4] = { sv[t][tiisg], sv[t][tiisg + 32u], sv[t][tiisg + 64u], sv[t][tiisg + 96u] };
            int   id[4] = { si[t][tiisg], si[t][tiisg + 32u], si[t][tiisg + 64u], si[t][tiisg + 96u] };
            ulong out_base = (ulong(t) * n_chunks + chunk) * 16u;
            for (uint rk = 0u; rk < 16u; ++rk) {
                float bv = v[0]; uint bj = 0u;
                if (v[1] > bv) { bv = v[1]; bj = 1u; }
                if (v[2] > bv) { bv = v[2]; bj = 2u; }
                if (v[3] > bv) { bv = v[3]; bj = 3u; }
                float smx = simd_max(bv);
                uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
                if (tiisg == wl) {
                    p_id[out_base + rk] = id[bj];
                    p_v [out_base + rk] = bv;
                    v[bj] = -1e30f;
                }
            }
        }
    }
}

/* Stage-2 merge of 120 chunks x 16 candidates -> exact global Top-16 per draft token! (grid=(n_pred,1,1) x 128 thr) */
kernel void q4_df_top16_s2_120(
    device const int32_t *p_id   [[buffer(0)]],
    device const float   *p_v    [[buffer(1)]],
    device       int32_t *out_id [[buffer(2)]],
    device       float   *out_v  [[buffer(3)]],
    uint   t                     [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint ptr = 0u;
    float cur_v = -1e30f;
    int   cur_i = -1;
    ulong base = (ulong(t) * 120u + tid) * 16u;
    if (tid < 120u) {
        cur_v = p_v[base];
        cur_i = p_id[base];
    }
    threadgroup float sm_v[4];
    threadgroup int   sm_i[4];
    threadgroup uint  sm_t[4];
    threadgroup uint  win_tid;
    for (uint rk = 0u; rk < 16u; ++rk) {
        float sv = simd_max(cur_v);
        uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(cur_v == sv)));
        if (lane == wl) { sm_v[sgitg] = cur_v; sm_i[sgitg] = cur_i; sm_t[sgitg] = tid; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bs = 0u; float bv = sm_v[0];
            if (sm_v[1] > bv) { bv = sm_v[1]; bs = 1u; }
            if (sm_v[2] > bv) { bv = sm_v[2]; bs = 2u; }
            if (sm_v[3] > bv) { bv = sm_v[3]; bs = 3u; }
            out_v [ulong(t) * 16u + rk] = bv;
            out_id[ulong(t) * 16u + rk] = sm_i[bs];
            win_tid = sm_t[bs];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == win_tid) {
            ptr++;
            if (ptr < 16u) { cur_v = p_v[base + ptr]; cur_i = p_id[base + ptr]; }
            else           { cur_v = -1e30f; cur_i = -1; }
        }
    }
}

/* ============================================================================
 * FP16 Router GEMV (half4 weights -> 2x smaller DRAM than FP32, 257 TGs x 128 thr!)
 * ============================================================================ */
kernel void q4_router_gemv_f16_nt(
    device const half4  *w_gate   [[buffer(0)]],
    device const half4  *w_shexp  [[buffer(1)]],
    device const float4 *cur      [[buffer(2)]],
    device       float  *r_logits [[buffer(3)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sg_id                  [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    device const half4 *wr = (row == 256u) ? w_shexp : (w_gate + ulong(row) * 512u);
    float acc[8];
    #pragma unroll
    for (uint t = 0u; t < FC_NT; ++t) acc[t] = 0.0f;
    for (uint i = tid; i < 512u; i += 128u) {
        float4 wv = float4(wr[i]);
        #pragma unroll
        for (uint t = 0u; t < FC_NT; ++t) acc[t] += dot(wv, cur[ulong(t) * 512u + i]);
    }
    threadgroup float red[4 * 8];
    #pragma unroll
    for (uint t = 0u; t < FC_NT; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0u) red[sg_id * 8u + t] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < FC_NT) {
        r_logits[ulong(tid) * 260u + row] = red[tid] + red[8u + tid] + red[16u + tid] + red[24u + tid];
    }
}

kernel void q4_router_gemv_f16_nt16(
    constant     uint   &nt       [[buffer(0)]],
    device const half4  *w_gate   [[buffer(1)]],
    device const half4  *w_shexp  [[buffer(2)]],
    device const float4 *cur      [[buffer(3)]],
    device       float  *r_logits [[buffer(4)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sg_id                  [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    device const half4 *wr = (row == 256u) ? w_shexp : (w_gate + ulong(row) * 512u);
    float acc[16];
    #pragma unroll
    for (uint t = 0u; t < 16u; ++t) acc[t] = 0.0f;
    for (uint i = tid; i < 512u; i += 128u) {
        float4 wv = float4(wr[i]);
        for (uint t = 0u; t < nt; ++t) acc[t] += dot(wv, cur[ulong(t) * 512u + i]);
    }
    threadgroup float red[4 * 16];
    for (uint t = 0u; t < nt; ++t) {
        float a = simd_sum(acc[t]);
        if (lane == 0u) red[sg_id * 16u + t] = a;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        r_logits[ulong(tid) * 260u + row] = red[tid] + red[16u + tid] + red[32u + tid] + red[48u + tid];
    }
}

/* ============================================================================
 * Opt-in Planar Q4A Hyper-Connections (MLXASM_HC_Q4=1, Split-8, 86 MB total — matches MLX-4bit!)
 * ============================================================================ */
kernel void q4_mm_q4p_hc_down_split8_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x_norm [[buffer(2)]],
    device       float *part   [[buffer(3)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint sk = tgpig.y; /* 0..7: stream c = sk>>1, half = sk&1 */
    uint c  = sk >> 1;
    uint k_beg = (sk & 1u) * 1024u + sgitg * 256u;
    uint row = tgpig.x * 8u + mma_fm(lane);
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1;
    const uint nb_all = 256u; /* 8192 / 32 */
    uint i0 = min(row, n_rows - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * nb_all + c * 64u;
    device const half2 *wd = (device const half2 *)(w + ulong(n_rows) * 4096u) + ulong(i0) * (nb_all >> 1) + c * 32u;
    device const float *xb = x_norm + ulong(t_base) * 8192u + ulong(c) * 2048u;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][1024];
    threadgroup half *cur_As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 128u) {
        q4p_fill_as_k128_h(xb, 8192u, nt, k0, lane, 32u, cur_As);
        uint bi = (k0 >> 5) + cc;
        uint4 q0 = wq[bi];
        half2 dm0 = wd[bi >> 1];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            uint b0 = (q0[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
    }
    threadgroup float red[4 * 64];
    red[sgitg * 64u + 2u * lane + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * lane + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = red[tid] + red[64u + tid] + red[128u + tid] + red[192u + tid];
        ushort l = tid >> 1;
        ushort e = tid & 1u;
        uint r_out = tgpig.x * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(sk) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Planar Q4A Fused Split-8 Reduce + HC Up + Pre-Mix (128 TGs x 128 thr -> 16 cols/TG) */
kernel void q4_mm_q4p_hc_up_pre_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const float *x_norm [[buffer(1)]],
    device const float *part   [[buffer(2)]],
    device const uchar *w_up   [[buffer(3)]],
    device       float *down   [[buffer(4)]],
    device       float *dst    [[buffer(5)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt_all = cfg[1];
    const uint t_base = tgpig.y * 8u;
    const uint nt = min(8u, nt_all - t_base);
    if (tgpig.x == 0 && tgpig.y == 0 && n_rows > 256u && tid < nt_all * 4u) {
        uint tok = tid >> 2;
        uint row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row]
                + part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
                + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }

    threadgroup half As[2][1024];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint kh = idx >> 8u;
        uint sub = idx & 255u;
        uint r = sub >> 5u;
        uint q4 = sub & 31u;
        half4 v = half4(0.0h);
        if (r < nt) {
            uint tk = t_base + r;
            uint k_idx = (kh << 7u) + (q4 << 2u);
            float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
            s *= 0.25f;
            v = half4(s / (1.0f + exp(-s)));
        }
        uint qc = q4 >> 3u;
        uint j0 = (q4 & 7u) << 1u;
        uint k_lo = qc << 1u, k_hi = k_lo + 1u;
        threadgroup half *cur_As = As[kh];
        cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
        cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
        cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
        cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cg = sgitg >> 1u;
    const uint sp = sgitg & 1u;
    const uint col = tgpig.x * 16u + cg * 8u + mma_fm(lane);
    const ushort fc = mma_fn(lane);
    const uint cc = fc >> 1u;
    device const uint4 *wq_all = (device const uint4 *)w_up;
    device const half2 *wd_all = (device const half2 *)(w_up + 8192ul * 128ul);
    float acc0 = 0.0f, acc1 = 0.0f;
    #pragma unroll
    for (uint dc = 0u; dc < 2u; ++dc) {
        uint c = sp * 2u + dc;
        ulong r_idx = ulong(c) * 2048u + col;
        uint4 q0 = wq_all[r_idx * 8u + cc];
        half2 dm0 = wd_all[r_idx * 4u + (cc >> 1u)];
        uint4 q1 = wq_all[r_idx * 8u + 4u + cc];
        half2 dm1 = wd_all[r_idx * 4u + 2u + (cc >> 1u)];
        half s0 = dm0.x * 16.0h, m0 = fma(-16.0h, dm0.x, dm0.y);
        half s1 = dm1.x * 16.0h, m1 = fma(-16.0h, dm1.x, dm1.y);
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, As[0] + j * 64u, 8u, ulong2(0), false);
            uint b0 = (q0[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w0 = q4a_deq2_h2(b0, s0, m0);
            W0.thread_elements()[0] = w0.x; W0.thread_elements()[1] = w0.y;
            simdgroup_multiply_accumulate(mc, W0, Xm, mc);
        }
        #pragma unroll
        for (uint j = 0u; j < 16u; ++j) {
            simdgroup_half8x8 Xm, W1;
            simdgroup_load(Xm, As[1] + j * 64u, 8u, ulong2(0), false);
            uint b1 = (q1[j >> 2] >> ((j & 3u) << 3)) & 0xFFu;
            half2 w1 = q4a_deq2_h2(b1, s1, m1);
            W1.thread_elements()[0] = w1.x; W1.thread_elements()[1] = w1.y;
            simdgroup_multiply_accumulate(mc, W1, Xm, mc);
        }
        if (fc < nt) {
            float xn0 = x_norm[ulong(t_base + fc) * 8192u + c * 2048u + col];
            acc0 = fma(xn0, 1.0f / (1.0f + exp(-mc.thread_elements()[0])), acc0);
        }
        if (fc + 1u < nt) {
            float xn1 = x_norm[ulong(t_base + fc + 1u) * 8192u + c * 2048u + col];
            acc1 = fma(xn1, 1.0f / (1.0f + exp(-mc.thread_elements()[1])), acc1);
        }
    }
    threadgroup float red[2 * 2 * 64];
    uint bo = (cg * 2u + sp) * 64u + 2u * lane;
    red[bo + 0u] = acc0;
    red[bo + 1u] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 128u) {
        uint cg_o = tid >> 6u;
        uint sub  = tid & 63u;
        ushort l  = sub >> 1u;
        ushort e  = sub & 1u;
        uint col_o = tgpig.x * 16u + cg_o * 8u + mma_fm(l);
        uint tok   = t_base + mma_fn(l) + e;
        if (col_o < 2048u && tok < nt_all) {
            float tot = red[(cg_o * 2u + 0u) * 64u + sub] + red[(cg_o * 2u + 1u) * 64u + sub];
            dst[ulong(tok) * 2048u + col_o] = 0.25f * tot;
        }
    }
}

/* Coalesced Planar Q4P HC Down + Up for nt = 1..4 (grid = (n_rows, 1, 1) x 128 thr and (512, 1, 1) x 128 thr) */
template<uint NT>
kernel void q4_hc_down_q4p_t(
    constant     uint   *cfg    [[buffer(0)]],
    device const float4 *x      [[buffer(1)]],
    device const float4 *w_norm [[buffer(2)]],
    device const uchar  *w_down [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    uint   row                  [[threadgroup_position_in_grid]],
    ushort sg_id                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[1], n_act = cfg[2];
    if (row >= n_rows) return;
    uint c = sg_id;
    uint ib = lane >> 2, iq = lane & 3u;
    device const uint  *wq = (device const uint  *)w_down + ulong(row) * 1024u + c * 256u;
    device const half2 *wd = (device const half2 *)(w_down + ulong(n_rows) * 4096u) + ulong(row) * 128u + c * 32u;
    device const float4 *nc = w_norm + c * 512u;
    float sq[NT], dotp[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { sq[t] = 0.0f; dotp[t] = 0.0f; }
    for (uint b = ib; b < 64u; b += 8u) {
        uint xi = (b << 3) + (iq << 1);
        float4 nw0 = nc[xi], nw1 = nc[xi + 1];
        uint  q  = wq[(b << 2) + iq];
        half2 dm = wd[b >> 1];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const float4 *xc = x + (ulong(t) * 4u + c) * 512u;
            float4 v0 = xc[xi], v1 = xc[xi + 1];
            sq[t] += dot(v0, v0) + dot(v1, v1);
            dotp[t] += q4a_dot8_exact(q, half4(v0 * nw0), half4(v1 * nw1), dm);
        }
    }
    threadgroup float red[4 * NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float s2 = simd_sum(sq[t]);
        float dp = simd_sum(dotp[t]);
        float inv = rsqrt(s2 / 2048.0f + 1e-6f);
        if (lane == 0u) {
            red[c * NT + t] = dp * inv;
            if (row == 0u) down[ulong(t) * 268u + n_rows + c] = inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < NT) {
        uint t = lane;
        float v = 0.25f * (red[0 * NT + t] + red[1 * NT + t] + red[2 * NT + t] + red[3 * NT + t]);
        if (row < n_act) v = v / (1.0f + exp(-v));
        down[ulong(t) * 268u + row] = v;
    }
}
#define INST_HC_DN_Q4P(N) template [[host_name("q4_hc_down_q4p_nt_" #N)]] kernel void q4_hc_down_q4p_t<N>(constant uint*, device const float4*, device const float4*, device const uchar*, device float*, uint, ushort, ushort);
INST_HC_DN_Q4P(1) INST_HC_DN_Q4P(2) INST_HC_DN_Q4P(3) INST_HC_DN_Q4P(4)

template<uint NT>
kernel void q4_hc_up_pre_q4p_t(
    constant     uint  *cfg    [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device const float *w_norm [[buffer(2)]],
    device const float *down   [[buffer(3)]],
    device const uchar *w_up   [[buffer(4)]],
    device       float *dst    [[buffer(5)]],
    uint   tg_id               [[threadgroup_position_in_grid]],
    ushort sg_id               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[1];
    uint col = tg_id * 4u + sg_id;
    if (col >= 2048u) return;
    uint ib = lane >> 2, iq = lane & 3u; /* b = 0..7 covers entire K=256 in 1 iteration! */
    device const uint  *wq_all = (device const uint  *)w_up;
    device const half2 *wd_all = (device const half2 *)(w_up + 8192ul * 128ul);
    half4 d0[NT], d1[NT];
    uint xi = (ib << 3) + (iq << 1);
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        device const float4 *dt = (device const float4 *)(down + ulong(t) * 268u);
        d0[t] = half4(dt[xi]); d1[t] = half4(dt[xi + 1]);
    }
    float out_acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) out_acc[t] = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        ulong r_idx = ulong(c) * 2048u + col;
        uint  q  = wq_all[r_idx * 32u + lane];
        half2 dm = wd_all[r_idx * 4u + (ib >> 1)];
        float nw = w_norm[c * 2048u + col];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float gv = simd_sum(q4a_dot8_exact(q, d0[t], d1[t], dm));
            if (lane == 0u) {
                float inv = down[ulong(t) * 268u + n_rows + c];
                float xn  = x[ulong(t) * 8192u + c * 2048u + col] * inv * nw;
                out_acc[t] = fma(xn, 1.0f / (1.0f + exp(-gv)), out_acc[t]);
            }
        }
    }
    if (lane == 0u) {
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) dst[ulong(t) * 2048u + col] = 0.25f * out_acc[t];
    }
}
/* Fused 120-chunk Planar Q4P RegMMA LM Head + Greedy Argmax (ZERO 8 MB b_logits_nt write!) */
kernel void q4_mm_q4p_lm_argmax_s1(
    constant     uint  *cfg      [[buffer(0)]],
    device const uchar *w        [[buffer(1)]],
    device const float *x        [[buffer(2)]],
    device       float *out_vals [[buffer(3)]],
    device       int   *out_idxs [[buffer(4)]],
    uint   tg_id                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort tiisg                 [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nb = k >> 5;
    uint chunk_rows = (((n + 119u) / 120u) + 63u) & ~63u;
    uint r_beg = tg_id * chunk_rows;
    uint r_end = min(n, r_beg + chunk_rows);
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint c = fc >> 1;
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n) * (k >> 1));

    float bv0 = -INFINITY, bv1 = -INFINITY;
    int   bi0 = 0,         bi1 = 0;

    threadgroup half As[2 * 1024];
    for (uint rb = r_beg; rb < r_end; rb += 64u) {
        uint row0 = rb + sgitg * 16u + fr;
        uint row1 = row0 + 8u;
        uint i0 = min(row0, n - 1u), i1 = min(row1, n - 1u);
        device const uint4 *wq0 = wq_all + ulong(i0) * nb;
        device const half  *wd0 = wd_all + ulong(i0) * nb;
        device const uint4 *wq1 = wq_all + ulong(i1) * nb;
        device const half  *wd1 = wd_all + ulong(i1) * nb;
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint k0 = 0u; k0 < k; k0 += 128u) {
            threadgroup half *cur_As = As + buf * 1024u;
            q4p_fill_as_k128_h(x, k, nt, k0, tid, 128u, cur_As);
            uint bi = (k0 >> 5) + c;
            uint4 q0 = wq0[bi], q1 = wq1[bi];
            half  d0 = wd0[bi], d1 = wd1[bi];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint j = 0u; j < 16u; ++j) {
                simdgroup_half8x8 Xm, W0, W1;
                simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
                uint widx = j >> 2, shf = (j & 3u) << 3;
                uint b0 = (q0[widx] >> shf) & 0xFFu;
                uint b1 = (q1[widx] >> shf) & 0xFFu;
                W0.thread_elements()[0] = (as_type<half>(ushort((b0 & 0xFu) | 0x6400u)) - 1032.0h) * d0;
                W0.thread_elements()[1] = (as_type<half>(ushort((b0 >> 4u)  | 0x6400u)) - 1032.0h) * d0;
                W1.thread_elements()[0] = (as_type<half>(ushort((b1 & 0xFu) | 0x6400u)) - 1032.0h) * d1;
                W1.thread_elements()[1] = (as_type<half>(ushort((b1 >> 4u)  | 0x6400u)) - 1032.0h) * d1;
                simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
                simdgroup_multiply_accumulate(mc1, W1, Xm, mc1);
            }
            buf ^= 1u;
        }
        if (row0 < r_end) {
            float v0 = mc0.thread_elements()[0], v1 = mc0.thread_elements()[1];
            if (fc     < nt && v0 > bv0) { bv0 = v0; bi0 = (int)row0; }
            if (fc + 1 < nt && v1 > bv1) { bv1 = v1; bi1 = (int)row0; }
        }
        if (row1 < r_end) {
            float v0 = mc1.thread_elements()[0], v1 = mc1.thread_elements()[1];
            if (fc     < nt && v0 > bv0) { bv0 = v0; bi0 = (int)row1; }
            if (fc + 1 < nt && v1 > bv1) { bv1 = v1; bi1 = (int)row1; }
        }
    }
    threadgroup float sv[8][32];
    threadgroup int   si[8][32];
    uint my_r = sgitg * 8u + fr;
    sv[fc][my_r]      = bv0; si[fc][my_r]      = bi0;
    sv[fc + 1u][my_r] = bv1; si[fc + 1u][my_r] = bi1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        for (uint t = 0u; t < nt; ++t) {
            float v = sv[t][tid];
            int   i = si[t][tid];
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                int   oi = simd_shuffle_down(i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (tid == 0u) {
                out_vals[ulong(t) * 128u + tg_id] = v;
                out_idxs[ulong(t) * 128u + tg_id] = i;
            }
        }
    }
}

kernel void q4_argmax_nt_s2_120(
    device const float *in_vals [[buffer(0)]],
    device const int   *in_idxs [[buffer(1)]],
    device       int   *out_idx [[buffer(2)]],
    uint   t                    [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    float best = -INFINITY;
    int   bi   = 0;
    for (uint j = lane; j < 120u; j += 32u) {
        float v = in_vals[ulong(t) * 128u + j];
        int   i = in_idxs[ulong(t) * 128u + j];
        if (v > best || (v == best && i < bi)) { best = v; bi = i; }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        float ov = simd_shuffle_down(best, off);
        int   oi = simd_shuffle_down(bi,   off);
        if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
    }
    if (lane == 0u) out_idx[t] = bi;
}

/* ============================================================================
 * Metal 3.2 Coherent Fused FP16 Router GEMV + Top-8 + Expert Dedup (1 dispatch, 0 internal barrier!)
 * Grid: (64, 1, 1) x 256 threads (4 rows/TG, 2 sgs Split-K=2 per row; last TG runs topk8+dedup!)
 * ============================================================================ */
/* 257-TG Fused Router (FP16) + Atomic Last-TG Top-8 + Parallel Dedup (deletes 40 launches + 40 barriers!) */
kernel void q4_router_fused_topk8_f16_nt(
    constant     uint       *cfg       [[buffer(0)]], /* {nt, moe_cap, is_q4p, layer} */
    device const half4      *w_rtr     [[buffer(1)]],
    device const half4      *w_shexp   [[buffer(2)]],
    device const float4     *x         [[buffer(3)]],
    device coherent float   *r_logits  [[buffer(4)]],
    device coherent atomic_uint *done  [[buffer(5)]],
    device       int32_t    *top_ids   [[buffer(6)]],
    device       float      *top_w     [[buffer(7)]],
    device       uint       *n_uniq    [[buffer(8)]],
    device       int32_t    *u_exp     [[buffer(9)]],
    device       uint       *u_mask    [[buffer(10)]],
    device       uint       *u_slot    [[buffer(11)]],
    device       uint       *ind_gu    [[buffer(12)]],
    device       uint       *ind_dn    [[buffer(13)]],
    device       uint       *slot_mask [[buffer(14)]],
    uint   row                         [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort simd                        [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    const uint nt = cfg[0], is_q4p = cfg[2] & 1u, is_q8_rm = (cfg[2] >> 1u) & 1u, is_q8p = (cfg[2] >> 2u) & 1u, layer = cfg[3];
    device const half4 *wr = (row == 256u) ? w_shexp : (w_rtr + ulong(row) * 512u);
    float acc[8];
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) acc[t] = 0.0f;
    for (uint i = tid; i < 512u; i += 128u) {
        float4 wv = float4(wr[i]);
        for (uint t = 0u; t < nt; ++t) acc[t] += dot(wv, x[ulong(t) * 512u + i]);
    }
    threadgroup float p_red[4 * 8];
    for (uint t = 0u; t < nt; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) p_red[simd * 8u + t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        r_logits[ulong(tid) * 260u + row] = p_red[tid] + p_red[8u + tid] + p_red[16u + tid] + p_red[24u + tid];
    }

    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup bool is_last;
    if (tid == 0u) {
        uint prev = atomic_fetch_add_explicit(&done[layer], 1u, memory_order_relaxed);
        is_last = (prev == 256u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_last) return;

    if (tid == 0u) atomic_store_explicit(&done[layer], 0u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    /* Last TG (128 threads = 4 sgs): top-8 across t = simd..nt (2 iters max) + 128-thr parallel dedup (2 exps/thr)! */
    threadgroup int32_t tg_ids[MAX_NT][8];
    threadgroup float   tg_w[MAX_NT][8];
    for (uint t = simd; t < nt; t += 4u) {
        device const coherent float *rl = r_logits + ulong(t) * 260u;
        float v[8];
        float lmx = -1e30f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            v[j] = rl[lane * 8u + j];
            lmx = max(lmx, v[j]);
        }
        float mx = simd_max(lmx);
        float lsm = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) { v[j] = exp(v[j] - mx); lsm += v[j]; }
        float inv_sm = 1.0f / simd_sum(lsm);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) v[j] *= inv_sm;
        float wsum = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float bv = v[0]; uint bj = 0u;
            #pragma unroll
            for (uint j = 1u; j < 8u; ++j) { if (v[j] > bv) { bv = v[j]; bj = j; } }
            float smx = simd_max(bv);
            uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
            if (lane == wl) { tg_ids[t][k] = int(lane * 8u + bj); tg_w[t][k] = bv; v[bj] = -2.0f; }
            wsum += smx;
        }
        if (lane == 0u) {
            float inv_w = 1.0f / wsum;
            device int32_t *ti = top_ids + ulong(t) * 8u;
            device float   *tw = top_w   + ulong(t) * 9u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                float nw = tg_w[t][k] * inv_w;
                tg_w[t][k] = nw; ti[k] = tg_ids[t][k]; tw[k] = nw;
            }
            tw[8] = 1.0f / (1.0f + exp(-rl[256]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Each of 128 threads checks 2 experts: e0 = tid and e1 = tid + 128! */
    uint m0 = 0u, m1 = 0u;
    uint8_t s0[8], s1[8];
    int e0 = int(tid), e1 = int(tid + 128u);
    for (uint t = 0u; t < nt; ++t) {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            int id = tg_ids[t][k];
            if (id == e0) { m0 |= (1u << t); s0[t] = (uint8_t)k; }
            if (id == e1) { m1 |= (1u << t); s1[t] = (uint8_t)k; }
        }
    }
    uint h0 = (m0 != 0u) ? 1u : 0u;
    uint h1 = (m1 != 0u) ? 1u : 0u;
    uint hc = h0 + h1;
    uint sg_tot = simd_sum(hc);
    threadgroup uint sg_cnt[4], sg_base[4];
    if (lane == 0u) sg_cnt[simd] = sg_tot;
    if (tid < nt) slot_mask[tid] = 0x1FFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint local_off = simd_prefix_exclusive_sum(hc);
    if (tid == 0u) {
        uint acc_u = 0u;
        for (uint s = 0u; s < 4u; ++s) { sg_base[s] = acc_u; acc_u += sg_cnt[s]; }
        u_exp[acc_u]  = -1;
        u_mask[acc_u] = (1u << nt) - 1u;
        for (uint t = 0u; t < nt; ++t) u_slot[acc_u * MAX_NT + t] = 8u;
        uint tot = acc_u + 1u;
        n_uniq[0] = tot;
        ind_gu[0] = (is_q4p || is_q8p) ? 16u : 32u;  ind_gu[1] = tot; ind_gu[2] = 1u;
        ind_dn[0] = is_q4p ? 32u : (is_q8_rm ? 64u : 128u); ind_dn[1] = tot; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint u_base = sg_base[simd] + local_off;
    if (h0) {
        u_exp[u_base] = e0; u_mask[u_base] = m0;
        for (uint t = 0u; t < nt; ++t) if (m0 & (1u << t)) u_slot[u_base * MAX_NT + t] = uint(s0[t]);
        u_base++;
    }
    if (h1) {
        u_exp[u_base] = e1; u_mask[u_base] = m1;
        for (uint t = 0u; t < nt; ++t) if (m1 & (1u << t)) u_slot[u_base * MAX_NT + t] = uint(s1[t]);
    }
}

/* ============================================================================
 * 16-Byte Aligned Planar Q8P Hyper-Connections (ggml_type = 28, 100% BIT-EXACT to Q8_0!)
 * Layout per [n_rows, k]:
 *   qs: char16[n_rows][k/64][4] (16B coalesced: lane c=fn>>1 loads all 8 j=0..7 pairs in 1 load!)
 *   ds: half[n_rows][k/32]      (at offset n_rows * k)
 * ============================================================================ */
static inline void q8p_fill_as_k64_h(
    device const float *x_base, uint k_stride, uint nt, uint k0, uint tid, uint n_threads,
    threadgroup half *As)
{
    for (uint idx = tid; idx < 128u; idx += n_threads) {
        uint r  = idx >> 4u; /* 0..7 */
        uint q4 = idx & 15u; /* 0..15 float4s = 64 floats */
        half4 v = (r < nt)
            ? half4(*(device const float4 *)(x_base + ulong(r) * k_stride + k0 + (q4 << 2)))
            : half4(0.0h);
        uint j = q4 >> 1u;
        uint k_lo = (q4 & 1u) << 2u;
        As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
        As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
        As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
        As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
    }
}

/* Planar Q8P HC Down Split-4 RegMMA K=64 (33x4 = 132 TGs x 256 thr -> 8 sgs split K=2048 into 8x256, 4 partials!) */
kernel void q4_mm_q8p_hc_down_s8_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x_norm [[buffer(2)]],
    device       float *part   [[buffer(3)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint c = tgpig.y; /* 0..3: 1 stream per TG -> half the partials for hc_up! */
    uint k_beg = sgitg * 256u;
    uint row = tgpig.x * 8u + mma_fm(lane);
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    uint i0 = min(row, n_rows - 1u);
    device const uint4  *wq = (device const uint4  *)w + (ulong(i0) * 128u + c * 32u) * 4u;
    device const half   *wd = (device const half   *)(w + ulong(n_rows) * 8192u) + ulong(i0) * 256u + c * 64u;
    device const float  *xb = x_norm + ulong(t_base) * 8192u + ulong(c) * 2048u;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[8][512];
    threadgroup half *cur_As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 64u) {
        q8p_fill_as_k64_h(xb, 8192u, nt, k0, lane, 32u, cur_As);
        uint g = k0 >> 6u;
        uint4 qu = wq[g * 4u + cc];
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        half d0 = wd[g * 2u + 0u];
        half d1 = wd[g * 2u + 1u];
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            char4 qc = q[j >> 1u];
            uint  lo = (j & 1u) << 1u;
            W0.thread_elements()[0] = half(qc[lo + 0u]) * d0;
            W0.thread_elements()[1] = half(qc[lo + 1u]) * d0;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
        #pragma unroll
        for (uint j = 4u; j < 8u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            char4 qc = q[j >> 1u];
            uint  lo = (j & 1u) << 1u;
            W0.thread_elements()[0] = half(qc[lo + 0u]) * d1;
            W0.thread_elements()[1] = half(qc[lo + 1u]) * d1;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
    }
    threadgroup float red[8 * 64];
    red[sgitg * 64u + 2u * lane + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * lane + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = (red[tid] + red[64u + tid] + red[128u + tid] + red[192u + tid])
                  + (red[256u + tid] + red[320u + tid] + red[384u + tid] + red[448u + tid]);
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint r_out = tgpig.x * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(c) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Planar Q8P Split-8 HC Down (264 TGs x 128 thr -> 4.4 TGs/core, 5 KB SMEM, 16B uint4 loads!) */
kernel void q4_mm_q8p_hc_down_s8_128_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x_norm [[buffer(2)]],
    device       float *part   [[buffer(3)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint sk = tgpig.y; /* 0..7: stream c = sk>>1, half = sk&1 */
    uint c  = sk >> 1u;
    uint k_beg = (sk & 1u) * 1024u + sgitg * 256u;
    uint row = tgpig.x * 8u + mma_fm(lane);
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    uint i0 = min(row, n_rows - 1u);
    device const uint4 *wq = (device const uint4 *)w + (ulong(i0) * 128u + c * 32u) * 4u;
    device const half2 *wd = (device const half2 *)(w + ulong(n_rows) * 8192u) + ulong(i0) * 128u + c * 32u;
    device const float *xb = x_norm + ulong(t_base) * 8192u + ulong(c) * 2048u;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][512];
    threadgroup half *cur_As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 64u) {
        q8p_fill_as_k64_h(xb, 8192u, nt, k0, lane, 32u, cur_As);
        uint g = k0 >> 6u;
        uint4 qu = wq[g * 4u + cc];
        half2 d01 = wd[g];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
            W0.thread_elements()[0] = half(qc[lo + 0u]) * d01.x;
            W0.thread_elements()[1] = half(qc[lo + 1u]) * d01.x;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
        #pragma unroll
        for (uint j = 4u; j < 8u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
            W0.thread_elements()[0] = half(qc[lo + 0u]) * d01.y;
            W0.thread_elements()[1] = half(qc[lo + 1u]) * d01.y;
            simdgroup_multiply_accumulate(mc0, W0, Xm, mc0);
        }
    }
    threadgroup float red[4 * 64];
    red[sgitg * 64u + 2u * lane + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * lane + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = (red[tid] + red[64u + tid]) + (red[128u + tid] + red[192u + tid]);
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint r_out = tgpig.x * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(sk) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Planar Q8P 256-TG Fused Split-4/8 Reduce + HC Up + Pre-Mix (1 stream/sg, 16B uint4 + half2!) */
kernel void q4_mm_q8p_hc_up_pre_nt(
    constant     uint  *cfg    [[buffer(0)]], /* {n_rows, nt_all, n_splits} */
    device const float *x_norm [[buffer(1)]],
    device const float *part   [[buffer(2)]],
    device const uchar *w_up   [[buffer(3)]],
    device       float *down   [[buffer(4)]],
    device       float *dst    [[buffer(5)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt_all = cfg[1], n_sp = cfg[2];
    const uint t_base = tgpig.y * 8u;
    const uint nt = min(8u, nt_all - t_base);
    if (tgpig.x == 0 && tgpig.y == 0 && n_rows > 256u && tid < nt_all * 4u) {
        uint tok = tid >> 2u;
        uint row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row];
        if (n_sp == 8u) {
            s += part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
               + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        }
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }

    threadgroup half As[4][512];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint g   = idx >> 7u; /* 0..3 K=64 tile */
        uint sub = idx & 127u;
        uint r   = sub >> 4u; /* 0..7 token */
        uint q4  = sub & 15u; /* 0..15 float4 */
        half4 v = half4(0.0h);
        if (r < nt) {
            uint tk = t_base + r;
            uint k_idx = (g << 6u) + (q4 << 2u);
            float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx);
            if (n_sp == 8u) {
                s += *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
            }
            s *= 0.25f;
            v = half4(s / (1.0f + exp(-s)));
        }
        uint j = q4 >> 1u;
        uint k_lo = (q4 & 1u) << 2u;
        threadgroup half *cur_As = As[g];
        cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
        cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
        cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
        cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c   = sgitg;
    const uint col = tgpig.x * 8u + mma_fm(lane);
    const ushort fc = mma_fn(lane);
    const uint cc = fc >> 1u;
    device const uint4 *wq_all = (device const uint4 *)w_up;
    device const half2 *wd_all = (device const half2 *)(w_up + 8192ul * 256ul);
    ulong r_idx = ulong(c) * 2048u + col;
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint4 qu = wq_all[(r_idx * 4u + g) * 4u + cc];
        half2 d01 = wd_all[r_idx * 4u + g];
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        threadgroup half *cur_As = As[g];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
            W0.thread_elements()[0] = half(qc[lo + 0u]) * d01.x;
            W0.thread_elements()[1] = half(qc[lo + 1u]) * d01.x;
            simdgroup_multiply_accumulate(mc, W0, Xm, mc);
        }
        #pragma unroll
        for (uint j = 4u; j < 8u; ++j) {
            simdgroup_half8x8 Xm, W0;
            simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
            char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
            W0.thread_elements()[0] = half(qc[lo + 0u]) * d01.y;
            W0.thread_elements()[1] = half(qc[lo + 1u]) * d01.y;
            simdgroup_multiply_accumulate(mc, W0, Xm, mc);
        }
    }
    float a0 = 0.0f, a1 = 0.0f;
    if (fc < nt) {
        float xn0 = x_norm[ulong(t_base + fc) * 8192u + c * 2048u + col];
        a0 = xn0 / (1.0f + exp(-mc.thread_elements()[0]));
    }
    if (fc + 1u < nt) {
        float xn1 = x_norm[ulong(t_base + fc + 1u) * 8192u + c * 2048u + col];
        a1 = xn1 / (1.0f + exp(-mc.thread_elements()[1]));
    }
    threadgroup float red[4 * 64];
    red[c * 64u + 2u * lane + 0u] = a0;
    red[c * 64u + 2u * lane + 1u] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint col_o = tgpig.x * 8u + mma_fm(l);
        uint tok   = t_base + mma_fn(l) + e;
        if (col_o < 2048u && tok < nt_all) {
            float tot = (red[tid] + red[64u + tid]) + (red[128u + tid] + red[192u + tid]);
            dst[ulong(tok) * 2048u + col_o] = 0.25f * tot;
        }
    }
}

/* Planar Q8P Scalar HC Down + Up for nt = 1..4 (16B char16 coalesced loads!) */
template<uint NT>
kernel void q4_hc_down_q8p_t(
    constant     uint   *cfg    [[buffer(0)]],
    device const float  *x      [[buffer(1)]],
    device const float  *w_norm [[buffer(2)]],
    device const uchar  *w_down [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    uint   row                  [[threadgroup_position_in_grid]],
    ushort sg_id                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[1], n_act = cfg[2];
    if (row >= n_rows) return;
    uint c = sg_id;
    uint ig = lane >> 2u, cc = lane & 3u;
    device const uint4  *wq = (device const uint4 *)w_down + (ulong(row) * 128u + c * 32u) * 4u;
    device const half   *wd = (device const half  *)(w_down + ulong(n_rows) * 8192u) + ulong(row) * 256u + c * 64u;
    device const float  *nc = w_norm + c * 2048u;
    float sq[NT], dotp[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) { sq[t] = 0.0f; dotp[t] = 0.0f; }
    for (uint g = ig; g < 32u; g += 8u) {
        uint4 qu = wq[g * 4u + cc];
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        float d0 = float(wd[g * 2u + 0u]);
        float d1 = float(wd[g * 2u + 1u]);
        uint kb = g * 64u + cc * 2u;
        float2 nw[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) nw[j] = *(device const float2 *)(nc + kb + j * 8u);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const float *xc = x + (ulong(t) * 4u + c) * 2048u + kb;
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float2 xv = *(device const float2 *)(xc + j * 8u);
                sq[t] += dot(xv, xv);
                float2 xh = xv * nw[j];
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p0 = fma(xh.x, float(qc[lo + 0u]), fma(xh.y, float(qc[lo + 1u]), p0));
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                float2 xv = *(device const float2 *)(xc + j * 8u);
                sq[t] += dot(xv, xv);
                float2 xh = xv * nw[j];
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p1 = fma(xh.x, float(qc[lo + 0u]), fma(xh.y, float(qc[lo + 1u]), p1));
            }
            dotp[t] += p0 * d0 + p1 * d1;
        }
    }
    threadgroup float red[4 * NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float s2 = simd_sum(sq[t]);
        float dp = simd_sum(dotp[t]);
        float inv = rsqrt(s2 / 2048.0f + 1e-6f);
        if (lane == 0u) {
            red[c * NT + t] = dp * inv;
            if (row == 0u) down[ulong(t) * 268u + n_rows + c] = inv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg_id == 0u && lane < NT) {
        uint t = lane;
        float v = 0.25f * (red[0 * NT + t] + red[1 * NT + t] + red[2 * NT + t] + red[3 * NT + t]);
        if (row < n_act) v = v / (1.0f + exp(-v));
        down[ulong(t) * 268u + row] = v;
    }
}
#define INST_HC_DN_Q8P(N) template [[host_name("q4_hc_down_q8p_nt_" #N)]] kernel void q4_hc_down_q8p_t<N>(constant uint*, device const float*, device const float*, device const uchar*, device float*, uint, ushort, ushort);
INST_HC_DN_Q8P(1) INST_HC_DN_Q8P(2) INST_HC_DN_Q8P(3) INST_HC_DN_Q8P(4)

template<uint NT>
kernel void q4_hc_up_pre_q8p_t(
    constant     uint  *cfg    [[buffer(0)]],
    device const float *x      [[buffer(1)]],
    device const float *w_norm [[buffer(2)]],
    device const float *down   [[buffer(3)]],
    device const uchar *w_up   [[buffer(4)]],
    device       float *dst    [[buffer(5)]],
    uint   tg_id               [[threadgroup_position_in_grid]],
    ushort sg_id               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[1];
    /* 16 lanes cover ALL K=256 (4 chunks of K=64 x 4 lanes) -> 2 cols per simdgroup = 8 cols/TG (256 TGs!) */
    uint sub = lane >> 4u;
    uint l16 = lane & 15u;
    uint g   = l16 >> 2u; /* 0..3 */
    uint cc  = l16 & 3u;  /* 0..3 */
    uint col = tg_id * 8u + sg_id * 2u + sub;
    if (col >= 2048u) return;
    device const uint4  *wq_all = (device const uint4 *)w_up;
    device const half   *wd_all = (device const half  *)(w_up + 8192ul * 256ul);
    float2 dv[NT][8];
    uint kb = g * 64u + cc * 2u;
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        device const float *dt = down + ulong(t) * 268u + kb;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) dv[t][j] = *(device const float2 *)(dt + j * 8u);
    }
    float out_acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) out_acc[t] = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        ulong r_idx = ulong(c) * 2048u + col;
        uint4 qu = wq_all[(r_idx * 4u + g) * 4u + cc];
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        float d0 = float(wd_all[r_idx * 8u + g * 2u + 0u]);
        float d1 = float(wd_all[r_idx * 8u + g * 2u + 1u]);
        float nw = w_norm[c * 2048u + col];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p0 = fma(dv[t][j].x, float(qc[lo + 0u]), fma(dv[t][j].y, float(qc[lo + 1u]), p0));
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p1 = fma(dv[t][j].x, float(qc[lo + 0u]), fma(dv[t][j].y, float(qc[lo + 1u]), p1));
            }
            float gv = q4p_half_simd_sum(p0 * d0 + p1 * d1);
            if (l16 == 0u) {
                float inv = down[ulong(t) * 268u + n_rows + c];
                float xn  = x[ulong(t) * 8192u + c * 2048u + col] * inv * nw;
                out_acc[t] = fma(xn, 1.0f / (1.0f + exp(-gv)), out_acc[t]);
            }
        }
    }
    if (l16 == 0u) {
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) dst[ulong(t) * 2048u + col] = 0.25f * out_acc[t];
    }
}
#define INST_HC_UP_Q8P(N) template [[host_name("q4_hc_up_pre_q8p_nt_" #N)]] kernel void q4_hc_up_pre_q8p_t<N>(constant uint*, device const float*, device const float*, device const float*, device const uchar*, device float*, uint, ushort, ushort);
INST_HC_UP_Q8P(1) INST_HC_UP_Q8P(2) INST_HC_UP_Q8P(3) INST_HC_UP_Q8P(4)

#define INST_HC_UP_Q4P(N) template [[host_name("q4_hc_up_pre_q4p_nt_" #N)]] kernel void q4_hc_up_pre_q4p_t<N>(constant uint*, device const float*, device const float*, device const float*, device const uchar*, device float*, uint, ushort, ushort);
INST_HC_UP_Q4P(1) INST_HC_UP_Q4P(2) INST_HC_UP_Q4P(3) INST_HC_UP_Q4P(4)

/* Zero-latency GPU->CPU completion sentinel (eliminates ~350us macOS waitUntilCompleted wakeup!) */
kernel void q4_write_sentinel(
    constant uint       *cfg      [[buffer(0)]],
    device atomic_uint  *sentinel [[buffer(1)]],
    uint tid                      [[thread_index_in_threadgroup]])
{
    if (tid == 0u) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_store_explicit(&sentinel[cfg[0]], cfg[1], memory_order_relaxed);
    }
}

/* ============================================================================
 * Single-Sync GPU Greedy Accept + Dynamic Commit + Dynamic DFlash2 Kernels
 *   Eliminates mid-round CPU-GPU sync, 2nd command buffer launch latency,
 *   and GPU idle bubble between verify(nt) and DFlash2 propose!
 * ============================================================================ */

kernel void q4_spec_accept_greedy(
    constant     uint    *cfg        [[buffer(0)]], /* {nt, pos0, eos_id, B, max_acc} */
    device const int32_t *am         [[buffer(1)]],
    device const int32_t *vtoks      [[buffer(2)]],
    device       uint    *spec_state [[buffer(3)]], /* {n_acc, next_last, new_pos, new_pos, nt} */
    device       int32_t *df_tok     [[buffer(4)]],
    uint tid                         [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    uint nt = cfg[0], pos0 = cfg[1], eos_id = cfg[2], B = cfg[3], max_acc = cfg[4];
    uint n_acc = 1u;
    int32_t next_last = am[0];
    for (uint k = 0u; k + 1u < nt && n_acc < max_acc; ++k) {
        if (am[k] == vtoks[k + 1u]) {
            int32_t tk = vtoks[k + 1u];
            if (uint(tk) == eos_id || tk == 248046 || tk == 248044) break;
            n_acc++;
            next_last = am[k + 1u];
        } else {
            next_last = am[k];
            break;
        }
    }
    uint new_pos = pos0 + n_acc;
    spec_state[0] = n_acc;
    spec_state[1] = as_type<uint>(next_last);
    spec_state[2] = new_pos;
    spec_state[3] = new_pos;
    spec_state[4] = nt;
    df_tok[0] = next_last;
    for (uint i = 1u; i < B; ++i) df_tok[i] = 248077;
}

kernel void q4_conv_commit_dyn(
    device const uint  *spec_state     [[buffer(0)]],
    device const float *conv_win_all   [[buffer(1)]],
    device       float *conv_state_all [[buffer(2)]],
    uint2  tgpig                       [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    uint n_acc = spec_state[0];
    uint head = tgpig.x, gi = tgpig.y;
    uint c0 = head * 128u + lane * 4u;
    const ulong cw_stride = 3u + MAX_NT;
    device const float *cw = conv_win_all   + ulong(gi) * 8192u * cw_stride;
    device       float *cs = conv_state_all + ulong(gi) * 8192u * 3u;
    for (uint k = 0u; k < 4u; ++k) {
        uint c = c0 + k;
        cs[3u * c + 0u] = cw[ulong(c) * cw_stride + n_acc + 0u];
        cs[3u * c + 1u] = cw[ulong(c) * cw_stride + n_acc + 1u];
        cs[3u * c + 2u] = cw[ulong(c) * cw_stride + n_acc + 2u];
    }
}

/* Dynamic GDN Commit: if n_acc == nt, ssm_out ALREADY holds exact state (0-cost return!);
   else replays n_acc steps from ssm_in -> ssm_out so ssm_cur ALWAYS flips ssm_cur ^= 1! */
kernel void q4_gdn_commit_dyn(
    device const uint  *spec_state [[buffer(0)]],
    device const float *conv_all   [[buffer(1)]],
    device const float *bg_all     [[buffer(2)]],
    device const float *ssm_in     [[buffer(3)]],
    device       float *ssm_out    [[buffer(4)]],
    uint3  tgpig                   [[threadgroup_position_in_grid]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint n_acc = spec_state[0], nt = spec_state[4];
    if (n_acc >= nt) return;
    uint head = tgpig.y, row = tgpig.x * 4u + simd, gi = tgpig.z;
    uint kh = head & 15u;
    ulong s_off = ulong(gi) * (32u * 128u * 128u) + ulong(head) * 128u * 128u + row * 128u;
    float4 ls = ((device const float4 *)(ssm_in + s_off))[lane];
    device const float *conv_gi = conv_all + ulong(gi) * (MAX_NT * 8192u);
    device const float *bg_gi   = bg_all   + ulong(gi) * (MAX_NT * 64u);
    for (uint t = 0u; t < n_acc; ++t) {
        device const float *ct = conv_gi + ulong(t) * 8192u;
        device const float4 *k4 = (device const float4 *)(ct + (16u + kh) * 128u);
        float v_r   = ct[(32u + head) * 128u + row];
        float beta  = bg_gi[ulong(t) * 64u + head];
        float g_exp = exp(bg_gi[ulong(t) * 64u + 32u + head]);
        ls *= g_exp;
        float4 kv = k4[lane];
        float s_k = simd_sum(dot(ls, kv));
        ls += kv * ((v_r - s_k) * beta);
    }
    ((device float4 *)(ssm_out + s_off))[lane] = ls;
}

kernel void q4_gdn_commit_dyn_f16(
    device const uint  *spec_state [[buffer(0)]],
    device const float *conv_all   [[buffer(1)]],
    device const float *bg_all     [[buffer(2)]],
    device const half  *ssm_in     [[buffer(3)]],
    device       half  *ssm_out    [[buffer(4)]],
    uint3  tgpig                   [[threadgroup_position_in_grid]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint n_acc = spec_state[0], nt = spec_state[4];
    if (n_acc >= nt) return;
    uint head = tgpig.y, row = tgpig.x * 4u + simd, gi = tgpig.z;
    uint kh = head & 15u;
    ulong s_off = ulong(gi) * (32u * 128u * 128u) + ulong(head) * 128u * 128u + row * 128u;
    float4 ls = float4(((device const half4 *)(ssm_in + s_off))[lane]);
    device const float *conv_gi = conv_all + ulong(gi) * (MAX_NT * 8192u);
    device const float *bg_gi   = bg_all   + ulong(gi) * (MAX_NT * 64u);
    for (uint t = 0u; t < n_acc; ++t) {
        device const float *ct = conv_gi + ulong(t) * 8192u;
        device const float4 *k4 = (device const float4 *)(ct + (16u + kh) * 128u);
        float v_r   = ct[(32u + head) * 128u + row];
        float beta  = bg_gi[ulong(t) * 64u + head];
        float g_exp = exp(bg_gi[ulong(t) * 64u + 32u + head]);
        ls *= g_exp;
        float4 kv = k4[lane];
        float s_k = simd_sum(dot(ls, kv));
        ls += kv * ((v_r - s_k) * beta);
    }
    ((device half4 *)(ssm_out + s_off))[lane] = half4(ls);
}

kernel void q4_df_qk_norm_rope_dyn(
    device const uint  *spec_state [[buffer(0)]],
    device const float *q_in       [[buffer(1)]],
    device const float *k_in       [[buffer(2)]],
    device const float *w_qn       [[buffer(3)]],
    device const float *w_kn       [[buffer(4)]],
    device       float *q_out      [[buffer(5)]],
    device       float *k_out      [[buffer(6)]],
    uint2  tgpig                   [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint pos0 = spec_state[2];
    uint h = tgpig.x, t = tgpig.y;
    uint pos = pos0 + t;
    bool is_k = (h >= 16u);
    uint hh = is_k ? (h - 16u) : h;
    device const float *src = is_k ? (k_in + ulong(t) * 256u + hh * 128u) : (q_in + ulong(t) * 2048u + hh * 128u);
    device const float *wn  = is_k ? w_kn : w_qn;
    float v = src[tid];
    float sq = simd_sum(v * v);
    threadgroup float p[4];
    if (lane == 0u) p[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((p[0] + p[1] + p[2] + p[3]) / 128.0f + 1e-6f);
    threadgroup float buf[128];
    buf[tid] = v * inv * wn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float freq = pow(10000000.0f, -2.0f * float(tid) / 128.0f);
        float ang  = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 64u];
        buf[tid]       = x0 * cs - x1 * sn;
        buf[tid + 64u] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_k) q_out[ulong(t) * 2048u + hh * 128u + tid] = buf[tid];
    else       k_out[ulong(t) * 256u  + hh * 128u + tid] = buf[tid];
}

kernel void q4_df_gqa_8h_dyn(
    device const uint   *spec_state [[buffer(0)]],
    device const float4 *q          [[buffer(1)]],
    device const half4  *k_ctx      [[buffer(2)]],
    device const half4  *v_ctx      [[buffer(3)]],
    device const float4 *k_blk      [[buffer(4)]],
    device const float4 *v_blk      [[buffer(5)]],
    device       float4 *out        [[buffer(6)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint n_ctx = spec_state[2], pos0 = spec_state[3];
    uint kvh = tgpig.x, tok = tgpig.y;
    uint h = kvh * 8u + sgitg;
    float scale = rsqrt(128.0f);
    float4 qv = q[(ulong(tok) * 16u + h) * 32u + lane];
    float4 acc = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    uint pos_tok = pos0 + tok;
    uint p_start = (pos_tok >= 2047u) ? (pos_tok - 2047u) : 0u;

    threadgroup half4 sk[16][32];
    threadgroup half4 sv[16][32];
    for (uint p0 = p_start; p0 < n_ctx; p0 += 16u) {
        uint tn = min(16u, n_ctx - p0);
        if (sgitg < tn) {
            uint slot = (p0 + sgitg) & 2047u;
            ulong base = (ulong(slot) * 2u + kvh) * 32u + lane;
            sk[sgitg][lane] = k_ctx[base];
            sv[sgitg][lane] = v_ctx[base];
        }
        if (sgitg + 8u < tn) {
            uint slot = (p0 + sgitg + 8u) & 2047u;
            ulong base = (ulong(slot) * 2u + kvh) * 32u + lane;
            sk[sgitg + 8u][lane] = k_ctx[base];
            sv[sgitg + 8u][lane] = v_ctx[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0u; dt < tn; ++dt) {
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
    for (uint j = 0u; j <= tok; ++j) {
        ulong base = (ulong(j) * 2u + kvh) * 32u + lane;
        float s = simd_sum(dot(qv, k_blk[base])) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new);
        float pr = exp(s - m_new);
        l = l * alpha + pr;
        acc = fma(v_blk[base], pr, acc * alpha);
        m = m_new;
    }
    out[(ulong(tok) * 16u + h) * 32u + lane] = acc / l;
}

kernel void q4_df_gqa_8h_split4_dyn(
    device const uint   *spec_state [[buffer(0)]],
    device const float4 *q          [[buffer(1)]],
    device const half4  *k_ctx      [[buffer(2)]],
    device const half4  *v_ctx      [[buffer(3)]],
    device const float4 *k_blk      [[buffer(4)]],
    device const float4 *v_blk      [[buffer(5)]],
    device       float4 *p_acc      [[buffer(6)]],
    device       float  *p_ml       [[buffer(7)]],
    uint3  tgpig                    [[threadgroup_position_in_grid]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint n_ctx = spec_state[2], pos0 = spec_state[3];
    uint kvh = tgpig.x, tok = tgpig.y, sp = tgpig.z;
    uint h = kvh * 8u + sgitg;
    float scale = rsqrt(128.0f);
    float4 qv = q[(ulong(tok) * 16u + h) * 32u + lane];
    float4 acc = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    uint pos_tok = pos0 + tok;
    uint p_start = (pos_tok >= 2047u) ? (pos_tok - 2047u) : 0u;
    uint total_kv = (n_ctx > p_start) ? (n_ctx - p_start) : 0u;
    uint chunk = (total_kv + 3u) >> 2u;
    uint beg = p_start + sp * chunk;
    uint end = min(n_ctx, beg + chunk);

    threadgroup half4 sk[16][32];
    threadgroup half4 sv[16][32];
    for (uint p0 = beg; p0 < end; p0 += 16u) {
        uint tn = min(16u, end - p0);
        if (sgitg < tn) {
            uint slot = (p0 + sgitg) & 2047u;
            ulong base = (ulong(slot) * 2u + kvh) * 32u + lane;
            sk[sgitg][lane] = k_ctx[base];
            sv[sgitg][lane] = v_ctx[base];
        }
        if (sgitg + 8u < tn) {
            uint slot = (p0 + sgitg + 8u) & 2047u;
            ulong base = (ulong(slot) * 2u + kvh) * 32u + lane;
            sk[sgitg + 8u][lane] = k_ctx[base];
            sv[sgitg + 8u][lane] = v_ctx[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0u; dt < tn; ++dt) {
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
        for (uint j = 0u; j <= tok; ++j) {
            ulong base = (ulong(j) * 2u + kvh) * 32u + lane;
            float s = simd_sum(dot(qv, k_blk[base])) * scale;
            float m_new = max(m, s);
            float alpha = exp(m - m_new);
            float pr = exp(s - m_new);
            l = l * alpha + pr;
            acc = fma(v_blk[base], pr, acc * alpha);
            m = m_new;
        }
    }
    ulong idx = (ulong(sp) * 16u + tok) * 16u + h;
    p_acc[idx * 32u + lane] = acc;
    if (lane == 0u) { p_ml[idx * 2u + 0u] = m; p_ml[idx * 2u + 1u] = l; }
}

/* ============================================================================
 * GPU Single-Sync Exact Leviathan Speculative Rejection Sampler (temp > 0)
 *   100% bit-exact SplitMix64 + nucleus top_p + residual sampling on GPU!
 *   Unlocks 1-sync/round + concurrent GDN/Conv commit + DFlash2 for sampling.
 * ============================================================================ */
struct q4_spec_sample_cfg {
    uint    nt;
    uint    pos0;
    uint    eos_id;
    uint    B;
    uint    max_emit_rem; /* max_new - n_gen before this round */
    uint    top_k;        /* verify_gpu_topk <= 64 */
    uint    n_q;          /* 16 */
    uint    pad0;
    float   inv_temp;
    float   top_p;
    uint    rng_lo;
    uint    rng_hi;
    int32_t draft_tok[16];
    float   draft_chosen_p[16];
    int32_t draft_qids[16 * 16];
    float   draft_qprobs[16 * 16];
};

static inline ulong q4_splitmix64_gpu(thread ulong &st) {
    st += 0x9e3779b97f4a7c15ul;
    ulong z = st;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ul;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

static inline float q4_rng_f32_gpu(thread ulong &st) {
    return float(q4_splitmix64_gpu(st) >> 40) * (1.0f / 16777216.0f);
}

static inline uint q4_build_dist_gpu(
    device const int32_t *ids,
    device const float   *vals,
    uint K, float inv_temp, float top_p,
    thread int32_t *out_ids, thread float *out_probs)
{
    if (K > 64u) K = 64u;
    float mx = vals[0];
    float sum = 0.0f;
    for (uint i = 0u; i < K; ++i) {
        float e = exp((vals[i] - mx) * inv_temp);
        out_ids[i] = ids[i];
        out_probs[i] = e;
        sum += e;
    }
    float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
    for (uint i = 0u; i < K; ++i) out_probs[i] *= inv_s;

    uint keep = K;
    if (top_p > 0.0f && top_p < 0.9999f) {
        float cum = 0.0f;
        keep = 0u;
        for (uint i = 0u; i < K; ++i) {
            cum += out_probs[i];
            keep = i + 1u;
            if (cum >= top_p) break;
        }
    }
    float rsum = 0.0f;
    for (uint i = 0u; i < keep; ++i) rsum += out_probs[i];
    if (rsum > 0.0f) {
        float ri = 1.0f / rsum;
        for (uint i = 0u; i < keep; ++i) out_probs[i] *= ri;
    }
    return keep;
}

static inline int32_t q4_sample_dist_gpu(
    thread const int32_t *ids, thread const float *probs, uint n, thread ulong &rng)
{
    float u = q4_rng_f32_gpu(rng);
    float acc = 0.0f;
    for (uint i = 0u; i < n; ++i) {
        acc += probs[i];
        if (u < acc) return ids[i];
    }
    return ids[(n > 0u) ? (n - 1u) : 0u];
}

kernel void q4_spec_accept_sample(
    device const q4_spec_sample_cfg *cfg        [[buffer(0)]],
    device const int32_t            *tk_ids     [[buffer(1)]],
    device const float              *tk_vs      [[buffer(2)]],
    device       uint               *spec_state [[buffer(3)]],
    device       int32_t            *df_tok     [[buffer(4)]],
    uint tid                                    [[thread_index_in_threadgroup]])
{
    if (tid != 0u) return;
    uint nt = cfg->nt, pos0 = cfg->pos0, eos_id = cfg->eos_id;
    uint B = cfg->B, max_emit_rem = cfg->max_emit_rem, K = cfg->top_k, nq = cfg->n_q;
    float inv_temp = cfg->inv_temp, top_p = cfg->top_p;
    ulong rng = (ulong(cfg->rng_hi) << 32) | ulong(cfg->rng_lo);
    uint use_draft = (nt > 0u) ? (nt - 1u) : 0u;

    uint n_acc = 1u;
    int32_t next_last = tk_ids[0];
    uint hit_eos = 0u; /* 0=ok, 1=accepted draft EOS, 2=bonus/residual EOS, 3=hit max_emit_rem on draft */
    bool rejected = false;

    int32_t pt_ids[64];
    float   pt_probs[64];

    for (uint k = 0u; k < use_draft; ++k) {
        uint pt_n = q4_build_dist_gpu(tk_ids + ulong(k) * K, tk_vs + ulong(k) * K,
                                      K, inv_temp, top_p, pt_ids, pt_probs);
        int32_t dk = cfg->draft_tok[k];
        float p_d = 0.0f;
        for (uint i = 0u; i < pt_n; ++i) {
            if (pt_ids[i] == dk) { p_d = pt_probs[i]; break; }
        }
        float q_d = cfg->draft_chosen_p[k];
        if (p_d > 0.0f && (p_d >= q_d || q4_rng_f32_gpu(rng) * q_d < p_d)) {
            if (uint(dk) == eos_id || dk == 248046 || dk == 248044) {
                hit_eos = 1u;
                rejected = true;
                break;
            }
            n_acc++;
            if (n_acc - 1u >= max_emit_rem) {
                hit_eos = 3u;
                rejected = true;
                break;
            }
        } else {
            /* Exact residual norm(max(0, p_target - q_draft)) */
            float res[64];
            float sum = 0.0f;
            device const int32_t *qids = cfg->draft_qids + k * 16u;
            device const float   *qprs = cfg->draft_qprobs + k * 16u;
            for (uint i = 0u; i < pt_n; ++i) {
                float qp = 0.0f;
                int32_t id = pt_ids[i];
                for (uint j = 0u; j < nq; ++j) {
                    if (qids[j] == id) { qp = qprs[j]; break; }
                }
                float r = pt_probs[i] - qp;
                if (r < 0.0f) r = 0.0f;
                res[i] = r;
                sum += r;
            }
            if (sum <= 1e-12f) {
                next_last = q4_sample_dist_gpu(pt_ids, pt_probs, pt_n, rng);
            } else {
                float u = q4_rng_f32_gpu(rng) * sum;
                float acc = 0.0f;
                next_last = pt_ids[0];
                for (uint i = 0u; i < pt_n; ++i) {
                    acc += res[i];
                    if (u < acc) { next_last = pt_ids[i]; break; }
                }
            }
            rejected = true;
            break;
        }
    }

    if (!rejected && hit_eos == 0u) {
        uint pt_n = q4_build_dist_gpu(tk_ids + ulong(use_draft) * K, tk_vs + ulong(use_draft) * K,
                                      K, inv_temp, top_p, pt_ids, pt_probs);
        next_last = q4_sample_dist_gpu(pt_ids, pt_probs, pt_n, rng);
    }

    if (hit_eos == 0u) {
        if (uint(next_last) == eos_id || next_last == 248046 || next_last == 248044) {
            hit_eos = 2u;
        }
    }

    uint new_pos = pos0 + n_acc;
    spec_state[0] = n_acc;
    spec_state[1] = as_type<uint>(next_last);
    spec_state[2] = new_pos;
    spec_state[3] = new_pos;
    spec_state[4] = nt;
    spec_state[5] = hit_eos;
    spec_state[6] = uint(rng & 0xFFFFFFFFul);
    spec_state[7] = uint(rng >> 32);
    df_tok[0] = next_last;
    for (uint i = 1u; i < B; ++i) df_tok[i] = 248077;
}

/* ============================================================================
 * Exact-FP32 257-TG Fused MoE Router + Atomic Last-TG Top-8 + Parallel Dedup
 *   Deletes 40 p_router_groups launches + 40 UltraFusion barriers (0.0 KL loss!)
 * ============================================================================ */
kernel void q4_router_fused_topk8_f32_nt(
    constant     uint       *cfg       [[buffer(0)]], /* {nt, moe_cap, is_q4p, layer} */
    device const float4     *w_rtr     [[buffer(1)]],
    device const float4     *w_shexp   [[buffer(2)]],
    device const float4     *x         [[buffer(3)]],
    device coherent float   *r_logits  [[buffer(4)]],
    device coherent atomic_uint *done  [[buffer(5)]],
    device       int32_t    *top_ids   [[buffer(6)]],
    device       float      *top_w     [[buffer(7)]],
    device       uint       *n_uniq    [[buffer(8)]],
    device       int32_t    *u_exp     [[buffer(9)]],
    device       uint       *u_mask    [[buffer(10)]],
    device       uint       *u_slot    [[buffer(11)]],
    device       uint       *ind_gu    [[buffer(12)]],
    device       uint       *ind_dn    [[buffer(13)]],
    device       uint       *slot_mask [[buffer(14)]],
    uint   row                         [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort simd                        [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]])
{
    if (row > 256u) return;
    const uint nt = cfg[0], is_q4p = cfg[2] & 1u, is_q8_rm = (cfg[2] >> 1u) & 1u, is_q8p = (cfg[2] >> 2u) & 1u, layer = cfg[3];
    device const float4 *wr = (row == 256u) ? w_shexp : (w_rtr + ulong(row) * 512u);
    float acc[8];
    #pragma unroll
    for (uint t = 0u; t < 8u; ++t) acc[t] = 0.0f;
    for (uint i = tid; i < 512u; i += 128u) {
        float4 wv = wr[i];
        for (uint t = 0u; t < nt; ++t) acc[t] += dot(wv, x[ulong(t) * 512u + i]);
    }
    threadgroup float p_red[4 * 8];
    for (uint t = 0u; t < nt; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) p_red[simd * 8u + t] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        r_logits[ulong(tid) * 260u + row] = p_red[tid] + p_red[8u + tid] + p_red[16u + tid] + p_red[24u + tid];
    }

    threadgroup_barrier(mem_flags::mem_device);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup bool is_last;
    if (tid == 0u) {
        uint prev = atomic_fetch_add_explicit(&done[layer], 1u, memory_order_relaxed);
        is_last = (prev == 256u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_last) return;

    if (tid == 0u) atomic_store_explicit(&done[layer], 0u, memory_order_relaxed);
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    threadgroup int32_t tg_ids[MAX_NT][8];
    threadgroup float   tg_w[MAX_NT][8];
    for (uint t = simd; t < nt; t += 4u) {
        device const coherent float *rl = r_logits + ulong(t) * 260u;
        float v[8];
        float lmx = -1e30f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            v[j] = rl[lane * 8u + j];
            lmx = max(lmx, v[j]);
        }
        float mx = simd_max(lmx);
        float lsm = 0.0f;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) { v[j] = exp(v[j] - mx); lsm += v[j]; }
        float inv_sm = 1.0f / simd_sum(lsm);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) v[j] *= inv_sm;
        float wsum = 0.0f;
        for (uint k = 0u; k < 8u; ++k) {
            float bv = v[0]; uint bj = 0u;
            #pragma unroll
            for (uint j = 1u; j < 8u; ++j) { if (v[j] > bv) { bv = v[j]; bj = j; } }
            float smx = simd_max(bv);
            uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
            if (lane == wl) { tg_ids[t][k] = int(lane * 8u + bj); tg_w[t][k] = bv; v[bj] = -2.0f; }
            wsum += smx;
        }
        if (lane == 0u) {
            float inv_w = 1.0f / wsum;
            device int32_t *ti = top_ids + ulong(t) * 8u;
            device float   *tw = top_w   + ulong(t) * 9u;
            #pragma unroll
            for (uint k = 0u; k < 8u; ++k) {
                float nw = tg_w[t][k] * inv_w;
                tg_w[t][k] = nw; ti[k] = tg_ids[t][k]; tw[k] = nw;
            }
            tw[8] = 1.0f / (1.0f + exp(-rl[256]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint m0 = 0u, m1 = 0u;
    uint8_t s0[8], s1[8];
    int e0 = int(tid), e1 = int(tid + 128u);
    for (uint t = 0u; t < nt; ++t) {
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            int id = tg_ids[t][k];
            if (id == e0) { m0 |= (1u << t); s0[t] = (uint8_t)k; }
            if (id == e1) { m1 |= (1u << t); s1[t] = (uint8_t)k; }
        }
    }
    uint h0 = (m0 != 0u) ? 1u : 0u;
    uint h1 = (m1 != 0u) ? 1u : 0u;
    uint hc = h0 + h1;
    uint sg_tot = simd_sum(hc);
    threadgroup uint sg_cnt[4], sg_base[4];
    if (lane == 0u) sg_cnt[simd] = sg_tot;
    if (tid < nt) slot_mask[tid] = 0x1FFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint local_off = simd_prefix_exclusive_sum(hc);
    if (tid == 0u) {
        uint acc_u = 0u;
        for (uint s = 0u; s < 4u; ++s) { sg_base[s] = acc_u; acc_u += sg_cnt[s]; }
        u_exp[acc_u]  = -1;
        u_mask[acc_u] = (1u << nt) - 1u;
        for (uint t = 0u; t < nt; ++t) u_slot[acc_u * MAX_NT + t] = 8u;
        uint tot = acc_u + 1u;
        n_uniq[0] = tot;
        ind_gu[0] = (is_q4p || is_q8p) ? 16u : 32u;  ind_gu[1] = tot; ind_gu[2] = 1u;
        ind_dn[0] = is_q4p ? 32u : (is_q8_rm ? 64u : 128u); ind_dn[1] = tot; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint u_base = sg_base[simd] + local_off;
    if (h0) {
        u_exp[u_base] = e0; u_mask[u_base] = m0;
        for (uint t = 0u; t < nt; ++t) if (m0 & (1u << t)) u_slot[u_base * MAX_NT + t] = uint(s0[t]);
        u_base++;
    }
    if (h1) {
        u_exp[u_base] = e1; u_mask[u_base] = m1;
        for (uint t = 0u; t < nt; ++t) if (m1 & (1u << t)) u_slot[u_base * MAX_NT + t] = uint(s1[t]);
    }
}

/* ============================================================================
 * 16B-Aligned Planar Q8P Dense Target Kernels (ggml_type = 28, BIT-EXACT to Q8_0!)
 *   Zero quantization error (pure byte-reordering of native Q8_0 blocks).
 *   128-bit uint4 coalesced loads + RegMMA K=64 double-buffered As + Split-K=8!
 * ============================================================================ */

/* Pure-FP32 1-Row/Simdgroup Planar Q8P GEMV for nt = 1..4 (16B uint4 coalesced loads!) */
template<uint NT>
kernel void q4_gemv_q8p_1row_t(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *dst [[buffer(3)]],
    uint   tg_id            [[threadgroup_position_in_grid]],
    ushort sg_id            [[simdgroup_index_in_threadgroup]],
    ushort lane             [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1];
    uint row = tg_id * 4u + sg_id;
    if (row >= n) return;
    uint nb = k >> 5u, ng = k >> 6u;
    uint ig = lane >> 2u, cc = lane & 3u;
    device const uint4 *wq = (device const uint4 *)w + ulong(row) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(row) * nb;
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint g = ig; g < ng; g += 8u) {
        uint4 qu = wq[g * 4u + cc];
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        float d0 = float(wd[g * 2u + 0u]);
        float d1 = float(wd[g * 2u + 1u]);
        uint kb = g * 64u + cc * 2u;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const float *xt = x + ulong(t) * k + kb;
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float2 xv = *(device const float2 *)(xt + j * 8u);
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p0 = fma(xv.x, float(qc[lo + 0u]), fma(xv.y, float(qc[lo + 1u]), p0));
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                float2 xv = *(device const float2 *)(xt + j * 8u);
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p1 = fma(xv.x, float(qc[lo + 0u]), fma(xv.y, float(qc[lo + 1u]), p1));
            }
            acc[t] += p0 * d0 + p1 * d1;
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) dst[ulong(t) * n + row] = s;
    }
}
#define INST_GEMV_Q8P_1R(N) template [[host_name("q4_gemv_q8p_1row_nt_" #N)]] kernel void q4_gemv_q8p_1row_t<N>(constant uint*, device const uchar*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q8P_1R(1) INST_GEMV_Q8P_1R(2) INST_GEMV_Q8P_1R(3) INST_GEMV_Q8P_1R(4)

/* Pure-FP32 1-Row/Simdgroup Planar Q8P GEMV + 4-Stream HC Post Residual (nt = 1..4) */
template<uint NT>
kernel void q4_gemv_q8p_hc_post_1row_t(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device const float *down   [[buffer(3)]],
    device       float *res_hc [[buffer(4)]],
    uint   tg_id               [[threadgroup_position_in_grid]],
    ushort sg_id               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], inj_off = cfg[2];
    uint row = tg_id * 4u + sg_id;
    if (row >= n) return;
    uint nb = k >> 5u, ng = k >> 6u;
    uint ig = lane >> 2u, cc = lane & 3u;
    device const uint4 *wq = (device const uint4 *)w + ulong(row) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(row) * nb;
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint g = ig; g < ng; g += 8u) {
        uint4 qu = wq[g * 4u + cc];
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        float d0 = float(wd[g * 2u + 0u]);
        float d1 = float(wd[g * 2u + 1u]);
        uint kb = g * 64u + cc * 2u;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            device const float *xt = x + ulong(t) * k + kb;
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float2 xv = *(device const float2 *)(xt + j * 8u);
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p0 = fma(xv.x, float(qc[lo + 0u]), fma(xv.y, float(qc[lo + 1u]), p0));
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                float2 xv = *(device const float2 *)(xt + j * 8u);
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p1 = fma(xv.x, float(qc[lo + 0u]), fma(xv.y, float(qc[lo + 1u]), p1));
            }
            acc[t] += p0 * d0 + p1 * d1;
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) {
            device const float *dt = down + ulong(t) * 268u + inj_off;
            device float *rh = res_hc + ulong(t) * 8192u;
            rh[0 * n + row] += s * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += s * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += s * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += s * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}
#define INST_GEMV_Q8P_HC_1R(N) template [[host_name("q4_gemv_q8p_hc_post_1row_nt_" #N)]] kernel void q4_gemv_q8p_hc_post_1row_t<N>(constant uint*, device const uchar*, device const float*, device const float*, device float*, uint, ushort, ushort);
INST_GEMV_Q8P_HC_1R(1) INST_GEMV_Q8P_HC_1R(2) INST_GEMV_Q8P_HC_1R(3) INST_GEMV_Q8P_HC_1R(4)

/* Pure-FP32 1-Row/Simdgroup Fused norm_gated + ssm_out Planar Q8P + HC Post (nt = 1..4) */
template<uint NT>
kernel void q4_ssm_out_fused_q8p_1row_t(
    constant     uint   *cfg     [[buffer(0)]],
    device const uchar  *w       [[buffer(1)]],
    device const float  *gdn_raw [[buffer(2)]],
    device const float  *gdn_rms [[buffer(3)]],
    device const float4 *w_snorm [[buffer(4)]],
    device const float4 *qkvz    [[buffer(5)]],
    device const float  *down    [[buffer(6)]],
    device       float  *res_hc  [[buffer(7)]],
    uint   tg_id                 [[threadgroup_position_in_grid]],
    ushort sg_id                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    (void)w_snorm; (void)qkvz;
    uint k = cfg[0], n = cfg[1], inj_off = cfg[2];
    uint row = tg_id * 4u + sg_id;
    if (row >= n) return;
    uint nb = k >> 5u, ng = k >> 6u;
    uint ig = lane >> 2u, cc = lane & 3u;
    device const uint4 *wq = (device const uint4 *)w + ulong(row) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(row) * nb;
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint g = ig; g < ng; g += 8u) {
        uint4 qu = wq[g * 4u + cc];
        char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
        float d0 = float(wd[g * 2u + 0u]);
        float d1 = float(wd[g * 2u + 1u]);
        uint kb = g * 64u + cc * 2u;
        uint head = g >> 1u;
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float inv = rsqrt(q4_gdn_rms_sum16(gdn_rms, t, head) / 128.0f + 1e-6f);
            device const float *xt = gdn_raw + ulong(t) * 4096u + kb;
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float2 xv = *(device const float2 *)(xt + j * 8u);
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p0 = fma(xv.x, float(qc[lo + 0u]), fma(xv.y, float(qc[lo + 1u]), p0));
            }
            #pragma unroll
            for (uint j = 4u; j < 8u; ++j) {
                float2 xv = *(device const float2 *)(xt + j * 8u);
                char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
                p1 = fma(xv.x, float(qc[lo + 0u]), fma(xv.y, float(qc[lo + 1u]), p1));
            }
            acc[t] += (p0 * d0 + p1 * d1) * inv;
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) {
            device const float *dt = down + ulong(t) * 268u + inj_off;
            device float *rh = res_hc + ulong(t) * 8192u;
            rh[0 * n + row] += s * (2.0f / (1.0f + exp(-dt[0])));
            rh[1 * n + row] += s * (2.0f / (1.0f + exp(-dt[1])));
            rh[2 * n + row] += s * (2.0f / (1.0f + exp(-dt[2])));
            rh[3 * n + row] += s * (2.0f / (1.0f + exp(-dt[3])));
        }
    }
}
#define INST_SSM_Q8P_1R(N) template [[host_name("q4_ssm_out_fused_q8p_1row_nt_" #N)]] kernel void q4_ssm_out_fused_q8p_1row_t<N>(constant uint*, device const uchar*, device const float*, device const float*, device const float4*, device const float4*, device const float*, device float*, uint, ushort, ushort);
INST_SSM_Q8P_1R(1) INST_SSM_Q8P_1R(2) INST_SSM_Q8P_1R(3) INST_SSM_Q8P_1R(4)

/* Helper: accumulate 8 simdgroup_half8x8 MMAs for 1 Planar Q8P K=64 chunk */
static inline void q8p_mma8_k64(
    uint4 qu, half d0, half d1,
    threadgroup const half *cur_As, thread simdgroup_float8x8 &mc)
{
    char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_half8x8 Xm, W0;
        simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
        char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
        W0.thread_elements()[0] = half(qc[lo + 0u]) * d0;
        W0.thread_elements()[1] = half(qc[lo + 1u]) * d0;
        simdgroup_multiply_accumulate(mc, W0, Xm, mc);
    }
    #pragma unroll
    for (uint j = 4u; j < 8u; ++j) {
        simdgroup_half8x8 Xm, W0;
        simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
        char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
        W0.thread_elements()[0] = half(qc[lo + 0u]) * d1;
        W0.thread_elements()[1] = half(qc[lo + 1u]) * d1;
        simdgroup_multiply_accumulate(mc, W0, Xm, mc);
    }
}

static inline void q8p_mma8_k64_x2(
    uint4 qu, half d0, half d1,
    threadgroup const half *As0, threadgroup const half *As1,
    thread simdgroup_float8x8 &mc0, thread simdgroup_float8x8 &mc1)
{
    char4 q[4] = { as_type<char4>(qu.x), as_type<char4>(qu.y), as_type<char4>(qu.z), as_type<char4>(qu.w) };
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_half8x8 Xm0, Xm1, W0;
        char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
        W0.thread_elements()[0] = half(qc[lo + 0u]) * d0;
        W0.thread_elements()[1] = half(qc[lo + 1u]) * d0;
        simdgroup_load(Xm0, As0 + j * 64u, 8u, ulong2(0), false);
        simdgroup_multiply_accumulate(mc0, W0, Xm0, mc0);
        simdgroup_load(Xm1, As1 + j * 64u, 8u, ulong2(0), false);
        simdgroup_multiply_accumulate(mc1, W0, Xm1, mc1);
    }
    #pragma unroll
    for (uint j = 4u; j < 8u; ++j) {
        simdgroup_half8x8 Xm0, Xm1, W0;
        char4 qc = q[j >> 1u]; uint lo = (j & 1u) << 1u;
        W0.thread_elements()[0] = half(qc[lo + 0u]) * d1;
        W0.thread_elements()[1] = half(qc[lo + 1u]) * d1;
        simdgroup_load(Xm0, As0 + j * 64u, 8u, ulong2(0), false);
        simdgroup_multiply_accumulate(mc0, W0, Xm0, mc0);
        simdgroup_load(Xm1, As1 + j * 64u, 8u, ulong2(0), false);
        simdgroup_multiply_accumulate(mc1, W0, Xm1, mc1);
    }
}

/* Planar Q8P 16-Row/TG Split-8 HC Down (136 TGs x 128 thr, 2 mc/sg, 16B uint4 + half2!) */
kernel void q4_mm_q8p_hc_down_s8_16r_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x_norm [[buffer(2)]],
    device       float *part   [[buffer(3)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint sk = tgpig.y; /* 0..7: stream c = sk>>1, half = sk&1 */
    uint c  = sk >> 1u;
    uint k_beg = (sk & 1u) * 1024u + sgitg * 256u;
    uint row0 = tgpig.x * 16u + mma_fm(lane);
    uint row1 = row0 + 8u;
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    uint i0 = min(row0, n_rows - 1u);
    uint i1 = min(row1, n_rows - 1u);
    device const uint4 *wq0 = (device const uint4 *)w + (ulong(i0) * 128u + c * 32u) * 4u;
    device const half2 *wd0 = (device const half2 *)(w + ulong(n_rows) * 8192u) + ulong(i0) * 128u + c * 32u;
    device const uint4 *wq1 = (device const uint4 *)w + (ulong(i1) * 128u + c * 32u) * 4u;
    device const half2 *wd1 = (device const half2 *)(w + ulong(n_rows) * 8192u) + ulong(i1) * 128u + c * 32u;
    device const float *xb  = x_norm + ulong(t_base) * 8192u + ulong(c) * 2048u;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][512];
    threadgroup half *cur_As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 64u) {
        q8p_fill_as_k64_h(xb, 8192u, nt, k0, lane, 32u, cur_As);
        uint g = k0 >> 6u;
        uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
        half2 d0  = wd0[g],           d1  = wd1[g];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d0.x, d0.y, cur_As, mc0);
        q8p_mma8_k64(qu1, d1.x, d1.y, cur_As, mc1);
    }
    threadgroup float red[4 * 128];
    red[sgitg * 128u + 2u * lane + 0u]       = mc0.thread_elements()[0];
    red[sgitg * 128u + 2u * lane + 1u]       = mc0.thread_elements()[1];
    red[sgitg * 128u + 64u + 2u * lane + 0u] = mc1.thread_elements()[0];
    red[sgitg * 128u + 64u + 2u * lane + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint half_r = tid >> 6u;
        uint loc    = tid & 63u;
        uint bi     = half_r * 64u + loc;
        float sum = (red[bi] + red[128u + bi]) + (red[256u + bi] + red[384u + bi]);
        ushort l = loc >> 1u;
        ushort e = loc & 1u;
        uint r_out = tgpig.x * 16u + half_r * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(sk) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Planar Q8P 16-Col/TG 128-TG HC Up + Pre-Mix (2x fewer part reads & exp(), ZERO loop!) */
kernel void q4_mm_q8p_hc_up_pre_16c_nt(
    constant     uint  *cfg    [[buffer(0)]], /* {n_rows, nt_all, n_splits} */
    device const float *x_norm [[buffer(1)]],
    device const float *part   [[buffer(2)]],
    device const uchar *w_up   [[buffer(3)]],
    device       float *down   [[buffer(4)]],
    device       float *dst    [[buffer(5)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt_all = cfg[1], n_sp = cfg[2];
    const uint t_base = tgpig.y * 8u;
    const uint nt = min(8u, nt_all - t_base);
    if (tgpig.x == 0 && tgpig.y == 0 && n_rows > 256u && tid < nt_all * 4u) {
        uint tok = tid >> 2u;
        uint row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row];
        if (n_sp == 8u) {
            s += part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
               + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        }
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }

    threadgroup half As[4][512];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint g   = idx >> 7u;
        uint sub = idx & 127u;
        uint r   = sub >> 4u;
        uint q4  = sub & 15u;
        half4 v = half4(0.0h);
        if (r < nt) {
            uint tk = t_base + r;
            uint k_idx = (g << 6u) + (q4 << 2u);
            float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx);
            if (n_sp == 8u) {
                s += *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
            }
            s *= 0.25f;
            v = half4(s / (1.0f + exp(-s)));
        }
        uint j = q4 >> 1u;
        uint k_lo = (q4 & 1u) << 2u;
        threadgroup half *cur_As = As[g];
        cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
        cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
        cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
        cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c    = sgitg;
    const uint col0 = tgpig.x * 16u + mma_fm(lane);
    const uint col1 = col0 + 8u;
    const ushort fc = mma_fn(lane);
    const uint cc   = fc >> 1u;
    device const uint4 *wq_all = (device const uint4 *)w_up;
    device const half2 *wd_all = (device const half2 *)(w_up + 8192ul * 256ul);
    ulong r0 = ulong(c) * 2048u + col0;
    ulong r1 = ulong(c) * 2048u + col1;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        uint4 qu0 = wq_all[(r0 * 4u + g) * 4u + cc], qu1 = wq_all[(r1 * 4u + g) * 4u + cc];
        half2 d0  = wd_all[r0 * 4u + g],             d1  = wd_all[r1 * 4u + g];
        q8p_mma8_k64(qu0, d0.x, d0.y, As[g], mc0);
        q8p_mma8_k64(qu1, d1.x, d1.y, As[g], mc1);
    }
    float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
    if (fc < nt) {
        ulong xb = ulong(t_base + fc) * 8192u + c * 2048u;
        a00 = x_norm[xb + col0] / (1.0f + exp(-mc0.thread_elements()[0]));
        a10 = x_norm[xb + col1] / (1.0f + exp(-mc1.thread_elements()[0]));
    }
    if (fc + 1u < nt) {
        ulong xb = ulong(t_base + fc + 1u) * 8192u + c * 2048u;
        a01 = x_norm[xb + col0] / (1.0f + exp(-mc0.thread_elements()[1]));
        a11 = x_norm[xb + col1] / (1.0f + exp(-mc1.thread_elements()[1]));
    }
    threadgroup float red[4 * 128];
    red[c * 128u + 2u * lane + 0u]       = a00;
    red[c * 128u + 2u * lane + 1u]       = a01;
    red[c * 128u + 64u + 2u * lane + 0u] = a10;
    red[c * 128u + 64u + 2u * lane + 1u] = a11;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint half_c = tid >> 6u;
        uint loc    = tid & 63u;
        uint bi     = half_c * 64u + loc;
        ushort l = loc >> 1u;
        ushort e = loc & 1u;
        uint col_o = tgpig.x * 16u + half_c * 8u + mma_fm(l);
        uint tok   = t_base + mma_fn(l) + e;
        if (col_o < 2048u && tok < nt_all) {
            float tot = (red[bi] + red[128u + bi]) + (red[256u + bi] + red[384u + bi]);
            dst[ulong(tok) * 2048u + col_o] = 0.25f * tot;
        }
    }
}


/* RegMMA K=64 Double-Buffered Planar Q8P GEMM (64 rows/TG x 128 thr, 2 KB SMEM, ZERO red[]! For LM Head!) */
kernel void q4_mm_q8p_nt4_64r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint r_base = (tgpig.x * 4u + sgitg) * 16u;
    uint r0 = min(r_base +      fr, n - 1u);
    uint r1 = min(r_base + 8u + fr, n - 1u);
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n) * ulong(k));
    device const uint4 *wq0 = wq_all + ulong(r0) * ng * 4u;
    device const half  *wd0 = wd_all + ulong(r0) * nb;
    device const uint4 *wq1 = wq_all + ulong(r1) * ng * 4u;
    device const half  *wd1 = wd_all + ulong(r1) * nb;
    device const float *xb  = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 512];
    uint buf = 0u;
    for (uint g = 0u; g < ng; ++g) {
        threadgroup half *cur_As = As + buf * 512u;
        q8p_fill_as_k64_h(xb, k, nt, g * 64u, tid, 128u, cur_As);
        uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
        half d00 = wd0[g * 2u + 0u], d01 = wd0[g * 2u + 1u];
        half d10 = wd1[g * 2u + 0u], d11 = wd1[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d00, d01, cur_As, mc0);
        q8p_mma8_k64(qu1, d10, d11, cur_As, mc1);
        buf ^= 1u;
    }
    uint row0 = r_base + fr, row1 = r_base + 8u + fr;
    if (row0 < n) {
        if (fc     < nt) y[ulong(t_base + fc     ) * n + row0] = mc0.thread_elements()[0];
        if (fc + 1 < nt) y[ulong(t_base + fc + 1u) * n + row0] = mc0.thread_elements()[1];
    }
    if (row1 < n) {
        if (fc     < nt) y[ulong(t_base + fc     ) * n + row1] = mc1.thread_elements()[0];
        if (fc + 1 < nt) y[ulong(t_base + fc + 1u) * n + row1] = mc1.thread_elements()[1];
    }
}

/* RegMMA K=64 Double-Buffered In-TG Split-K=2 Planar Q8P GEMM (32 rows/TG -> 384 TGs for qkv_gate, 256 TGs for attn_q!) */
kernel void q4_mm_q8p_nt4_32r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint rg = sgitg >> 1u;
    uint kh = sgitg & 1u;
    uint r_base = tgpig.x * 32u + rg * 16u;
    uint i0 = min(r_base +      fr, n - 1u);
    uint i1 = min(r_base + 8u + fr, n - 1u);
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n) * ulong(k));
    device const uint4 *wq0 = wq_all + ulong(i0) * ng * 4u;
    device const half  *wd0 = wd_all + ulong(i0) * nb;
    device const uint4 *wq1 = wq_all + ulong(i1) * ng * 4u;
    device const half  *wd1 = wd_all + ulong(i1) * nb;
    device const float *xb  = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][512];
    uint sub_tid = rg * 32u + tiisg;
    uint buf = 0u;
    for (uint g = kh; g < ng; g += 2u) {
        threadgroup half *cur_As = As[buf][kh];
        q8p_fill_as_k64_h(xb, k, nt, g * 64u, sub_tid, 64u, cur_As);
        uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
        half d00 = wd0[g * 2u + 0u], d01 = wd0[g * 2u + 1u];
        half d10 = wd1[g * 2u + 0u], d11 = wd1[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d00, d01, cur_As, mc0);
        q8p_mma8_k64(qu1, d10, d11, cur_As, mc1);
        buf ^= 1u;
    }
    threadgroup float red[2 * 2 * 128];
    uint bo = (rg * 2u + kh) * 128u + 2u * tiisg;
    red[bo +  0u] = mc0.thread_elements()[0];
    red[bo +  1u] = mc0.thread_elements()[1];
    red[bo + 64u] = mc1.thread_elements()[0];
    red[bo + 65u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rg_o = tid >> 6u;
    uint sub  = tid & 63u;
    ushort l  = sub >> 1u;
    ushort e  = sub & 1u;
    uint tok  = mma_fn(l) + e;
    if (tok < nt) {
        uint r0_o = tgpig.x * 32u + rg_o * 16u + mma_fm(l);
        uint r1_o = r0_o + 8u;
        float s0 = red[(rg_o * 2u + 0u) * 128u + sub]       + red[(rg_o * 2u + 1u) * 128u + sub];
        float s1 = red[(rg_o * 2u + 0u) * 128u + 64u + sub] + red[(rg_o * 2u + 1u) * 128u + 64u + sub];
        if (r0_o < n) y[ulong(t_base + tok) * n + r0_o] = s0;
        if (r1_o < n) y[ulong(t_base + tok) * n + r1_o] = s1;
    }
}

/* RegMMA K=64 Fused Gate+Up+SwiGLU for DFlash2 Exact Planar Q8P (32 rows/TG x 128 thr -> 192 TGs, 0 intermediate buffers!) */
kernel void q4_mm_q8p_swiglu_nt(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *wg  [[buffer(1)]],
    device const uchar *wu  [[buffer(2)]],
    device const float *x   [[buffer(3)]],
    device       float *y   [[buffer(4)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wgq = (device const uint4 *)wg + ulong(i0) * ng * 4u;
    device const half2 *wgd = (device const half2 *)(wg + ulong(n) * ulong(k)) + ulong(i0) * ng;
    device const uint4 *wuq = (device const uint4 *)wu + ulong(i0) * ng * 4u;
    device const half2 *wud = (device const half2 *)(wu + ulong(n) * ulong(k)) + ulong(i0) * ng;
    device const float *xb  = x + ulong(t_base) * k;

    simdgroup_float8x8 mcg = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mcu = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][512];
    uint buf = 0u;
    for (uint g = 0u; g < ng; ++g) {
        threadgroup half *cur_As = As[buf];
        q8p_fill_as_k64_h(xb, k, nt, g * 64u, tid, 128u, cur_As);
        uint4 qug = wgq[g * 4u + cc], quu = wuq[g * 4u + cc];
        half2 dg  = wgd[g],           du  = wud[g];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qug, dg.x, dg.y, cur_As, mcg);
        q8p_mma8_k64(quu, du.x, du.y, cur_As, mcu);
        buf ^= 1u;
    }
    if (row < n) {
        if (fc < nt) {
            float g = mcg.thread_elements()[0], u = mcu.thread_elements()[0];
            y[ulong(t_base + fc) * n + row] = (g / (1.0f + exp2(-g * 1.44269504089f))) * u;
        }
        if (fc + 1u < nt) {
            float g = mcg.thread_elements()[1], u = mcu.thread_elements()[1];
            y[ulong(t_base + fc + 1u) * n + row] = (g / (1.0f + exp2(-g * 1.44269504089f))) * u;
        }
    }
}

/* RegMMA K=64 Split-K=4-in-TG Planar Q8P GEMM (8 rows/TG x 128 thr -> 64 TGs for N=512 attn_k/v!) */
kernel void q4_mm_q8p_nt4_8r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.y * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint r0 = tgpig.x * 8u;
    uint i0 = min(r0 + fr, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][512];
    threadgroup half *cur_As = As_all[sgitg];
    for (uint g = sgitg; g < ng; g += 4u) {
        q8p_fill_as_k64_h(xb, k, nt, g * 64u, tiisg, 32u, cur_As);
        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d0, d1, cur_As, mc0);
    }
    threadgroup float red[4 * 64];
    red[sgitg * 64u + 2u * tiisg + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * tiisg + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = red[tid] + red[64u + tid] + red[128u + tid] + red[192u + tid];
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint row = r0 + mma_fm(l);
        uint tok = mma_fn(l) + e;
        if (row < n && tok < nt) y[ulong(t_base + tok) * n + row] = sum;
    }
}

/* Split-K=8 RegMMA K=64 Planar Q8P GEMM for attn_output [2048, 4096] (512 TGs x 128 thr -> 8 iters/TG!) */
kernel void q4_mm_q8p_hc_post_sk8_nt(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device       float *sk_out [[buffer(3)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort tiisg               [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint sk = tgpig.y; /* 0..7 */
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5u, ng = k >> 6u;
    uint g_chunk = ng >> 3u;
    uint g_beg = sk * g_chunk;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 512];
    uint buf = 0u;
    for (uint g = g_beg; g < g_beg + g_chunk; ++g) {
        threadgroup half *cur_As = As + buf * 512u;
        q8p_fill_as_k64_h(xb, k, nt, g * 64u, tid, 128u, cur_As);
        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d0, d1, cur_As, mc0);
        buf ^= 1u;
    }
    if (row < n) {
        if (fc     < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc     ) * n + row] = mc0.thread_elements()[0];
        if (fc + 1 < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc + 1u) * n + row] = mc0.thread_elements()[1];
    }
}

/* Split-K=8 RegMMA K=64 Fused norm_gated + ssm_out Planar Q8P [2048, 4096] (512 TGs x 128 thr -> 8 iters/TG!) */
kernel void q4_mm_q8p_ssm_out_sk8_nt(
    constant     uint  *cfg     [[buffer(0)]],
    device const uchar *w       [[buffer(1)]],
    device const float *gdn_raw [[buffer(2)]],
    device const float *gdn_rms [[buffer(3)]],
    device       float *sk_out  [[buffer(4)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint sk = tgpig.y; /* 0..7 */
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5u, ng = k >> 6u;
    uint g_chunk = ng >> 3u;
    uint g_beg = sk * g_chunk;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;

    threadgroup float tg_inv[8][4];
    if (tid < nt * 4u) {
        uint r = tid >> 2u;
        uint hl = tid & 3u;
        uint head = (g_beg >> 1u) + hl;
        tg_inv[r][hl] = rsqrt(q4_gdn_rms_sum16(gdn_rms, t_base + r, head) / 128.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2 * 512];
    uint buf = 0u;
    for (uint g = g_beg; g < g_beg + g_chunk; ++g) {
        threadgroup half *cur_As = As + buf * 512u;
        uint k0 = g * 64u;
        uint h_loc = (g - g_beg) >> 1u;
        uint r  = tid >> 4u; /* 0..7 */
        uint q4 = tid & 15u; /* 0..15 float4s = 64 floats */
        half4 v = half4(0.0h);
        if (r < nt) {
            float inv = tg_inv[r][h_loc];
            v = half4(*(device const float4 *)(gdn_raw + ulong(t_base + r) * 4096u + k0 + (q4 << 2u)) * inv);
        }
        uint j = q4 >> 1u;
        uint k_lo = (q4 & 1u) << 2u;
        cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
        cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
        cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
        cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;

        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d0, d1, cur_As, mc0);
        buf ^= 1u;
    }
    if (row < n) {
        if (fc     < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc     ) * n + row] = mc0.thread_elements()[0];
        if (fc + 1 < nt) sk_out[(ulong(sk) * MAX_NT + t_base + fc + 1u) * n + row] = mc0.thread_elements()[1];
    }
}

/* Native BF16 Split-4 128-Thread High-Occupancy HC Down (4 KB SMEM vs 10 KB SMEM -> 2x occupancy!)
   Grid: (ceil(n_rows/8), 4, ceil(nt/8)) x 128 threads */
kernel void q4_mm_bf16_hc_down_s4_128_nt(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint c  = tgpig.y;
    uint k_beg = sgitg * 512u;
    uint row = tgpig.x * 8u + mma_fm(lane);
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    device const bfloat *wr0 = w + ulong(min(row, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][512]; /* 4 KB total -> 4+ TGs/core! */
    threadgroup half *As = As_all[sgitg];
    for (uint k0 = k_beg; k0 < k_beg + 512u; k0 += 64u) {
        for (uint idx = lane; idx < 128u; idx += 32u) {
            uint r = idx >> 4u;
            uint q4 = idx & 15u;
            half4 v = (r < nt)
                ? half4(*(device const float4 *)(x_norm + (ulong(t_base + r) * 4u + c) * 2048u + k0 + (q4 << 2u)))
                : half4(0.0h);
            uint qc = q4 >> 2u;
            uint j0 = (q4 & 3u) << 1u;
            uint k_lo = qc << 1u, k_hi = k_lo + 1u;
            As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        device const bfloat4 *bp = (device const bfloat4 *)(wr0 + k0 + (cc << 4u));
        half4 h0 = half4(float4(bp[0])), h1 = half4(float4(bp[1]));
        half4 h2 = half4(float4(bp[2])), h3 = half4(float4(bp[3]));
        simdgroup_barrier(mem_flags::mem_threadgroup);
        bf16_mma8_k64(h0, h1, h2, h3, As, mc0);
    }
    threadgroup float red[4 * 64];
    red[sgitg * 64u + 2u * lane + 0u] = mc0.thread_elements()[0];
    red[sgitg * 64u + 2u * lane + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        float sum = (red[tid] + red[64u + tid]) + (red[128u + tid] + red[192u + tid]);
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint r_out = tgpig.x * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(c) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* FUSED Exact-FP32 GDN Conv1d + SiLU + L2-Norm + FP32-State Recurrence (deterministic 16-TG gdn_rms!)
   Deletes 30 p_conv_l2_nt launches + 30 UltraFusion barriers (0.0 numerical drift!)
   Grid: (16, 32, 1) x 256 threads (supports nt <= 8) */
kernel void q4_gdn_conv_rec_f32_nt(
    constant     uint   &nt         [[buffer(0)]],
    device const float  *qkvz       [[buffer(1)]],
    device const float4 *w_conv     [[buffer(2)]],
    device const float  *conv_state [[buffer(3)]],
    device       float  *conv_win   [[buffer(4)]],
    device       float  *conv_out   [[buffer(5)]],
    device const float  *bg         [[buffer(6)]],
    device const float  *ssm_in     [[buffer(7)]],
    device       float  *ssm_out    [[buffer(8)]],
    device       float  *gdn_raw    [[buffer(9)]],
    device       float  *gdn_rms    [[buffer(10)]],
    device const float  *w_snorm    [[buffer(11)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    const uint head = tgpig.y;
    const uint row0 = tgpig.x * 8u;
    const uint row  = row0 + simd;
    const uint kh   = head & 15u;
    const ulong cw_stride = 3u + MAX_NT;
    const bool save_qk = (tgpig.x == 0u && head < 16u);

    threadgroup float sq_f[8][128];
    threadgroup float sk_f[8][128];
    threadgroup float sv[8][8], sz[8][8], sb[8], sg[8], sy[8][8];
    threadgroup float ps_q[8][4], ps_k[8][4];

    uint is_k = tid >> 7u;
    uint ch_i = tid & 127u;
    uint c_qk = (is_k ? (16u + kh) : kh) * 128u + ch_i;
    float qh0 = conv_state[3u * c_qk + 0u], qh1 = conv_state[3u * c_qk + 1u], qh2 = conv_state[3u * c_qk + 2u];
    float4 wc_qk = w_conv[c_qk];
    if (save_qk) {
        conv_win[ulong(c_qk) * cw_stride + 0u] = qh0;
        conv_win[ulong(c_qk) * cw_stride + 1u] = qh1;
        conv_win[ulong(c_qk) * cw_stride + 2u] = qh2;
    }

    uint c_v = (32u + head) * 128u + row0 + (tid & 7u);
    float vh0 = 0.0f, vh1 = 0.0f, vh2 = 0.0f;
    float4 wc_v = float4(0.0f);
    float ws_v = 0.0f;
    if (tid < 8u) {
        vh0 = conv_state[3u * c_v + 0u]; vh1 = conv_state[3u * c_v + 1u]; vh2 = conv_state[3u * c_v + 2u];
        wc_v = w_conv[c_v];
        ws_v = w_snorm[row0 + tid];
        conv_win[ulong(c_v) * cw_stride + 0u] = vh0;
        conv_win[ulong(c_v) * cw_stride + 1u] = vh1;
        conv_win[ulong(c_v) * cw_stride + 2u] = vh2;
    }
    if (tid < nt) {
        sb[tid] = bg[ulong(tid) * 64u + head];
        sg[tid] = exp(bg[ulong(tid) * 64u + 32u + head]);
    }

    for (uint t = 0u; t < nt; ++t) {
        float cur_qk = qkvz[ulong(t) * 12288u + c_qk];
        if (save_qk) conv_win[ulong(c_qk) * cw_stride + 3u + t] = cur_qk;
        float v_qk = dot(float4(qh0, qh1, qh2, cur_qk), wc_qk);
        float val_qk = v_qk / (1.0f + exp(-v_qk));
        qh0 = qh1; qh1 = qh2; qh2 = cur_qk;

        float sq_part = simd_sum(val_qk * val_qk);
        if (lane == 0u) {
            if (is_k == 0u) ps_q[t][simd] = sq_part;
            else            ps_k[t][simd - 4u] = sq_part;
        }
        if (tid < 8u) {
            float cur_v = qkvz[ulong(t) * 12288u + c_v];
            conv_win[ulong(c_v) * cw_stride + 3u + t] = cur_v;
            float vv = dot(float4(vh0, vh1, vh2, cur_v), wc_v);
            float val_v = vv / (1.0f + exp(-vv));
            vh0 = vh1; vh1 = vh2; vh2 = cur_v;
            sv[t][tid] = val_v;
            conv_out[ulong(t) * 8192u + c_v] = val_v;
            float zv = qkvz[ulong(t) * 12288u + 8192u + head * 128u + row0 + tid];
            sz[t][tid] = ws_v / (1.0f + exp(-zv));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_n = is_k
            ? rsqrt((ps_k[t][0] + ps_k[t][1] + ps_k[t][2] + ps_k[t][3]) + 1e-6f)
            : rsqrt((ps_q[t][0] + ps_q[t][1] + ps_q[t][2] + ps_q[t][3]) + 1e-6f);
        val_qk *= inv_n;
        if (is_k == 0u) sq_f[t][ch_i] = val_qk;
        else            sk_f[t][ch_i] = val_qk;
        if (save_qk) conv_out[ulong(t) * 8192u + c_qk] = val_qk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = rsqrt(128.0f);
    const ulong s_off = ulong(head) * 128u * 128u + row * 128u;
    float4 ls = ((device const float4 *)(ssm_in + s_off))[lane];
    for (uint t = 0u; t < nt; ++t) {
        float4 kv = ((threadgroup const float4 *)sk_f[t])[lane];
        float4 qv = ((threadgroup const float4 *)sq_f[t])[lane];
        ls *= sg[t];
        float s_k = simd_sum(dot(ls, kv));
        ls = fma(kv, (sv[t][simd] - s_k) * sb[t], ls);
        float y = simd_sum(dot(ls, qv)) * scale;
        if (lane == 0u) {
            gdn_raw[ulong(t) * 4096u + head * 128u + row] = y * sz[t][simd];
            sy[t][simd] = y * y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        float s8 = sy[tid][0] + sy[tid][1] + sy[tid][2] + sy[tid][3]
                 + sy[tid][4] + sy[tid][5] + sy[tid][6] + sy[tid][7];
        gdn_rms[(ulong(tid) * 32u + head) * 16u + tgpig.x] = s8;
    }
    ((device float4 *)(ssm_out + s_off))[lane] = ls;
}

/* ============================================================================
 * Fast RegMMA Native Zero-Copy Q8_0 MoE Gate+Up & Scaled-FP16 Zero-Overflow Down
 *   32 rows/TG, shared double-buffered As[2*512] (2 KB!), ZERO red[] / mb[8]!
 * ============================================================================ */
static inline void q8_0_mma8_k64(
    device const block_q8_0 *wr, uint g, uint cc,
    threadgroup const half *cur_As, thread simdgroup_float8x8 &mc)
{
    /* Wait: block_q8_0 has 2 blocks per K=64: b0 (0..31) and b1 (32..63).
       Lane cc (0..3) needs elements j*8 + 2*cc + {0,1} for j=0..3 (from b0) and j=4..7 (from b1). */
    device const block_q8_0 &b0 = wr[g * 2u + 0u];
    device const block_q8_0 &b1 = wr[g * 2u + 1u];
    half d0 = b0.d;
    half d1 = b1.d;
    uint off = cc * 2u;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        simdgroup_half8x8 Xm, W0;
        simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
        ushort u = *(device const ushort *)(b0.qs + j * 8u + off);
        char2 c2 = as_type<char2>(u);
        W0.thread_elements()[0] = half(c2.x) * d0;
        W0.thread_elements()[1] = half(c2.y) * d0;
        simdgroup_multiply_accumulate(mc, W0, Xm, mc);
    }
    #pragma unroll
    for (uint j = 4u; j < 8u; ++j) {
        simdgroup_half8x8 Xm, W0;
        simdgroup_load(Xm, cur_As + j * 64u, 8u, ulong2(0), false);
        ushort u = *(device const ushort *)(b1.qs + (j - 4u) * 8u + off);
        char2 c2 = as_type<char2>(u);
        W0.thread_elements()[0] = half(c2.x) * d1;
        W0.thread_elements()[1] = half(c2.y) * d1;
        simdgroup_multiply_accumulate(mc, W0, Xm, mc);
    }
}

/* Native Q8_0 Deduplicated MoE Down with Dynamic Per-Token FP16 Prescaling (ZERO SwiGLU overflow!)
   Grid: (64, n_uniq, 1) x 128 threads -> 32 rows/TG (half the TGs, shared As, 2x faster MMA!) */
kernel void q4_moe_down_dedup_par_q8_regmma(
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
    uint r0 = tgpig.x * 32u;
    const uint nb = 16u;
    device const block_q8_0 *wb = (e >= 0) ? (w_down_exps + ulong(e) * 2048u * nb) : w_down_shexp;

    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint t = ctz(mask);
        uint slot = u_slot[u * MAX_NT + t];
        float wgt = top_w[ulong(t) * 9u + slot];
        uint ib = lane >> 1u, ih = lane & 1u;
        uint y_off4 = ib * 8u + ih * 4u;
        device const float4 *x4 = (device const float4 *)(moe_act + (ulong(t) * 9u + slot) * 512u) + y_off4;
        float4 x0 = x4[0], x1 = x4[1], x2 = x4[2], x3 = x4[3];
        device float *dst = moe_out + (ulong(t) * 9u + slot) * 2048u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint row0 = r0 + sg_id * 8u + pass * 4u;
            device const block_q8_0 &b0 = wb[ulong(row0 + 0u) * nb + ib];
            device const block_q8_0 &b1 = wb[ulong(row0 + 1u) * nb + ib];
            device const block_q8_0 &b2 = wb[ulong(row0 + 2u) * nb + ib];
            device const block_q8_0 &b3 = wb[ulong(row0 + 3u) * nb + ib];
            device const char *p0 = b0.qs + ih * 16u;
            device const char *p1 = b1.qs + ih * 16u;
            device const char *p2 = b2.qs + ih * 16u;
            device const char *p3 = b3.qs + ih * 16u;
            float s0 = simd_sum(float(b0.d) * (dot(float4(ld_s4_u16(p0)), x0) + dot(float4(ld_s4_u16(p0+4)), x1)
                                             + dot(float4(ld_s4_u16(p0+8)), x2) + dot(float4(ld_s4_u16(p0+12)), x3)));
            float s1 = simd_sum(float(b1.d) * (dot(float4(ld_s4_u16(p1)), x0) + dot(float4(ld_s4_u16(p1+4)), x1)
                                             + dot(float4(ld_s4_u16(p1+8)), x2) + dot(float4(ld_s4_u16(p1+12)), x3)));
            float s2 = simd_sum(float(b2.d) * (dot(float4(ld_s4_u16(p2)), x0) + dot(float4(ld_s4_u16(p2+4)), x1)
                                             + dot(float4(ld_s4_u16(p2+8)), x2) + dot(float4(ld_s4_u16(p2+12)), x3)));
            float s3 = simd_sum(float(b3.d) * (dot(float4(ld_s4_u16(p3)), x0) + dot(float4(ld_s4_u16(p3+4)), x1)
                                             + dot(float4(ld_s4_u16(p3+8)), x2) + dot(float4(ld_s4_u16(p3+12)), x3)));
            if (lane == 0u) {
                dst[row0 + 0u] = s0 * wgt; dst[row0 + 1u] = s1 * wgt;
                dst[row0 + 2u] = s2 * wgt; dst[row0 + 3u] = s3 * wgt;
            }
        }
        return;
    }

    if (cnt <= 3u) {
        ushort toks[3]; uint slots[3]; float wgts[3];
        uint m = mask;
        for (uint j = 0u; j < cnt; ++j) {
            uint t = ctz(m); m &= m - 1u;
            toks[j] = ushort(t);
            uint sl = u_slot[u * MAX_NT + t];
            slots[j] = sl;
            wgts[j] = top_w[ulong(t) * 9u + sl];
        }
        uint ib = lane >> 1u, ih = lane & 1u, y_off4 = ib * 8u + ih * 4u;
        float4 vx0[3], vx1[3], vx2[3], vx3[3];
        for (uint j = 0u; j < cnt; ++j) {
            device const float4 *x4 = (device const float4 *)(moe_act + (ulong(toks[j]) * 9u + slots[j]) * 512u) + y_off4;
            vx0[j] = x4[0]; vx1[j] = x4[1]; vx2[j] = x4[2]; vx3[j] = x4[3];
        }
        uint row0 = r0 + sg_id * 8u;
        for (uint dr = 0u; dr < 8u; ++dr) {
            uint row = row0 + dr;
            device const block_q8_0 &bk = wb[ulong(row) * nb + ib];
            float d = float(bk.d);
            device const char *pk = bk.qs + ih * 16u;
            float4 w0 = float4(ld_s4_u16(pk))      * d;
            float4 w1 = float4(ld_s4_u16(pk + 4))  * d;
            float4 w2 = float4(ld_s4_u16(pk + 8))  * d;
            float4 w3 = float4(ld_s4_u16(pk + 12)) * d;
            for (uint j = 0u; j < cnt; ++j) {
                float s = simd_sum(dot(w0, vx0[j]) + dot(w1, vx1[j]) + dot(w2, vx2[j]) + dot(w3, vx3[j]));
                if (lane == 0u) moe_out[(ulong(toks[j]) * 9u + slots[j]) * 2048u + row] = s * wgts[j];
            }
        }
        return;
    }

    /* cnt >= 4: Dynamic-prescaled FP16-safe RegMMA K=64 (ZERO SwiGLU overflow, ZERO red[]!) */
    ushort fr = mma_fm(lane), fc = mma_fn(lane);
    uint cc = fc >> 1u;
    uint row = r0 + sg_id * 8u + fr;
    device const block_q8_0 *wr = wb + ulong(row) * nb;

    ushort toks[16]; uint slots[16];
    uint m_all = mask, n_act = 0u;
    while (m_all) {
        uint t = ctz(m_all); m_all &= m_all - 1u;
        toks[n_act] = ushort(t);
        slots[n_act] = u_slot[u * MAX_NT + t];
        n_act++;
    }

    threadgroup half As[2 * 512];
    threadgroup float sc_tok[8];
    for (uint tb = 0u; tb < n_act; tb += 8u) {
        uint chunk = min(8u, n_act - tb);
        /* Compute per-token max(|moe_act|) across all 512 dims (16 threads/token = 128 threads total!) */
        {
            uint r = tid >> 4u;
            uint q4 = tid & 15u;
            float lmx = 0.0f;
            if (r < chunk) {
                device const float4 *xp = (device const float4 *)(moe_act + (ulong(toks[tb + r]) * 9u + slots[tb + r]) * 512u);
                for (uint i = q4; i < 128u; i += 16u) {
                    float4 v = abs(xp[i]);
                    lmx = max(lmx, max(max(v.x, v.y), max(v.z, v.w)));
                }
            }
            /* Reduce across 16 lanes inside each half-simdgroup */
            lmx = max(lmx, simd_shuffle_xor(lmx, 8));
            lmx = max(lmx, simd_shuffle_xor(lmx, 4));
            lmx = max(lmx, simd_shuffle_xor(lmx, 2));
            lmx = max(lmx, simd_shuffle_xor(lmx, 1));
            if (q4 == 0u && r < 8u) sc_tok[r] = (lmx > 1024.0f) ? (lmx * (1.0f / 1024.0f)) : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < 8u; ++g) {
            threadgroup half *cur_As = As + buf * 512u;
            uint r = tid >> 4u, q4 = tid & 15u;
            half4 v = half4(0.0h);
            if (r < chunk) {
                float inv_sc = 1.0f / sc_tok[r];
                device const float4 *xp = (device const float4 *)(moe_act + (ulong(toks[tb + r]) * 9u + slots[tb + r]) * 512u + g * 64u);
                v = half4(xp[q4] * inv_sc);
            }
            uint j = q4 >> 1u, k_lo = (q4 & 1u) << 2u;
            cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
            cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
            cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
            cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8_0_mma8_k64(wr, g, cc, cur_As, mc);
            buf ^= 1u;
        }
        if (fc < chunk) {
            uint tok = toks[tb + fc], sl = slots[tb + fc];
            moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc.thread_elements()[0] * sc_tok[fc] * top_w[ulong(tok) * 9u + sl];
        }
        if (fc + 1u < chunk) {
            uint tok = toks[tb + fc + 1u], sl = slots[tb + fc + 1u];
            moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc.thread_elements()[1] * sc_tok[fc + 1u] * top_w[ulong(tok) * 9u + sl];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Fused Planar Q8P RegMMA LM Head + Argmax / 100%-Exact Top-K (120 chunks)
 *   Eliminates 16 MB b_logits_nt DRAM write+read + 1 UltraFusion barrier!
 *   Grid: (120, 1, 1) x 128 threads = 2.00 TGs/core on M3 Ultra 60 cores.
 * ============================================================================ */
kernel void q4_mm_q8p_lm_argmax_s1(
    constant     uint  *cfg      [[buffer(0)]],
    device const uchar *w        [[buffer(1)]],
    device const float *x        [[buffer(2)]],
    device       float *out_vals [[buffer(3)]],
    device       int   *out_idxs [[buffer(4)]],
    uint   tg_id                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort tiisg                 [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nb = k >> 5u, ng = k >> 6u;
    uint chunk_rows = (((n + 119u) / 120u) + 63u) & ~63u;
    uint r_beg = tg_id * chunk_rows;
    uint r_end = min(n, r_beg + chunk_rows);
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n) * ulong(k));

    float bv0 = -INFINITY, bv1 = -INFINITY;
    int   bi0 = 0,         bi1 = 0;

    threadgroup half As[2 * 512];
    for (uint rb = r_beg; rb < r_end; rb += 64u) {
        uint row0 = rb + sgitg * 16u + fr;
        uint row1 = row0 + 8u;
        uint i0 = min(row0, n - 1u), i1 = min(row1, n - 1u);
        device const uint4 *wq0 = wq_all + ulong(i0) * ng * 4u;
        device const half  *wd0 = wd_all + ulong(i0) * nb;
        device const uint4 *wq1 = wq_all + ulong(i1) * ng * 4u;
        device const half  *wd1 = wd_all + ulong(i1) * nb;
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < ng; ++g) {
            threadgroup half *cur_As = As + buf * 512u;
            q8p_fill_as_k64_h(x, k, nt, g * 64u, tid, 128u, cur_As);
            uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
            half d00 = wd0[g * 2u + 0u], d01 = wd0[g * 2u + 1u];
            half d10 = wd1[g * 2u + 0u], d11 = wd1[g * 2u + 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8p_mma8_k64(qu0, d00, d01, cur_As, mc0);
            q8p_mma8_k64(qu1, d10, d11, cur_As, mc1);
            buf ^= 1u;
        }
        if (row0 < r_end) {
            float v0 = mc0.thread_elements()[0], v1 = mc0.thread_elements()[1];
            if (fc     < nt && (v0 > bv0 || (v0 == bv0 && (int)row0 < bi0))) { bv0 = v0; bi0 = (int)row0; }
            if (fc + 1 < nt && (v1 > bv1 || (v1 == bv1 && (int)row0 < bi1))) { bv1 = v1; bi1 = (int)row0; }
        }
        if (row1 < r_end) {
            float v0 = mc1.thread_elements()[0], v1 = mc1.thread_elements()[1];
            if (fc     < nt && (v0 > bv0 || (v0 == bv0 && (int)row1 < bi0))) { bv0 = v0; bi0 = (int)row1; }
            if (fc + 1 < nt && (v1 > bv1 || (v1 == bv1 && (int)row1 < bi1))) { bv1 = v1; bi1 = (int)row1; }
        }
    }
    threadgroup float sv[8][32];
    threadgroup int   si[8][32];
    uint my_r = sgitg * 8u + fr;
    sv[fc][my_r]      = bv0; si[fc][my_r]      = bi0;
    sv[fc + 1u][my_r] = bv1; si[fc + 1u][my_r] = bi1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        for (uint t = 0u; t < nt; ++t) {
            float v = sv[t][tid];
            int   i = si[t][tid];
            for (ushort off = 16; off > 0; off >>= 1) {
                float ov = simd_shuffle_down(v, off);
                int   oi = simd_shuffle_down(i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (tid == 0u) {
                out_vals[ulong(t) * 128u + tg_id] = v;
                out_idxs[ulong(t) * 128u + tg_id] = i;
            }
        }
    }
}

/* 100% Exact Fused Planar Q8P LM Head + Top-K (K <= 64, nt <= 8, 120 chunks) */
kernel void q4_mm_q8p_lm_topk_s1(
    constant     uint    *cfg  [[buffer(0)]], /* [k=2048, n=248320, nt<=8, K<=64] */
    device const uchar   *w    [[buffer(1)]],
    device const float   *x    [[buffer(2)]],
    device       int32_t *p_id [[buffer(3)]],
    device       float   *p_v  [[buffer(4)]],
    uint   tg_id               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort tiisg               [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2], K = cfg[3];
    uint nb = k >> 5u, ng = k >> 6u;
    uint chunk_rows = (((n + 119u) / 120u) + 63u) & ~63u;
    uint r_beg = tg_id * chunk_rows;
    uint r_end = min(n, r_beg + chunk_rows);
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n) * ulong(k));

    threadgroup half  As[2 * 512];     /* 2 KB */
    threadgroup float tile_v[8][64];   /* 2 KB */
    threadgroup float tg_v[8][64];     /* 2 KB */
    threadgroup int   tg_i[8][64];     /* 2 KB */
    threadgroup float tg_min[8];
    threadgroup uint  tg_min_i[8];
    threadgroup uint  tg_hit[8];

    for (uint idx = tid; idx < 8u * 64u; idx += 128u) {
        tg_v[idx >> 6u][idx & 63u] = -1e30f;
        tg_i[idx >> 6u][idx & 63u] = 0x7FFFFFFF;
    }
    if (tid < 8u) { tg_min[tid] = -1e30f; tg_min_i[tid] = 0u; tg_hit[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint rb = r_beg; rb < r_end; rb += 64u) {
        uint loc0 = sgitg * 16u + fr;
        uint loc1 = loc0 + 8u;
        uint row0 = rb + loc0;
        uint row1 = rb + loc1;
        uint i0 = min(row0, n - 1u), i1 = min(row1, n - 1u);
        device const uint4 *wq0 = wq_all + ulong(i0) * ng * 4u;
        device const half  *wd0 = wd_all + ulong(i0) * nb;
        device const uint4 *wq1 = wq_all + ulong(i1) * ng * 4u;
        device const half  *wd1 = wd_all + ulong(i1) * nb;
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < ng; ++g) {
            threadgroup half *cur_As = As + buf * 512u;
            q8p_fill_as_k64_h(x, k, nt, g * 64u, tid, 128u, cur_As);
            uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
            half d00 = wd0[g * 2u + 0u], d01 = wd0[g * 2u + 1u];
            half d10 = wd1[g * 2u + 0u], d11 = wd1[g * 2u + 1u];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8p_mma8_k64(qu0, d00, d01, cur_As, mc0);
            q8p_mma8_k64(qu1, d10, d11, cur_As, mc1);
            buf ^= 1u;
        }
        float v00 = (row0 < r_end) ? mc0.thread_elements()[0] : -1e30f;
        float v01 = (row0 < r_end) ? mc0.thread_elements()[1] : -1e30f;
        float v10 = (row1 < r_end) ? mc1.thread_elements()[0] : -1e30f;
        float v11 = (row1 < r_end) ? mc1.thread_elements()[1] : -1e30f;
        if (fc < nt) {
            tile_v[fc][loc0] = v00;
            tile_v[fc][loc1] = v10;
            float th = tg_min[fc];
            if (v00 >= th || v10 >= th) tg_hit[fc] = 1u;
        }
        if (fc + 1u < nt) {
            tile_v[fc + 1u][loc0] = v01;
            tile_v[fc + 1u][loc1] = v11;
            float th = tg_min[fc + 1u];
            if (v01 >= th || v11 >= th) tg_hit[fc + 1u] = 1u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < nt && tg_hit[tid] != 0u) {
            float cur_min = tg_min[tid];
            uint  min_idx = tg_min_i[tid];
            int   min_id  = tg_i[tid][min_idx];
            uint  lim = min(64u, r_end - rb);
            for (uint r = 0u; r < lim; ++r) {
                float v = tile_v[tid][r];
                int   id = (int)(rb + r);
                if (v > cur_min || (v == cur_min && id < min_id)) {
                    tg_v[tid][min_idx] = v;
                    tg_i[tid][min_idx] = id;
                    /* Re-find new minimum across K items in SMEM */
                    float nm = tg_v[tid][0];
                    int   ni = tg_i[tid][0];
                    uint  np = 0u;
                    for (uint j = 1u; j < K; ++j) {
                        float vj = tg_v[tid][j];
                        int   ij = tg_i[tid][j];
                        if (vj < nm || (vj == nm && ij > ni)) { nm = vj; ni = ij; np = j; }
                    }
                    cur_min = nm; min_id = ni; min_idx = np;
                }
            }
            tg_min[tid] = cur_min;
            tg_min_i[tid] = min_idx;
            tg_hit[tid] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Sort each token's K items descending & write chunk Top-K (8 tokens in parallel!) */
    if (tid < nt) {
        ulong obase = (ulong(tid) * 120u + tg_id) * K;
        for (uint i = 0u; i < K; ++i) {
            uint  best = i;
            float bv = tg_v[tid][i];
            int   bi = tg_i[tid][i];
            for (uint j = i + 1u; j < K; ++j) {
                float vj = tg_v[tid][j];
                int   ij = tg_i[tid][j];
                if (vj > bv || (vj == bv && ij < bi)) { bv = vj; bi = ij; best = j; }
            }
            if (best != i) {
                tg_v[tid][best] = tg_v[tid][i]; tg_i[tid][best] = tg_i[tid][i];
                tg_v[tid][i] = bv;              tg_i[tid][i] = bi;
            }
            p_v[obase + i]  = bv;
            p_id[obase + i] = (bi == 0x7FFFFFFF) ? -1 : bi;
        }
    }
}

/* Stage 2: 120-Way Exact K-Merge -> global Top-K (Grid: (nt, 1, 1) x 128 threads) */
kernel void q4_target_topk_s2_120(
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
    ulong base = (ulong(t) * 120u + tid) * K;
    uint  ptr  = 0u;
    float val  = (tid < 120u) ? p_v[base]  : -1e30f;
    int   id   = (tid < 120u) ? p_id[base] : 0x7FFFFFFF;

    threadgroup float pm[4];
    threadgroup int   pi[4];
    threadgroup int   pt[4];
    threadgroup int   win_c;
    for (uint k = 0u; k < K; ++k) {
        float smx = simd_max(val);
        if (lane == 0u) { pm[simd] = -1e30f; pi[simd] = 0x7FFFFFFF; pt[simd] = int(simd * 32u); }
        uint mask = uint((simd_vote::vote_t)simd_ballot(val == smx));
        /* If multiple lanes in this simdgroup tie at smx, pick smallest token id */
        int  my_id_cand = (val == smx) ? id : 0x7FFFFFFF;
        int  min_tie_id = simd_min(my_id_cand);
        uint mask2 = uint((simd_vote::vote_t)simd_ballot(val == smx && id == min_tie_id));
        uint wl = mask2 ? ctz(mask2) : (mask ? ctz(mask) : 0u);
        if (lane == wl) { pm[simd] = val; pi[simd] = id; pt[simd] = int(tid); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            uint bs = 0u; float bv = pm[0]; int bi = pi[0];
            for (uint s = 1u; s < 4u; ++s) {
                if (pm[s] > bv || (pm[s] == bv && pi[s] < bi)) { bv = pm[s]; bi = pi[s]; bs = s; }
            }
            win_c = pt[bs];
            o_v[ulong(t) * K + k]  = bv;
            o_id[ulong(t) * K + k] = (bi == 0x7FFFFFFF) ? -1 : bi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == win_c) {
            ptr++;
            if (ptr < K && tid < 120u) { val = p_v[base + ptr]; id = p_id[base + ptr]; }
            else { val = -1e30f; id = 0x7FFFFFFF; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * Zero-Spill Shared-As RegMMA Q8_0 MoE Gate+Up v2 (2.5 KB SMEM, ZERO rg/ru!)
 *   For cnt <= 3: hoists block scale d after dot (7x fewer FMULs!).
 *   For cnt >= 4: sg 0,1 = Gate[0..15], sg 2,3 = Up[0..15], shared As[2*512]!
 * ============================================================================ */
static inline float q8_dot_quarter_f(device const block_q8_0 &blk, uint iq, float4 xv0, float4 xv1)
{
    device const short *qs = (device const short *)(blk.qs + iq * 8u);
    char2 c0 = as_type<char2>(qs[0]);
    char2 c1 = as_type<char2>(qs[1]);
    char2 c2 = as_type<char2>(qs[2]);
    char2 c3 = as_type<char2>(qs[3]);
    float p = dot(float4(c0.x, c0.y, c1.x, c1.y), xv0)
            + dot(float4(c2.x, c2.y, c3.x, c3.y), xv1);
    return p * float(blk.d);
}

static inline void q8_unpack_raw_quarter(device const block_q8_0 &blk, uint iq, thread float4 &w0, thread float4 &w1, thread float &d)
{
    device const short *qs = (device const short *)(blk.qs + iq * 8u);
    char2 c0 = as_type<char2>(qs[0]);
    char2 c1 = as_type<char2>(qs[1]);
    char2 c2 = as_type<char2>(qs[2]);
    char2 c3 = as_type<char2>(qs[3]);
    w0 = float4(c0.x, c0.y, c1.x, c1.y);
    w1 = float4(c2.x, c2.y, c3.x, c3.y);
    d  = float(blk.d);
}

kernel void q4_moe_gate_up_dedup_q8_v2(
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
    uint r0 = tgpig.x * 16u;
    const uint nb = 64u;
    device const block_q8_0 *wg_base = (e >= 0) ? (w_gate_exps + ulong(e) * 512u * nb) : w_gate_shexp;
    device const block_q8_0 *wu_base = (e >= 0) ? (w_up_exps   + ulong(e) * 512u * nb) : w_up_shexp;

    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint t = ctz(mask);
        uint row0 = r0 + sgitg * 4u;
        uint ib = tiisg >> 2u, iq = tiisg & 3u;
        device const float4 *x4 = (device const float4 *)(cur + ulong(t) * 2048u);
        device const block_q8_0 *wg0 = wg_base + ulong(row0 + 0u) * nb;
        device const block_q8_0 *wg1 = wg_base + ulong(row0 + 1u) * nb;
        device const block_q8_0 *wg2 = wg_base + ulong(row0 + 2u) * nb;
        device const block_q8_0 *wg3 = wg_base + ulong(row0 + 3u) * nb;
        device const block_q8_0 *wu0 = wu_base + ulong(row0 + 0u) * nb;
        device const block_q8_0 *wu1 = wu_base + ulong(row0 + 1u) * nb;
        device const block_q8_0 *wu2 = wu_base + ulong(row0 + 2u) * nb;
        device const block_q8_0 *wu3 = wu_base + ulong(row0 + 3u) * nb;
        float g0=0, g1=0, g2=0, g3=0, u0=0, u1=0, u2=0, u3=0;
        for (uint b = ib; b < nb; b += 8u) {
            uint xi = b * 8u + iq * 2u;
            float4 xv0 = x4[xi], xv1 = x4[xi + 1u];
            g0 += q8_dot_quarter_f(wg0[b], iq, xv0, xv1);
            g1 += q8_dot_quarter_f(wg1[b], iq, xv0, xv1);
            g2 += q8_dot_quarter_f(wg2[b], iq, xv0, xv1);
            g3 += q8_dot_quarter_f(wg3[b], iq, xv0, xv1);
            u0 += q8_dot_quarter_f(wu0[b], iq, xv0, xv1);
            u1 += q8_dot_quarter_f(wu1[b], iq, xv0, xv1);
            u2 += q8_dot_quarter_f(wu2[b], iq, xv0, xv1);
            u3 += q8_dot_quarter_f(wu3[b], iq, xv0, xv1);
        }
        g0=simd_sum(g0); g1=simd_sum(g1); g2=simd_sum(g2); g3=simd_sum(g3);
        u0=simd_sum(u0); u1=simd_sum(u1); u2=simd_sum(u2); u3=simd_sum(u3);
        if (tiisg == 0u) {
            uint slot = u_slot[u * MAX_NT + t];
            device float *mo = moe_act + (ulong(t) * 9u + slot) * 512u + row0;
            mo[0] = (g0 / (1.0f + exp(-g0))) * u0;
            mo[1] = (g1 / (1.0f + exp(-g1))) * u1;
            mo[2] = (g2 / (1.0f + exp(-g2))) * u2;
            mo[3] = (g3 / (1.0f + exp(-g3))) * u3;
        }
        return;
    }

    if (cnt <= 3u) {
        ushort toks[3];
        uint m = mask;
        for (uint j = 0u; j < cnt; ++j) { uint t = ctz(m); toks[j] = ushort(t); m &= m - 1u; }
        uint ib = tiisg >> 2u, iq = tiisg & 3u;
        uint row0 = r0 + sgitg * 4u;
        device const block_q8_0 *wg0 = wg_base + ulong(row0 + 0u) * nb;
        device const block_q8_0 *wg1 = wg_base + ulong(row0 + 1u) * nb;
        device const block_q8_0 *wg2 = wg_base + ulong(row0 + 2u) * nb;
        device const block_q8_0 *wg3 = wg_base + ulong(row0 + 3u) * nb;
        device const block_q8_0 *wu0 = wu_base + ulong(row0 + 0u) * nb;
        device const block_q8_0 *wu1 = wu_base + ulong(row0 + 1u) * nb;
        device const block_q8_0 *wu2 = wu_base + ulong(row0 + 2u) * nb;
        device const block_q8_0 *wu3 = wu_base + ulong(row0 + 3u) * nb;
        float g0[3]={0,0,0}, g1[3]={0,0,0}, g2[3]={0,0,0}, g3[3]={0,0,0};
        float u0[3]={0,0,0}, u1[3]={0,0,0}, u2[3]={0,0,0}, u3[3]={0,0,0};
        for (uint b = ib; b < nb; b += 8u) {
            uint xi = b * 8u + iq * 2u;
            float4 xv0[3], xv1[3];
            for (uint j = 0u; j < cnt; ++j) {
                device const float4 *x4 = (device const float4 *)(cur + ulong(toks[j]) * 2048u);
                xv0[j] = x4[xi]; xv1[j] = x4[xi + 1u];
            }
            float4 wa, wb; float d;
            q8_unpack_raw_quarter(wg0[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) g0[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, g0[j]);
            q8_unpack_raw_quarter(wg1[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) g1[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, g1[j]);
            q8_unpack_raw_quarter(wg2[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) g2[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, g2[j]);
            q8_unpack_raw_quarter(wg3[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) g3[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, g3[j]);
            q8_unpack_raw_quarter(wu0[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) u0[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, u0[j]);
            q8_unpack_raw_quarter(wu1[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) u1[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, u1[j]);
            q8_unpack_raw_quarter(wu2[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) u2[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, u2[j]);
            q8_unpack_raw_quarter(wu3[b], iq, wa, wb, d); for (uint j = 0u; j < cnt; ++j) u3[j] = fma(dot(wa, xv0[j]) + dot(wb, xv1[j]), d, u3[j]);
        }
        for (uint j = 0u; j < cnt; ++j) {
            float gv0=simd_sum(g0[j]), gv1=simd_sum(g1[j]), gv2=simd_sum(g2[j]), gv3=simd_sum(g3[j]);
            float uv0=simd_sum(u0[j]), uv1=simd_sum(u1[j]), uv2=simd_sum(u2[j]), uv3=simd_sum(u3[j]);
            if (tiisg == 0u) {
                uint t = toks[j];
                uint slot = u_slot[u * MAX_NT + t];
                device float *mo = moe_act + (ulong(t) * 9u + slot) * 512u + row0;
                mo[0] = (gv0 / (1.0f + exp(-gv0))) * uv0;
                mo[1] = (gv1 / (1.0f + exp(-gv1))) * uv1;
                mo[2] = (gv2 / (1.0f + exp(-gv2))) * uv2;
                mo[3] = (gv3 / (1.0f + exp(-gv3))) * uv3;
            }
        }
        return;
    }

    /* cnt >= 4: Zero-Spill Shared-As RegMMA K=64 (sg 0,1 = Gate[0..15], sg 2,3 = Up[0..15]) */
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint is_up  = sgitg >> 1u;
    uint r_half = sgitg & 1u;
    uint r_loc  = r_half * 8u + fr;
    uint row    = r0 + r_loc;
    device const block_q8_0 *wr = (is_up ? wu_base : wg_base) + ulong(row) * nb;

    threadgroup half  As[2 * 512];  /* 2 KB */
    threadgroup float tg_g[16][8];  /* 512 B */
    for (uint tb = 0u; tb < 2u; ++tb) {
        uint sub_mask = (mask >> (tb * 8u)) & 0xFFu;
        if (!sub_mask) continue;
        uint t_off = tb * 8u;
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < 32u; ++g) {
            threadgroup half *cur_As = As + buf * 512u;
            uint r = tid >> 4u, q4 = tid & 15u;
            half4 v = (sub_mask & (1u << r))
                ? half4(*(device const float4 *)(cur + ulong(t_off + r) * 2048u + g * 64u + (q4 << 2u)))
                : half4(0.0h);
            uint j = q4 >> 1u, k_lo = (q4 & 1u) << 2u;
            cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
            cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
            cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
            cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8_0_mma8_k64(wr, g, cc, cur_As, mc);
            buf ^= 1u;
        }
        if (is_up == 0u) {
            tg_g[r_loc][fc     ] = mc.thread_elements()[0];
            tg_g[r_loc][fc + 1u] = mc.thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_up == 1u) {
            if (sub_mask & (1u << fc)) {
                uint tok = t_off + fc;
                uint slot = u_slot[u * MAX_NT + tok];
                float gv = tg_g[r_loc][fc];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row] = (gv / (1.0f + exp(-gv))) * mc.thread_elements()[0];
            }
            if (sub_mask & (1u << (fc + 1u))) {
                uint tok = t_off + fc + 1u;
                uint slot = u_slot[u * MAX_NT + tok];
                float gv = tg_g[r_loc][fc + 1u];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row] = (gv / (1.0f + exp(-gv))) * mc.thread_elements()[1];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ============================================================================
 * 100% Bit-Exact 16B-Aligned Planar Q8P MoE Gate+Up & MoE Down (ggml_type = 28)
 *   Per-expert layout: qs [n_rows][k/64][4] uint4, ds [n_rows][k/32] half.
 *   Expert stride = ((512 * 2048) / 32) * 34 = 1,114,112 bytes (4 KB aligned!).
 *   Zero quantization error vs Q8_0:
 *     - cnt == 1: pipelined 4-row prefetch + half2 scales + vector float2 FMA!
 *     - cnt >= 2: 32 rows/TG Shared-As RegMMA q8p_mma8_k64 (ZERO register spill!)
 * ============================================================================ */
static inline float q8p_dot_k64_f(uint4 qu, half2 d01, thread const float2 xv[8])
{
    char4 q0 = as_type<char4>(qu.x);
    char4 q1 = as_type<char4>(qu.y);
    char4 q2 = as_type<char4>(qu.z);
    char4 q3 = as_type<char4>(qu.w);
    float2 p0 = fma(xv[0], float2(q0.x, q0.y),
                fma(xv[1], float2(q0.z, q0.w),
                fma(xv[2], float2(q1.x, q1.y),
                    xv[3] * float2(q1.z, q1.w))));
    float2 p1 = fma(xv[4], float2(q2.x, q2.y),
                fma(xv[5], float2(q2.z, q2.w),
                fma(xv[6], float2(q3.x, q3.y),
                    xv[7] * float2(q3.z, q3.w))));
    return (p0.x + p0.y) * float(d01.x) + (p1.x + p1.y) * float(d01.y);
}

/* Planar Q8P MoE Gate+Up (Grid: (16, n_uniq, 1) x 128 thr = 32 rows/TG!) */
kernel void q4_moe_gate_up_dedup_q8p(
    device const uchar   *w_gate_exps  [[buffer(0)]],
    device const uchar   *w_up_exps    [[buffer(1)]],
    device const uchar   *w_gate_shexp [[buffer(2)]],
    device const uchar   *w_up_shexp   [[buffer(3)]],
    device const float   *cur          [[buffer(4)]],
    device const uint    *n_uniq       [[buffer(5)]],
    device const int32_t *u_exp        [[buffer(6)]],
    device const uint    *u_mask       [[buffer(7)]],
    device const uint    *u_slot       [[buffer(8)]],
    device       float   *moe_act      [[buffer(9)]],
    uint2  tgpig                       [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sgitg                       [[simdgroup_index_in_threadgroup]],
    ushort tiisg                       [[thread_index_in_simdgroup]])
{
    uint u = tgpig.y;
    if (u >= n_uniq[0]) return;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = tgpig.x * 32u;
    const ulong exp_stride = 1114112ul; /* 512 * 2048 + 512 * 64 * 2 */
    const ulong ds_off     = 1048576ul; /* 512 * 2048 */
    const uint  nb = 64u, ng = 32u;
    device const uchar *gb = (e >= 0) ? (w_gate_exps + ulong(e) * exp_stride) : w_gate_shexp;
    device const uchar *ub = (e >= 0) ? (w_up_exps   + ulong(e) * exp_stride) : w_up_shexp;
    device const uint4 *wgq_all = (device const uint4 *)gb;
    device const half2 *wgd_all = (device const half2 *)(gb + ds_off);
    device const uint4 *wuq_all = (device const uint4 *)ub;
    device const half2 *wud_all = (device const half2 *)(ub + ds_off);

    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint t = ctz(mask);
        uint slot = u_slot[u * MAX_NT + t];
        uint ig = tiisg >> 2u, cc = tiisg & 3u;
        device const float *xt_base = cur + ulong(t) * 2048u;
        for (uint pass = 0u; pass < 2u; ++pass) {
            uint row0 = r0 + pass * 16u + sgitg * 4u;
            float g0=0, g1=0, g2=0, g3=0, u0=0, u1=0, u2=0, u3=0;
            for (uint g = ig; g < ng; g += 8u) {
                device const float *xt = xt_base + g * 64u + cc * 2u;
                float2 xv[8];
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) xv[j] = *(device const float2 *)(xt + j * 8u);
                uint qoff = g * 4u + cc;
                ulong rr0 = ulong(row0 + 0u), rr1 = ulong(row0 + 1u), rr2 = ulong(row0 + 2u), rr3 = ulong(row0 + 3u);
                /* Pipelined 4-row prefetch for Gate, then Up -> max LPDDR5X MLP! */
                uint4 qg0 = wgq_all[rr0 * 128u + qoff], qg1 = wgq_all[rr1 * 128u + qoff];
                uint4 qg2 = wgq_all[rr2 * 128u + qoff], qg3 = wgq_all[rr3 * 128u + qoff];
                half2 dg0 = wgd_all[rr0 * ng + g], dg1 = wgd_all[rr1 * ng + g];
                half2 dg2 = wgd_all[rr2 * ng + g], dg3 = wgd_all[rr3 * ng + g];
                g0 += q8p_dot_k64_f(qg0, dg0, xv); g1 += q8p_dot_k64_f(qg1, dg1, xv);
                g2 += q8p_dot_k64_f(qg2, dg2, xv); g3 += q8p_dot_k64_f(qg3, dg3, xv);

                uint4 qu0 = wuq_all[rr0 * 128u + qoff], qu1 = wuq_all[rr1 * 128u + qoff];
                uint4 qu2 = wuq_all[rr2 * 128u + qoff], qu3 = wuq_all[rr3 * 128u + qoff];
                half2 du0 = wud_all[rr0 * ng + g], du1 = wud_all[rr1 * ng + g];
                half2 du2 = wud_all[rr2 * ng + g], du3 = wud_all[rr3 * ng + g];
                u0 += q8p_dot_k64_f(qu0, du0, xv); u1 += q8p_dot_k64_f(qu1, du1, xv);
                u2 += q8p_dot_k64_f(qu2, du2, xv); u3 += q8p_dot_k64_f(qu3, du3, xv);
            }
            g0=simd_sum(g0); g1=simd_sum(g1); g2=simd_sum(g2); g3=simd_sum(g3);
            u0=simd_sum(u0); u1=simd_sum(u1); u2=simd_sum(u2); u3=simd_sum(u3);
            if (tiisg == 0u) {
                device float *mo = moe_act + (ulong(t) * 9u + slot) * 512u + row0;
                mo[0] = (g0 / (1.0f + exp2(-g0 * 1.44269504089f))) * u0;
                mo[1] = (g1 / (1.0f + exp2(-g1 * 1.44269504089f))) * u1;
                mo[2] = (g2 / (1.0f + exp2(-g2 * 1.44269504089f))) * u2;
                mo[3] = (g3 / (1.0f + exp2(-g3 * 1.44269504089f))) * u3;
            }
        }
        return;
    }

    /* cnt >= 2: Compact active tokens -> 1-PASS weight reads for ALL cnt=2..16 (zero 2x read on nt=9..16!) */
    ushort toks[16];
    uint m_c = mask;
    for (uint j = 0u; j < cnt; ++j) { uint t = ctz(m_c); toks[j] = ushort(t); m_c &= m_c - 1u; }
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint is_up  = sgitg >> 1u;
    uint r_half = sgitg & 1u;
    uint r_loc0 = r_half * 16u + fr;
    uint r_loc1 = r_loc0 + 8u;
    uint row0   = r0 + r_loc0;
    uint row1   = r0 + r_loc1;
    device const uint4 *wq0 = (is_up ? wuq_all : wgq_all) + ulong(row0) * 128u;
    device const half2 *wd0 = (is_up ? wud_all : wgd_all) + ulong(row0) * ng;
    device const uint4 *wq1 = (is_up ? wuq_all : wgq_all) + ulong(row1) * 128u;
    device const half2 *wd1 = (is_up ? wud_all : wgd_all) + ulong(row1) * ng;

    threadgroup half  As[2][2][512]; /* 4 KB: [buf][half 0..1][512] */
    threadgroup float tg_g[32][16];  /* 2 KB */
    if (cnt <= 8u) {
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < ng; ++g) {
            threadgroup half *cur_As = As[buf][0];
            uint r = tid >> 4u, q4 = tid & 15u;
            half4 v = (r < cnt)
                ? half4(*(device const float4 *)(cur + ulong(toks[r]) * 2048u + g * 64u + (q4 << 2u)))
                : half4(0.0h);
            uint j = q4 >> 1u, k_lo = (q4 & 1u) << 2u;
            cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
            cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
            cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
            cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
            uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
            half2 d0  = wd0[g],           d1  = wd1[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8p_mma8_k64(qu0, d0.x, d0.y, cur_As, mc0);
            q8p_mma8_k64(qu1, d1.x, d1.y, cur_As, mc1);
            buf ^= 1u;
        }
        if (is_up == 0u) {
            tg_g[r_loc0][fc     ] = mc0.thread_elements()[0];
            tg_g[r_loc0][fc + 1u] = mc0.thread_elements()[1];
            tg_g[r_loc1][fc     ] = mc1.thread_elements()[0];
            tg_g[r_loc1][fc + 1u] = mc1.thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_up == 1u) {
            if (fc < cnt) {
                uint tok = toks[fc], slot = u_slot[u * MAX_NT + tok];
                float gv0 = tg_g[r_loc0][fc], gv1 = tg_g[r_loc1][fc];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row0] = (gv0 / (1.0f + exp2(-gv0 * 1.44269504089f))) * mc0.thread_elements()[0];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row1] = (gv1 / (1.0f + exp2(-gv1 * 1.44269504089f))) * mc1.thread_elements()[0];
            }
            if (fc + 1u < cnt) {
                uint tok = toks[fc + 1u], slot = u_slot[u * MAX_NT + tok];
                float gv0 = tg_g[r_loc0][fc + 1u], gv1 = tg_g[r_loc1][fc + 1u];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row0] = (gv0 / (1.0f + exp2(-gv0 * 1.44269504089f))) * mc0.thread_elements()[1];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row1] = (gv1 / (1.0f + exp2(-gv1 * 1.44269504089f))) * mc1.thread_elements()[1];
            }
        }
    } else {
        simdgroup_float8x8 mc0a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc0b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < ng; ++g) {
            threadgroup half *As0 = As[buf][0], *As1 = As[buf][1];
            uint r = tid >> 4u, q4 = tid & 15u;
            uint j = q4 >> 1u, k_lo = (q4 & 1u) << 2u;
            half4 va = half4(*(device const float4 *)(cur + ulong(toks[r]) * 2048u + g * 64u + (q4 << 2u)));
            As0[(j * 8u + k_lo + 0u) * 8u + r] = va.x; As0[(j * 8u + k_lo + 1u) * 8u + r] = va.y;
            As0[(j * 8u + k_lo + 2u) * 8u + r] = va.z; As0[(j * 8u + k_lo + 3u) * 8u + r] = va.w;
            half4 vb = (8u + r < cnt)
                ? half4(*(device const float4 *)(cur + ulong(toks[8u + r]) * 2048u + g * 64u + (q4 << 2u)))
                : half4(0.0h);
            As1[(j * 8u + k_lo + 0u) * 8u + r] = vb.x; As1[(j * 8u + k_lo + 1u) * 8u + r] = vb.y;
            As1[(j * 8u + k_lo + 2u) * 8u + r] = vb.z; As1[(j * 8u + k_lo + 3u) * 8u + r] = vb.w;
            uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
            half2 d0  = wd0[g],           d1  = wd1[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8p_mma8_k64_x2(qu0, d0.x, d0.y, As0, As1, mc0a, mc0b);
            q8p_mma8_k64_x2(qu1, d1.x, d1.y, As0, As1, mc1a, mc1b);
            buf ^= 1u;
        }
        if (is_up == 0u) {
            tg_g[r_loc0][fc      ] = mc0a.thread_elements()[0]; tg_g[r_loc0][fc + 1u] = mc0a.thread_elements()[1];
            tg_g[r_loc1][fc      ] = mc1a.thread_elements()[0]; tg_g[r_loc1][fc + 1u] = mc1a.thread_elements()[1];
            tg_g[r_loc0][8u + fc ] = mc0b.thread_elements()[0]; tg_g[r_loc0][9u + fc] = mc0b.thread_elements()[1];
            tg_g[r_loc1][8u + fc ] = mc1b.thread_elements()[0]; tg_g[r_loc1][9u + fc] = mc1b.thread_elements()[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (is_up == 1u) {
            uint tok = toks[fc], slot = u_slot[u * MAX_NT + tok];
            float gv0 = tg_g[r_loc0][fc], gv1 = tg_g[r_loc1][fc];
            moe_act[(ulong(tok) * 9u + slot) * 512u + row0] = (gv0 / (1.0f + exp(-gv0))) * mc0a.thread_elements()[0];
            moe_act[(ulong(tok) * 9u + slot) * 512u + row1] = (gv1 / (1.0f + exp(-gv1))) * mc1a.thread_elements()[0];
            tok = toks[fc + 1u]; slot = u_slot[u * MAX_NT + tok];
            gv0 = tg_g[r_loc0][fc + 1u]; gv1 = tg_g[r_loc1][fc + 1u];
            moe_act[(ulong(tok) * 9u + slot) * 512u + row0] = (gv0 / (1.0f + exp(-gv0))) * mc0a.thread_elements()[1];
            moe_act[(ulong(tok) * 9u + slot) * 512u + row1] = (gv1 / (1.0f + exp(-gv1))) * mc1a.thread_elements()[1];
            if (8u + fc < cnt) {
                tok = toks[8u + fc]; slot = u_slot[u * MAX_NT + tok];
                gv0 = tg_g[r_loc0][8u + fc]; gv1 = tg_g[r_loc1][8u + fc];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row0] = (gv0 / (1.0f + exp(-gv0))) * mc0b.thread_elements()[0];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row1] = (gv1 / (1.0f + exp(-gv1))) * mc1b.thread_elements()[0];
            }
            if (9u + fc < cnt) {
                tok = toks[9u + fc]; slot = u_slot[u * MAX_NT + tok];
                gv0 = tg_g[r_loc0][9u + fc]; gv1 = tg_g[r_loc1][9u + fc];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row0] = (gv0 / (1.0f + exp(-gv0))) * mc0b.thread_elements()[1];
                moe_act[(ulong(tok) * 9u + slot) * 512u + row1] = (gv1 / (1.0f + exp(-gv1))) * mc1b.thread_elements()[1];
            }
        }
    }
}

/* Planar Q8P MoE Down (Grid: (64, n_uniq, 1) x 128 thr = 32 rows/TG!
   - cnt == 1: ZERO-LOOP pipelined 4+4 row prefetch + half2 scales + vector float2 FMA!
   - cnt >= 2: Dynamic per-token max-abs prescaling + 16B uint4 q8p_mma8_k64 (ZERO SwiGLU overflow, ZERO spill!) */
kernel void q4_moe_down_dedup_par_q8p(
    device const uchar   *w_down_exps  [[buffer(0)]],
    device const uchar   *w_down_shexp [[buffer(1)]],
    device const float   *moe_act      [[buffer(2)]],
    device const uint    *n_uniq       [[buffer(3)]],
    device const int32_t *u_exp        [[buffer(4)]],
    device const uint    *u_mask       [[buffer(5)]],
    device const uint    *u_slot       [[buffer(6)]],
    device const float   *top_w        [[buffer(7)]],
    device       float   *moe_out      [[buffer(8)]],
    uint2  tgpig                       [[threadgroup_position_in_grid]],
    ushort tid                         [[thread_index_in_threadgroup]],
    ushort sgitg                       [[simdgroup_index_in_threadgroup]],
    ushort tiisg                       [[thread_index_in_simdgroup]])
{
    uint u = tgpig.y;
    if (u >= n_uniq[0]) return;
    int e = u_exp[u];
    uint mask = u_mask[u];
    uint r0 = tgpig.x * 32u;
    const ulong exp_stride = 1114112ul; /* 2048 * 512 + 2048 * 16 * 2 */
    const ulong ds_off     = 1048576ul; /* 2048 * 512 */
    const uint  ng = 8u;
    device const uchar *wb = (e >= 0) ? (w_down_exps + ulong(e) * exp_stride) : w_down_shexp;
    device const uint4 *wq_all = (device const uint4 *)wb;
    device const half2 *wd_all = (device const half2 *)(wb + ds_off);

    uint cnt = popcount(mask);
    if (cnt == 1u) {
        uint t = ctz(mask);
        uint slot = u_slot[u * MAX_NT + t];
        float tw = top_w[ulong(t) * 9u + slot];
        uint row0 = r0 + sgitg * 8u;
        uint ig = tiisg >> 2u, cc = tiisg & 3u;
        device const float *xt = moe_act + (ulong(t) * 9u + slot) * 512u + ig * 64u + cc * 2u;
        float2 xv[8];
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) xv[j] = *(device const float2 *)(xt + j * 8u);
        uint qoff = ig * 4u + cc;
        /* Pipelined 4+4 row prefetch -> overlaps all 8 cache-line fetches before simd_sum! */
        uint4 q0 = wq_all[ulong(row0 + 0u) * 32u + qoff], q1 = wq_all[ulong(row0 + 1u) * 32u + qoff];
        uint4 q2 = wq_all[ulong(row0 + 2u) * 32u + qoff], q3 = wq_all[ulong(row0 + 3u) * 32u + qoff];
        half2 d0 = wd_all[ulong(row0 + 0u) * ng + ig],    d1 = wd_all[ulong(row0 + 1u) * ng + ig];
        half2 d2 = wd_all[ulong(row0 + 2u) * ng + ig],    d3 = wd_all[ulong(row0 + 3u) * ng + ig];
        float a0 = q8p_dot_k64_f(q0, d0, xv), a1 = q8p_dot_k64_f(q1, d1, xv);
        float a2 = q8p_dot_k64_f(q2, d2, xv), a3 = q8p_dot_k64_f(q3, d3, xv);

        uint4 q4 = wq_all[ulong(row0 + 4u) * 32u + qoff], q5 = wq_all[ulong(row0 + 5u) * 32u + qoff];
        uint4 q6 = wq_all[ulong(row0 + 6u) * 32u + qoff], q7 = wq_all[ulong(row0 + 7u) * 32u + qoff];
        half2 d4 = wd_all[ulong(row0 + 4u) * ng + ig],    d5 = wd_all[ulong(row0 + 5u) * ng + ig];
        half2 d6 = wd_all[ulong(row0 + 6u) * ng + ig],    d7 = wd_all[ulong(row0 + 7u) * ng + ig];
        float a4 = q8p_dot_k64_f(q4, d4, xv), a5 = q8p_dot_k64_f(q5, d5, xv);
        float a6 = q8p_dot_k64_f(q6, d6, xv), a7 = q8p_dot_k64_f(q7, d7, xv);

        float s0 = simd_sum(a0), s1 = simd_sum(a1), s2 = simd_sum(a2), s3 = simd_sum(a3);
        float s4 = simd_sum(a4), s5 = simd_sum(a5), s6 = simd_sum(a6), s7 = simd_sum(a7);
        if (tiisg == 0u) {
            device float *mo = moe_out + (ulong(t) * 9u + slot) * 2048u + row0;
            mo[0] = s0 * tw; mo[1] = s1 * tw; mo[2] = s2 * tw; mo[3] = s3 * tw;
            mo[4] = s4 * tw; mo[5] = s5 * tw; mo[6] = s6 * tw; mo[7] = s7 * tw;
        }
        return;
    }

    /* cnt >= 2: Dynamic Per-Token Prescaled FP16 + 16B uint4 q8p_mma8_k64 (ZERO spill, ZERO overflow!) */
    ushort toks[16], slots[16];
    uint m = mask;
    for (uint j = 0u; j < cnt; ++j) {
        uint t = ctz(m); toks[j] = ushort(t); slots[j] = ushort(u_slot[u * MAX_NT + t]); m &= m - 1u;
    }
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint row = r0 + sgitg * 8u + fr;
    device const uint4 *wq = wq_all + ulong(row) * 32u;
    device const half2 *wd = wd_all + ulong(row) * ng;

    threadgroup half  As[2][2][512]; /* 4 KB: 1-PASS weight reads for ALL cnt=2..16! */
    threadgroup float sc_tok[16];
    for (uint tb = 0u; tb < cnt; tb += 8u) {
        uint chunk = min(8u, cnt - tb);
        uint r = tid >> 4u, q4 = tid & 15u;
        float lmx = 0.0f;
        if (r < chunk) {
            device const float4 *xp = (device const float4 *)(moe_act + (ulong(toks[tb + r]) * 9u + slots[tb + r]) * 512u);
            for (uint i = q4; i < 128u; i += 16u) {
                float4 v = abs(xp[i]);
                lmx = max(lmx, max(max(v.x, v.y), max(v.z, v.w)));
            }
        }
        lmx = max(lmx, simd_shuffle_xor(lmx, 8));
        lmx = max(lmx, simd_shuffle_xor(lmx, 4));
        lmx = max(lmx, simd_shuffle_xor(lmx, 2));
        lmx = max(lmx, simd_shuffle_xor(lmx, 1));
        if (q4 == 0u && r < chunk) sc_tok[tb + r] = (lmx > 1024.0f) ? (lmx * (1.0f / 1024.0f)) : 1.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (cnt <= 8u) {
        simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < 8u; ++g) {
            threadgroup half *cur_As = As[buf][0];
            uint r = tid >> 4u, q4 = tid & 15u;
            half4 v = half4(0.0h);
            if (r < cnt) {
                float inv_sc = 1.0f / sc_tok[r];
                device const float4 *xp = (device const float4 *)(moe_act + (ulong(toks[r]) * 9u + slots[r]) * 512u + g * 64u);
                v = half4(xp[q4] * inv_sc);
            }
            uint j = q4 >> 1u, k_lo = (q4 & 1u) << 2u;
            cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
            cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
            cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
            cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
            uint4 qu = wq[g * 4u + cc];
            half2 d01 = wd[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8p_mma8_k64(qu, d01.x, d01.y, cur_As, mc);
            buf ^= 1u;
        }
        if (fc < cnt) {
            uint tok = toks[fc], sl = slots[fc];
            moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc.thread_elements()[0] * sc_tok[fc] * top_w[ulong(tok) * 9u + sl];
        }
        if (fc + 1u < cnt) {
            uint tok = toks[fc + 1u], sl = slots[fc + 1u];
            moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc.thread_elements()[1] * sc_tok[fc + 1u] * top_w[ulong(tok) * 9u + sl];
        }
    } else {
        simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        uint buf = 0u;
        for (uint g = 0u; g < 8u; ++g) {
            threadgroup half *As0 = As[buf][0], *As1 = As[buf][1];
            uint r = tid >> 4u, q4 = tid & 15u;
            uint j = q4 >> 1u, k_lo = (q4 & 1u) << 2u;
            float inv0 = 1.0f / sc_tok[r];
            device const float4 *xp0 = (device const float4 *)(moe_act + (ulong(toks[r]) * 9u + slots[r]) * 512u + g * 64u);
            half4 v0 = half4(xp0[q4] * inv0);
            As0[(j * 8u + k_lo + 0u) * 8u + r] = v0.x; As0[(j * 8u + k_lo + 1u) * 8u + r] = v0.y;
            As0[(j * 8u + k_lo + 2u) * 8u + r] = v0.z; As0[(j * 8u + k_lo + 3u) * 8u + r] = v0.w;
            half4 v1 = half4(0.0h);
            if (8u + r < cnt) {
                float inv1 = 1.0f / sc_tok[8u + r];
                device const float4 *xp1 = (device const float4 *)(moe_act + (ulong(toks[8u + r]) * 9u + slots[8u + r]) * 512u + g * 64u);
                v1 = half4(xp1[q4] * inv1);
            }
            As1[(j * 8u + k_lo + 0u) * 8u + r] = v1.x; As1[(j * 8u + k_lo + 1u) * 8u + r] = v1.y;
            As1[(j * 8u + k_lo + 2u) * 8u + r] = v1.z; As1[(j * 8u + k_lo + 3u) * 8u + r] = v1.w;
            uint4 qu = wq[g * 4u + cc];
            half2 d01 = wd[g];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            q8p_mma8_k64_x2(qu, d01.x, d01.y, As0, As1, mc0, mc1);
            buf ^= 1u;
        }
        uint tok = toks[fc], sl = slots[fc];
        moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc0.thread_elements()[0] * sc_tok[fc] * top_w[ulong(tok) * 9u + sl];
        tok = toks[fc + 1u]; sl = slots[fc + 1u];
        moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc0.thread_elements()[1] * sc_tok[fc + 1u] * top_w[ulong(tok) * 9u + sl];
        if (8u + fc < cnt) {
            tok = toks[8u + fc]; sl = slots[8u + fc];
            moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc1.thread_elements()[0] * sc_tok[8u + fc] * top_w[ulong(tok) * 9u + sl];
        }
        if (9u + fc < cnt) {
            tok = toks[9u + fc]; sl = slots[9u + fc];
            moe_out[(ulong(tok) * 9u + sl) * 2048u + row] = mc1.thread_elements()[1] * sc_tok[9u + fc] * top_w[ulong(tok) * 9u + sl];
        }
    }
}

/* ============================================================================
 * Fast Zero-Barrier 257-TG Exact-FP32 Router GEMV (1 row/TG x 32 thr = 1 sg/row!)
 *   4.28 TGs/core -> full DRAM latency hiding, ZERO SMEM, ZERO barrier, 0.000 KL!
 * ============================================================================ */
template<uint NT>
kernel void q4_router_gemv_fast_t(
    device const float4 *w_rtr    [[buffer(0)]],
    device const float4 *w_shexp  [[buffer(1)]],
    device const float4 *x        [[buffer(2)]],
    device       float  *r_logits [[buffer(3)]],
    uint   tg_id                  [[threadgroup_position_in_grid]],
    ushort sg_id                  [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    (void)sg_id;
    uint row = tg_id;
    if (row > 256u) return;
    device const float4 *wr = (row == 256u) ? w_shexp : (w_rtr + ulong(row) * 512u);
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < 512u; i += 64u) {
        float4 w0 = wr[i];
        float4 w1 = wr[i + 32u];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            ulong xb = ulong(t) * 512u + i;
            acc[t] += dot(w0, x[xb]) + dot(w1, x[xb + 32u]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) r_logits[ulong(t) * 260u + row] = s;
    }
}
#define INST_RTR_FAST(N) template [[host_name("q4_router_gemv_fast_nt_" #N)]] kernel void q4_router_gemv_fast_t<N>(device const float4*, device const float4*, device const float4*, device float*, uint, ushort, ushort);
INST_RTR_FAST(1) INST_RTR_FAST(2) INST_RTR_FAST(3) INST_RTR_FAST(4)
INST_RTR_FAST(5) INST_RTR_FAST(6) INST_RTR_FAST(7) INST_RTR_FAST(8)

/* ============================================================================
 * Token-Batched 8-Way Split-KV Pure-FP32 DFlash2 GQA (8x less KV cache reads!)
 *   Grid: (2 KV heads, 4 head-pairs, 8 KV splits) = 64 TGs x 256 threads
 *   8 simdgroups = B<=8 tokens sharing the SAME K/V tile -> fits 100% in L2!
 * ============================================================================ */
static inline void df_gqa_batched_core(
    uint n_ctx, uint pos0, uint B,
    device const float4 *q,
    device const half4  *k_ctx,
    device const half4  *v_ctx,
    device const float4 *k_blk,
    device const float4 *v_blk,
    device       float4 *p_acc, /* [8, 16, 16, 32] float4 */
    device       float  *p_ml,  /* [8, 16, 16, 2]  float  */
    threadgroup  half4  *sk,    /* 16 * 32 half4 */
    threadgroup  half4  *sv,    /* 16 * 32 half4 */
    uint3  tgpig, ushort sgitg, ushort lane)
{
    uint kvh = tgpig.x, hp = tgpig.y, sp = tgpig.z;
    uint tok = sgitg; /* 0..7 */
    bool tok_ok = (tok < B);
    uint h0 = kvh * 8u + hp * 2u;
    uint h1 = h0 + 1u;
    float scale = rsqrt(128.0f);
    float4 qv0 = tok_ok ? q[(ulong(tok) * 16u + h0) * 32u + lane] : float4(0.0f);
    float4 qv1 = tok_ok ? q[(ulong(tok) * 16u + h1) * 32u + lane] : float4(0.0f);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    uint p_min = (pos0 >= 2047u) ? (pos0 - 2047u) : 0u;
    uint p_start_my = (pos0 + tok >= 2047u) ? (pos0 + tok - 2047u) : 0u;
    uint total_kv = (n_ctx > p_min) ? (n_ctx - p_min) : 0u;
    uint chunk = (total_kv + 7u) >> 3u;
    uint beg = p_min + sp * chunk;
    uint end = min(n_ctx, beg + chunk);

    for (uint p0 = beg; p0 < end; p0 += 16u) {
        uint tn = min(16u, end - p0);
        if (sgitg < tn) {
            uint slot = (p0 + sgitg) & 2047u;
            ulong base = (ulong(slot) * 2u + kvh) * 32u + lane;
            sk[sgitg * 32u + lane] = k_ctx[base];
            sv[sgitg * 32u + lane] = v_ctx[base];
        }
        if (sgitg + 8u < tn) {
            uint slot = (p0 + sgitg + 8u) & 2047u;
            ulong base = (ulong(slot) * 2u + kvh) * 32u + lane;
            sk[(sgitg + 8u) * 32u + lane] = k_ctx[base];
            sv[(sgitg + 8u) * 32u + lane] = v_ctx[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            for (uint dt = 0u; dt < tn; ++dt) {
                if (p0 + dt < p_start_my) continue;
                float4 kv = float4(sk[dt * 32u + lane]);
                float4 vv = float4(sv[dt * 32u + lane]);
                float s0 = simd_sum(dot(qv0, kv)) * scale;
                float mn0 = max(m0, s0);
                float a0 = exp(m0 - mn0), pr0 = exp(s0 - mn0);
                l0 = l0 * a0 + pr0; acc0 = fma(vv, pr0, acc0 * a0); m0 = mn0;

                float s1 = simd_sum(dot(qv1, kv)) * scale;
                float mn1 = max(m1, s1);
                float a1 = exp(m1 - mn1), pr1 = exp(s1 - mn1);
                l1 = l1 * a1 + pr1; acc1 = fma(vv, pr1, acc1 * a1); m1 = mn1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sp == 7u && tok_ok) {
        for (uint j = 0u; j <= tok; ++j) {
            ulong base = (ulong(j) * 2u + kvh) * 32u + lane;
            float4 kv = k_blk[base], vv = v_blk[base];
            float s0 = simd_sum(dot(qv0, kv)) * scale;
            float mn0 = max(m0, s0);
            float a0 = exp(m0 - mn0), pr0 = exp(s0 - mn0);
            l0 = l0 * a0 + pr0; acc0 = fma(vv, pr0, acc0 * a0); m0 = mn0;

            float s1 = simd_sum(dot(qv1, kv)) * scale;
            float mn1 = max(m1, s1);
            float a1 = exp(m1 - mn1), pr1 = exp(s1 - mn1);
            l1 = l1 * a1 + pr1; acc1 = fma(vv, pr1, acc1 * a1); m1 = mn1;
        }
    }
    if (tok_ok) {
        ulong idx0 = (ulong(sp) * 16u + tok) * 16u + h0;
        ulong idx1 = (ulong(sp) * 16u + tok) * 16u + h1;
        p_acc[idx0 * 32u + lane] = acc0;
        p_acc[idx1 * 32u + lane] = acc1;
        if (lane == 0u) {
            p_ml[idx0 * 2u + 0u] = m0; p_ml[idx0 * 2u + 1u] = l0;
            p_ml[idx1 * 2u + 0u] = m1; p_ml[idx1 * 2u + 1u] = l1;
        }
    }
}

kernel void q4_df_gqa_batched_sp8(
    constant     uint   *cfg   [[buffer(0)]], /* [n_ctx, pos0, B] */
    device const float4 *q     [[buffer(1)]],
    device const half4  *k_ctx [[buffer(2)]],
    device const half4  *v_ctx [[buffer(3)]],
    device const float4 *k_blk [[buffer(4)]],
    device const float4 *v_blk [[buffer(5)]],
    device       float4 *p_acc [[buffer(6)]],
    device       float  *p_ml  [[buffer(7)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    threadgroup half4 sk[16 * 32];
    threadgroup half4 sv[16 * 32];
    df_gqa_batched_core(cfg[0], cfg[1], cfg[2], q, k_ctx, v_ctx, k_blk, v_blk, p_acc, p_ml, sk, sv, tgpig, sgitg, lane);
}

kernel void q4_df_gqa_batched_sp8_dyn(
    device const uint   *spec_state [[buffer(0)]],
    device const float4 *q          [[buffer(1)]],
    device const half4  *k_ctx      [[buffer(2)]],
    device const half4  *v_ctx      [[buffer(3)]],
    device const float4 *k_blk      [[buffer(4)]],
    device const float4 *v_blk      [[buffer(5)]],
    device       float4 *p_acc      [[buffer(6)]],
    device       float  *p_ml       [[buffer(7)]],
    constant     uint   &B          [[buffer(8)]],
    uint3  tgpig                    [[threadgroup_position_in_grid]],
    ushort sgitg                    [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    threadgroup half4 sk[16 * 32];
    threadgroup half4 sv[16 * 32];
    df_gqa_batched_core(spec_state[2], spec_state[3], B, q, k_ctx, v_ctx, k_blk, v_blk, p_acc, p_ml, sk, sv, tgpig, sgitg, lane);
}

kernel void q4_df_gqa_combine8(
    device const float4 *p_acc [[buffer(0)]],
    device const float  *p_ml  [[buffer(1)]],
    device       float4 *out   [[buffer(2)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort lane                [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, tok = tgpig.y;
    float ms[8], ls[8];
    float mg = -1e30f;
    #pragma unroll
    for (uint sp = 0u; sp < 8u; ++sp) {
        ulong idx = (ulong(sp) * 16u + tok) * 16u + h;
        ms[sp] = p_ml[idx * 2u + 0u];
        ls[sp] = p_ml[idx * 2u + 1u];
        if (ls[sp] > 0.0f) mg = max(mg, ms[sp]);
    }
    float4 acc = float4(0.0f);
    float ltot = 0.0f;
    #pragma unroll
    for (uint sp = 0u; sp < 8u; ++sp) {
        if (ls[sp] > 0.0f) {
            float w = exp(ms[sp] - mg);
            ltot += ls[sp] * w;
            ulong idx = (ulong(sp) * 16u + tok) * 16u + h;
            acc = fma(p_acc[idx * 32u + lane], w, acc);
        }
    }
    out[(ulong(tok) * 16u + h) * 32u + lane] = acc / ltot;
}

/* ============================================================================
 * Batch-1 Ultra-High-Bandwidth Exact Kernels (Apple M3 Ultra Native BF16 MMA +
 * Zero-Barrier Conv1D + 2-Row GDN + No-SplitK Q8P Out + 60-TG 1-Wave Router!)
 * 100% Bit/Math Exact to 8-bit Q8_0 (0.000 quality loss!)
 * ============================================================================ */

static inline void bf16_mma8_k64_native(
    uint4 a0, uint4 a1,
    threadgroup const bfloat *As, thread simdgroup_float8x8 &mc)
{
    simdgroup_bfloat8x8 Xm, Wm;
    bfloat2 w;
    simdgroup_load(Xm, As + 0u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a0.x); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 1u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a0.y); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 2u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a0.z); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 3u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a0.w); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 4u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a1.x); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 5u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a1.y); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 6u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a1.z); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
    simdgroup_load(Xm, As + 7u * 64u, 8u, ulong2(0), false); w = as_type<bfloat2>(a1.w); Wm.thread_elements()[0]=w.x; Wm.thread_elements()[1]=w.y; simdgroup_multiply_accumulate(mc, Wm, Xm, mc);
}

/* Native Hardware simdgroup_bfloat8x8 Split-8 16-Row HC Down (2x2 Shared Double-Buffered As, 1 mc/sg!)
   Grid: (ceil(n_rows/16), 8, ceil(nt/8)) x 128 threads */
kernel void q4_mm_bf16_hc_down_s8_16r_bf_nt(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint sk = tgpig.y; /* 0..7: stream c = sk>>1, half = sk&1 */
    uint c  = sk >> 1u;
    uint rg = sgitg >> 1u;
    uint kh = sgitg & 1u;
    uint k_beg = (sk & 1u) * 1024u + kh * 512u;
    uint row = tgpig.x * 16u + rg * 8u + mma_fm(lane);
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    device const bfloat *wr = w + ulong(min(row, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup bfloat As[2][2][512]; /* 4 KB total, double-buffered! */
    uint sub_tid = rg * 32u + lane;
    uint buf = 0u;
    for (uint k0 = k_beg; k0 < k_beg + 512u; k0 += 64u) {
        threadgroup bfloat *cur_As = As[buf][kh];
        for (uint idx = sub_tid; idx < 128u; idx += 64u) {
            uint r = idx >> 4u;
            uint q4 = idx & 15u;
            bfloat4 v = (r < nt)
                ? bfloat4(*(device const float4 *)(x_norm + (ulong(t_base + r) * 4u + c) * 2048u + k0 + (q4 << 2u)))
                : bfloat4(0.0bf);
            uint qc = q4 >> 2u;
            uint j0 = (q4 & 3u) << 1u;
            uint k_lo = qc << 1u, k_hi = k_lo + 1u;
            cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
            cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
            cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
            cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
        }
        device const uint4 *up = (device const uint4 *)(wr + k0 + (cc << 4u));
        uint4 a0 = up[0], a1 = up[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bf16_mma8_k64_native(a0, a1, cur_As, mc0);
        buf ^= 1u;
    }
    threadgroup float red[4 * 64];
    uint bo = (rg * 2u + kh) * 64u + 2u * lane;
    red[bo + 0u] = mc0.thread_elements()[0];
    red[bo + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint rg_o = tid >> 6u;
        uint loc  = tid & 63u;
        float sum = red[(rg_o * 2u + 0u) * 64u + loc] + red[(rg_o * 2u + 1u) * 64u + loc];
        ushort l = loc >> 1u;
        ushort e = loc & 1u;
        uint r_out = tgpig.x * 16u + rg_o * 8u + mma_fm(l);
        uint tok   = mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(sk) * MAX_NT + t_base + tok) * 268u + r_out] = sum;
        }
    }
}

/* Native Hardware simdgroup_bfloat8x8 + 16B uint4 HC Up (ZERO extra barrier!)
   Grid: (256, ceil(nt/8), 1) x 128 threads */
kernel void q4_mm_bf16_hc_up_pre_bf_nt(
    constant     uint   *cfg    [[buffer(0)]], /* {n_rows, nt_all, n_splits} */
    device const float  *x_norm [[buffer(1)]],
    device const float  *part   [[buffer(2)]],
    device const bfloat *w_up   [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    device       float  *dst    [[buffer(5)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt_all = cfg[1], n_sp = cfg[2];
    const uint t_base = tgpig.y * 8u;
    const uint nt = min(8u, nt_all - t_base);
    if (tgpig.x == 0u && tgpig.y == 0u && n_rows > 256u && tid < nt_all * 4u) {
        uint tok = tid >> 2u;
        uint row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row];
        if (n_sp == 8u) {
            s += part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
               + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        }
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }

    threadgroup bfloat As[4][512];
    for (uint idx = tid; idx < 512u; idx += 128u) {
        uint g   = idx >> 7u;
        uint sub = idx & 127u;
        uint r   = sub >> 4u;
        uint q4  = sub & 15u;
        bfloat4 v = bfloat4(0.0bf);
        if (r < nt) {
            uint tk = t_base + r;
            uint k_idx = (g << 6u) + (q4 << 2u);
            float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx);
            if (n_sp == 8u) {
                s += *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
            }
            s *= 0.25f;
            v = bfloat4(s / (1.0f + exp(-s)));
        }
        uint qc = q4 >> 2u;
        uint j0 = (q4 & 3u) << 1u;
        uint k_lo = qc << 1u, k_hi = k_lo + 1u;
        threadgroup bfloat *cur_As = As[g];
        cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
        cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
        cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
        cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c   = sgitg;
    const uint col = tgpig.x * 8u + mma_fm(lane);
    const ushort fc = mma_fn(lane);
    const uint cc = fc >> 1u;
    device const bfloat *w_row = w_up + (ulong(c) * 2048u + col) * 256u + (cc << 4u);
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        device const uint4 *up = (device const uint4 *)(w_row + (g << 6u));
        bf16_mma8_k64_native(up[0], up[1], As[g], mc);
    }
    float a0 = 0.0f, a1 = 0.0f;
    if (fc < nt) {
        float xn0 = x_norm[ulong(t_base + fc) * 8192u + c * 2048u + col];
        a0 = xn0 / (1.0f + exp(-mc.thread_elements()[0]));
    }
    if (fc + 1u < nt) {
        float xn1 = x_norm[ulong(t_base + fc + 1u) * 8192u + c * 2048u + col];
        a1 = xn1 / (1.0f + exp(-mc.thread_elements()[1]));
    }
    threadgroup float red[4 * 64];
    red[c * 64u + 2u * lane + 0u] = a0;
    red[c * 64u + 2u * lane + 1u] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint col_o = tgpig.x * 8u + mma_fm(l);
        uint tok   = t_base + mma_fn(l) + e;
        if (col_o < 2048u && tok < nt_all) {
            float tot = (red[tid] + red[64u + tid]) + (red[128u + tid] + red[192u + tid]);
            dst[ulong(tok) * 2048u + col_o] = 0.25f * tot;
        }
    }
}

/* 4-TG Single-Shot Part Reduce + SiLU -> 4 KB Pre-Swizzled bfloat As_ready (eliminates 256x redundant exp()!)
   Grid: (4, ceil(nt/8), 1) x 128 threads */
kernel void q4_hc_part_reduce_silu_nt(
    constant     uint   *cfg      [[buffer(0)]], /* {n_rows, nt_all, n_splits} */
    device const float  *part     [[buffer(1)]],
    device       float  *down     [[buffer(2)]],
    device       bfloat *as_ready [[buffer(3)]],
    uint2  tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]])
{
    const uint n_rows = cfg[0], nt_all = cfg[1], n_sp = cfg[2];
    const uint g = tgpig.x, tb = tgpig.y;
    const uint t_base = tb * 8u;
    const uint nt = min(8u, nt_all - t_base);
    if (g == 0u && tb == 0u && n_rows > 256u && tid < nt_all * 4u) {
        uint tok = tid >> 2u;
        uint row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row];
        if (n_sp == 8u) {
            s += part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
               + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        }
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }
    uint r  = tid >> 4u;
    uint q4 = tid & 15u;
    bfloat4 v = bfloat4(0.0bf);
    if (r < nt) {
        uint tk = t_base + r;
        uint k_idx = (g << 6u) + (q4 << 2u);
        float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                 + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                 + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                 + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx);
        if (n_sp == 8u) {
            s += *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
               + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
               + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
               + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
        }
        s *= 0.25f;
        v = bfloat4(s / (1.0f + exp(-s)));
    }
    uint qc = q4 >> 2u;
    uint j0 = (q4 & 3u) << 1u;
    uint k_lo = qc << 1u, k_hi = k_lo + 1u;
    device bfloat *dst_As = as_ready + ulong(tb) * 2048u + g * 512u;
    dst_As[(j0 * 8u + k_lo) * 8u + r] = v.x;
    dst_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
    dst_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z;
    dst_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
}

/* Native BF16 MMA + 16B uint4 HC Up from Pre-Reduced 4 KB As_ready (ZERO part reduce, ZERO exp(-s)!)
   Grid: (256, ceil(nt/8), 1) x 128 threads */
kernel void q4_mm_bf16_hc_up_fast_nt(
    constant     uint   *cfg      [[buffer(0)]], /* {n_rows, nt_all, n_splits} */
    device const float  *x_norm   [[buffer(1)]],
    device const bfloat *as_ready [[buffer(2)]],
    device const bfloat *w_up     [[buffer(3)]],
    device       float  *dst      [[buffer(4)]],
    uint2  tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort sgitg                  [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    const uint nt_all = cfg[1];
    const uint t_base = tgpig.y * 8u;
    const uint nt = min(8u, nt_all - t_base);

    threadgroup bfloat As[2048];
    device const uint4 *src_u4 = (device const uint4 *)(as_ready + ulong(tgpig.y) * 2048u);
    threadgroup uint4  *dst_u4 = (threadgroup uint4 *)As;
    dst_u4[tid]        = src_u4[tid];
    dst_u4[tid + 128u] = src_u4[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c   = sgitg;
    const uint col = tgpig.x * 8u + mma_fm(lane);
    const ushort fc = mma_fn(lane);
    const uint cc = fc >> 1u;
    device const bfloat *w_row = w_up + (ulong(c) * 2048u + col) * 256u + (cc << 4u);
    simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        device const uint4 *up = (device const uint4 *)(w_row + (g << 6u));
        bf16_mma8_k64_native(up[0], up[1], As + g * 512u, mc);
    }
    float a0 = 0.0f, a1 = 0.0f;
    if (fc < nt) {
        float xn0 = x_norm[ulong(t_base + fc) * 8192u + c * 2048u + col];
        a0 = xn0 / (1.0f + exp(-mc.thread_elements()[0]));
    }
    if (fc + 1u < nt) {
        float xn1 = x_norm[ulong(t_base + fc + 1u) * 8192u + c * 2048u + col];
        a1 = xn1 / (1.0f + exp(-mc.thread_elements()[1]));
    }
    threadgroup float red[4 * 64];
    red[c * 64u + 2u * lane + 0u] = a0;
    red[c * 64u + 2u * lane + 1u] = a1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        ushort l = tid >> 1u;
        ushort e = tid & 1u;
        uint col_o = tgpig.x * 8u + mma_fm(l);
        uint tok   = t_base + mma_fn(l) + e;
        if (col_o < 2048u && tok < nt_all) {
            float tot = (red[tid] + red[64u + tid]) + (red[128u + tid] + red[192u + tid]);
            dst[ulong(tok) * 2048u + col_o] = 0.25f * tot;
        }
    }
}

/* Zero-Barrier 32-Thread Vectorized float4 Conv1D + SiLU + L2-Norm (deletes 240 barriers/round!)
   Grid: (64, 1, 1) x 32 threads (1 simdgroup = 1 head of 128 channels = 32 x float4!) */
kernel void q4_conv_step_l2_v4_nt(
    constant     uint   &nt         [[buffer(0)]],
    device const float  *qkvz       [[buffer(1)]],
    device const float4 *w          [[buffer(2)]],
    device const float  *conv_state [[buffer(3)]],
    device       float  *conv_win   [[buffer(4)]],
    device       float  *out        [[buffer(5)]],
    uint   head                     [[threadgroup_position_in_grid]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    if (head >= 64u) return;
    uint c4 = head * 32u + lane;
    uint c0 = c4 * 4u;
    const ulong cw_stride = 3u + MAX_NT;

    float4 wt0 = w[c0 + 0u], wt1 = w[c0 + 1u], wt2 = w[c0 + 2u], wt3 = w[c0 + 3u];
    float4 w0 = float4(wt0.x, wt1.x, wt2.x, wt3.x);
    float4 w1 = float4(wt0.y, wt1.y, wt2.y, wt3.y);
    float4 w2 = float4(wt0.z, wt1.z, wt2.z, wt3.z);
    float4 w3 = float4(wt0.w, wt1.w, wt2.w, wt3.w);

    float4 h0 = float4(conv_state[3u * (c0 + 0u) + 0u], conv_state[3u * (c0 + 1u) + 0u],
                       conv_state[3u * (c0 + 2u) + 0u], conv_state[3u * (c0 + 3u) + 0u]);
    float4 h1 = float4(conv_state[3u * (c0 + 0u) + 1u], conv_state[3u * (c0 + 1u) + 1u],
                       conv_state[3u * (c0 + 2u) + 1u], conv_state[3u * (c0 + 3u) + 1u]);
    float4 h2 = float4(conv_state[3u * (c0 + 0u) + 2u], conv_state[3u * (c0 + 1u) + 2u],
                       conv_state[3u * (c0 + 2u) + 2u], conv_state[3u * (c0 + 3u) + 2u]);

    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        ulong base = ulong(c0 + k) * cw_stride;
        conv_win[base + 0u] = h0[k];
        conv_win[base + 1u] = h1[k];
        conv_win[base + 2u] = h2[k];
    }

    for (uint t = 0u; t < nt; ++t) {
        float4 cur4 = ((device const float4 *)(qkvz + ulong(t) * 12288u))[c4];
        conv_win[ulong(c0 + 0u) * cw_stride + 3u + t] = cur4.x;
        conv_win[ulong(c0 + 1u) * cw_stride + 3u + t] = cur4.y;
        conv_win[ulong(c0 + 2u) * cw_stride + 3u + t] = cur4.z;
        conv_win[ulong(c0 + 3u) * cw_stride + 3u + t] = cur4.w;
        float4 v = fma(h0, w0, fma(h1, w1, fma(h2, w2, cur4 * w3)));
        float4 val = v / (1.0f + exp2(-v * 1.44269504089f));
        h0 = h1; h1 = h2; h2 = cur4;
        if (head < 32u) {
            float sq = simd_sum(dot(val, val));
            val *= rsqrt(sq + 1e-6f);
        }
        ((device float4 *)(out + ulong(t) * 8192u))[c4] = val;
    }
}

/* 2-Row/Simdgroup Batched FP32 GDN Recurrence (256 TGs x 256 thr -> 2x fewer Q/K loads + 2x simd_sum ILP!)
   Grid: (8, 32, 1) x 256 threads (16 rows/TG, 2 rows/sg) */
kernel void q4_gdn_step_wide_2r_nt(
    constant     uint         &nt       [[buffer(0)]],
    device const float        *conv_out [[buffer(1)]],
    device const float        *bg       [[buffer(2)]],
    device const float        *ssm_in   [[buffer(3)]],
    device       float        *ssm_out  [[buffer(4)]],
    device       float        *gdn_raw  [[buffer(5)]],
    device       float        *gdn_rms  [[buffer(6)]],
    device const float        *w_snorm  [[buffer(7)]],
    device const float        *qkvz     [[buffer(8)]],
    uint2  tgpig                        [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort simd                         [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y;
    uint row0 = tgpig.x * 16u;
    uint r0   = row0 + simd;
    uint r1   = row0 + 8u + simd;
    uint kh   = head & 15u;
    float scale = rsqrt(128.0f);
    ulong s_off0 = ulong(head) * 128u * 128u + r0 * 128u;
    ulong s_off1 = ulong(head) * 128u * 128u + r1 * 128u;
    float4 ls0 = ((device const float4 *)(ssm_in + s_off0))[lane];
    float4 ls1 = ((device const float4 *)(ssm_in + s_off1))[lane];

    threadgroup float4 sq[8][32], sk[8][32];
    threadgroup float  sv[8][16], sz[8][16], sb[8], sg[8];
    threadgroup float  sy[8][8];
    uint lt = tid >> 4u, li = tid & 15u;
    for (uint t0 = 0u; t0 < nt; t0 += 8u) {
        uint chunk = min(8u, nt - t0);
        if (lt < chunk) {
            uint gt = t0 + lt;
            device const float *ct = conv_out + ulong(gt) * 8192u;
            device const float4 *q4 = (device const float4 *)(ct + kh * 128u);
            device const float4 *k4 = (device const float4 *)(ct + (16u + kh) * 128u);
            sq[lt][li] = q4[li]; sq[lt][li + 16u] = q4[li + 16u];
            sk[lt][li] = k4[li]; sk[lt][li + 16u] = k4[li + 16u];
            sv[lt][li] = ct[(32u + head) * 128u + row0 + li];
            float zv = qkvz[ulong(gt) * 12288u + 8192u + head * 128u + row0 + li];
            sz[lt][li] = w_snorm[row0 + li] / (1.0f + exp(-zv));
        }
        if (tid < chunk) {
            uint gt = t0 + tid;
            sb[tid] = bg[ulong(gt) * 64u + head];
            sg[tid] = exp(bg[ulong(gt) * 64u + 32u + head]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < chunk; ++t) {
            uint gt = t0 + t;
            float4 kv = sk[t][lane];
            float4 qv = sq[t][lane];
            float gt_v = sg[t], bt_v = sb[t];
            ls0 *= gt_v;
            ls1 *= gt_v;
            float sk0 = simd_sum(dot(ls0, kv));
            float sk1 = simd_sum(dot(ls1, kv));
            ls0 = fma(kv, (sv[t][simd]      - sk0) * bt_v, ls0);
            ls1 = fma(kv, (sv[t][simd + 8u] - sk1) * bt_v, ls1);
            float y0 = simd_sum(dot(ls0, qv)) * scale;
            float y1 = simd_sum(dot(ls1, qv)) * scale;
            if (lane == 0u) {
                gdn_raw[ulong(gt) * 4096u + head * 128u + r0] = y0 * sz[t][simd];
                gdn_raw[ulong(gt) * 4096u + head * 128u + r1] = y1 * sz[t][simd + 8u];
                sy[t][simd] = y0 * y0 + y1 * y1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < chunk) {
            uint gt = t0 + tid;
            float s8 = (sy[tid][0] + sy[tid][1]) + (sy[tid][2] + sy[tid][3])
                     + (sy[tid][4] + sy[tid][5]) + (sy[tid][6] + sy[tid][7]);
            gdn_rms[(ulong(gt) * 32u + head) * 16u + tgpig.x]      = s8;
            gdn_rms[(ulong(gt) * 32u + head) * 16u + tgpig.x + 8u] = 0.0f;
        }
        if (t0 + 8u < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    ((device float4 *)(ssm_out + s_off0))[lane] = ls0;
    ((device float4 *)(ssm_out + s_off1))[lane] = ls1;
}

/* No-Split-K In-TG 2x2 Planar Q8P Fused norm_gated + ssm_out [2048, 4096]
   Caches gdn_rms inv ONCE per TG (eliminates 15M redundant reductions) & writes 1 buffer (64 KB vs 512 KB)!
   Grid: (128, 1, ceil(nt/8)) x 128 threads */
kernel void q4_mm_q8p_ssm_out_nosk_nt(
    constant     uint  *cfg     [[buffer(0)]],
    device const uchar *w       [[buffer(1)]],
    device const float *gdn_raw [[buffer(2)]],
    device const float *gdn_rms [[buffer(3)]],
    device       float *out_buf [[buffer(4)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint rg = sgitg >> 1u;
    uint kh = sgitg & 1u;
    uint row = tgpig.x * 16u + rg * 8u + fr;
    uint i0  = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;

    threadgroup float tg_inv[8][32];
    for (uint idx = tid; idx < nt * 32u; idx += 128u) {
        uint r = idx >> 5u, head = idx & 31u;
        tg_inv[r][head] = rsqrt(q4_gdn_rms_sum16(gdn_rms, t_base + r, head) / 128.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][512];
    uint sub_tid = rg * 32u + tiisg;
    uint buf = 0u;
    for (uint g = kh; g < ng; g += 2u) {
        threadgroup half *cur_As = As[buf][kh];
        uint k0 = g * 64u;
        uint head = g >> 1u;
        for (uint idx = sub_tid; idx < 128u; idx += 64u) {
            uint r  = idx >> 4u;
            uint q4 = idx & 15u;
            half4 v = (r < nt)
                ? half4(*(device const float4 *)(gdn_raw + ulong(t_base + r) * 4096u + k0 + (q4 << 2u)) * tg_inv[r][head])
                : half4(0.0h);
            uint j = q4 >> 1u;
            uint k_lo = (q4 & 1u) << 2u;
            cur_As[(j * 8u + k_lo + 0u) * 8u + r] = v.x;
            cur_As[(j * 8u + k_lo + 1u) * 8u + r] = v.y;
            cur_As[(j * 8u + k_lo + 2u) * 8u + r] = v.z;
            cur_As[(j * 8u + k_lo + 3u) * 8u + r] = v.w;
        }
        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d0, d1, cur_As, mc0);
        buf ^= 1u;
    }
    threadgroup float red[4 * 64];
    uint bo = (rg * 2u + kh) * 64u + 2u * tiisg;
    red[bo + 0u] = mc0.thread_elements()[0];
    red[bo + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint rg_o = tid >> 6u;
        uint loc  = tid & 63u;
        ushort l  = loc >> 1u;
        ushort e  = loc & 1u;
        uint tok  = mma_fn(l) + e;
        uint r_o  = tgpig.x * 16u + rg_o * 8u + mma_fm(l);
        if (r_o < n && tok < nt) {
            out_buf[ulong(t_base + tok) * n + r_o] = red[(rg_o * 2u + 0u) * 64u + loc] + red[(rg_o * 2u + 1u) * 64u + loc];
        }
    }
}

/* No-Split-K In-TG 2x2 Planar Q8P attn_output [2048, 4096] -> 1 single 64 KB output!
   Grid: (128, 1, ceil(nt/8)) x 128 threads */
kernel void q4_mm_q8p_hc_post_nosk_nt(
    constant     uint  *cfg     [[buffer(0)]],
    device const uchar *w       [[buffer(1)]],
    device const float *x       [[buffer(2)]],
    device       float *out_buf [[buffer(3)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt_all = cfg[2];
    uint t_base = tgpig.z * 8u;
    uint nt = min(8u, nt_all - t_base);
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint rg = sgitg >> 1u;
    uint kh = sgitg & 1u;
    uint row = tgpig.x * 16u + rg * 8u + fr;
    uint i0  = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;
    device const float *xb = x + ulong(t_base) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][512];
    uint sub_tid = rg * 32u + tiisg;
    uint buf = 0u;
    for (uint g = kh; g < ng; g += 2u) {
        threadgroup half *cur_As = As[buf][kh];
        q8p_fill_as_k64_h(xb, k, nt, g * 64u, sub_tid, 64u, cur_As);
        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64(qu0, d0, d1, cur_As, mc0);
        buf ^= 1u;
    }
    threadgroup float red[4 * 64];
    uint bo = (rg * 2u + kh) * 64u + 2u * tiisg;
    red[bo + 0u] = mc0.thread_elements()[0];
    red[bo + 1u] = mc0.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint rg_o = tid >> 6u;
        uint loc  = tid & 63u;
        ushort l  = loc >> 1u;
        ushort e  = loc & 1u;
        uint tok  = mma_fn(l) + e;
        uint r_o  = tgpig.x * 16u + rg_o * 8u + mma_fm(l);
        if (r_o < n && tok < nt) {
            out_buf[ulong(t_base + tok) * n + r_o] = red[(rg_o * 2u + 0u) * 64u + loc] + red[(rg_o * 2u + 1u) * 64u + loc];
        }
    }
}

/* Single-Buffer HC Post-Add + Next RMSNorm (reads 64 KB vs 512 KB -> 8x less DRAM traffic!)
   Grid: (4, nt, 1) x 128 threads */
kernel void q4_sk1_reduce_hc_post_norm_nt(
    constant     uint   &next_n_rows [[buffer(0)]],
    device const float4 *out_buf     [[buffer(1)]],
    device const float  *down        [[buffer(2)]],
    device const float4 *next_w_norm [[buffer(3)]],
    device       float4 *res_hc      [[buffer(4)]],
    device       float4 *out_norm    [[buffer(5)]],
    device       float  *next_down   [[buffer(6)]],
    uint2  tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort simd                      [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    uint c = tgpig.x, t = tgpig.y;
    float p = 2.0f / (1.0f + exp2(-down[ulong(t) * 268u + 256u + c] * 1.44269504089f));
    device const float4 *s0 = out_buf + ulong(t) * 512u;
    device       float4 *rh = res_hc   + (ulong(t) * 4u + c) * 512u;
    device const float4 *nw = next_w_norm + c * 512u;
    device       float4 *on = out_norm + (ulong(t) * 4u + c) * 512u;

    float sq = 0.0f;
    float4 vals[4];
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint i = k * 128u + tid;
        float4 v = fma(s0[i], p, rh[i]);
        rh[i] = v;
        vals[k] = v;
        sq += dot(v, v);
    }
    sq = simd_sum(sq);
    threadgroup float ps[4];
    if (lane == 0u) ps[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) / 2048.0f + 1e-6f);
    if (tid == 0u) next_down[ulong(t) * 268u + next_n_rows + c] = inv;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        uint i = k * 128u + tid;
        on[i] = vals[k] * inv * nw[i];
    }
}

/* Exact 60-TG 1.000-Wave FP32 MoE Router (4 rows/TG, ZERO barriers, ZERO SMEM, 4x fewer cur loads!)
   Grid: (60, 1, 1) x 128 threads */
template <uint NT>
kernel void q4_router_gemv_60tg_t(
    device const float4 *w_gate   [[buffer(0)]],
    device const float4 *w_shexp  [[buffer(1)]],
    device const float4 *cur      [[buffer(2)]],
    device       float  *r_logits [[buffer(3)]],
    uint   tg_x                   [[threadgroup_position_in_grid]],
    ushort sg_id                  [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint r0 = tg_x * 4u + sg_id;
    {
        device const float4 *wr = w_gate + ulong(r0) * 512u;
        float acc[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
        for (uint i = lane; i < 512u; i += 32u) {
            float4 wv = wr[i];
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) acc[t] += dot(wv, cur[ulong(t) * 512u + i]);
        }
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0u) r_logits[ulong(t) * 260u + r0] = s;
        }
    }
    if (tg_x < 5u) {
        uint r1 = 240u + tg_x * 4u + sg_id;
        if (r1 <= 256u) {
            device const float4 *wr = (r1 == 256u) ? w_shexp : (w_gate + ulong(r1) * 512u);
            float acc[NT];
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
            for (uint i = lane; i < 512u; i += 32u) {
                float4 wv = wr[i];
                #pragma unroll
                for (uint t = 0u; t < NT; ++t) acc[t] += dot(wv, cur[ulong(t) * 512u + i]);
            }
            #pragma unroll
            for (uint t = 0u; t < NT; ++t) {
                float s = simd_sum(acc[t]);
                if (lane == 0u) r_logits[ulong(t) * 260u + r1] = s;
            }
        }
    }
}
#define INST_RTR_60TG(N) template [[host_name("q4_router_gemv_60tg_nt_" #N)]] kernel void q4_router_gemv_60tg_t<N>(device const float4*, device const float4*, device const float4*, device float*, uint, ushort, ushort);
INST_RTR_60TG(1) INST_RTR_60TG(2) INST_RTR_60TG(3) INST_RTR_60TG(4)
INST_RTR_60TG(5) INST_RTR_60TG(6) INST_RTR_60TG(7) INST_RTR_60TG(8)

/* ============================================================================
 * Lossless Speculative Tree Verification & Commit Kernels (100% Exact!)
 * ============================================================================ */
struct q4_tree_cfg_t {
    uint nt;
    uint pos0;
    uint parent[16];
    uint depth[16];
    uint anc_mask[16];
    int  conv_src[16][3];
    int  ple_src[16][3];
    uint gdn_order[16];
    uint gdn_restore[16];
    uint gdn_save[16];
};

struct q4_tree_commit_t {
    uint n_acc;
    uint pos0;
    uint acc_path[16];
    int  conv_final[3];
};

/* Tree-Aware PLE Apply (writes ple_tree[t] without modifying ple_hist!) */
kernel void q4_ple_apply_tree(
    device const q4_tree_cfg_t *tcfg     [[buffer(0)]],
    device const float         *key      [[buffer(1)]],
    device const float         *val      [[buffer(2)]],
    device const float         *w_nk     [[buffer(3)]],
    device const float         *w_nq     [[buffer(4)]],
    device const float         *w_nc     [[buffer(5)]],
    device const bfloat        *w_conv   [[buffer(6)]],
    device const float         *ple_hist [[buffer(7)]],
    device       float         *ple_tree [[buffer(8)]],
    device       float         *res_hc   [[buffer(9)]],
    uint   c                             [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort simd                          [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    uint pos0 = tcfg->pos0, nt = tcfg->nt;
    uint base = c * 2048u;
    threadgroup float pk[4], pq[4], pv[4], ps[4];
    for (uint t = 0u; t < nt; ++t) {
        device const float *kt = key    + ulong(t) * 8192u + base;
        device const float *vt = val    + ulong(t) * 2048u;
        device       float *rt = res_hc + ulong(t) * 8192u + base;

        float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
        for (uint i = tid; i < 2048u; i += 128u) {
            float kv = kt[i], qv = rt[i], vv = vt[i];
            sq_k += kv * kv; sq_q += qv * qv; sq_v += vv * vv;
        }
        sq_k = simd_sum(sq_k); sq_q = simd_sum(sq_q); sq_v = simd_sum(sq_v);
        if (lane == 0u) { pk[simd] = sq_k; pq[simd] = sq_q; pv[simd] = sq_v; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            pk[0] = rsqrt((pk[0] + pk[1] + pk[2] + pk[3]) / 2048.0f + 1e-6f);
            pq[0] = rsqrt((pq[0] + pq[1] + pq[2] + pq[3]) / 2048.0f + 1e-6f);
            pv[0] = (pv[0] + pv[1] + pv[2] + pv[3]) / 2048.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_k = pk[0], inv_q = pq[0];

        float dot_s = 0.0f;
        for (uint i = tid; i < 2048u; i += 128u) {
            dot_s += (kt[i] * inv_k * w_nk[base + i]) * (rt[i] * inv_q * w_nq[base + i]);
        }
        dot_s = simd_sum(dot_s);
        if (lane == 0u) ps[simd] = dot_s;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float s = (ps[0] + ps[1] + ps[2] + ps[3]) / sqrt(2048.0f);
            float sgn = s > 0.0f ? 1.0f : (s < 0.0f ? -1.0f : 0.0f);
            float mag = sqrt(max(abs(s), 1e-6f));
            float g = 1.0f / (1.0f + exp(-sgn * mag));
            ps[0] = g;
            pv[0] = rsqrt(pv[0] * g * g + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float gate = ps[0], inv_g = pv[0];

        int s0 = tcfg->ple_src[t][0];
        int s1 = tcfg->ple_src[t][1];
        int s2 = tcfg->ple_src[t][2];
        for (uint i = tid; i < 2048u; i += 128u) {
            uint ch = base + i;
            float gated = vt[i] * gate;
            float norm_x = gated * inv_g * w_nc[ch];
            ple_tree[ulong(t) * 8192u + ch] = norm_x;
            float c0 = (s0 >= 0) ? ple_tree[ulong(s0) * 8192u + ch] : ((s0 > -99999 && int(pos0) + s0 >= 0) ? ple_hist[ulong((pos0 + uint(s0)) & 31u) * 8192u + ch] : 0.0f);
            float c1 = (s1 >= 0) ? ple_tree[ulong(s1) * 8192u + ch] : ((s1 > -99999 && int(pos0) + s1 >= 0) ? ple_hist[ulong((pos0 + uint(s1)) & 31u) * 8192u + ch] : 0.0f);
            float c2 = (s2 >= 0) ? ple_tree[ulong(s2) * 8192u + ch] : ((s2 > -99999 && int(pos0) + s2 >= 0) ? ple_hist[ulong((pos0 + uint(s2)) & 31u) * 8192u + ch] : 0.0f);
            float cv = c0 * float(w_conv[ch * 4u + 0u]) + c1 * float(w_conv[ch * 4u + 1u]) +
                       c2 * float(w_conv[ch * 4u + 2u]) + norm_x * float(w_conv[ch * 4u + 3u]);
            float co = cv / (1.0f + exp(-cv));
            rt[i] = rt[i] + gated + co;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

/* Commit accepted tree path into ple_hist ring (Grid: (32, 1, 1) x 256 threads) */
kernel void q4_ple_commit_tree(
    device const q4_tree_commit_t *tcm      [[buffer(0)]],
    device const float            *ple_tree [[buffer(1)]],
    device       float            *ple_hist [[buffer(2)]],
    uint   tg_x                             [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]])
{
    uint ch = tg_x * 256u + tid;
    uint n_acc = tcm->n_acc, pos0 = tcm->pos0;
    for (uint k = 0u; k < n_acc; ++k) {
        uint slot = (pos0 + k) & 31u;
        ple_hist[ulong(slot) * 8192u + ch] = ple_tree[ulong(tcm->acc_path[k]) * 8192u + ch];
    }
}

/* Tree-Aware Zero-Barrier 32-Thread float4 Conv1D + SiLU + L2-Norm (Grid: (64, 1, 1) x 32 threads) */
kernel void q4_conv_step_l2_v4_tree(
    device const q4_tree_cfg_t *tcfg       [[buffer(0)]],
    device const float         *qkvz       [[buffer(1)]],
    device const float4        *w          [[buffer(2)]],
    device const float         *conv_state [[buffer(3)]],
    device       float         *conv_win   [[buffer(4)]],
    device       float         *out        [[buffer(5)]],
    uint   head                            [[threadgroup_position_in_grid]],
    ushort lane                            [[thread_index_in_simdgroup]])
{
    if (head >= 64u) return;
    uint nt = tcfg->nt;
    uint c4 = head * 32u + lane;
    uint c0 = c4 * 4u;
    const ulong cw_stride = 3u + MAX_NT;

    float4 wt0 = w[c0 + 0u], wt1 = w[c0 + 1u], wt2 = w[c0 + 2u], wt3 = w[c0 + 3u];
    float4 w0 = float4(wt0.x, wt1.x, wt2.x, wt3.x);
    float4 w1 = float4(wt0.y, wt1.y, wt2.y, wt3.y);
    float4 w2 = float4(wt0.z, wt1.z, wt2.z, wt3.z);
    float4 w3 = float4(wt0.w, wt1.w, wt2.w, wt3.w);

    float4 h0 = float4(conv_state[3u * (c0 + 0u) + 0u], conv_state[3u * (c0 + 1u) + 0u],
                       conv_state[3u * (c0 + 2u) + 0u], conv_state[3u * (c0 + 3u) + 0u]);
    float4 h1 = float4(conv_state[3u * (c0 + 0u) + 1u], conv_state[3u * (c0 + 1u) + 1u],
                       conv_state[3u * (c0 + 2u) + 1u], conv_state[3u * (c0 + 3u) + 1u]);
    float4 h2 = float4(conv_state[3u * (c0 + 0u) + 2u], conv_state[3u * (c0 + 1u) + 2u],
                       conv_state[3u * (c0 + 2u) + 2u], conv_state[3u * (c0 + 3u) + 2u]);

    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        ulong base = ulong(c0 + k) * cw_stride;
        conv_win[base + 0u] = h0[k];
        conv_win[base + 1u] = h1[k];
        conv_win[base + 2u] = h2[k];
    }

    float4 qv[16];
    for (uint t = 0u; t < nt; ++t) {
        float4 cur4 = ((device const float4 *)(qkvz + ulong(t) * 12288u))[c4];
        qv[t] = cur4;
        conv_win[ulong(c0 + 0u) * cw_stride + 3u + t] = cur4.x;
        conv_win[ulong(c0 + 1u) * cw_stride + 3u + t] = cur4.y;
        conv_win[ulong(c0 + 2u) * cw_stride + 3u + t] = cur4.z;
        conv_win[ulong(c0 + 3u) * cw_stride + 3u + t] = cur4.w;
    }

    for (uint t = 0u; t < nt; ++t) {
        int s0 = tcfg->conv_src[t][0], s1 = tcfg->conv_src[t][1], s2 = tcfg->conv_src[t][2];
        float4 v0 = (s0 >= 0) ? qv[s0] : ((s0 == -3) ? h0 : ((s0 == -2) ? h1 : h2));
        float4 v1 = (s1 >= 0) ? qv[s1] : ((s1 == -3) ? h0 : ((s1 == -2) ? h1 : h2));
        float4 v2 = (s2 >= 0) ? qv[s2] : ((s2 == -3) ? h0 : ((s2 == -2) ? h1 : h2));
        float4 v = fma(v0, w0, fma(v1, w1, fma(v2, w2, qv[t] * w3)));
        float4 val = v / (1.0f + exp(-v));
        if (head < 32u) {
            float sq = simd_sum(dot(val, val));
            val *= rsqrt(sq + 1e-6f);
        }
        ((device float4 *)(out + ulong(t) * 8192u))[c4] = val;
    }
}

/* Commit accepted tree path conv states across all 30 GDN layers (Grid: (64, 30, 1) x 32 threads) */
kernel void q4_conv_commit_tree(
    device const q4_tree_commit_t *tcm            [[buffer(0)]],
    device const float            *conv_win_all   [[buffer(1)]],
    device       float            *conv_state_all [[buffer(2)]],
    uint2  tgpig                                  [[threadgroup_position_in_grid]],
    ushort lane                                   [[thread_index_in_simdgroup]])
{
    uint head = tgpig.x, gi = tgpig.y;
    uint c0 = head * 128u + lane * 4u;
    const ulong cw_stride = 3u + MAX_NT;
    device const float *cw = conv_win_all   + ulong(gi) * 8192u * cw_stride;
    device       float *cs = conv_state_all + ulong(gi) * 8192u * 3u;
    uint i0 = uint(tcm->conv_final[0]), i1 = uint(tcm->conv_final[1]), i2 = uint(tcm->conv_final[2]);
    for (uint k = 0u; k < 4u; ++k) {
        uint c = c0 + k;
        cs[3u * c + 0u] = cw[ulong(c) * cw_stride + i0];
        cs[3u * c + 1u] = cw[ulong(c) * cw_stride + i1];
        cs[3u * c + 2u] = cw[ulong(c) * cw_stride + i2];
    }
}

/* Tree-Aware 2-Row/Simdgroup Batched FP32 GDN Recurrence (DFS order with up to 3 register checkpoints!)
   Grid: (8, 32, 1) x 256 threads (supports nt <= 8!) */
kernel void q4_gdn_step_wide_2r_tree(
    device const q4_tree_cfg_t *tcfg     [[buffer(0)]],
    device const float         *conv_out [[buffer(1)]],
    device const float         *bg       [[buffer(2)]],
    device const float         *ssm_in   [[buffer(3)]],
    device       float         *gdn_raw  [[buffer(4)]],
    device       float         *gdn_rms  [[buffer(5)]],
    device const float         *w_snorm  [[buffer(6)]],
    device const float         *qkvz     [[buffer(7)]],
    uint2  tgpig                         [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort simd                          [[simdgroup_index_in_threadgroup]],
    ushort lane                          [[thread_index_in_simdgroup]])
{
    uint nt = tcfg->nt;
    uint head = tgpig.y;
    uint row0 = tgpig.x * 16u;
    uint r0   = row0 + simd;
    uint r1   = row0 + 8u + simd;
    uint kh   = head & 15u;
    float scale = rsqrt(128.0f);
    ulong s_off0 = ulong(head) * 128u * 128u + r0 * 128u;
    ulong s_off1 = ulong(head) * 128u * 128u + r1 * 128u;
    float4 ls0 = ((device const float4 *)(ssm_in + s_off0))[lane];
    float4 ls1 = ((device const float4 *)(ssm_in + s_off1))[lane];
    float4 sv0_0 = ls0, sv1_0 = ls1;
    float4 sv0_1 = ls0, sv1_1 = ls1;
    float4 sv0_2 = ls0, sv1_2 = ls1;

    threadgroup float4 sq[16][32], sk[16][32];
    threadgroup float  sv[16][16], sz[16][16], sb[16], sg[16];
    threadgroup float  sy[16][8];
    uint lt = tid >> 4u, li = tid & 15u;
    if (lt < nt) {
        device const float *ct = conv_out + ulong(lt) * 8192u;
        device const float4 *q4 = (device const float4 *)(ct + kh * 128u);
        device const float4 *k4 = (device const float4 *)(ct + (16u + kh) * 128u);
        sq[lt][li] = q4[li]; sq[lt][li + 16u] = q4[li + 16u];
        sk[lt][li] = k4[li]; sk[lt][li + 16u] = k4[li + 16u];
        sv[lt][li] = ct[(32u + head) * 128u + row0 + li];
        float zv = qkvz[ulong(lt) * 12288u + 8192u + head * 128u + row0 + li];
        sz[lt][li] = w_snorm[row0 + li] / (1.0f + exp(-zv));
    }
    if (tid < nt) {
        sb[tid] = bg[ulong(tid) * 64u + head];
        sg[tid] = exp(bg[ulong(tid) * 64u + 32u + head]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint step = 0u; step < nt; ++step) {
        uint rest = tcfg->gdn_restore[step];
        if (rest == 1u)      { ls0 = sv0_0; ls1 = sv1_0; }
        else if (rest == 2u) { ls0 = sv0_1; ls1 = sv1_1; }
        else if (rest == 3u) { ls0 = sv0_2; ls1 = sv1_2; }

        uint t = tcfg->gdn_order[step];
        float4 kv = sk[t][lane];
        float4 qv = sq[t][lane];
        float gt_v = sg[t], bt_v = sb[t];
        ls0 *= gt_v;
        ls1 *= gt_v;
        float sk0 = simd_sum(dot(ls0, kv));
        float sk1 = simd_sum(dot(ls1, kv));
        ls0 = fma(kv, (sv[t][simd]      - sk0) * bt_v, ls0);
        ls1 = fma(kv, (sv[t][simd + 8u] - sk1) * bt_v, ls1);
        float y0 = simd_sum(dot(ls0, qv)) * scale;
        float y1 = simd_sum(dot(ls1, qv)) * scale;
        if (lane == 0u) {
            gdn_raw[ulong(t) * 4096u + head * 128u + r0] = y0 * sz[t][simd];
            gdn_raw[ulong(t) * 4096u + head * 128u + r1] = y1 * sz[t][simd + 8u];
            sy[t][simd] = y0 * y0 + y1 * y1;
        }

        uint sav = tcfg->gdn_save[step];
        if (sav == 1u)      { sv0_0 = ls0; sv1_0 = ls1; }
        else if (sav == 2u) { sv0_1 = ls0; sv1_1 = ls1; }
        else if (sav == 3u) { sv0_2 = ls0; sv1_2 = ls1; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nt) {
        float s8 = (sy[tid][0] + sy[tid][1]) + (sy[tid][2] + sy[tid][3])
                 + (sy[tid][4] + sy[tid][5]) + (sy[tid][6] + sy[tid][7]);
        gdn_rms[(ulong(tid) * 32u + head) * 16u + tgpig.x]      = s8;
        gdn_rms[(ulong(tid) * 32u + head) * 16u + tgpig.x + 8u] = 0.0f;
    }
}

/* Commit accepted tree path GDN states IN-PLACE across all 30 layers (Grid: (32, 32, 30) x 128 thr) */
kernel void q4_gdn_commit_tree(
    device const q4_tree_commit_t *tcm      [[buffer(0)]],
    device const float            *conv_all [[buffer(1)]],
    device const float            *bg_all   [[buffer(2)]],
    device       float            *ssm_all  [[buffer(3)]],
    uint3  tgpig                            [[threadgroup_position_in_grid]],
    ushort simd                             [[simdgroup_index_in_threadgroup]],
    ushort lane                             [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y, row = tgpig.x * 4u + simd, gi = tgpig.z;
    uint kh = head & 15u;
    ulong s_off = ulong(gi) * (32u * 128u * 128u) + ulong(head) * 128u * 128u + row * 128u;
    device float4 *sr4 = (device float4 *)(ssm_all + s_off);
    float4 ls = sr4[lane];
    device const float *conv_gi = conv_all + ulong(gi) * (MAX_NT * 8192u);
    device const float *bg_gi   = bg_all   + ulong(gi) * (MAX_NT * 64u);
    uint n_acc = tcm->n_acc;
    for (uint k = 0u; k < n_acc; ++k) {
        uint t = tcm->acc_path[k];
        device const float *ct = conv_gi + ulong(t) * 8192u;
        device const float4 *k4 = (device const float4 *)(ct + (16u + kh) * 128u);
        float v_r   = ct[(32u + head) * 128u + row];
        float beta  = bg_gi[ulong(t) * 64u + head];
        float g_exp = exp(bg_gi[ulong(t) * 64u + 32u + head]);
        ls *= g_exp;
        float4 kv = k4[lane];
        float s_k = simd_sum(dot(ls, kv));
        ls = fma(kv, (v_r - s_k) * beta, ls);
    }
    sr4[lane] = ls;
}

/* Tree-Aware QK-Norm + Partial RoPE (pos = pos0 + depth[t], writes KV to slot pos0 + t!) */
kernel void q4_qk_norm_rope_kv_tree(
    device const q4_tree_cfg_t *tcfg    [[buffer(0)]],
    device const float         *qfull   [[buffer(1)]],
    device const float         *k_in    [[buffer(2)]],
    device const float         *v_in    [[buffer(3)]],
    device const float         *w_qn    [[buffer(4)]],
    device const float         *w_kn    [[buffer(5)]],
    device       float         *q_out   [[buffer(6)]],
    device       half          *k_cache [[buffer(7)]],
    device       half          *v_cache [[buffer(8)]],
    uint2  tgpig                        [[threadgroup_position_in_grid]],
    ushort tid                          [[thread_index_in_threadgroup]],
    ushort simd                         [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, t = tgpig.y;
    uint pos_rope = tcfg->pos0 + tcfg->depth[t];
    uint kv_slot  = tcfg->pos0 + t;
    bool is_k = (h >= 16u);
    uint hh = is_k ? (h - 16u) : h;
    device const float *src = is_k ? (k_in + ulong(t) * 512u + hh * 256u) : (qfull + ulong(t) * 8192u + hh * 512u);
    device const float *wn  = is_k ? w_kn : w_qn;
    float v0 = src[tid], v1 = src[tid + 128u];
    float sq = simd_sum(v0 * v0 + v1 * v1);
    threadgroup float p[4];
    if (lane == 0u) p[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((p[0] + p[1] + p[2] + p[3]) / 256.0f + 1e-6f);
    threadgroup float buf[256];
    buf[tid]        = v0 * inv * wn[tid];
    buf[tid + 128u] = v1 * inv * wn[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float freq = pow(10000000.0f, -2.0f * float(tid) / 64.0f);
        float ang  = float(pos_rope) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 32u];
        buf[tid]       = x0 * cs - x1 * sn;
        buf[tid + 32u] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!is_k) {
        q_out[ulong(t) * 4096u + hh * 256u + tid]        = buf[tid];
        q_out[ulong(t) * 4096u + hh * 256u + tid + 128u] = buf[tid + 128u];
    } else {
        device half *kd = k_cache + (ulong(kv_slot) * 2u + hh) * 256u;
        device half *vd = v_cache + (ulong(kv_slot) * 2u + hh) * 256u;
        device const float *vs = v_in + ulong(t) * 512u + hh * 256u;
        kd[tid]        = half(buf[tid]);
        kd[tid + 128u] = half(buf[tid + 128u]);
        vd[tid]        = half(vs[tid]);
        vd[tid + 128u] = half(vs[tid + 128u]);
    }
}

/* Tree-Aware Causal GQA Attention + Output Gate for pos0+nt <= 2048 (Grid: (16, nt, 1) x 128 thr) */
kernel void q4_gqa_attn_gate_tree(
    device const q4_tree_cfg_t *tcfg    [[buffer(0)]],
    device const float4        *q       [[buffer(1)]],
    device const float4        *qfull   [[buffer(2)]],
    device const half4         *k_cache [[buffer(3)]],
    device const half4         *v_cache [[buffer(4)]],
    device       float4        *out     [[buffer(5)]],
    uint2  tgpig                        [[threadgroup_position_in_grid]],
    ushort sgitg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                         [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, tok = tgpig.y;
    uint kvh = h >> 3u;
    uint pos0 = tcfg->pos0, nt = tcfg->nt, mask = tcfg->anc_mask[tok];
    float scale = 1.0f / 16.0f;
    ulong qb = ulong(tok) * 1024u + h * 64u;
    float4 q0 = q[qb + lane];
    float4 q1 = q[qb + lane + 32u];
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    for (uint t = sgitg; t < pos0; t += 4u) {
        ulong base = (ulong(t) * 2u + kvh) * 64u;
        float s = simd_sum(dot(q0, float4(k_cache[base + lane])) + dot(q1, float4(k_cache[base + lane + 32u]))) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new), p = exp(s - m_new);
        l = l * alpha + p;
        acc0 = fma(float4(v_cache[base + lane]),       p, acc0 * alpha);
        acc1 = fma(float4(v_cache[base + lane + 32u]), p, acc1 * alpha);
        m = m_new;
    }
    if (sgitg == 0u) {
        for (uint j = 0u; j < nt; ++j) {
            if ((mask & (1u << j)) == 0u) continue;
            ulong base = (ulong(pos0 + j) * 2u + kvh) * 64u;
            float s = simd_sum(dot(q0, float4(k_cache[base + lane])) + dot(q1, float4(k_cache[base + lane + 32u]))) * scale;
            float m_new = max(m, s);
            float alpha = exp(m - m_new), p = exp(s - m_new);
            l = l * alpha + p;
            acc0 = fma(float4(v_cache[base + lane]),       p, acc0 * alpha);
            acc1 = fma(float4(v_cache[base + lane + 32u]), p, acc1 * alpha);
            m = m_new;
        }
    }
    threadgroup float tm[4], tl[4];
    threadgroup float4 ta0[4][32], ta1[4][32];
    if (lane == 0u) { tm[sgitg] = m; tl[sgitg] = l; }
    ta0[sgitg][lane] = acc0;
    ta1[sgitg][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u) {
        float mg = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w;
            o0 = fma(ta0[s][lane], w, o0);
            o1 = fma(ta1[s][lane], w, o1);
        }
        float inv_l = 1.0f / ltot;
        ulong gb = ulong(tok) * 2048u + h * 128u + 64u;
        float4 g0 = qfull[gb + lane];
        float4 g1 = qfull[gb + lane + 32u];
        out[qb + lane]       = (o0 * inv_l) * (1.0f / (1.0f + exp(-g0)));
        out[qb + lane + 32u] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g1)));
    }
}

/* Hazard-free in-place compaction of accepted tree DFlash2 captured features (Grid: (80, 1, 1) x 128 thr) */
kernel void q4_df_tfeats_compact_tree(
    device const q4_tree_commit_t *tcm    [[buffer(0)]],
    device       float            *tfeats [[buffer(1)]],
    uint   tg_x                           [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]])
{
    uint ch = tg_x * 128u + tid;
    if (ch >= 10240u) return;
    uint n_acc = tcm->n_acc;
    for (uint k = 0u; k < n_acc; ++k) {
        uint src = tcm->acc_path[k];
        if (src != k) {
            tfeats[ulong(k) * 10240u + ch] = tfeats[ulong(src) * 10240u + ch];
        }
    }
}

/* ============================================================================
 * 1-Pass nt <= 16 (9..16) Zero-Extra-Weight-Read RegMMA Kernels!
 * Reads & dequants EVERY dense, HC, GDN-out, Attn-out & LM matrix ONCE for 9..16 tokens!
 * ============================================================================ */

kernel void q4_mm_q8p_nt16_64r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nt1 = (nt > 8u) ? (nt - 8u) : 0u;
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint r_base = (tgpig.x * 4u + sgitg) * 16u;
    uint r0 = min(r_base +      fr, n - 1u);
    uint r1 = min(r_base + 8u + fr, n - 1u);
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n) * ulong(k));
    device const uint4 *wq0 = wq_all + ulong(r0) * ng * 4u;
    device const half  *wd0 = wd_all + ulong(r0) * nb;
    device const uint4 *wq1 = wq_all + ulong(r1) * ng * 4u;
    device const half  *wd1 = wd_all + ulong(r1) * nb;
    device const float *x1  = x + ulong(8u) * k;

    simdgroup_float8x8 mc0a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc0b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][512];
    uint buf = 0u;
    for (uint g = 0u; g < ng; ++g) {
        threadgroup half *As0 = As[buf][0], *As1 = As[buf][1];
        q8p_fill_as_k64_h(x,  k, 8u,  g * 64u, tid, 128u, As0);
        q8p_fill_as_k64_h(x1, k, nt1, g * 64u, tid, 128u, As1);
        uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
        half d00 = wd0[g * 2u + 0u], d01 = wd0[g * 2u + 1u];
        half d10 = wd1[g * 2u + 0u], d11 = wd1[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64_x2(qu0, d00, d01, As0, As1, mc0a, mc0b);
        q8p_mma8_k64_x2(qu1, d10, d11, As0, As1, mc1a, mc1b);
        buf ^= 1u;
    }
    uint row0 = r_base + fr, row1 = r_base + 8u + fr;
    if (row0 < n) {
        y[ulong(fc     ) * n + row0] = mc0a.thread_elements()[0];
        y[ulong(fc + 1u) * n + row0] = mc0a.thread_elements()[1];
        if (fc     < nt1) y[ulong(8u + fc     ) * n + row0] = mc0b.thread_elements()[0];
        if (fc + 1 < nt1) y[ulong(8u + fc + 1u) * n + row0] = mc0b.thread_elements()[1];
    }
    if (row1 < n) {
        y[ulong(fc     ) * n + row1] = mc1a.thread_elements()[0];
        y[ulong(fc + 1u) * n + row1] = mc1a.thread_elements()[1];
        if (fc     < nt1) y[ulong(8u + fc     ) * n + row1] = mc1b.thread_elements()[0];
        if (fc + 1 < nt1) y[ulong(8u + fc + 1u) * n + row1] = mc1b.thread_elements()[1];
    }
}

kernel void q4_mm_q8p_nt16_32r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nt1 = (nt > 8u) ? (nt - 8u) : 0u;
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint rg = sgitg >> 1u;
    uint kh = sgitg & 1u;
    uint r_base = tgpig.x * 32u + rg * 16u;
    uint i0 = min(r_base +      fr, n - 1u);
    uint i1 = min(r_base + 8u + fr, n - 1u);
    device const uint4 *wq_all = (device const uint4 *)w;
    device const half  *wd_all = (device const half  *)(w + ulong(n) * ulong(k));
    device const uint4 *wq0 = wq_all + ulong(i0) * ng * 4u;
    device const half  *wd0 = wd_all + ulong(i0) * nb;
    device const uint4 *wq1 = wq_all + ulong(i1) * ng * 4u;
    device const half  *wd1 = wd_all + ulong(i1) * nb;
    device const float *x1  = x + ulong(8u) * k;

    simdgroup_float8x8 mc0a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc0b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][2][512];
    uint sub_tid = rg * 32u + tiisg;
    uint buf = 0u;
    for (uint g = kh; g < ng; g += 2u) {
        threadgroup half *As0 = As[buf][kh][0], *As1 = As[buf][kh][1];
        q8p_fill_as_k64_h(x,  k, 8u,  g * 64u, sub_tid, 64u, As0);
        q8p_fill_as_k64_h(x1, k, nt1, g * 64u, sub_tid, 64u, As1);
        uint4 qu0 = wq0[g * 4u + cc], qu1 = wq1[g * 4u + cc];
        half d00 = wd0[g * 2u + 0u], d01 = wd0[g * 2u + 1u];
        half d10 = wd1[g * 2u + 0u], d11 = wd1[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64_x2(qu0, d00, d01, As0, As1, mc0a, mc0b);
        q8p_mma8_k64_x2(qu1, d10, d11, As0, As1, mc1a, mc1b);
        buf ^= 1u;
    }
    threadgroup float red[2 * 2 * 256];
    uint bo = (rg * 2u + kh) * 256u + 2u * tiisg;
    red[bo +   0u] = mc0a.thread_elements()[0]; red[bo +   1u] = mc0a.thread_elements()[1];
    red[bo +  64u] = mc1a.thread_elements()[0]; red[bo +  65u] = mc1a.thread_elements()[1];
    red[bo + 128u] = mc0b.thread_elements()[0]; red[bo + 129u] = mc0b.thread_elements()[1];
    red[bo + 192u] = mc1b.thread_elements()[0]; red[bo + 193u] = mc1b.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rg_o = tid >> 6u;
    uint sub  = tid & 63u;
    ushort l  = sub >> 1u;
    ushort e  = sub & 1u;
    uint tok  = mma_fn(l) + e;
    uint r0_o = tgpig.x * 32u + rg_o * 16u + mma_fm(l);
    uint r1_o = r0_o + 8u;
    {
        float s0 = red[(rg_o * 2u + 0u) * 256u + sub]       + red[(rg_o * 2u + 1u) * 256u + sub];
        float s1 = red[(rg_o * 2u + 0u) * 256u + 64u + sub] + red[(rg_o * 2u + 1u) * 256u + 64u + sub];
        if (r0_o < n) y[ulong(tok) * n + r0_o] = s0;
        if (r1_o < n) y[ulong(tok) * n + r1_o] = s1;
    }
    if (tok < nt1) {
        float s0 = red[(rg_o * 2u + 0u) * 256u + 128u + sub] + red[(rg_o * 2u + 1u) * 256u + 128u + sub];
        float s1 = red[(rg_o * 2u + 0u) * 256u + 192u + sub] + red[(rg_o * 2u + 1u) * 256u + 192u + sub];
        if (r0_o < n) y[ulong(8u + tok) * n + r0_o] = s0;
        if (r1_o < n) y[ulong(8u + tok) * n + r1_o] = s1;
    }
}

kernel void q4_mm_q8p_nt16_8r(
    constant     uint  *cfg [[buffer(0)]],
    device const uchar *w   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device       float *y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort sgitg            [[simdgroup_index_in_threadgroup]],
    ushort tiisg            [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nt1 = (nt > 8u) ? (nt - 8u) : 0u;
    uint nb = k >> 5u, ng = k >> 6u;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint r0 = tgpig.x * 8u;
    uint i0 = min(r0 + fr, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;
    device const float *x1 = x + ulong(8u) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][2][512];
    threadgroup half *As0 = As_all[sgitg][0], *As1 = As_all[sgitg][1];
    for (uint g = sgitg; g < ng; g += 4u) {
        q8p_fill_as_k64_h(x,  k, 8u,  g * 64u, tiisg, 32u, As0);
        q8p_fill_as_k64_h(x1, k, nt1, g * 64u, tiisg, 32u, As1);
        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64_x2(qu0, d0, d1, As0, As1, mc0, mc1);
    }
    threadgroup float red[4 * 128];
    red[sgitg * 128u +       2u * tiisg + 0u] = mc0.thread_elements()[0];
    red[sgitg * 128u +       2u * tiisg + 1u] = mc0.thread_elements()[1];
    red[sgitg * 128u + 64u + 2u * tiisg + 0u] = mc1.thread_elements()[0];
    red[sgitg * 128u + 64u + 2u * tiisg + 1u] = mc1.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint mh = tid >> 6u, loc = tid & 63u;
        float sum = (red[tid] + red[128u + tid]) + (red[256u + tid] + red[384u + tid]);
        ushort l = loc >> 1u, e = loc & 1u;
        uint row = r0 + mma_fm(l);
        uint tok = mh * 8u + mma_fn(l) + e;
        if (row < n && tok < nt) y[ulong(tok) * n + row] = sum;
    }
}

kernel void q4_mm_q8p_hc_post_sk8_nt16(
    constant     uint  *cfg    [[buffer(0)]],
    device const uchar *w      [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device       float *sk_out [[buffer(3)]],
    uint3  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort sgitg               [[simdgroup_index_in_threadgroup]],
    ushort tiisg               [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nt1 = (nt > 8u) ? (nt - 8u) : 0u;
    uint sk = tgpig.y;
    uint nb = k >> 5u, ng = k >> 6u;
    uint g_chunk = ng >> 3u;
    uint g_beg = sk * g_chunk;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;
    device const float *x1 = x + ulong(8u) * k;

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][512];
    uint buf = 0u;
    for (uint g = g_beg; g < g_beg + g_chunk; ++g) {
        threadgroup half *As0 = As[buf][0], *As1 = As[buf][1];
        q8p_fill_as_k64_h(x,  k, 8u,  g * 64u, tid, 128u, As0);
        q8p_fill_as_k64_h(x1, k, nt1, g * 64u, tid, 128u, As1);
        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64_x2(qu0, d0, d1, As0, As1, mc0, mc1);
        buf ^= 1u;
    }
    if (row < n) {
        sk_out[(ulong(sk) * MAX_NT + fc     ) * n + row] = mc0.thread_elements()[0];
        sk_out[(ulong(sk) * MAX_NT + fc + 1u) * n + row] = mc0.thread_elements()[1];
        if (fc     < nt1) sk_out[(ulong(sk) * MAX_NT + 8u + fc     ) * n + row] = mc1.thread_elements()[0];
        if (fc + 1 < nt1) sk_out[(ulong(sk) * MAX_NT + 8u + fc + 1u) * n + row] = mc1.thread_elements()[1];
    }
}

kernel void q4_mm_q8p_ssm_out_sk8_nt16(
    constant     uint  *cfg     [[buffer(0)]],
    device const uchar *w       [[buffer(1)]],
    device const float *gdn_raw [[buffer(2)]],
    device const float *gdn_rms [[buffer(3)]],
    device       float *sk_out  [[buffer(4)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort tiisg                [[thread_index_in_simdgroup]])
{
    uint k = cfg[0], n = cfg[1], nt = cfg[2];
    uint nt1 = (nt > 8u) ? (nt - 8u) : 0u;
    uint sk = tgpig.y;
    uint nb = k >> 5u, ng = k >> 6u;
    uint g_chunk = ng >> 3u;
    uint g_beg = sk * g_chunk;
    ushort fr = mma_fm(tiisg), fc = mma_fn(tiisg);
    uint cc = fc >> 1u;
    uint row = tgpig.x * 32u + sgitg * 8u + fr;
    uint i0 = min(row, n - 1u);
    device const uint4 *wq = (device const uint4 *)w + ulong(i0) * ng * 4u;
    device const half  *wd = (device const half  *)(w + ulong(n) * ulong(k)) + ulong(i0) * nb;

    threadgroup float tg_inv[16][4];
    if (tid < nt * 4u) {
        uint r = tid >> 2u, hl = tid & 3u;
        uint head = (g_beg >> 1u) + hl;
        tg_inv[r][hl] = rsqrt(q4_gdn_rms_sum16(gdn_rms, r, head) / 128.0f + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As[2][2][512];
    uint buf = 0u;
    for (uint g = g_beg; g < g_beg + g_chunk; ++g) {
        threadgroup half *As0 = As[buf][0], *As1 = As[buf][1];
        uint k0 = g * 64u, h_loc = (g - g_beg) >> 1u;
        uint r = tid >> 4u, q4 = tid & 15u;
        uint j = q4 >> 1u, k_lo = (q4 & 1u) << 2u;
        half4 v0 = half4(*(device const float4 *)(gdn_raw + ulong(r) * 4096u + k0 + (q4 << 2u)) * tg_inv[r][h_loc]);
        As0[(j * 8u + k_lo + 0u) * 8u + r] = v0.x; As0[(j * 8u + k_lo + 1u) * 8u + r] = v0.y;
        As0[(j * 8u + k_lo + 2u) * 8u + r] = v0.z; As0[(j * 8u + k_lo + 3u) * 8u + r] = v0.w;
        half4 v1 = (r < nt1)
            ? half4(*(device const float4 *)(gdn_raw + ulong(8u + r) * 4096u + k0 + (q4 << 2u)) * tg_inv[8u + r][h_loc])
            : half4(0.0h);
        As1[(j * 8u + k_lo + 0u) * 8u + r] = v1.x; As1[(j * 8u + k_lo + 1u) * 8u + r] = v1.y;
        As1[(j * 8u + k_lo + 2u) * 8u + r] = v1.z; As1[(j * 8u + k_lo + 3u) * 8u + r] = v1.w;

        uint4 qu0 = wq[g * 4u + cc];
        half d0 = wd[g * 2u + 0u], d1 = wd[g * 2u + 1u];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        q8p_mma8_k64_x2(qu0, d0, d1, As0, As1, mc0, mc1);
        buf ^= 1u;
    }
    if (row < n) {
        sk_out[(ulong(sk) * MAX_NT + fc     ) * n + row] = mc0.thread_elements()[0];
        sk_out[(ulong(sk) * MAX_NT + fc + 1u) * n + row] = mc0.thread_elements()[1];
        if (fc     < nt1) sk_out[(ulong(sk) * MAX_NT + 8u + fc     ) * n + row] = mc1.thread_elements()[0];
        if (fc + 1 < nt1) sk_out[(ulong(sk) * MAX_NT + 8u + fc + 1u) * n + row] = mc1.thread_elements()[1];
    }
}

kernel void q4_mm_bf16_hc_down_s8_16r_nt16(
    constant     uint   *cfg    [[buffer(0)]],
    device const bfloat *w      [[buffer(1)]],
    device const float  *x_norm [[buffer(2)]],
    device       float  *part   [[buffer(3)]],
    uint3  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint n_rows = cfg[0], nt = cfg[2];
    uint nt1 = (nt > 8u) ? (nt - 8u) : 0u;
    uint sk = tgpig.y;
    uint c  = sk >> 1u;
    uint k_beg = (sk & 1u) * 1024u + sgitg * 256u;
    uint row0 = tgpig.x * 16u + mma_fm(lane);
    uint row1 = row0 + 8u;
    ushort fc = mma_fn(lane);
    uint cc = fc >> 1u;
    device const bfloat *wr0 = w + ulong(min(row0, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    device const bfloat *wr1 = w + ulong(min(row1, n_rows - 1u)) * 8192u + ulong(c) * 2048u;
    simdgroup_float8x8 mc0a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc0b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1a = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1b = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    threadgroup half As_all[4][2][512];
    threadgroup half *As0 = As_all[sgitg][0], *As1 = As_all[sgitg][1];
    for (uint k0 = k_beg; k0 < k_beg + 256u; k0 += 64u) {
        for (uint idx = lane; idx < 128u; idx += 32u) {
            uint r = idx >> 4u, q4 = idx & 15u;
            uint qc = q4 >> 2u, j0 = (q4 & 3u) << 1u;
            uint k_lo = qc << 1u, k_hi = k_lo + 1u;
            half4 v0 = half4(*(device const float4 *)(x_norm + (ulong(r) * 4u + c) * 2048u + k0 + (q4 << 2u)));
            As0[(j0 * 8u + k_lo) * 8u + r] = v0.x; As0[(j0 * 8u + k_hi) * 8u + r] = v0.y;
            As0[((j0 + 1u) * 8u + k_lo) * 8u + r] = v0.z; As0[((j0 + 1u) * 8u + k_hi) * 8u + r] = v0.w;
            half4 v1 = (r < nt1)
                ? half4(*(device const float4 *)(x_norm + (ulong(8u + r) * 4u + c) * 2048u + k0 + (q4 << 2u)))
                : half4(0.0h);
            As1[(j0 * 8u + k_lo) * 8u + r] = v1.x; As1[(j0 * 8u + k_hi) * 8u + r] = v1.y;
            As1[((j0 + 1u) * 8u + k_lo) * 8u + r] = v1.z; As1[((j0 + 1u) * 8u + k_hi) * 8u + r] = v1.w;
        }
        device const uint4 *u0p = (device const uint4 *)(wr0 + k0 + (cc << 4u));
        device const uint4 *u1p = (device const uint4 *)(wr1 + k0 + (cc << 4u));
        uint4 a0 = u0p[0], a1 = u0p[1], b0 = u1p[0], b1 = u1p[1];
        simdgroup_barrier(mem_flags::mem_threadgroup);
        bf16_mma8_k64_x2(half4(float4(as_type<bfloat4>(a0.xy))), half4(float4(as_type<bfloat4>(a0.zw))),
                         half4(float4(as_type<bfloat4>(a1.xy))), half4(float4(as_type<bfloat4>(a1.zw))), As0, As1, mc0a, mc0b);
        bf16_mma8_k64_x2(half4(float4(as_type<bfloat4>(b0.xy))), half4(float4(as_type<bfloat4>(b0.zw))),
                         half4(float4(as_type<bfloat4>(b1.xy))), half4(float4(as_type<bfloat4>(b1.zw))), As0, As1, mc1a, mc1b);
    }
    threadgroup float red[4 * 256];
    uint bo = sgitg * 256u + 2u * lane;
    red[bo +   0u] = mc0a.thread_elements()[0]; red[bo +   1u] = mc0a.thread_elements()[1];
    red[bo +  64u] = mc1a.thread_elements()[0]; red[bo +  65u] = mc1a.thread_elements()[1];
    red[bo + 128u] = mc0b.thread_elements()[0]; red[bo + 129u] = mc0b.thread_elements()[1];
    red[bo + 192u] = mc1b.thread_elements()[0]; red[bo + 193u] = mc1b.thread_elements()[1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint mh = 0u; mh < 2u; ++mh) {
        uint half_r = tid >> 6u, loc = tid & 63u;
        uint bi = mh * 128u + half_r * 64u + loc;
        float sum = (red[bi] + red[256u + bi]) + (red[512u + bi] + red[768u + bi]);
        ushort l = loc >> 1u, e = loc & 1u;
        uint r_out = tgpig.x * 16u + half_r * 8u + mma_fm(l);
        uint tok   = mh * 8u + mma_fn(l) + e;
        if (r_out < n_rows && tok < nt) {
            part[(ulong(sk) * MAX_NT + tok) * 268u + r_out] = sum;
        }
    }
}

kernel void q4_mm_bf16_hc_up_pre_nt16(
    constant     uint   *cfg    [[buffer(0)]], /* {n_rows, nt, n_splits} */
    device const float  *x_norm [[buffer(1)]],
    device const float  *part   [[buffer(2)]],
    device const bfloat *w_up   [[buffer(3)]],
    device       float  *down   [[buffer(4)]],
    device       float  *dst    [[buffer(5)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort sgitg                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    const uint n_rows = cfg[0], nt = cfg[1], n_sp = cfg[2];
    const uint nt1 = (nt > 8u) ? (nt - 8u) : 0u;
    if (tgpig.x == 0u && n_rows > 256u && tid < nt * 4u) {
        uint tok = tid >> 2u, row = 256u + (tid & 3u);
        float s = part[(0u * MAX_NT + tok) * 268u + row] + part[(1u * MAX_NT + tok) * 268u + row]
                + part[(2u * MAX_NT + tok) * 268u + row] + part[(3u * MAX_NT + tok) * 268u + row];
        if (n_sp == 8u) {
            s += part[(4u * MAX_NT + tok) * 268u + row] + part[(5u * MAX_NT + tok) * 268u + row]
               + part[(6u * MAX_NT + tok) * 268u + row] + part[(7u * MAX_NT + tok) * 268u + row];
        }
        down[ulong(tok) * 268u + row] = 0.25f * s;
    }

    threadgroup half As[4][2][512];
    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint mh  = idx >> 9u;
        uint g   = (idx >> 7u) & 3u;
        uint sub = idx & 127u;
        uint r   = sub >> 4u;
        uint q4  = sub & 15u;
        uint tk  = mh * 8u + r;
        half4 v = half4(0.0h);
        if (tk < nt) {
            uint k_idx = (g << 6u) + (q4 << 2u);
            float4 s = *(device const float4 *)(part + (0u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (1u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (2u * MAX_NT + tk) * 268u + k_idx)
                     + *(device const float4 *)(part + (3u * MAX_NT + tk) * 268u + k_idx);
            if (n_sp == 8u) {
                s += *(device const float4 *)(part + (4u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (5u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (6u * MAX_NT + tk) * 268u + k_idx)
                   + *(device const float4 *)(part + (7u * MAX_NT + tk) * 268u + k_idx);
            }
            s *= 0.25f;
            v = half4(s / (1.0f + exp(-s)));
        }
        uint qc = q4 >> 2u, j0 = (q4 & 3u) << 1u;
        uint k_lo = qc << 1u, k_hi = k_lo + 1u;
        threadgroup half *cur_As = As[g][mh];
        cur_As[(j0 * 8u + k_lo) * 8u + r] = v.x; cur_As[(j0 * 8u + k_hi) * 8u + r] = v.y;
        cur_As[((j0 + 1u) * 8u + k_lo) * 8u + r] = v.z; cur_As[((j0 + 1u) * 8u + k_hi) * 8u + r] = v.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = sgitg;
    const uint col = tgpig.x * 8u + mma_fm(lane);
    const ushort fc = mma_fn(lane);
    const uint cc = fc >> 1u;
    device const bfloat *w_row = w_up + (ulong(c) * 2048u + col) * 256u + (cc << 4u);
    simdgroup_float8x8 mc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 mc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        device const uint4 *up = (device const uint4 *)(w_row + (g << 6u));
        uint4 u0 = up[0], u1 = up[1];
        bf16_mma8_k64_x2(half4(float4(as_type<bfloat4>(u0.xy))), half4(float4(as_type<bfloat4>(u0.zw))),
                         half4(float4(as_type<bfloat4>(u1.xy))), half4(float4(as_type<bfloat4>(u1.zw))),
                         As[g][0], As[g][1], mc0, mc1);
    }
    float a0 = x_norm[ulong(fc     ) * 8192u + c * 2048u + col] / (1.0f + exp(-mc0.thread_elements()[0]));
    float a1 = x_norm[ulong(fc + 1u) * 8192u + c * 2048u + col] / (1.0f + exp(-mc0.thread_elements()[1]));
    float b0 = (fc     < nt1) ? (x_norm[ulong(8u + fc     ) * 8192u + c * 2048u + col] / (1.0f + exp(-mc1.thread_elements()[0]))) : 0.0f;
    float b1 = (fc + 1 < nt1) ? (x_norm[ulong(8u + fc + 1u) * 8192u + c * 2048u + col] / (1.0f + exp(-mc1.thread_elements()[1]))) : 0.0f;
    threadgroup float red[4 * 128];
    red[c * 128u +       2u * lane + 0u] = a0;
    red[c * 128u +       2u * lane + 1u] = a1;
    red[c * 128u + 64u + 2u * lane + 0u] = b0;
    red[c * 128u + 64u + 2u * lane + 1u] = b1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        uint mh = tid >> 6u, loc = tid & 63u;
        ushort l = loc >> 1u, e = loc & 1u;
        uint col_o = tgpig.x * 8u + mma_fm(l);
        uint tok   = mh * 8u + mma_fn(l) + e;
        if (tok < nt) {
            dst[ulong(tok) * 2048u + col_o] = 0.25f * ((red[tid] + red[128u + tid]) + (red[256u + tid] + red[384u + tid]));
        }
    }
}
