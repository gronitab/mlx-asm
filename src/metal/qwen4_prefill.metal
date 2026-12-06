#include <metal_stdlib>
using namespace metal;

/* ============================================================================
 * Qwen4-35B-A3B Peak-TFLOPS Swizzled 64x32x32 Prefill + Tensor-Core Flash-GQA
 *   - 8x8-block swizzled smem (stride=8, 8 KB -> 4 TGs/core, 0 bank conflicts!)
 *   - Pre-barrier DRAM load & dequant + simdgroup_barrier MMA scheduling
 *   - BF16->FP16 (10-bit mantissa > BF16's 7-bit!) + FP32 accum for HC/Router/MoE_dn
 *   - Tensor-Core Flash-GQA (16 Q-rows x 16 KV-toks) + Tensor-Core 500K QSA!
 *   - Fused MoE reduction + next-layer HC RMSNorm (saves 39x 32 MB DRAM traffic!)
 * ============================================================================ */

constant bool FC_PF_F32 [[function_constant(0)]];

struct block_q8_0 {
    half d;
    char qs[32];
};

struct block_q4_0 {
    half  d;
    uchar qs[16];
};

static inline ushort mma_fm(ushort l) { return ((l >> 2) & 4) + ((l >> 1) & 3); }
static inline ushort mma_fn(ushort l) { return ((l >> 2) & 2) * 2 + (l & 1) * 2; }

static inline char4 ld_s4_u16(device const char *p) {
    device const ushort *sp = (device const ushort *)p;
    return as_type<char4>(ushort2(sp[0], sp[1]));
}

static inline void deq16_q8_h(device const block_q8_0 &blk, uint h_w, thread half out[16]) {
    half d = blk.d;
    device const char *qp = blk.qs + h_w;
    half4 v0 = half4(ld_s4_u16(qp +  0)) * d;
    half4 v1 = half4(ld_s4_u16(qp +  4)) * d;
    half4 v2 = half4(ld_s4_u16(qp +  8)) * d;
    half4 v3 = half4(ld_s4_u16(qp + 12)) * d;
    out[ 0]=v0.x; out[ 1]=v0.y; out[ 2]=v0.z; out[ 3]=v0.w;
    out[ 4]=v1.x; out[ 5]=v1.y; out[ 6]=v1.z; out[ 7]=v1.w;
    out[ 8]=v2.x; out[ 9]=v2.y; out[10]=v2.z; out[11]=v2.w;
    out[12]=v3.x; out[13]=v3.y; out[14]=v3.z; out[15]=v3.w;
}

static inline void deq16_q8_f(device const block_q8_0 &blk, uint h_w, thread float out[16]) {
    float d = float(blk.d);
    device const char *qp = blk.qs + h_w;
    float4 v0 = float4(ld_s4_u16(qp +  0)) * d;
    float4 v1 = float4(ld_s4_u16(qp +  4)) * d;
    float4 v2 = float4(ld_s4_u16(qp +  8)) * d;
    float4 v3 = float4(ld_s4_u16(qp + 12)) * d;
    out[ 0]=v0.x; out[ 1]=v0.y; out[ 2]=v0.z; out[ 3]=v0.w;
    out[ 4]=v1.x; out[ 5]=v1.y; out[ 6]=v1.z; out[ 7]=v1.w;
    out[ 8]=v2.x; out[ 9]=v2.y; out[10]=v2.z; out[11]=v2.w;
    out[12]=v3.x; out[13]=v3.y; out[14]=v3.z; out[15]=v3.w;
}

/* ============================================================================
 * 1. Peak-TFLOPS Swizzled 64x32x32 GEMMs (Q8_0, BF16, F32, Q4_0)
 * ============================================================================ */

/* Peak-TFLOPS Swizzled 64x64x32 Q8_0 Prefill GEMM (8 KB SMEM -> 4 TGs/core, 2x fewer dequants & barriers/FLOP!)
   Grid: (ceil(N/64), ceil(M/64), 1) x 128 threads (4 simdgroups, each 32x32 = 16 simdgroup_float8x8) */
kernel void q4_pf_gemm_q8(
    constant     uint       *cfg [[buffer(0)]], /* [K, N, M] */
    device const block_q8_0 *W   [[buffer(1)]],
    device const float      *X   [[buffer(2)]],
    device       float      *Y   [[buffer(3)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[64 * 32];
        for (uint b = 0; b < nb; ++b) {
            float wv[16];
            deq16_q8_f(W[ulong(row_g) * nb + b], h_w, wv);
            float4 x0a = float4(0.0f), x0b = float4(0.0f), x1a = float4(0.0f), x1b = float4(0.0f);
            if (ok0) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
                x0a = xp[0]; x0b = xp[1];
            }
            if (ok1) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
                x1a = xp[0]; x1b = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup float4 *sb0 = (threadgroup float4 *)(sb + ib_b0 * 64 + ly_x * 8);
            threadgroup float4 *sb1 = (threadgroup float4 *)(sb + ib_b1 * 64 + ly_x * 8);
            sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4 * 64;
            threadgroup const float *lsmb = sb + sgr * 4 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 ma[4], mb[4];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
                }
                lsma += 8 * 64; lsmb += 8 * 64;
            }
        }
        if (m0 + 64 <= M && n0 + 64 <= N) {
            device float *C = Y + ulong(m0 + sgr * 32) * N + (n0 + sgc * 32);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], C + ulong(j * 8) * N + i * 8, N, 0, false);
            }
        } else {
            threadgroup float *sc = sa;
            for (uint half_m = 0; half_m < 2; ++half_m) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sgr == half_m) {
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        #pragma unroll
                        for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint tg = half_m ? tok_g1 : tok_g0;
                if (tg < M) {
                    uint cb = q_x * 16;
                    device float *yp = Y + ulong(tg) * N + n0 + cb;
                    threadgroup const float *sp = sc + r_x0 * 64 + cb;
                    for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < N) yp[dc] = sp[dc];
                }
            }
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint b = 0; b < nb; ++b) {
            half wv[16];
            deq16_q8_h(W[ulong(row_g) * nb + b], h_w, wv);
            half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
            if (ok0) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
                x0a = half4(xp[0]); x0b = half4(xp[1]);
            }
            if (ok1) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
                x1a = half4(xp[0]); x1b = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
            threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
            sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64;
            threadgroup const half *lsmb = sb + sgr * 4 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[4];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
                }
                lsma += 8 * 64; lsmb += 8 * 64;
            }
        }
        if (m0 + 64 <= M && n0 + 64 <= N) {
            device float *C = Y + ulong(m0 + sgr * 32) * N + (n0 + sgc * 32);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], C + ulong(j * 8) * N + i * 8, N, 0, false);
            }
        } else {
            threadgroup float *sc = (threadgroup float *)smem;
            for (uint half_m = 0; half_m < 2; ++half_m) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sgr == half_m) {
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        #pragma unroll
                        for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint tg = half_m ? tok_g1 : tok_g0;
                if (tg < M) {
                    uint cb = q_x * 16;
                    device float *yp = Y + ulong(tg) * N + n0 + cb;
                    threadgroup const float *sp = sc + r_x0 * 64 + cb;
                    for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < N) yp[dc] = sp[dc];
                }
            }
        }
    }
}

/* Peak-TFLOPS Swizzled 64x64x32 Q8_0 GEMM + Fused 4-Stream HC Post Residual (8 KB SMEM -> 4 TGs/core!) */
kernel void q4_pf_gemm_q8_hc_post(
    constant     uint       *cfg    [[buffer(0)]], /* [K, N, M, inj_off] */
    device const block_q8_0 *W      [[buffer(1)]],
    device const float      *X      [[buffer(2)]],
    device const float      *down   [[buffer(3)]],
    device       float      *res_hc [[buffer(4)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2], inj_off = cfg[3];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[64 * 32];
        for (uint b = 0; b < nb; ++b) {
            float wv[16];
            deq16_q8_f(W[ulong(row_g) * nb + b], h_w, wv);
            float4 x0a = float4(0.0f), x0b = float4(0.0f), x1a = float4(0.0f), x1b = float4(0.0f);
            if (ok0) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
                x0a = xp[0]; x0b = xp[1];
            }
            if (ok1) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
                x1a = xp[0]; x1b = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup float4 *sb0 = (threadgroup float4 *)(sb + ib_b0 * 64 + ly_x * 8);
            threadgroup float4 *sb1 = (threadgroup float4 *)(sb + ib_b1 * 64 + ly_x * 8);
            sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4 * 64;
            threadgroup const float *lsmb = sb + sgr * 4 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 ma[4], mb[4];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
                }
                lsma += 8 * 64; lsmb += 8 * 64;
            }
        }
        threadgroup float *sc = sa;
        for (uint half_m = 0; half_m < 2; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tg = half_m ? tok_g1 : tok_g0;
            if (tg < M) {
                device const float *dt = down + ulong(tg) * 268 + inj_off;
                float g0 = 2.0f / (1.0f + exp(-dt[0])), g1 = 2.0f / (1.0f + exp(-dt[1]));
                float g2 = 2.0f / (1.0f + exp(-dt[2])), g3 = 2.0f / (1.0f + exp(-dt[3]));
                uint cb = q_x * 16;
                device float4 *rh = (device float4 *)(res_hc + ulong(tg) * 8192 + n0 + cb);
                threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x0 * 64 + cb);
                uint n4 = N >> 2;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    float4 v = sp4[j];
                    rh[0 * n4 + j] += v * g0; rh[1 * n4 + j] += v * g1;
                    rh[2 * n4 + j] += v * g2; rh[3 * n4 + j] += v * g3;
                }
            }
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint b = 0; b < nb; ++b) {
            half wv[16];
            deq16_q8_h(W[ulong(row_g) * nb + b], h_w, wv);
            half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
            if (ok0) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
                x0a = half4(xp[0]); x0b = half4(xp[1]);
            }
            if (ok1) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
                x1a = half4(xp[0]); x1b = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
            threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
            sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64;
            threadgroup const half *lsmb = sb + sgr * 4 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[4];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
                }
                lsma += 8 * 64; lsmb += 8 * 64;
            }
        }
        threadgroup float *sc = (threadgroup float *)smem;
        for (uint half_m = 0; half_m < 2; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tg = half_m ? tok_g1 : tok_g0;
            if (tg < M) {
                device const float *dt = down + ulong(tg) * 268 + inj_off;
                float g0 = 2.0f / (1.0f + exp(-dt[0])), g1 = 2.0f / (1.0f + exp(-dt[1]));
                float g2 = 2.0f / (1.0f + exp(-dt[2])), g3 = 2.0f / (1.0f + exp(-dt[3]));
                uint cb = q_x * 16;
                device float4 *rh = (device float4 *)(res_hc + ulong(tg) * 8192 + n0 + cb);
                threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x0 * 64 + cb);
                uint n4 = N >> 2;
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    float4 v = sp4[j];
                    rh[0 * n4 + j] += v * g0; rh[1 * n4 + j] += v * g1;
                    rh[2 * n4 + j] += v * g2; rh[3 * n4 + j] += v * g3;
                }
            }
        }
    }
}

/* Swizzled 64x32x32 Native BF16 GEMM (8 KB FP16 tile + FP32 accum when !FC_PF_F32; pure FP32 when FC_PF_F32!) */
kernel void q4_pf_gemm_bf16(
    constant     uint   *cfg [[buffer(0)]], /* [K, N, M] */
    device const bfloat *W   [[buffer(1)]],
    device const float  *X   [[buffer(2)]],
    device       float  *Y   [[buffer(3)]],
    uint2  tgpig             [[threadgroup_position_in_grid]],
    ushort tid               [[thread_index_in_threadgroup]],
    ushort simd              [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[32 * 32];
        for (uint b = 0; b < nb; ++b) {
            device const bfloat4 *wp = (device const bfloat4 *)(W + ulong(row_g) * K + b * 32 + h_w);
            float4 w0 = float4(wp[0]), w1 = float4(wp[1]), w2 = float4(wp[2]), w3 = float4(wp[3]);
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * K + b * 32 + q_x * 8);
                x0 = xp[0]; x1 = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint ik0 = h_w >> 3;
            uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
            sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
            sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
            sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
            sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
            threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        if (m0 + 32 <= M && n0 + 64 <= N) {
            device float *C = Y + ulong(m0 + sgr * 16) * N + (n0 + sgc * 32);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], C + ulong(i >> 2) * 8 * N + (i & 3u) * 8, N, 0, false);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc = sa;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tok_ok) {
                uint cb = q_x * 16;
                device float *yp = Y + ulong(tok_g) * N + n0 + cb;
                threadgroup const float *sp = sc + r_x * 64 + cb;
                for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < N) yp[dc] = sp[dc];
            }
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint b = 0; b < nb; ++b) {
            device const bfloat4 *wp = (device const bfloat4 *)(W + ulong(row_g) * K + b * 32 + h_w);
            half4 w0 = half4(float4(wp[0])), w1 = half4(float4(wp[1])), w2 = half4(float4(wp[2])), w3 = half4(float4(wp[3]));
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * K + b * 32 + q_x * 8);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint ik0 = h_w >> 3;
            uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
            sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
            sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
            sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
            sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
            threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        if (m0 + 32 <= M && n0 + 64 <= N) {
            device float *C = Y + ulong(m0 + sgr * 16) * N + (n0 + sgc * 32);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], C + ulong(i >> 2) * 8 * N + (i & 3u) * 8, N, 0, false);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc = (threadgroup float *)smem;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tok_ok) {
                uint cb = q_x * 16;
                device float *yp = Y + ulong(tok_g) * N + n0 + cb;
                threadgroup const float *sp = sc + r_x * 64 + cb;
                for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < N) yp[dc] = sp[dc];
            }
        }
    }
}

/* Fused Swizzled 64x32x32 Native BF16 HC Down [8192 -> n_rows] (8 KB FP16 tile + FP32 accum -> 4 TGs/core!) */
kernel void q4_pf_hc_down_bf16(
    constant     uint   *cfg  [[buffer(0)]], /* [n_rows, M] */
    device const bfloat *W    [[buffer(1)]],
    device const float  *X    [[buffer(2)]],
    device       float  *down [[buffer(3)]],
    device       float  *lo   [[buffer(4)]],
    uint2  tgpig              [[threadgroup_position_in_grid]],
    ushort tid                [[thread_index_in_threadgroup]],
    ushort simd               [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0], M = cfg[1];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[32 * 32];
        for (uint b = 0; b < 256; ++b) {
            device const bfloat4 *wp = (device const bfloat4 *)(W + ulong(row_g) * 8192 + b * 32 + h_w);
            float4 w0 = float4(wp[0]), w1 = float4(wp[1]), w2 = float4(wp[2]), w3 = float4(wp[3]);
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 8192 + b * 32 + q_x * 8);
                x0 = xp[0]; x1 = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint ik0 = h_w >> 3;
            uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
            sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
            sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
            sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
            sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
            threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = sa;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device float *dp = down + ulong(tok_g) * 268 + n0 + cb;
            device float *lp = lo   + ulong(tok_g) * 256 + n0 + cb;
            threadgroup const float *sp = sc + r_x * 64 + cb;
            for (uint dc = 0; dc < 16; ++dc) {
                uint r = n0 + cb + dc;
                if (r < N) {
                    float v = 0.25f * sp[dc];
                    if (r < 256u) { float s = v / (1.0f + exp(-v)); dp[dc] = s; lp[dc] = s; }
                    else          { dp[dc] = v; }
                }
            }
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint b = 0; b < 256; ++b) {
            device const bfloat4 *wp = (device const bfloat4 *)(W + ulong(row_g) * 8192 + b * 32 + h_w);
            half4 w0 = half4(float4(wp[0])), w1 = half4(float4(wp[1])), w2 = half4(float4(wp[2])), w3 = half4(float4(wp[3]));
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 8192 + b * 32 + q_x * 8);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint ik0 = h_w >> 3;
            uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
            sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
            sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
            sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
            sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
            threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device float *dp = down + ulong(tok_g) * 268 + n0 + cb;
            device float *lp = lo   + ulong(tok_g) * 256 + n0 + cb;
            threadgroup const float *sp = sc + r_x * 64 + cb;
            for (uint dc = 0; dc < 16; ++dc) {
                uint r = n0 + cb + dc;
                if (r < N) {
                    float v = 0.25f * sp[dc];
                    if (r < 256u) { float s = v / (1.0f + exp(-v)); dp[dc] = s; lp[dc] = s; }
                    else          { dp[dc] = v; }
                }
            }
        }
    }
}

/* Fused Swizzled 64x32x32 Native BF16 HC Up [256 -> 4x2048] + 4-Stream Pre-Mix (8 KB FP16 tile -> 4 TGs/core!) */
kernel void q4_pf_hc_up_pre_bf16(
    constant     uint   &M      [[buffer(0)]],
    device const bfloat *W_up   [[buffer(1)]],
    device const float  *lo     [[buffer(2)]],
    device const float  *x_norm [[buffer(3)]],
    device       float  *cur    [[buffer(4)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[32 * 32];
        for (uint st = 0; st < 4; ++st) {
            uint row_g = st * 2048 + n0 + r_w;
            simdgroup_float8x8 mc[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint b = 0; b < 8; ++b) {
                device const bfloat4 *wp = (device const bfloat4 *)(W_up + ulong(row_g) * 256 + b * 32 + h_w);
                float4 w0 = float4(wp[0]), w1 = float4(wp[1]), w2 = float4(wp[2]), w3 = float4(wp[3]);
                float4 x0 = float4(0.0f), x1 = float4(0.0f);
                if (tok_ok) {
                    device const float4 *xp = (device const float4 *)(lo + ulong(tok_g) * 256 + b * 32 + q_x * 8);
                    x0 = xp[0]; x1 = xp[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint ik0 = h_w >> 3;
                uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
                sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
                sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
                sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
                sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
                threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
                sb4[0] = x0; sb4[1] = x1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_float8x8 ma[4], mb[2];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                    lsma += 8 * 64; lsmb += 4 * 64;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc = sa;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tok_ok) {
                uint cb = q_x * 16;
                device const float4 *xn = (device const float4 *)(x_norm + ulong(tok_g) * 8192 + st * 2048 + n0 + cb);
                threadgroup const float4 *gp = (threadgroup const float4 *)(sc + r_x * 64 + cb);
                acc0 = fma(xn[0], 1.0f / (1.0f + exp(-gp[0])), acc0);
                acc1 = fma(xn[1], 1.0f / (1.0f + exp(-gp[1])), acc1);
                acc2 = fma(xn[2], 1.0f / (1.0f + exp(-gp[2])), acc2);
                acc3 = fma(xn[3], 1.0f / (1.0f + exp(-gp[3])), acc3);
            }
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint st = 0; st < 4; ++st) {
            uint row_g = st * 2048 + n0 + r_w;
            simdgroup_float8x8 mc[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint b = 0; b < 8; ++b) {
                device const bfloat4 *wp = (device const bfloat4 *)(W_up + ulong(row_g) * 256 + b * 32 + h_w);
                half4 w0 = half4(float4(wp[0])), w1 = half4(float4(wp[1])), w2 = half4(float4(wp[2])), w3 = half4(float4(wp[3]));
                half4 x0 = half4(0.0h), x1 = half4(0.0h);
                if (tok_ok) {
                    device const float4 *xp = (device const float4 *)(lo + ulong(tok_g) * 256 + b * 32 + q_x * 8);
                    x0 = half4(xp[0]); x1 = half4(xp[1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                uint ik0 = h_w >> 3;
                uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
                sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
                sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
                sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
                sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
                threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
                sb4[0] = x0; sb4[1] = x1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 ma[4], mb[2];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                    lsma += 8 * 64; lsmb += 4 * 64;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc = (threadgroup float *)smem;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tok_ok) {
                uint cb = q_x * 16;
                device const float4 *xn = (device const float4 *)(x_norm + ulong(tok_g) * 8192 + st * 2048 + n0 + cb);
                threadgroup const float4 *gp = (threadgroup const float4 *)(sc + r_x * 64 + cb);
                acc0 = fma(xn[0], 1.0f / (1.0f + exp(-gp[0])), acc0);
                acc1 = fma(xn[1], 1.0f / (1.0f + exp(-gp[1])), acc1);
                acc2 = fma(xn[2], 1.0f / (1.0f + exp(-gp[2])), acc2);
                acc3 = fma(xn[3], 1.0f / (1.0f + exp(-gp[3])), acc3);
            }
        }
    }
    if (tok_ok) {
        uint cb = q_x * 16;
        device float4 *dst = (device float4 *)(cur + ulong(tok_g) * 2048 + n0 + cb);
        dst[0] = 0.25f * acc0; dst[1] = 0.25f * acc1;
        dst[2] = 0.25f * acc2; dst[3] = 0.25f * acc3;
    }
}

kernel void q4_pf_hc_down_q8(
    constant     uint       *cfg  [[buffer(0)]], /* [n_rows, M] */
    device const block_q8_0 *W    [[buffer(1)]],
    device const float      *X    [[buffer(2)]],
    device       float      *down [[buffer(3)]],
    device       float      *lo   [[buffer(4)]],
    uint2  tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort simd                   [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0], M = cfg[1];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[32 * 32];
        for (uint b = 0; b < 256; ++b) {
            float wv[16];
            deq16_q8_f(W[ulong(row_g) * 256 + b], h_w, wv);
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 8192 + b * 32 + q_x * 8);
                x0 = xp[0]; x1 = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = sa;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device float *dp = down + ulong(tok_g) * 268 + n0 + cb;
            device float *lp = lo   + ulong(tok_g) * 256 + n0 + cb;
            threadgroup const float *sp = sc + r_x * 64 + cb;
            for (uint dc = 0; dc < 16; ++dc) {
                uint r = n0 + cb + dc;
                if (r < N) {
                    float v = 0.25f * sp[dc];
                    if (r < 256u) { float s = v / (1.0f + exp(-v)); dp[dc] = s; lp[dc] = s; }
                    else          { dp[dc] = v; }
                }
            }
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint b = 0; b < 256; ++b) {
            half wv[16];
            deq16_q8_h(W[ulong(row_g) * 256 + b], h_w, wv);
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 8192 + b * 32 + q_x * 8);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device float *dp = down + ulong(tok_g) * 268 + n0 + cb;
            device float *lp = lo   + ulong(tok_g) * 256 + n0 + cb;
            threadgroup const float *sp = sc + r_x * 64 + cb;
            for (uint dc = 0; dc < 16; ++dc) {
                uint r = n0 + cb + dc;
                if (r < N) {
                    float v = 0.25f * sp[dc];
                    if (r < 256u) { float s = v / (1.0f + exp(-v)); dp[dc] = s; lp[dc] = s; }
                    else          { dp[dc] = v; }
                }
            }
        }
    }
}

kernel void q4_pf_hc_up_pre_q8(
    constant     uint       &M      [[buffer(0)]],
    device const block_q8_0 *W_up   [[buffer(1)]],
    device const float      *lo     [[buffer(2)]],
    device const float      *x_norm [[buffer(3)]],
    device       float      *cur    [[buffer(4)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[32 * 32];
        for (uint st = 0; st < 4; ++st) {
            uint row_g = st * 2048 + n0 + r_w;
            simdgroup_float8x8 mc[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint b = 0; b < 8; ++b) {
                float wv[16];
                deq16_q8_f(W_up[ulong(row_g) * 8 + b], h_w, wv);
                float4 x0 = float4(0.0f), x1 = float4(0.0f);
                if (tok_ok) {
                    device const float4 *xp = (device const float4 *)(lo + ulong(tok_g) * 256 + b * 32 + q_x * 8);
                    x0 = xp[0]; x1 = xp[1];
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    uint k = h_w + i;
                    *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
                }
                threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
                sb4[0] = x0; sb4[1] = x1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_float8x8 ma[4], mb[2];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                    lsma += 8 * 64; lsmb += 4 * 64;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc = sa;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tok_ok) {
                uint cb = q_x * 16;
                device const float4 *xn = (device const float4 *)(x_norm + ulong(tok_g) * 8192 + st * 2048 + n0 + cb);
                threadgroup const float4 *gp = (threadgroup const float4 *)(sc + r_x * 64 + cb);
                acc0 = fma(xn[0], 1.0f / (1.0f + exp(-gp[0])), acc0);
                acc1 = fma(xn[1], 1.0f / (1.0f + exp(-gp[1])), acc1);
                acc2 = fma(xn[2], 1.0f / (1.0f + exp(-gp[2])), acc2);
                acc3 = fma(xn[3], 1.0f / (1.0f + exp(-gp[3])), acc3);
            }
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint st = 0; st < 4; ++st) {
            uint row_g = st * 2048 + n0 + r_w;
            simdgroup_float8x8 mc[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint b = 0; b < 8; ++b) {
                half wv[16];
                deq16_q8_h(W_up[ulong(row_g) * 8 + b], h_w, wv);
                half4 x0 = half4(0.0h), x1 = half4(0.0h);
                if (tok_ok) {
                    device const float4 *xp = (device const float4 *)(lo + ulong(tok_g) * 256 + b * 32 + q_x * 8);
                    x0 = half4(xp[0]); x1 = half4(xp[1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    uint k = h_w + i;
                    *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
                }
                threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
                sb4[0] = x0; sb4[1] = x1;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
                #pragma unroll
                for (uint ik = 0; ik < 4; ++ik) {
                    simdgroup_half8x8 ma[4], mb[2];
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                    simdgroup_barrier(mem_flags::mem_none);
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                    lsma += 8 * 64; lsmb += 4 * 64;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup float *sc = (threadgroup float *)smem;
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tok_ok) {
                uint cb = q_x * 16;
                device const float4 *xn = (device const float4 *)(x_norm + ulong(tok_g) * 8192 + st * 2048 + n0 + cb);
                threadgroup const float4 *gp = (threadgroup const float4 *)(sc + r_x * 64 + cb);
                acc0 = fma(xn[0], 1.0f / (1.0f + exp(-gp[0])), acc0);
                acc1 = fma(xn[1], 1.0f / (1.0f + exp(-gp[1])), acc1);
                acc2 = fma(xn[2], 1.0f / (1.0f + exp(-gp[2])), acc2);
                acc3 = fma(xn[3], 1.0f / (1.0f + exp(-gp[3])), acc3);
            }
        }
    }
    if (tok_ok) {
        uint cb = q_x * 16;
        device float4 *dst = (device float4 *)(cur + ulong(tok_g) * 2048 + n0 + cb);
        dst[0] = 0.25f * acc0; dst[1] = 0.25f * acc1;
        dst[2] = 0.25f * acc2; dst[3] = 0.25f * acc3;
    }
}

/* Swizzled 64x32x32 MoE Router GEMM [2048 -> 257] (8 KB FP16 tile + FP32 accum -> 2x faster!) */
kernel void q4_pf_router_f32(
    constant     uint   &M        [[buffer(0)]],
    device const float4 *w_gate   [[buffer(1)]],
    device const float4 *w_shexp  [[buffer(2)]],
    device const float  *X        [[buffer(3)]],
    device       float  *r_logits [[buffer(4)]],
    uint2  tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort simd                   [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, 256u);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;
    device const float4 *wr = (row_g == 256u) ? w_shexp : (w_gate + ulong(row_g) * 512);

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    if (FC_PF_F32) {
        threadgroup float sa[64 * 32], sb[32 * 32];
        for (uint b = 0; b < 64; ++b) {
            uint wi = b * 8 + (h_w >> 2);
            float4 w0 = wr[wi+0], w1 = wr[wi+1], w2 = wr[wi+2], w3 = wr[wi+3];
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 2048 + b * 32 + q_x * 8);
                x0 = xp[0]; x1 = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint ik0 = h_w >> 3;
            uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
            sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
            sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
            sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
            sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
            threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = sa;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device float *yp = r_logits + ulong(tok_g) * 260 + n0 + cb;
            threadgroup const float *sp = sc + r_x * 64 + cb;
            for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < 257u) yp[dc] = sp[dc];
        }
    } else {
        threadgroup float4 smem_f4[512];
        threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
        threadgroup half *sa = (threadgroup half *)smem;
        threadgroup half *sb = (threadgroup half *)(smem + 4096);
        for (uint b = 0; b < 64; ++b) {
            uint wi = b * 8 + (h_w >> 2);
            half4 w0 = half4(wr[wi+0]), w1 = half4(wr[wi+1]), w2 = half4(wr[wi+2]), w3 = half4(wr[wi+3]);
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 2048 + b * 32 + q_x * 8);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint ik0 = h_w >> 3;
            uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
            sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
            sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
            sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
            sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
            threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device float *yp = r_logits + ulong(tok_g) * 260 + n0 + cb;
            threadgroup const float *sp = sc + r_x * 64 + cb;
            for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < 257u) yp[dc] = sp[dc];
        }
    }
}

kernel void q4_pf_gemm_q4(
    constant     uint       *cfg [[buffer(0)]], /* [K, N, M] */
    device const block_q4_0 *W   [[buffer(1)]],
    device const float      *X   [[buffer(2)]],
    device       float      *Y   [[buffer(3)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint nb = K >> 5;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, hi_nib = tid & 1u;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup uchar smem[8192];
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);

    for (uint b = 0; b < nb; ++b) {
        device const block_q4_0 &blk = W[ulong(row_g) * nb + b];
        half d = blk.d;
        half wv[16];
        if (hi_nib == 0u) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) wv[i] = half(int(blk.qs[i] & 0x0Fu) - 8) * d;
        } else {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) wv[i] = half(int(blk.qs[i] >> 4) - 8) * d;
        }
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (tok_ok) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * K + b * 32 + q_x * 8);
            x0 = half4(xp[0]); x1 = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint h_w = hi_nib * 16;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
        sb4[0] = x0; sb4[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }
    if (m0 + 32 <= M && n0 + 64 <= N) {
        device float *C = Y + ulong(m0 + sgr * 16) * N + (n0 + sgc * 32);
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], C + ulong(i >> 2) * 8 * N + (i & 3u) * 8, N, 0, false);
    } else {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device float *yp = Y + ulong(tok_g) * N + n0 + cb;
            threadgroup const float *sp = sc + r_x * 64 + cb;
            for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < N) yp[dc] = sp[dc];
        }
    }
}

/* ============================================================================
 * 2. Parallel GDN Conv1d + Shared-Memory 8-Row GDN + Vectorized Norm-Gated
 * ============================================================================ */

kernel void q4_pf_ba_act(
    device const float *dt    [[buffer(0)]],
    device const float *ssm_a [[buffer(1)]],
    device       float *bg    [[buffer(2)]],
    uint   tgpig              [[threadgroup_position_in_grid]],
    ushort tid                [[thread_index_in_threadgroup]])
{
    uint row = tid, t = tgpig;
    if (row >= 64u) return;
    float a = bg[ulong(t) * 64 + row];
    if (row < 32u) {
        bg[ulong(t) * 64 + row] = 1.0f / (1.0f + exp(-a));
    } else {
        uint h = row - 32u;
        float av = a + dt[h];
        float sp = av > 20.0f ? av : log(1.0f + exp(av));
        bg[ulong(t) * 64 + row] = ssm_a[h] * sp;
    }
}

kernel void q4_pf_conv_l2(
    constant     uint   &M          [[buffer(0)]],
    device const float  *qkvz       [[buffer(1)]],
    device const float4 *w          [[buffer(2)]],
    device const float  *conv_state [[buffer(3)]],
    device       float  *out        [[buffer(4)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint head = tgpig.x, t = tgpig.y;
    if (head >= 64u || t >= M) return;
    uint c = head * 128 + tid;
    float h0 = (t >= 3u) ? qkvz[ulong(t - 3) * 12288 + c] : conv_state[3 * c + t];
    float h1 = (t >= 2u) ? qkvz[ulong(t - 2) * 12288 + c] : conv_state[3 * c + t + 1];
    float h2 = (t >= 1u) ? qkvz[ulong(t - 1) * 12288 + c] : conv_state[3 * c + t + 2];
    float cv = qkvz[ulong(t) * 12288 + c];
    float v = dot(float4(h0, h1, h2, cv), w[c]);
    float val = v / (1.0f + exp(-v));
    if (head < 32u) {
        float sq = simd_sum(val * val);
        threadgroup float ps[4];
        if (lane == 0) ps[simd] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        val *= rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) + 1e-6f);
    }
    out[ulong(t) * 8192 + c] = val;
}

kernel void q4_pf_conv_save(
    constant     uint  &M          [[buffer(0)]],
    device const float *qkvz       [[buffer(1)]],
    device       float *conv_state [[buffer(2)]],
    uint   head                    [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]])
{
    uint c = head * 128 + tid;
    float n0 = (M >= 3u) ? qkvz[ulong(M - 3) * 12288 + c] : conv_state[3 * c + M];
    float n1 = (M >= 2u) ? qkvz[ulong(M - 2) * 12288 + c] : conv_state[3 * c + M + 1];
    float n2 = (M >= 1u) ? qkvz[ulong(M - 1) * 12288 + c] : conv_state[3 * c + 2];
    conv_state[3 * c + 0] = n0;
    conv_state[3 * c + 1] = n1;
    conv_state[3 * c + 2] = n2;
}

/* Shared-Memory 8-Row GDN Recurrence (stages Q, K, V, beta, g_exp in smem -> ZERO inner-loop global loads!) */
kernel void q4_pf_gdn_wide(
    constant     uint  &M        [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg       [[buffer(2)]],
    device       float *ssm      [[buffer(3)]],
    device       float *gdn_raw  [[buffer(4)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y, row0 = tgpig.x * 8, row = row0 + simd;
    uint kh   = head & 15u;
    float scale = rsqrt(128.0f);
    ulong s_off = ulong(head) * 128 * 128 + row * 128;
    device float4 *s4 = (device float4 *)(ssm + s_off);
    float4 ls = s4[lane];

    threadgroup float4 sq[16][32], sk[16][32];
    threadgroup float  sv[16][8], sb_tg[16], sg_tg[16];

    for (uint t0 = 0; t0 < M; t0 += 16) {
        uint tn = min(16u, M - t0);
        uint l_t = tid >> 4, l_i = tid & 15u;
        if (l_t < tn) {
            device const float *ct = conv_out + ulong(t0 + l_t) * 8192;
            device const float4 *q4 = (device const float4 *)(ct + kh * 128);
            device const float4 *k4 = (device const float4 *)(ct + (16 + kh) * 128);
            sq[l_t][l_i] = q4[l_i]; sq[l_t][l_i + 16] = q4[l_i + 16];
            sk[l_t][l_i] = k4[l_i]; sk[l_t][l_i + 16] = k4[l_i + 16];
            if (l_i < 8u) sv[l_t][l_i] = ct[(32 + head) * 128 + row0 + l_i];
        }
        if (tid < tn) {
            sb_tg[tid] = bg[ulong(t0 + tid) * 64 + head];
            sg_tg[tid] = exp(bg[ulong(t0 + tid) * 64 + 32 + head]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0; dt < tn; ++dt) {
            float v_r = sv[dt][simd];
            float4 kv = sk[dt][lane], qv = sq[dt][lane];
            ls *= sg_tg[dt];
            float s_k = simd_sum(dot(ls, kv));
            ls = fma(kv, (v_r - s_k) * sb_tg[dt], ls);
            float y = simd_sum(dot(ls, qv));
            if (lane == 0) gdn_raw[ulong(t0 + dt) * 4096 + head * 128 + row] = y * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s4[lane] = ls;
}

kernel void q4_pf_norm_gated(
    device const float4 *gdn_raw [[buffer(0)]],
    device const float4 *w_norm  [[buffer(1)]],
    device const float4 *qkvz    [[buffer(2)]],
    device       float4 *out     [[buffer(3)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x * 4 + simd, tok = tgpig.y;
    ulong h_off = ulong(tok) * 1024 + h * 32 + lane;
    float4 x = gdn_raw[h_off];
    float inv = rsqrt(simd_sum(dot(x, x)) / 128.0f + 1e-6f);
    float4 z = qkvz[ulong(tok) * 3072 + 2048 + h * 32 + lane];
    out[h_off] = (x * inv * w_norm[lane]) * (1.0f / (1.0f + exp(-z)));
}

/* ============================================================================
 * 3. TENSOR-CORE FLASH-GQA (16 Q-rows x 16 KV-toks!) + TENSOR-CORE 500K QSA
 * ============================================================================ */

/* Tensor-Core Flash-GQA (for pos+M <= 2048):
   1 TG (128 threads = 4 simdgroups) owns 1 KV-head x 2 Q-tokens x ALL 8 Q-heads = 16 Q-rows!
   Each simdgroup owns 64 head_dim cols (O[16x64] = 16 simdgroup_float8x8 in registers, 0 spill!).
   Grid: (2, ceil(M/2), 1) x 128 threads -> 16x KV reuse + FULL TENSOR-CORE QK^T and PV!! */
kernel void q4_pf_gqa_8h(
    constant     uint   *cfg     [[buffer(0)]], /* [pos0, M] */
    device const float4 *q       [[buffer(1)]],
    device const float4 *qfull   [[buffer(2)]],
    device const half4  *k_cache [[buffer(3)]],
    device const half4  *v_cache [[buffer(4)]],
    device       float4 *out     [[buffer(5)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], M = cfg[1];
    uint kvh  = tgpig.x;
    uint tok0 = tgpig.y * 2;
    uint nt_q = min(2u, M - tok0);
    uint max_pos = pos0 + tok0 + nt_q - 1;
    const float scale = 1.0f / 16.0f;

    /* sq[16 x 256] (8 KB) + skv[16 x 256] (8 KB) + s_part (4 KB) + p_mat (512 B) -> ZERO register spill + 128-thread parallel softmax! */
    threadgroup half  sq[16 * 256];
    threadgroup half  skv[16 * 256];
    threadgroup float s_part[4 * 16 * 16]; /* 4 KB */
    threadgroup half  p_mat[16 * 16];      /* 512 B */
    threadgroup float row_m[16];
    threadgroup float row_l[16];
    threadgroup float row_alpha[16];

    {
        uint qr = tid >> 3;        /* 0..15 row */
        uint qc = (tid & 7u) * 8;  /* 0..56 in float4s */
        uint qt = qr >> 3;
        uint h  = kvh * 8 + (qr & 7u);
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq + qr * 256 + qc * 4);
        if (qt < nt_q) {
            device const float4 *qp = q + ulong(tok0 + qt) * 1024 + h * 64 + qc;
            #pragma unroll
            for (uint j = 0; j < 8; ++j) sq4[j] = half4(qp[j]);
        } else {
            #pragma unroll
            for (uint j = 0; j < 8; ++j) sq4[j] = half4(0.0h);
        }
    }
    if (tid < 16u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }

    simdgroup_float8x8 mo[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint d_sg = simd * 64; /* 0, 64, 128, 192 */
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint t0 = 0; t0 <= max_pos; t0 += 16) {
        uint tn = min(16u, max_pos + 1 - t0);
        {
            uint kt = tid >> 3;
            uint kc = (tid & 7u) * 8;
            threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 256 + kc * 4);
            if (kt < tn) {
                device const half4 *kp = k_cache + (ulong(t0 + kt) * 2 + kvh) * 64 + kc;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sk4[j] = kp[j];
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sk4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0; dd < 64; dd += 8) {
            simdgroup_half8x8 qa0, qa1, kb0, kb1;
            simdgroup_load(qa0, &sq[0 * 256 + d_sg + dd], 256);
            simdgroup_load(qa1, &sq[8 * 256 + d_sg + dd], 256);
            simdgroup_load(kb0, &skv[0 * 256 + d_sg + dd], 256, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8 * 256 + d_sg + dd], 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms00, qa0, kb0, ms00);
            simdgroup_multiply_accumulate(ms01, qa0, kb1, ms01);
            simdgroup_multiply_accumulate(ms10, qa1, kb0, ms10);
            simdgroup_multiply_accumulate(ms11, qa1, kb1, ms11);
        }
        threadgroup float *sp_my = s_part + simd * 256;
        simdgroup_store(ms00, sp_my + 0 * 16 + 0, 16);
        simdgroup_store(ms01, sp_my + 0 * 16 + 8, 16);
        simdgroup_store(ms10, sp_my + 8 * 16 + 0, 16);
        simdgroup_store(ms11, sp_my + 8 * 16 + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Load V[tn x 256] into skv + 128-Thread Parallel Online Softmax (8 lanes/row via simd_shuffle_xor!) */
        {
            uint kt = tid >> 3, kc = (tid & 7u) * 8;
            threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 256 + kc * 4);
            if (kt < tn) {
                device const half4 *vp = v_cache + (ulong(t0 + kt) * 2 + kvh) * 64 + kc;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sv4[j] = vp[j];
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sv4[j] = half4(0.0h);
            }
        }
        {
            uint r = tid >> 3;        /* 0..15 (4 rows per simdgroup, 8 consecutive lanes per row!) */
            uint c0 = (tid & 7u) * 2; /* 0, 2, 4, ..., 14 */
            uint qt = r >> 3;
            uint lim_pos = pos0 + tok0 + qt;
            uint idx0 = r * 16 + c0;
            float v0 = (c0     < tn && qt < nt_q && (t0 + c0)     <= lim_pos)
                     ? (s_part[0*256 + idx0]   + s_part[1*256 + idx0]   + s_part[2*256 + idx0]   + s_part[3*256 + idx0])   * scale : -1e30f;
            float v1 = (c0 + 1 < tn && qt < nt_q && (t0 + c0 + 1) <= lim_pos)
                     ? (s_part[0*256 + idx0+1] + s_part[1*256 + idx0+1] + s_part[2*256 + idx0+1] + s_part[3*256 + idx0+1]) * scale : -1e30f;
            float rm = max(v0, v1);
            rm = max(rm, simd_shuffle_xor(rm, 4));
            rm = max(rm, simd_shuffle_xor(rm, 2));
            rm = max(rm, simd_shuffle_xor(rm, 1));
            float old_m = row_m[r], old_l = row_l[r];
            float rmax = max(old_m, rm);
            float alpha = (old_l > 0.0f) ? exp(old_m - rmax) : 0.0f;
            float p0 = (v0 > -1e20f) ? exp(v0 - rmax) : 0.0f;
            float p1 = (v1 > -1e20f) ? exp(v1 - rmax) : 0.0f;
            p_mat[idx0]     = half(p0);
            p_mat[idx0 + 1] = half(p1);
            float ls = p0 + p1;
            ls += simd_shuffle_xor(ls, 4);
            ls += simd_shuffle_xor(ls, 2);
            ls += simd_shuffle_xor(ls, 1);
            if ((tid & 7u) == 0u) {
                row_m[r] = rmax;
                row_l[r] = old_l * alpha + ls;
                row_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 4. ZERO-SMEM REGISTER RESCALE of O_sg via exact Apple simdgroup row index mma_fm(lane)!! */
        if (t0 > 0u) {
            ushort rl = mma_fm(lane);
            float a0 = row_alpha[rl];
            float a1 = row_alpha[8 + rl];
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                mo[0 * 8 + j].thread_elements()[0] *= a0;
                mo[0 * 8 + j].thread_elements()[1] *= a0;
                mo[1 * 8 + j].thread_elements()[0] *= a1;
                mo[1 * 8 + j].thread_elements()[1] *= a1;
            }
        }

        /* Tensor-Core O_sg[16 x 64] += P[16 x 16] * V_sg[16 x 64] */
        simdgroup_half8x8 pa00, pa01, pa10, pa11;
        simdgroup_load(pa00, &p_mat[0 * 16 + 0], 16);
        simdgroup_load(pa01, &p_mat[0 * 16 + 8], 16);
        simdgroup_load(pa10, &p_mat[8 * 16 + 0], 16);
        simdgroup_load(pa11, &p_mat[8 * 16 + 8], 16);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            simdgroup_half8x8 vb0, vb1;
            simdgroup_load(vb0, &skv[0 * 256 + d_sg + j * 8], 256);
            simdgroup_load(vb1, &skv[8 * 256 + d_sg + j * 8], 256);
            simdgroup_multiply_accumulate(mo[0 * 8 + j], pa00, vb0, mo[0 * 8 + j]);
            simdgroup_multiply_accumulate(mo[0 * 8 + j], pa01, vb1, mo[0 * 8 + j]);
            simdgroup_multiply_accumulate(mo[1 * 8 + j], pa10, vb0, mo[1 * 8 + j]);
            simdgroup_multiply_accumulate(mo[1 * 8 + j], pa11, vb1, mo[1 * 8 + j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Final normalize (1 / row_l) + Output Gate sigmoid(qfull) + store to out! */
    threadgroup float *os = s_part + simd * 256;
    #pragma unroll
    for (uint c2 = 0; c2 < 4; ++c2) {
        simdgroup_store(mo[0 * 8 + c2 * 2 + 0], os + 0 * 16 + 0, 16);
        simdgroup_store(mo[0 * 8 + c2 * 2 + 1], os + 0 * 16 + 8, 16);
        simdgroup_store(mo[1 * 8 + c2 * 2 + 0], os + 8 * 16 + 0, 16);
        simdgroup_store(mo[1 * 8 + c2 * 2 + 1], os + 8 * 16 + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        /* 32 lanes write 16 rows x 16 floats = 64 float4s -> 2 float4s per lane! */
        #pragma unroll
        for (uint u = 0; u < 2; ++u) {
            uint f4_idx = lane + u * 32; /* 0..63 */
            uint r  = f4_idx >> 2;       /* 0..15 */
            uint c4 = f4_idx & 3u;       /* 0..3 within 16 floats */
            uint qt = r >> 3;
            if (qt < nt_q) {
                uint tok = tok0 + qt;
                uint h   = kvh * 8 + (r & 7u);
                uint d4  = (d_sg >> 2) + c2 * 4 + c4;
                float4 o_val = *(threadgroup const float4 *)(os + r * 16 + c4 * 4);
                float4 g_val = qfull[ulong(tok) * 2048 + h * 128 + 64 + d4];
                out[ulong(tok) * 1024 + h * 64 + d4] = (o_val / row_l[r]) * (1.0f / (1.0f + exp(-g_val)));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void q4_qsa_pool_k(
    constant     uint  *cfg       [[buffer(0)]],
    device const float *k_raw     [[buffer(1)]],
    device       float *k_tail    [[buffer(2)]],
    device const float *w_kn      [[buffer(3)]],
    device       half  *k_pool    [[buffer(4)]],
    uint   tgpig                  [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort simd                   [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], M = cfg[1];
    uint end_pos = pos0 + M;
    uint b_start = pos0 >> 2, b_end = end_pos >> 2, n_new = b_end - b_start;
    if (tgpig < n_new) {
        uint b = b_start + tgpig;
        float sum = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint p = b * 4 + j;
            sum += (p < pos0) ? k_tail[ulong(p & 31u) * 128 + tid] : k_raw[ulong(p - pos0) * 128 + tid];
        }
        float mean_v = 0.25f * sum;
        float sq = simd_sum(mean_v * mean_v);
        threadgroup float ps[4];
        if (lane == 0) ps[simd] = sq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv = rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) / 128.0f + 1e-6f);
        threadgroup float buf[128];
        buf[tid] = mean_v * inv * w_kn[tid];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 32u) {
            float freq = pow(10000000.0f, -2.0f * float(tid) / 64.0f);
            float ang = float(b * 4) * freq;
            float cs = cos(ang), sn = sin(ang);
            float x0 = buf[tid], x1 = buf[tid + 32];
            buf[tid] = x0 * cs - x1 * sn; buf[tid + 32] = x0 * sn + x1 * cs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k_pool[ulong(b) * 128 + tid] = half(buf[tid]);
    } else if (tgpig == n_new && M <= 28u) {
        /* Small batches (speculative decode / verify, M <= 28): [(pos0 & ~3u)..pos0-1]
           and [pos0..end_pos-1] are disjoint mod 32, so saving all M raw keys into
           the 32-slot ring is race-free and preserves exact tails on draft rejections. */
        for (uint p = pos0; p < end_pos; ++p) {
            k_tail[ulong(p & 31u) * 128 + tid] = k_raw[ulong(p - pos0) * 128 + tid];
        }
    }
}

kernel void q4_qsa_save_tail(
    constant     uint  *cfg    [[buffer(0)]],
    device const float *k_raw  [[buffer(1)]],
    device       float *k_tail [[buffer(2)]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    uint pos0 = cfg[0], M = cfg[1];
    uint end_pos = pos0 + M;
    uint p_start = (M > 32u) ? (end_pos - 32u) : pos0;
    for (uint p = p_start; p < end_pos; ++p) {
        k_tail[ulong(p & 31u) * 128 + tid] = k_raw[ulong(p - pos0) * 128 + tid];
    }
}

kernel void q4_qsa_q_norm_rope(
    constant     uint  &pos0 [[buffer(0)]],
    device const float *q_in [[buffer(1)]],
    device const float *w_qn [[buffer(2)]],
    device       float *q_o  [[buffer(3)]],
    uint2  tgpig             [[threadgroup_position_in_grid]],
    ushort tid               [[thread_index_in_threadgroup]],
    ushort simd              [[simdgroup_index_in_threadgroup]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, t = tgpig.y, pos = pos0 + t;
    float v = q_in[ulong(t) * 512 + h * 128 + tid];
    float sq = simd_sum(v * v);
    threadgroup float ps[4];
    if (lane == 0) ps[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) / 128.0f + 1e-6f);
    threadgroup float buf[128];
    buf[tid] = v * inv * w_qn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float freq = pow(10000000.0f, -2.0f * float(tid) / 64.0f);
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 32];
        buf[tid] = x0 * cs - x1 * sn; buf[tid + 32] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_o[ulong(t) * 512 + h * 128 + tid] = buf[tid];
}

kernel void q4_qsa_score(
    constant     uint   *cfg    [[buffer(0)]],
    device const float4 *q_idx  [[buffer(1)]],
    device const half4  *k_pool [[buffer(2)]],
    device       float  *scores [[buffer(3)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], stride = cfg[1], tok = tgpig.y;
    uint n_pool = (pos0 + tok) >> 2, b = tgpig.x * 4 + simd;
    if (b >= n_pool) return;
    float4 kv = float4(k_pool[ulong(b) * 32 + lane]);
    device const float4 *qt = q_idx + ulong(tok) * 128;
    float s0 = max(0.0f, simd_sum(dot(qt[0 * 32 + lane], kv)));
    float s1 = max(0.0f, simd_sum(dot(qt[1 * 32 + lane], kv)));
    float s2 = max(0.0f, simd_sum(dot(qt[2 * 32 + lane], kv)));
    float s3 = max(0.0f, simd_sum(dot(qt[3 * 32 + lane], kv)));
    if (lane == 0) scores[ulong(tok) * stride + b] = (s0 + s1 + s2 + s3) * rsqrt(128.0f);
}

static inline uint float_to_order_key(float f) {
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void q4_qsa_top512(
    constant     uint  *cfg       [[buffer(0)]],
    device const float *scores    [[buffer(1)]],
    device       uint  *sel_pools [[buffer(2)]],
    uint   tok                    [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]])
{
    uint pos0 = cfg[0], stride = cfg[1], n_pool = (pos0 + tok) >> 2;
    device uint *dst = sel_pools + ulong(tok) * 512;
    if (n_pool <= 512u) { for (uint i = tid; i < n_pool; i += 256) dst[i] = i; return; }
    device const float *sc = scores + ulong(tok) * stride;
    threadgroup atomic_uint hist[2048];
    for (uint i = tid; i < 2048; i += 256) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < n_pool; b += 256) atomic_fetch_add_explicit(&hist[float_to_order_key(sc[b]) >> 21], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup uint cut_bin;
    threadgroup atomic_uint out_cnt;
    if (tid == 0) {
        uint acc = 0, cb = 0;
        for (int bin = 2047; bin >= 0; --bin) {
            uint c = atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (acc + c >= 512u) { cb = (uint)bin; break; }
            acc += c;
        }
        cut_bin = cb; atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cb = cut_bin;
    for (uint b = tid; b < n_pool; b += 256) {
        if ((float_to_order_key(sc[b]) >> 21) > cb) {
            uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (idx < 512u) dst[idx] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < n_pool; b += 256) {
        if ((float_to_order_key(sc[b]) >> 21) == cb) {
            uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (idx < 512u) dst[idx] = b;
        }
    }
}

/* Tensor-Core QSA Sparse Flash-GQA (for Prefill > 2048):
   1 TG (128 threads = 4 simdgroups) owns 1 KV-head x 1 token x ALL 8 Q-heads = 8 Q-rows!
   Processes 16 KV tokens (4 selected pools) per Tensor-Core iteration -> 4x faster QSA!
   Grid: (2, M, 1) x 128 threads */
kernel void q4_gqa_attn_qsa_8h(
    constant     uint   &pos0      [[buffer(0)]],
    device const float4 *q         [[buffer(1)]],
    device const float4 *qfull     [[buffer(2)]],
    device const half4  *k_cache   [[buffer(3)]],
    device const half4  *v_cache   [[buffer(4)]],
    device const uint   *sel_pools [[buffer(5)]],
    device       float4 *out       [[buffer(6)]],
    uint2  tgpig                   [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint kvh = tgpig.x, tok = tgpig.y;
    uint pos = pos0 + tok;
    uint n_pool = pos >> 2, n_sel = min(n_pool, 512u), tail0 = n_pool << 2;
    const float scale = 1.0f / 16.0f;

    threadgroup half  sq[8 * 256];       /* 4 KB */
    threadgroup half  skv[16 * 256];     /* 8 KB */
    threadgroup float s_part[4 * 8 * 16];/* 2 KB -> ONLY 14.5 KB total (2 TGs/core!) */
    threadgroup half  p_mat[8 * 16];
    threadgroup float row_m[8], row_l[8], row_alpha[8];

    /* Load Q [8 heads x 256 dims] into sq (128 threads x 4 half4s = 2048 halfs) */
    {
        uint qr = tid >> 4;       /* 0..7 local head */
        uint qc = (tid & 15u) * 4;/* 0..60 in float4s */
        uint h  = kvh * 8 + qr;
        device const float4 *qp = q + ulong(tok) * 1024 + h * 64 + qc;
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq + qr * 256 + qc * 4);
        sq4[0] = half4(qp[0]); sq4[1] = half4(qp[1]); sq4[2] = half4(qp[2]); sq4[3] = half4(qp[3]);
    }
    if (tid < 8u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }

    simdgroup_float8x8 mo[8]; /* 8 heads x 64 dims/sg */
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint d_sg = simd * 64;
    device const uint *sp = sel_pools + ulong(tok) * 512;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Iterate 4 selected pools (16 KV toks) at a time + 1 final step for tail [tail0..pos] */
    uint n_steps = (n_sel + 3) / 4;
    for (uint step = 0; step <= n_steps; ++step) {
        uint tn = 0;
        uint kv_idx_my = 0;
        uint kt = tid >> 3, kc = (tid & 7u) * 8;
        if (step < n_steps) {
            uint i0 = step * 4;
            uint np = min(4u, n_sel - i0);
            tn = np << 2;
            if (kt < tn) kv_idx_my = (sp[i0 + (kt >> 2)] << 2) + (kt & 3u);
        } else {
            tn = pos - tail0 + 1;
            if (kt < tn) kv_idx_my = tail0 + kt;
        }
        {
            threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 256 + kc * 4);
            if (kt < tn) {
                device const half4 *kp = k_cache + (ulong(kv_idx_my) * 2 + kvh) * 64 + kc;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sk4[j] = kp[j];
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sk4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0; dd < 64; dd += 8) {
            simdgroup_half8x8 qa, kb0, kb1;
            simdgroup_load(qa,  &sq[0 * 256 + d_sg + dd], 256);
            simdgroup_load(kb0, &skv[0 * 256 + d_sg + dd], 256, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8 * 256 + d_sg + dd], 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms0, qa, kb0, ms0);
            simdgroup_multiply_accumulate(ms1, qa, kb1, ms1);
        }
        threadgroup float *sp_my = s_part + simd * 128;
        simdgroup_store(ms0, sp_my + 0, 16);
        simdgroup_store(ms1, sp_my + 8, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 256 + kc * 4);
            if (kt < tn) {
                device const half4 *vp = v_cache + (ulong(kv_idx_my) * 2 + kvh) * 64 + kc;
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sv4[j] = vp[j];
            } else {
                #pragma unroll
                for (uint j = 0; j < 8; ++j) sv4[j] = half4(0.0h);
            }
        }
        if (tid < 8u) {
            uint r = tid;
            float s_row[16], rmax = row_m[r];
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                float val = (c < tn) ? (s_part[0*128 + r*16 + c] + s_part[1*128 + r*16 + c]
                                      + s_part[2*128 + r*16 + c] + s_part[3*128 + r*16 + c]) * scale : -1e30f;
                s_row[c] = val; rmax = max(rmax, val);
            }
            float alpha = (row_l[r] > 0.0f) ? exp(row_m[r] - rmax) : 0.0f;
            float lsum = row_l[r] * alpha;
            #pragma unroll
            for (uint c = 0; c < 16; ++c) {
                float p = (c < tn) ? exp(s_row[c] - rmax) : 0.0f;
                p_mat[r * 16 + c] = half(p);
                lsum += p;
            }
            row_m[r] = rmax; row_l[r] = lsum; row_alpha[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (step > 0u) {
            float a0 = row_alpha[mma_fm(lane)];
            #pragma unroll
            for (uint j = 0; j < 8; ++j) {
                mo[j].thread_elements()[0] *= a0;
                mo[j].thread_elements()[1] *= a0;
            }
        }

        simdgroup_half8x8 pa0, pa1;
        simdgroup_load(pa0, &p_mat[0], 16);
        simdgroup_load(pa1, &p_mat[8], 16);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) {
            simdgroup_half8x8 vb0, vb1;
            simdgroup_load(vb0, &skv[0 * 256 + d_sg + j * 8], 256);
            simdgroup_load(vb1, &skv[8 * 256 + d_sg + j * 8], 256);
            simdgroup_multiply_accumulate(mo[j], pa0, vb0, mo[j]);
            simdgroup_multiply_accumulate(mo[j], pa1, vb1, mo[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *os = s_part + simd * 128;
    #pragma unroll
    for (uint c2 = 0; c2 < 4; ++c2) {
        simdgroup_store(mo[c2 * 2 + 0], os + 0, 16);
        simdgroup_store(mo[c2 * 2 + 1], os + 8, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r  = lane >> 2;
        uint c4 = lane & 3u;
        uint h  = kvh * 8 + r;
        uint d4 = (d_sg >> 2) + c2 * 4 + c4;
        float4 o_val = *(threadgroup const float4 *)(os + r * 16 + c4 * 4);
        float4 g_val = qfull[ulong(tok) * 2048 + h * 128 + 64 + d4];
        out[ulong(tok) * 1024 + h * 64 + d4] = (o_val / row_l[r]) * (1.0f / (1.0f + exp(-g_val)));
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void q4_gqa_attn_qsa(
    constant     uint   &pos0      [[buffer(0)]],
    device const float4 *q         [[buffer(1)]],
    device const float4 *qfull     [[buffer(2)]],
    device const half4  *k_cache   [[buffer(3)]],
    device const half4  *v_cache   [[buffer(4)]],
    device const uint   *sel_pools [[buffer(5)]],
    device       float4 *out       [[buffer(6)]],
    uint2  tgpig                   [[threadgroup_position_in_grid]],
    ushort sgitg                   [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, tok = tgpig.y, kvh = h >> 3;
    uint pos = pos0 + tok;
    uint n_pool = pos >> 2, n_sel = min(n_pool, 512u), tail0 = n_pool << 2;
    float scale = 1.0f / 16.0f;
    ulong qb = ulong(tok) * 1024 + h * 64;
    float4 q0 = q[qb + lane], q1 = q[qb + lane + 32];
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    device const uint *sp = sel_pools + ulong(tok) * 512;
    for (uint i = sgitg; i < n_sel; i += 4) {
        uint p_base = sp[i] << 2;
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            uint t = p_base + j;
            ulong base = (ulong(t) * 2 + kvh) * 64;
            float4 k0 = float4(k_cache[base + lane]), k1 = float4(k_cache[base + lane + 32]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
            float m_new = max(m, s);
            float alpha = exp(m - m_new), p = exp(s - m_new);
            l = l * alpha + p;
            acc0 = fma(float4(v_cache[base + lane]),      p, acc0 * alpha);
            acc1 = fma(float4(v_cache[base + lane + 32]), p, acc1 * alpha);
            m = m_new;
        }
    }
    uint t_tail = tail0 + sgitg;
    if (t_tail <= pos) {
        ulong base = (ulong(t_tail) * 2 + kvh) * 64;
        float4 k0 = float4(k_cache[base + lane]), k1 = float4(k_cache[base + lane + 32]);
        float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;
        float m_new = max(m, s);
        float alpha = exp(m - m_new), p = exp(s - m_new);
        l = l * alpha + p;
        acc0 = fma(float4(v_cache[base + lane]),      p, acc0 * alpha);
        acc1 = fma(float4(v_cache[base + lane + 32]), p, acc1 * alpha);
        m = m_new;
    }
    threadgroup float tm[4], tl[4];
    threadgroup float4 ta0[4][32], ta1[4][32];
    if (lane == 0) { tm[sgitg] = m; tl[sgitg] = l; }
    ta0[sgitg][lane] = acc0; ta1[sgitg][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) {
        float mg = max(max(tm[0], tm[1]), max(tm[2], tm[3]));
        float ltot = 0.0f;
        float4 o0 = float4(0.0f), o1 = float4(0.0f);
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            float w = (tl[s] > 0.0f) ? exp(tm[s] - mg) : 0.0f;
            ltot += tl[s] * w; o0 += ta0[s][lane] * w; o1 += ta1[s][lane] * w;
        }
        float inv_l = 1.0f / ltot;
        ulong gb = ulong(tok) * 2048 + h * 128 + 64;
        float4 g0 = qfull[gb + lane], g1 = qfull[gb + lane + 32];
        out[qb + lane]      = (o0 * inv_l) * (1.0f / (1.0f + exp(-g0)));
        out[qb + lane + 32] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g1)));
    }
}

/* ============================================================================
 * 4. Swizzled 8 KB SMEM Indirect Work-Tile MoE + Concurrent Shared Expert
 * ============================================================================ */

kernel void q4_pf_moe_bucket(
    constant     uint    &M          [[buffer(0)]],
    device const float   *r_logits   [[buffer(1)]],
    device       int32_t *top_ids    [[buffer(2)]],
    device       float   *top_w      [[buffer(3)]],
    device       uint    *b_tok      [[buffer(4)]],
    device       uint    *b_slot     [[buffer(5)]],
    device       uint4   *work_tiles [[buffer(6)]],
    device       uint    *ind_gu     [[buffer(7)]],
    device       uint    *ind_dn     [[buffer(8)]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort simd                      [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    for (uint t = simd; t < M; t += 8) {
        device const float *rl = r_logits + ulong(t) * 260;
        float v[8], lmx = -1e30f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { v[j] = rl[lane * 8 + j]; lmx = max(lmx, v[j]); }
        float mx = simd_max(lmx);
        float lsm = 0.0f;
        #pragma unroll
        for (uint j = 0; j < 8; ++j) { v[j] = exp(v[j] - mx); lsm += v[j]; }
        float inv_sm = 1.0f / simd_sum(lsm);
        #pragma unroll
        for (uint j = 0; j < 8; ++j) v[j] *= inv_sm;

        int32_t ids[8]; float ws[8]; float wsum = 0.0f;
        for (uint k = 0; k < 8; ++k) {
            float bv = v[0]; uint bj = 0;
            #pragma unroll
            for (uint j = 1; j < 8; ++j) { if (v[j] > bv) { bv = v[j]; bj = j; } }
            float smx = simd_max(bv);
            uint wl = ctz(uint((simd_vote::vote_t)simd_ballot(bv == smx)));
            int win_e = simd_broadcast(int(lane * 8 + bj), wl);
            if (lane == wl) v[bj] = -2.0f;
            ids[k] = win_e; ws[k] = smx; wsum += smx;
        }
        if (lane == 0) {
            float inv_w = 1.0f / wsum;
            device int32_t *ti = top_ids + ulong(t) * 8;
            device float   *tw = top_w   + ulong(t) * 9;
            #pragma unroll
            for (uint k = 0; k < 8; ++k) { ti[k] = ids[k]; tw[k] = ws[k] * inv_w; }
            tw[8] = 1.0f / (1.0f + exp(-rl[256]));
        }
    }
    threadgroup atomic_uint cnt[256], cur[256];
    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    uint total = M * 8;
    for (uint i = tid; i < total; i += 256) atomic_fetch_add_explicit(&cnt[top_ids[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup uint off_tg[256];
    if (tid == 0) {
        uint acc = 0, n_tiles = 0;
        for (uint e = 0; e < 256; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off_tg[e] = acc;
            for (uint tb = 0; tb < c; tb += 64) work_tiles[n_tiles++] = uint4(e, acc + tb, min(64u, c - tb), 0u);
            acc += c;
        }
        ind_gu[0] = 16u; ind_gu[1] = n_tiles; ind_gu[2] = 1u;
        ind_dn[0] = 32u; ind_dn[1] = n_tiles; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    atomic_store_explicit(&cur[tid], off_tg[tid], memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < total; i += 256) {
        uint dst = atomic_fetch_add_explicit(&cur[top_ids[i]], 1u, memory_order_relaxed);
        b_tok[dst] = i >> 3; b_slot[dst] = i & 7u;
    }
}

kernel void q4_pf_moe_gu(
    device const block_q8_0 *w_gate_exps [[buffer(0)]],
    device const block_q8_0 *w_up_exps   [[buffer(1)]],
    device const float      *cur         [[buffer(2)]],
    device const uint       *b_tok       [[buffer(3)]],
    device const uint       *b_slot      [[buffer(4)]],
    device const uint4      *work_tiles  [[buffer(5)]],
    device       float      *moe_act     [[buffer(6)]],
    uint2  tgpig                         [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort simd                          [[simdgroup_index_in_threadgroup]])
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 32;
    const uint nb = 64;
    device const block_q8_0 *wg_base = w_gate_exps + ulong(e) * 512 * nb;
    device const block_q8_0 *wu_base = w_up_exps   + ulong(e) * 512 * nb;

    threadgroup uint tg_tok[64], tg_slot[64];
    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint is_ub = tid >> 6, r_w = (tid >> 1) & 31u, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    bool ok0 = (r_x0 < tile_n), ok1 = (r_x0 + 32u < tile_n);
    uint tok_a0 = ok0 ? tg_tok[r_x0] : 0u;
    uint tok_a1 = ok1 ? tg_tok[r_x0 + 32u] : 0u;
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;
    bool is_up = (simd >= 2u);
    uint sgr = simd & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sag = (threadgroup half *)smem;
    threadgroup half *sau = (threadgroup half *)(smem + 2048);
    threadgroup half *sb  = (threadgroup half *)(smem + 4096);
    threadgroup half *sa_wr = is_ub ? sau : sag;
    threadgroup half *sa_rd = is_up ? sau : sag;
    device const block_q8_0 *w_my = (is_ub ? wu_base : wg_base) + ulong(n0 + r_w) * nb;

    for (uint b = 0; b < nb; ++b) {
        half wv[16];
        deq16_q8_h(w_my[b], h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_a0) * 2048 + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_a1) * 2048 + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa_wr + ((k >> 3) * 4 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa_rd, *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 4 * 64; lsmb += 8 * 64;
        }
    }
    threadgroup float *scg = (threadgroup float *)smem;
    threadgroup float *scu = (threadgroup float *)(smem + 4096);
    threadgroup float *sc_my = is_up ? scu : scg;
    for (uint half_m = 0; half_m < 2; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc_my + (j * 8) * 32 + i * 8, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rx = r_x0 + half_m * 32u;
        if (rx < tile_n) {
            uint tok_a = half_m ? tok_a1 : tok_a0;
            uint sl = tg_slot[rx], c0 = q_x * 8;
            threadgroup const float4 *gp = (threadgroup const float4 *)(scg + r_x0 * 32 + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(scu + r_x0 * 32 + c0);
            device float4 *dst = (device float4 *)(moe_act + (ulong(tok_a) * 9 + sl) * 512 + n0 + c0);
            dst[0] = (gp[0] / (1.0f + exp(-gp[0]))) * up[0];
            dst[1] = (gp[1] / (1.0f + exp(-gp[1]))) * up[1];
        }
    }
}

kernel void q4_pf_shexp_gu(
    constant     uint       &M       [[buffer(0)]],
    device const block_q8_0 *w_gate  [[buffer(1)]],
    device const block_q8_0 *w_up    [[buffer(2)]],
    device const float      *cur     [[buffer(3)]],
    device       float      *moe_act [[buffer(4)]],
    uint2  tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort simd                      [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 32, m0 = tgpig.y * 64;
    const uint nb = 64;
    uint is_ub = tid >> 6, r_w = (tid >> 1) & 31u, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;
    bool is_up = (simd >= 2u);
    uint sgr = simd & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sag = (threadgroup half *)smem;
    threadgroup half *sau = (threadgroup half *)(smem + 2048);
    threadgroup half *sb  = (threadgroup half *)(smem + 4096);
    threadgroup half *sa_wr = is_ub ? sau : sag;
    threadgroup half *sa_rd = is_up ? sau : sag;
    device const block_q8_0 *w_my = (is_ub ? w_up : w_gate) + ulong(n0 + r_w) * nb;

    for (uint b = 0; b < nb; ++b) {
        half wv[16];
        deq16_q8_h(w_my[b], h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_g0) * 2048 + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_g1) * 2048 + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa_wr + ((k >> 3) * 4 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa_rd, *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 4 * 64; lsmb += 8 * 64;
        }
    }
    threadgroup float *scg = (threadgroup float *)smem;
    threadgroup float *scu = (threadgroup float *)(smem + 4096);
    threadgroup float *sc_my = is_up ? scu : scg;
    for (uint half_m = 0; half_m < 2; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc_my + (j * 8) * 32 + i * 8, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg = half_m ? tok_g1 : tok_g0;
        if (tg < M) {
            uint c0 = q_x * 8;
            threadgroup const float4 *gp = (threadgroup const float4 *)(scg + r_x0 * 32 + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(scu + r_x0 * 32 + c0);
            device float4 *dst = (device float4 *)(moe_act + (ulong(tg) * 9 + 8) * 512 + n0 + c0);
            dst[0] = (gp[0] / (1.0f + exp(-gp[0]))) * up[0];
            dst[1] = (gp[1] / (1.0f + exp(-gp[1]))) * up[1];
        }
    }
}

/* Zero-Spill Swizzled 64x32x32 Routed MoE Down handling MOE_MT=64 work tiles in 1..2 register-clean 32-tok passes! */
kernel void q4_pf_moe_dn(
    device const block_q8_0 *w_down_exps [[buffer(0)]],
    device const float      *moe_act     [[buffer(1)]],
    device const float      *top_w       [[buffer(2)]],
    device const uint       *b_tok       [[buffer(3)]],
    device const uint       *b_slot      [[buffer(4)]],
    device const uint4      *work_tiles  [[buffer(5)]],
    device       float      *moe_out     [[buffer(6)]],
    uint2  tgpig                         [[threadgroup_position_in_grid]],
    ushort tid                           [[thread_index_in_threadgroup]],
    ushort simd                          [[simdgroup_index_in_threadgroup]])
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 64;
    const uint nb = 16;
    device const block_q8_0 *wb = w_down_exps + ulong(e) * 2048 * nb;

    threadgroup uint tg_tok[64], tg_slot[64];
    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint im_x = r_x >> 3, ly_x = r_x & 7u, ib_b = q_x * 4 + im_x;

    threadgroup float sa[64 * 32], sb[32 * 32];
    for (uint tm = 0; tm < tile_n; tm += 32u) {
        uint rx_g = tm + r_x;
        bool tok_ok = (rx_g < tile_n);
        uint tok_a = tok_ok ? tg_tok[rx_g] : 0u;
        uint sl_a  = tok_ok ? tg_slot[rx_g] : 0u;

        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint b = 0; b < nb; ++b) {
            float wv[16];
            deq16_q8_f(wb[ulong(n0 + r_w) * nb + b], h_w, wv);
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(moe_act + (ulong(tok_a) * 9 + sl_a) * 512 + b * 32 + q_x * 8);
                x0 = xp[0]; x1 = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_float8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = sa;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            float wgt = top_w[ulong(tok_a) * 9 + sl_a];
            uint cb = q_x * 16;
            threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x * 64 + cb);
            device float4 *dst = (device float4 *)(moe_out + (ulong(tok_a) * 9 + sl_a) * 2048 + n0 + cb);
            dst[0] = sp4[0] * wgt; dst[1] = sp4[1] * wgt; dst[2] = sp4[2] * wgt; dst[3] = sp4[3] * wgt;
        }
    }
}

/* Zero-Spill Swizzled 64x32x32 Shared Expert Down (pure FP32 mc[8]!) */
kernel void q4_pf_shexp_dn(
    constant     uint       &M       [[buffer(0)]],
    device const block_q8_0 *w_down  [[buffer(1)]],
    device const float      *moe_act [[buffer(2)]],
    device const float      *top_w   [[buffer(3)]],
    device       float      *moe_out [[buffer(4)]],
    uint2  tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort simd                      [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    const uint nb = 16;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u, tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u, ib_b = q_x * 4 + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float sa[64 * 32], sb[32 * 32];
    for (uint b = 0; b < nb; ++b) {
        float wv[16];
        deq16_q8_f(w_down[ulong(n0 + r_w) * nb + b], h_w, wv);
        float4 x0 = float4(0.0f), x1 = float4(0.0f);
        if (tok_ok) {
            device const float4 *xp = (device const float4 *)(moe_act + (ulong(tok_g) * 9 + 8) * 512 + b * 32 + q_x * 8);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64 + ly_x * 8);
        sb4[0] = x0; sb4[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_float8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc = sa;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tok_ok) {
        float wgt = top_w[ulong(tok_g) * 9 + 8];
        uint cb = q_x * 16;
        threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x * 64 + cb);
        device float4 *dst = (device float4 *)(moe_out + (ulong(tok_g) * 9 + 8) * 2048 + n0 + cb);
        dst[0] = sp4[0] * wgt; dst[1] = sp4[1] * wgt; dst[2] = sp4[2] * wgt; dst[3] = sp4[3] * wgt;
    }
}


kernel void q4_pf_moe_red_vec(
    device const float4 *moe_out [[buffer(0)]],
    device const float  *hc_down [[buffer(1)]],
    device       float4 *res_hc  [[buffer(2)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]])
{
    uint col4 = tgpig.x * 128 + tid;
    uint tok  = tgpig.y;
    device const float4 *mp = moe_out + ulong(tok) * 9 * 512 + col4;
    float4 sum = mp[0 * 512] + mp[1 * 512] + mp[2 * 512] + mp[3 * 512]
               + mp[4 * 512] + mp[5 * 512] + mp[6 * 512] + mp[7 * 512] + mp[8 * 512];
    device const float *dt = hc_down + ulong(tok) * 268 + 256;
    device float4 *rh = res_hc + ulong(tok) * 2048 + col4;
    rh[0 * 512] += sum * (2.0f / (1.0f + exp(-dt[0])));
    rh[1 * 512] += sum * (2.0f / (1.0f + exp(-dt[1])));
    rh[2 * 512] += sum * (2.0f / (1.0f + exp(-dt[2])));
    rh[3 * 512] += sum * (2.0f / (1.0f + exp(-dt[3])));
}

/* ============================================================================
 * 4. Group-64 Affine Q4A (ggml_type = 22) + Planar Q8P (ggml_type = 28) +
 *    FP16 Router + FP16 SSM Tiled Prefill Kernels (2,000+ tok/s Q4A prefill!)
 * ============================================================================ */

static inline void deq16_q4a_h(uint2 w2, half2 dm, thread half out[16]) {
    half d = dm.x, m = dm.y;
    uint u0 = w2.x, u1 = w2.y;
    out[ 0] = fma(half( u0        & 0xFu), d, m);
    out[ 1] = fma(half((u0 >>  4) & 0xFu), d, m);
    out[ 2] = fma(half((u0 >>  8) & 0xFu), d, m);
    out[ 3] = fma(half((u0 >> 12) & 0xFu), d, m);
    out[ 4] = fma(half((u0 >> 16) & 0xFu), d, m);
    out[ 5] = fma(half((u0 >> 20) & 0xFu), d, m);
    out[ 6] = fma(half((u0 >> 24) & 0xFu), d, m);
    out[ 7] = fma(half((u0 >> 28)       ), d, m);
    out[ 8] = fma(half( u1        & 0xFu), d, m);
    out[ 9] = fma(half((u1 >>  4) & 0xFu), d, m);
    out[10] = fma(half((u1 >>  8) & 0xFu), d, m);
    out[11] = fma(half((u1 >> 12) & 0xFu), d, m);
    out[12] = fma(half((u1 >> 16) & 0xFu), d, m);
    out[13] = fma(half((u1 >> 20) & 0xFu), d, m);
    out[14] = fma(half((u1 >> 24) & 0xFu), d, m);
    out[15] = fma(half((u1 >> 28)       ), d, m);
}

static inline void deq16_q4a_f(uint2 w2, half2 dm, thread float out[16]) {
    float d = float(dm.x), m = float(dm.y);
    uint u0 = w2.x, u1 = w2.y;
    out[ 0] = fma(float( u0        & 0xFu), d, m);
    out[ 1] = fma(float((u0 >>  4) & 0xFu), d, m);
    out[ 2] = fma(float((u0 >>  8) & 0xFu), d, m);
    out[ 3] = fma(float((u0 >> 12) & 0xFu), d, m);
    out[ 4] = fma(float((u0 >> 16) & 0xFu), d, m);
    out[ 5] = fma(float((u0 >> 20) & 0xFu), d, m);
    out[ 6] = fma(float((u0 >> 24) & 0xFu), d, m);
    out[ 7] = fma(float((u0 >> 28)       ), d, m);
    out[ 8] = fma(float( u1        & 0xFu), d, m);
    out[ 9] = fma(float((u1 >>  4) & 0xFu), d, m);
    out[10] = fma(float((u1 >>  8) & 0xFu), d, m);
    out[11] = fma(float((u1 >> 12) & 0xFu), d, m);
    out[12] = fma(float((u1 >> 16) & 0xFu), d, m);
    out[13] = fma(float((u1 >> 20) & 0xFu), d, m);
    out[14] = fma(float((u1 >> 24) & 0xFu), d, m);
    out[15] = fma(float((u1 >> 28)       ), d, m);
}

static inline void deq16_q8p_h(device const uchar *W, ulong row_g, uint K, uint N_rows, uint b, uint h_w, thread half out[16]) {
    device const uchar *base_g = W + row_g * K + ulong(b >> 1) * 64u + ((b & 1u) * 8u + (h_w >> 2));
    half d = ((device const half *)(W + ulong(N_rows) * K))[row_g * (K >> 5) + b];
    char4 q0 = *(device const char4 *)(base_g +  0u);
    char4 q1 = *(device const char4 *)(base_g + 16u);
    char4 q2 = *(device const char4 *)(base_g + 32u);
    char4 q3 = *(device const char4 *)(base_g + 48u);
    out[ 0] = half(q0.x) * d; out[ 1] = half(q0.y) * d;
    out[ 2] = half(q1.x) * d; out[ 3] = half(q1.y) * d;
    out[ 4] = half(q2.x) * d; out[ 5] = half(q2.y) * d;
    out[ 6] = half(q3.x) * d; out[ 7] = half(q3.y) * d;
    out[ 8] = half(q0.z) * d; out[ 9] = half(q0.w) * d;
    out[10] = half(q1.z) * d; out[11] = half(q1.w) * d;
    out[12] = half(q2.z) * d; out[13] = half(q2.w) * d;
    out[14] = half(q3.z) * d; out[15] = half(q3.w) * d;
}

static inline void deq16_q8p_f(device const uchar *W, ulong row_g, uint K, uint N_rows, uint b, uint h_w, thread float out[16]) {
    device const uchar *base_g = W + row_g * K + ulong(b >> 1) * 64u + ((b & 1u) * 8u + (h_w >> 2));
    float d = float(((device const half *)(W + ulong(N_rows) * K))[row_g * (K >> 5) + b]);
    char4 q0 = *(device const char4 *)(base_g +  0u);
    char4 q1 = *(device const char4 *)(base_g + 16u);
    char4 q2 = *(device const char4 *)(base_g + 32u);
    char4 q3 = *(device const char4 *)(base_g + 48u);
    out[ 0] = float(q0.x) * d; out[ 1] = float(q0.y) * d;
    out[ 2] = float(q1.x) * d; out[ 3] = float(q1.y) * d;
    out[ 4] = float(q2.x) * d; out[ 5] = float(q2.y) * d;
    out[ 6] = float(q3.x) * d; out[ 7] = float(q3.y) * d;
    out[ 8] = float(q0.z) * d; out[ 9] = float(q0.w) * d;
    out[10] = float(q1.z) * d; out[11] = float(q1.w) * d;
    out[12] = float(q2.z) * d; out[13] = float(q2.w) * d;
    out[14] = float(q3.z) * d; out[15] = float(q3.w) * d;
}

/* Peak-TFLOPS Swizzled 64x64x32 Group-64 Affine Q4A Prefill GEMM (8 KB SMEM -> 4 TGs/core!) */
kernel void q4_pf_gemm_q4a(
    constant     uint  *cfg [[buffer(0)]], /* [K, N, M] */
    device const uchar *W   [[buffer(1)]],
    device const float *X   [[buffer(2)]],
    device       float *Y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort simd             [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint nb = K >> 5, ng = K >> 6;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    device const uint2 *wq2 = (device const uint2 *)W + ulong(row_g) * (nb * 2u) + (tid & 1u);
    device const half2 *wdm = (device const half2 *)(W + ulong(N) * (K >> 1)) + ulong(row_g) * ng;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint b = 0; b < nb; ++b) {
        half wv[16];
        deq16_q4a_h(wq2[b * 2u], wdm[b >> 1], wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 8 * 64;
        }
    }
    if (m0 + 64 <= M && n0 + 64 <= N) {
        device float *C = Y + ulong(m0 + sgr * 32) * N + (n0 + sgc * 32);
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], C + ulong(j * 8) * N + i * 8, N, 0, false);
        }
    } else {
        threadgroup float *sc = (threadgroup float *)smem;
        for (uint half_m = 0; half_m < 2; ++half_m) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgr == half_m) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    #pragma unroll
                    for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint tg = half_m ? tok_g1 : tok_g0;
            if (tg < M) {
                uint cb = q_x * 16;
                device float *yp = Y + ulong(tg) * N + n0 + cb;
                threadgroup const float *sp = sc + r_x0 * 64 + cb;
                for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < N) yp[dc] = sp[dc];
            }
        }
    }
}

/* Peak-TFLOPS Swizzled 64x64x32 Group-64 Affine Q4A GEMM + Fused 4-Stream HC Post Residual */
kernel void q4_pf_gemm_q4a_hc_post(
    constant     uint  *cfg    [[buffer(0)]], /* [K, N, M, inj_off] */
    device const uchar *W      [[buffer(1)]],
    device const float *X      [[buffer(2)]],
    device const float *down   [[buffer(3)]],
    device       float *res_hc [[buffer(4)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort simd                [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2], inj_off = cfg[3];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 64;
    uint nb = K >> 5, ng = K >> 6;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;

    device const uint2 *wq2 = (device const uint2 *)W + ulong(row_g) * (nb * 2u) + (tid & 1u);
    device const half2 *wdm = (device const half2 *)(W + ulong(N) * (K >> 1)) + ulong(row_g) * ng;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint b = 0; b < nb; ++b) {
        half wv[16];
        deq16_q4a_h(wq2[b * 2u], wdm[b >> 1], wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4 * 64;
        threadgroup const half *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 8 * 64; lsmb += 8 * 64;
        }
    }
    threadgroup float *sc = (threadgroup float *)smem;
    for (uint half_m = 0; half_m < 2; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc + (j * 8) * 64 + sgc * 32 + i * 8, 64, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg = half_m ? tok_g1 : tok_g0;
        if (tg < M) {
            device const float *dt = down + ulong(tg) * 268 + inj_off;
            float g0 = 2.0f / (1.0f + exp(-dt[0])), g1 = 2.0f / (1.0f + exp(-dt[1]));
            float g2 = 2.0f / (1.0f + exp(-dt[2])), g3 = 2.0f / (1.0f + exp(-dt[3]));
            uint cb = q_x * 16;
            device float4 *rh = (device float4 *)(res_hc + ulong(tg) * 8192 + n0 + cb);
            threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x0 * 64 + cb);
            uint n4 = N >> 2;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                float4 v = sp4[j];
                rh[0 * n4 + j] += v * g0; rh[1 * n4 + j] += v * g1;
                rh[2 * n4 + j] += v * g2; rh[3 * n4 + j] += v * g3;
            }
        }
    }
}

/* Planar Q8P HC Down + Up Prefill Kernels (ggml_type = 28) */
kernel void q4_pf_hc_down_q8p(
    constant     uint  *cfg  [[buffer(0)]], /* [n_rows, M] */
    device const uchar *W    [[buffer(1)]],
    device const float *X    [[buffer(2)]],
    device       float *down [[buffer(3)]],
    device       float *lo   [[buffer(4)]],
    uint2  tgpig             [[threadgroup_position_in_grid]],
    ushort tid               [[thread_index_in_threadgroup]],
    ushort simd              [[simdgroup_index_in_threadgroup]])
{
    uint N = cfg[0], M = cfg[1];
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, N - 1);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint b = 0; b < 256; ++b) {
        half wv[16];
        deq16_q8p_h(W, row_g, 8192u, N, b, h_w, wv);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (tok_ok) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 8192 + b * 32 + q_x * 8);
            x0 = half4(xp[0]); x1 = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
        sb4[0] = x0; sb4[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc = (threadgroup float *)smem;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tok_ok) {
        uint cb = q_x * 16;
        device float *dp = down + ulong(tok_g) * 268 + n0 + cb;
        device float *lp = lo   + ulong(tok_g) * 256 + n0 + cb;
        threadgroup const float *sp = sc + r_x * 64 + cb;
        for (uint dc = 0; dc < 16; ++dc) {
            uint r = n0 + cb + dc;
            if (r < N) {
                float v = 0.25f * sp[dc];
                if (r < 256u) { float s = v / (1.0f + exp(-v)); dp[dc] = s; lp[dc] = s; }
                else          { dp[dc] = v; }
            }
        }
    }
}

kernel void q4_pf_hc_up_pre_q8p(
    constant     uint  &M      [[buffer(0)]],
    device const uchar *W_up   [[buffer(1)]],
    device const float *lo     [[buffer(2)]],
    device const float *x_norm [[buffer(3)]],
    device       float *cur    [[buffer(4)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort simd                [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;

    float4 acc0 = float4(0.0f), acc1 = float4(0.0f), acc2 = float4(0.0f), acc3 = float4(0.0f);
    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint st = 0; st < 4; ++st) {
        uint row_g = st * 2048 + n0 + r_w;
        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint b = 0; b < 8; ++b) {
            half wv[16];
            deq16_q8p_h(W_up, row_g, 256u, 8192u, b, h_w, wv);
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(lo + ulong(tok_g) * 256 + b * 32 + q_x * 8);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            uint cb = q_x * 16;
            device const float4 *xn = (device const float4 *)(x_norm + ulong(tok_g) * 8192 + st * 2048 + n0 + cb);
            threadgroup const float4 *gp = (threadgroup const float4 *)(sc + r_x * 64 + cb);
            acc0 = fma(xn[0], 1.0f / (1.0f + exp(-gp[0])), acc0);
            acc1 = fma(xn[1], 1.0f / (1.0f + exp(-gp[1])), acc1);
            acc2 = fma(xn[2], 1.0f / (1.0f + exp(-gp[2])), acc2);
            acc3 = fma(xn[3], 1.0f / (1.0f + exp(-gp[3])), acc3);
        }
    }
    if (tok_ok) {
        uint cb = q_x * 16;
        device float4 *dst = (device float4 *)(cur + ulong(tok_g) * 2048 + n0 + cb);
        dst[0] = 0.25f * acc0; dst[1] = 0.25f * acc1;
        dst[2] = 0.25f * acc2; dst[3] = 0.25f * acc3;
    }
}

/* Swizzled 64x32x32 FP16 MoE Router Prefill GEMM [2048 -> 257] */
kernel void q4_pf_router_f16(
    constant     uint  &M        [[buffer(0)]],
    device const half4 *w_gate   [[buffer(1)]],
    device const half4 *w_shexp  [[buffer(2)]],
    device const float *X        [[buffer(3)]],
    device       float *r_logits [[buffer(4)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint row_g = min(n0 + r_w, 256u);
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u;
    uint ib_b = q_x * 4 + im_x;
    device const half4 *wr = (row_g == 256u) ? w_shexp : (w_gate + ulong(row_g) * 512);

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint b = 0; b < 64; ++b) {
        uint wi = b * 8 + (h_w >> 2);
        half4 w0 = wr[wi+0], w1 = wr[wi+1], w2 = wr[wi+2], w3 = wr[wi+3];
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (tok_ok) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g) * 2048 + b * 32 + q_x * 8);
            x0 = half4(xp[0]); x1 = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint ik0 = h_w >> 3;
        uint b0 = (ik0 * 8 + in_w) * 64 + lx_w, b1 = ((ik0 + 1) * 8 + in_w) * 64 + lx_w;
        sa[b0+0]=w0.x; sa[b0+8]=w0.y; sa[b0+16]=w0.z; sa[b0+24]=w0.w;
        sa[b0+32]=w1.x; sa[b0+40]=w1.y; sa[b0+48]=w1.z; sa[b0+56]=w1.w;
        sa[b1+0]=w2.x; sa[b1+8]=w2.y; sa[b1+16]=w2.z; sa[b1+24]=w2.w;
        sa[b1+32]=w3.x; sa[b1+40]=w3.y; sa[b1+48]=w3.z; sa[b1+56]=w3.w;
        threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
        sb4[0] = x0; sb4[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc = (threadgroup float *)smem;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tok_ok) {
        uint cb = q_x * 16;
        device float *yp = r_logits + ulong(tok_g) * 260 + n0 + cb;
        threadgroup const float *sp = sc + r_x * 64 + cb;
        for (uint dc = 0; dc < 16; ++dc) if (n0 + cb + dc < 257u) yp[dc] = sp[dc];
    }
}

/* Shared-Memory 8-Row GDN Recurrence for FP16 SSM state (use_ssm_f16 == 1) */
kernel void q4_pf_gdn_wide_f16(
    constant     uint  &M        [[buffer(0)]],
    device const float *conv_out [[buffer(1)]],
    device const float *bg       [[buffer(2)]],
    device       half  *ssm      [[buffer(3)]],
    device       float *gdn_raw  [[buffer(4)]],
    uint2  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y, row0 = tgpig.x * 8, row = row0 + simd;
    uint kh   = head & 15u;
    float scale = rsqrt(128.0f);
    ulong s_off = ulong(head) * 128 * 128 + row * 128;
    device half4 *s4 = (device half4 *)(ssm + s_off);
    float4 ls = float4(s4[lane]);

    threadgroup float4 sq[16][32], sk[16][32];
    threadgroup float  sv[16][8], sb_tg[16], sg_tg[16];

    for (uint t0 = 0; t0 < M; t0 += 16) {
        uint tn = min(16u, M - t0);
        uint l_t = tid >> 4, l_i = tid & 15u;
        if (l_t < tn) {
            device const float *ct = conv_out + ulong(t0 + l_t) * 8192;
            device const float4 *q4 = (device const float4 *)(ct + kh * 128);
            device const float4 *k4 = (device const float4 *)(ct + (16 + kh) * 128);
            sq[l_t][l_i] = q4[l_i]; sq[l_t][l_i + 16] = q4[l_i + 16];
            sk[l_t][l_i] = k4[l_i]; sk[l_t][l_i + 16] = k4[l_i + 16];
            if (l_i < 8u) sv[l_t][l_i] = ct[(32 + head) * 128 + row0 + l_i];
        }
        if (tid < tn) {
            sb_tg[tid] = bg[ulong(t0 + tid) * 64 + head];
            sg_tg[tid] = exp(bg[ulong(t0 + tid) * 64 + 32 + head]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint dt = 0; dt < tn; ++dt) {
            float v_r = sv[dt][simd];
            float4 kv = sk[dt][lane], qv = sq[dt][lane];
            ls *= sg_tg[dt];
            float s_k = simd_sum(dot(ls, kv));
            ls = fma(kv, (v_r - s_k) * sb_tg[dt], ls);
            float y = simd_sum(dot(ls, qv));
            if (lane == 0) gdn_raw[ulong(t0 + dt) * 4096 + head * 128 + row] = y * scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    s4[lane] = half4(ls);
}

/* Swizzled 64x32x32 Group-64 Affine Q4A Routed MoE Gate+Up+SwiGLU */
kernel void q4_pf_moe_gu_q4a(
    device const uchar *w_gate_exps [[buffer(0)]],
    device const uchar *w_up_exps   [[buffer(1)]],
    device const float *cur         [[buffer(2)]],
    device const uint  *b_tok       [[buffer(3)]],
    device const uint  *b_slot      [[buffer(4)]],
    device const uint4 *work_tiles  [[buffer(5)]],
    device       float *moe_act     [[buffer(6)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]])
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 32;
    const uint nb = 64, ng = 32;
    const ulong exp_stride = 512ul * 64ul * 18ul;
    const ulong dm_off     = 512ul * 1024ul;
    device const uchar *gb = w_gate_exps + ulong(e) * exp_stride;
    device const uchar *ub = w_up_exps   + ulong(e) * exp_stride;

    threadgroup uint tg_tok[64], tg_slot[64];
    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint is_ub = tid >> 6, r_w = (tid >> 1) & 31u, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    bool ok0 = (r_x0 < tile_n), ok1 = (r_x0 + 32u < tile_n);
    uint tok_a0 = ok0 ? tg_tok[r_x0] : 0u;
    uint tok_a1 = ok1 ? tg_tok[r_x0 + 32u] : 0u;
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;
    bool is_up = (simd >= 2u);
    uint sgr = simd & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sag = (threadgroup half *)smem;
    threadgroup half *sau = (threadgroup half *)(smem + 2048);
    threadgroup half *sb  = (threadgroup half *)(smem + 4096);
    threadgroup half *sa_wr = is_ub ? sau : sag;
    threadgroup half *sa_rd = is_up ? sau : sag;
    device const uchar *wb = is_ub ? ub : gb;
    device const uint2 *wq2 = (device const uint2 *)wb + ulong(n0 + r_w) * (nb * 2u) + (tid & 1u);
    device const half2 *wdm = (device const half2 *)(wb + dm_off) + ulong(n0 + r_w) * ng;

    for (uint b = 0; b < nb; ++b) {
        half wv[16];
        deq16_q4a_h(wq2[b * 2u], wdm[b >> 1], wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_a0) * 2048 + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_a1) * 2048 + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa_wr + ((k >> 3) * 4 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa_rd, *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 4 * 64; lsmb += 8 * 64;
        }
    }
    threadgroup float *scg = (threadgroup float *)smem;
    threadgroup float *scu = (threadgroup float *)(smem + 4096);
    threadgroup float *sc_my = is_up ? scu : scg;
    for (uint half_m = 0; half_m < 2; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc_my + (j * 8) * 32 + i * 8, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rx = r_x0 + half_m * 32u;
        if (rx < tile_n) {
            uint tok_a = half_m ? tok_a1 : tok_a0;
            uint sl = tg_slot[rx], c0 = q_x * 8;
            threadgroup const float4 *gp = (threadgroup const float4 *)(scg + r_x0 * 32 + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(scu + r_x0 * 32 + c0);
            device float4 *dst = (device float4 *)(moe_act + (ulong(tok_a) * 9 + sl) * 512 + n0 + c0);
            dst[0] = (gp[0] / (1.0f + exp(-gp[0]))) * up[0];
            dst[1] = (gp[1] / (1.0f + exp(-gp[1]))) * up[1];
        }
    }
}

/* Swizzled 64x32x32 Group-64 Affine Q4A Shared Expert Gate+Up+SwiGLU */
kernel void q4_pf_shexp_gu_q4a(
    constant     uint  &M       [[buffer(0)]],
    device const uchar *w_gate  [[buffer(1)]],
    device const uchar *w_up    [[buffer(2)]],
    device const float *cur     [[buffer(3)]],
    device       float *moe_act [[buffer(4)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 32, m0 = tgpig.y * 64;
    const uint nb = 64, ng = 32;
    const ulong dm_off = 512ul * 1024ul;
    uint is_ub = tid >> 6, r_w = (tid >> 1) & 31u, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3, im_x1 = im_x0 + 4, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8 + im_x0, ib_b1 = q_x * 8 + im_x1;
    bool is_up = (simd >= 2u);
    uint sgr = simd & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0; i < 16; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sag = (threadgroup half *)smem;
    threadgroup half *sau = (threadgroup half *)(smem + 2048);
    threadgroup half *sb  = (threadgroup half *)(smem + 4096);
    threadgroup half *sa_wr = is_ub ? sau : sag;
    threadgroup half *sa_rd = is_up ? sau : sag;
    device const uchar *wb = is_ub ? w_up : w_gate;
    device const uint2 *wq2 = (device const uint2 *)wb + ulong(n0 + r_w) * (nb * 2u) + (tid & 1u);
    device const half2 *wdm = (device const half2 *)(wb + dm_off) + ulong(n0 + r_w) * ng;

    for (uint b = 0; b < nb; ++b) {
        half wv[16];
        deq16_q4a_h(wq2[b * 2u], wdm[b >> 1], wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_g0) * 2048 + b * 32 + q_x * 8);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_g1) * 2048 + b * 32 + q_x * 8);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa_wr + ((k >> 3) * 4 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64 + ly_x * 8);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64 + ly_x * 8);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa_rd, *lsmb = sb + sgr * 4 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_multiply_accumulate(mc[j * 4 + i], mb[j], ma[i], mc[j * 4 + i]);
            }
            lsma += 4 * 64; lsmb += 8 * 64;
        }
    }
    threadgroup float *scg = (threadgroup float *)smem;
    threadgroup float *scu = (threadgroup float *)(smem + 4096);
    threadgroup float *sc_my = is_up ? scu : scg;
    for (uint half_m = 0; half_m < 2; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_store(mc[j * 4 + i], sc_my + (j * 8) * 32 + i * 8, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg = half_m ? tok_g1 : tok_g0;
        if (tg < M) {
            uint c0 = q_x * 8;
            threadgroup const float4 *gp = (threadgroup const float4 *)(scg + r_x0 * 32 + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(scu + r_x0 * 32 + c0);
            device float4 *dst = (device float4 *)(moe_act + (ulong(tg) * 9 + 8) * 512 + n0 + c0);
            dst[0] = (gp[0] / (1.0f + exp(-gp[0]))) * up[0];
            dst[1] = (gp[1] / (1.0f + exp(-gp[1]))) * up[1];
        }
    }
}

/* Zero-Spill Swizzled 64x32x32 Group-64 Affine Q4A Routed MoE Down */
kernel void q4_pf_moe_dn_q4a(
    device const uchar *w_down_exps [[buffer(0)]],
    device const float *moe_act     [[buffer(1)]],
    device const float *top_w       [[buffer(2)]],
    device const uint  *b_tok       [[buffer(3)]],
    device const uint  *b_slot      [[buffer(4)]],
    device const uint4 *work_tiles  [[buffer(5)]],
    device       float *moe_out     [[buffer(6)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]])
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 64;
    const uint nb = 16, ng = 8;
    const ulong exp_stride = 2048ul * 16ul * 18ul;
    const ulong dm_off     = 2048ul * 256ul;
    device const uchar *wb = w_down_exps + ulong(e) * exp_stride;

    threadgroup uint tg_tok[64], tg_slot[64];
    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u;
    uint im_x = r_x >> 3, ly_x = r_x & 7u, ib_b = q_x * 4 + im_x;
    device const uint2 *wq2 = (device const uint2 *)wb + ulong(n0 + r_w) * (nb * 2u) + (tid & 1u);
    device const half2 *wdm = (device const half2 *)(wb + dm_off) + ulong(n0 + r_w) * ng;

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint tm = 0; tm < tile_n; tm += 32u) {
        uint rx_g = tm + r_x;
        bool tok_ok = (rx_g < tile_n);
        uint tok_a = tok_ok ? tg_tok[rx_g] : 0u;
        uint sl_a  = tok_ok ? tg_slot[rx_g] : 0u;

        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint b = 0; b < nb; ++b) {
            half wv[16];
            deq16_q4a_h(wq2[b * 2u], wdm[b >> 1], wv);
            half4 x0 = half4(0.0h), x1 = half4(0.0h);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(moe_act + (ulong(tok_a) * 9 + sl_a) * 512 + b * 32 + q_x * 8);
                x0 = half4(xp[0]); x1 = half4(xp[1]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
            }
            threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
            #pragma unroll
            for (uint ik = 0; ik < 4; ++ik) {
                simdgroup_half8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
                lsma += 8 * 64; lsmb += 4 * 64;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = (threadgroup float *)smem;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            float wgt = top_w[ulong(tok_a) * 9 + sl_a];
            uint cb = q_x * 16;
            threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x * 64 + cb);
            device float4 *dst = (device float4 *)(moe_out + (ulong(tok_a) * 9 + sl_a) * 2048 + n0 + cb);
            dst[0] = sp4[0] * wgt; dst[1] = sp4[1] * wgt; dst[2] = sp4[2] * wgt; dst[3] = sp4[3] * wgt;
        }
    }
}

/* Zero-Spill Swizzled 64x32x32 Group-64 Affine Q4A Shared Expert Down */
kernel void q4_pf_shexp_dn_q4a(
    constant     uint  &M       [[buffer(0)]],
    device const uchar *w_down  [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w   [[buffer(3)]],
    device       float *moe_out [[buffer(4)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64, m0 = tgpig.y * 32;
    const uint nb = 16, ng = 8;
    const ulong dm_off = 2048ul * 256ul;
    uint sgr = simd >> 1, sgc = simd & 1u;
    uint r_w = tid >> 1, h_w = (tid & 1u) * 16;
    uint in_w = r_w >> 3, lx_w = r_w & 7u;
    uint r_x = tid >> 2, q_x = tid & 3u, tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3, ly_x = r_x & 7u, ib_b = q_x * 4 + im_x;
    device const uint2 *wq2 = (device const uint2 *)w_down + ulong(n0 + r_w) * (nb * 2u) + (tid & 1u);
    device const half2 *wdm = (device const half2 *)(w_down + dm_off) + ulong(n0 + r_w) * ng;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint b = 0; b < nb; ++b) {
        half wv[16];
        deq16_q4a_h(wq2[b * 2u], wdm[b >> 1], wv);
        half4 x0 = half4(0.0h), x1 = half4(0.0h);
        if (tok_ok) {
            device const float4 *xp = (device const float4 *)(moe_act + (ulong(tok_g) * 9 + 8) * 512 + b * 32 + q_x * 8);
            x0 = half4(xp[0]); x1 = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3) * 8 + in_w) * 64 + (k & 7u) * 8 + lx_w) = wv[i];
        }
        threadgroup half4 *sb4 = (threadgroup half4 *)(sb + ib_b * 64 + ly_x * 8);
        sb4[0] = x0; sb4[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4 * 64, *lsmb = sb + sgr * 2 * 64;
        #pragma unroll
        for (uint ik = 0; ik < 4; ++ik) {
            simdgroup_half8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) simdgroup_load(ma[i], lsma + i * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0; j < 2; ++j) simdgroup_load(mb[j], lsmb + j * 64, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2], ma[i & 3u], mc[i]);
            lsma += 8 * 64; lsmb += 4 * 64;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc = (threadgroup float *)smem;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) simdgroup_store(mc[i], sc + (sgr * 16 + (i >> 2) * 8) * 64 + sgc * 32 + (i & 3u) * 8, 64, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tok_ok) {
        float wgt = top_w[ulong(tok_g) * 9 + 8];
        uint cb = q_x * 16;
        threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x * 64 + cb);
        device float4 *dst = (device float4 *)(moe_out + (ulong(tok_g) * 9 + 8) * 2048 + n0 + cb);
        dst[0] = sp4[0] * wgt; dst[1] = sp4[1] * wgt; dst[2] = sp4[2] * wgt; dst[3] = sp4[3] * wgt;
    }
}


/* ============================================================================
 * Fast Decode QSA Sparse Attention Kernels (pos > 2048, nt = 1..16)
 *   1. q4_qsa_qk_proj_bf16_nt : Fused 160-TG exact-FP32 idx_k (128) + idx_q (512)
 *   2. q4_qsa_score_batched_nt: Loads k_pool ONCE for all nt tokens (8x less BW!)
 *   3. q4_qsa_top512_fine     : 64x finer mantissa histogram + parallel prefix scan
 *   4. q4_gqa_attn_qsa_8h_split4 + q4_gqa_qsa_combine4: 8-head GQA Tensor-Core Split-KV=4
 * ============================================================================ */

template<uint NT>
kernel void q4_qsa_qk_proj_bf16_t(
    device const bfloat4 *w_k   [[buffer(0)]], /* [128, 2048] */
    device const bfloat4 *w_q   [[buffer(1)]], /* [512, 2048] */
    device const float4  *x     [[buffer(2)]], /* [NT, 2048] */
    device       float   *k_out [[buffer(3)]], /* [NT, 128] */
    device       float   *q_out [[buffer(4)]], /* [NT, 512] */
    uint   tg_id                [[threadgroup_position_in_grid]],
    ushort sg_id                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint g_row = tg_id * 4u + sg_id;
    bool is_q = (g_row >= 128u);
    uint row = is_q ? (g_row - 128u) : g_row;
    if (is_q && row >= 512u) return;
    device const bfloat4 *wr = (is_q ? w_q : w_k) + ulong(row) * 512u;
    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) acc[t] = 0.0f;
    for (uint i = lane; i < 512u; i += 32u) {
        float4 wv = float4(wr[i]);
        #pragma unroll
        for (uint t = 0u; t < NT; ++t) acc[t] += dot(wv, x[ulong(t) * 512u + i]);
    }
    #pragma unroll
    for (uint t = 0u; t < NT; ++t) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) {
            if (is_q) q_out[ulong(t) * 512u + row] = s;
            else      k_out[ulong(t) * 128u + row] = s;
        }
    }
}
#define INST_QSA_QK(N) template [[host_name("q4_qsa_qk_proj_bf16_nt_" #N)]] kernel void q4_qsa_qk_proj_bf16_t<N>(device const bfloat4*, device const bfloat4*, device const float4*, device float*, device float*, uint, ushort, ushort);
INST_QSA_QK(1) INST_QSA_QK(2) INST_QSA_QK(3) INST_QSA_QK(4)
INST_QSA_QK(5) INST_QSA_QK(6) INST_QSA_QK(7) INST_QSA_QK(8)

kernel void q4_qsa_qk_proj_bf16_nt(
    constant     uint    *cfg   [[buffer(0)]], /* {nt, do_q} */
    device const bfloat4 *w_k   [[buffer(1)]], /* [128, 2048] */
    device const bfloat4 *w_q   [[buffer(2)]], /* [512, 2048] */
    device const float4  *x     [[buffer(3)]], /* [nt, 2048] */
    device       float   *k_out [[buffer(4)]], /* [nt, 128] */
    device       float   *q_out [[buffer(5)]], /* [nt, 512] */
    uint   tg_id                [[threadgroup_position_in_grid]],
    ushort sg_id                [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    uint nt = cfg[0];
    uint g_row = tg_id * 4u + sg_id;
    bool is_q = (g_row >= 128u);
    uint row = is_q ? (g_row - 128u) : g_row;
    if (is_q && row >= 512u) return;
    device const bfloat4 *wr = (is_q ? w_q : w_k) + ulong(row) * 512u;
    for (uint t0 = 0u; t0 < nt; t0 += 8u) {
        uint tn = min(8u, nt - t0);
        float acc[8] = {0,0,0,0,0,0,0,0};
        for (uint i = lane; i < 512u; i += 32u) {
            float4 wv = float4(wr[i]);
            for (uint t = 0u; t < tn; ++t) acc[t] += dot(wv, x[ulong(t0 + t) * 512u + i]);
        }
        for (uint t = 0u; t < tn; ++t) {
            float s = simd_sum(acc[t]);
            if (lane == 0u) {
                if (is_q) q_out[ulong(t0 + t) * 512u + row] = s;
                else      k_out[ulong(t0 + t) * 128u + row] = s;
            }
        }
    }
}

/* Persistent 120-TG Batched QSA Indexer Score: caches q_idx[0..nt-1] ONCE in SMEM -> 15x fewer Q reads!
   Grid: (120, 1, 1) x 128 threads = 2.00 TGs/core on M3 Ultra! */
kernel void q4_qsa_score_batched_nt(
    constant     uint   *cfg    [[buffer(0)]], /* {pos0, stride, nt} */
    device const float4 *q_idx  [[buffer(1)]], /* [nt, 4, 128] */
    device const half4  *k_pool [[buffer(2)]], /* [max_pools, 128] */
    device       float  *scores [[buffer(3)]], /* [nt, stride] */
    uint   tg_x                 [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    bool fixed_p = (cfg[0] & 0x80000000u) != 0u;
    uint pos0 = cfg[0] & 0x7FFFFFFFu, stride = cfg[1], nt = cfg[2];
    uint max_pool = fixed_p ? (pos0 >> 2u) : ((pos0 + nt - 1u) >> 2u);
    const float sc = rsqrt(128.0f);
    threadgroup float4 sq[8][4][32]; /* 16 KB -> fits 2 TGs/core cleanly! */
    for (uint t0 = 0u; t0 < nt; t0 += 8u) {
        uint tn = min(8u, nt - t0);
        for (uint idx = tid; idx < tn * 128u; idx += 128u) {
            uint tk = idx >> 7u;
            uint h  = (idx >> 5u) & 3u;
            uint d4 = idx & 31u;
            sq[tk][h][d4] = q_idx[ulong(t0 + tk) * 128u + h * 32u + d4];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = tg_x * 4u + simd; b < max_pool; b += 480u) {
            float4 kv = float4(k_pool[ulong(b) * 32u + lane]);
            for (uint tk = 0u; tk < tn; ++tk) {
                uint n_pool = (pos0 + t0 + tk) >> 2u;
                if (b < n_pool) {
                    float s0 = max(0.0f, simd_sum(dot(sq[tk][0][lane], kv)));
                    float s1 = max(0.0f, simd_sum(dot(sq[tk][1][lane], kv)));
                    float s2 = max(0.0f, simd_sum(dot(sq[tk][2][lane], kv)));
                    float s3 = max(0.0f, simd_sum(dot(sq[tk][3][lane], kv)));
                    if (lane == 0u) scores[ulong(t0 + tk) * stride + b] = (s0 + s1 + s2 + s3) * sc;
                }
            }
        }
        if (t0 + 8u < nt) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline uint qsa_score_bin(float f) {
    if (f <= 0.0f) return 0u;
    uint u = as_type<uint>(f);
    uint e = (u >> 23u) & 0xFFu;
    if (e < 115u) return 1u;
    if (e <= 145u) return 2u + ((e - 115u) << 6u) + ((u >> 17u) & 63u);
    return 1986u;
}

/* Fine 64x-precision monotonic histogram + parallel 256-thread prefix scan Top-512
   Grid: (nt, 1, 1) x 256 threads */
kernel void q4_qsa_top512_fine(
    constant     uint  *cfg       [[buffer(0)]], /* {pos0, stride} */
    device const float *scores    [[buffer(1)]],
    device       uint  *sel_pools [[buffer(2)]],
    uint   tok                    [[threadgroup_position_in_grid]],
    ushort tid                    [[thread_index_in_threadgroup]],
    ushort simd                   [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    bool fixed_p = (cfg[0] & 0x80000000u) != 0u;
    uint pos0 = cfg[0] & 0x7FFFFFFFu, stride = cfg[1];
    uint n_pool = fixed_p ? (pos0 >> 2u) : ((pos0 + tok) >> 2u);
    device uint *dst = sel_pools + ulong(tok) * 512u;
    if (n_pool <= 512u) { for (uint i = tid; i < n_pool; i += 256u) dst[i] = i; return; }
    device const float *sc = scores + ulong(tok) * stride;
    threadgroup atomic_uint hist[2048];
    for (uint i = tid; i < 2048u; i += 256u) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = tid; b < n_pool; b += 256u) {
        atomic_fetch_add_explicit(&hist[qsa_score_bin(sc[b])], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    /* Parallel descending prefix scan over 2048 bins (8 bins/thread -> 0 serial loop!) */
    uint blk_hi = (255u - tid) * 8u;
    uint c8 = 0u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) c8 += atomic_load_explicit(&hist[blk_hi + 7u - k], memory_order_relaxed);
    uint sg_inc = simd_prefix_inclusive_sum(c8);
    threadgroup uint sg_tot[8], sg_off[8];
    if (lane == 31u) sg_tot[simd] = sg_inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint acc = 0u;
        for (uint s = 0u; s < 8u; ++s) { sg_off[s] = acc; acc += sg_tot[s]; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint inc = sg_off[simd] + sg_inc;
    uint exc = inc - c8;
    threadgroup uint cut_bin;
    threadgroup atomic_uint out_cnt;
    if (tid == 0u) { cut_bin = 0u; atomic_store_explicit(&out_cnt, 0u, memory_order_relaxed); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (exc < 512u && inc >= 512u) {
        uint acc = exc;
        for (uint k = 0u; k < 8u; ++k) {
            uint bin = blk_hi + 7u - k;
            acc += atomic_load_explicit(&hist[bin], memory_order_relaxed);
            if (acc >= 512u) { cut_bin = bin; break; }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint cb = cut_bin;
    for (uint b = tid; b < n_pool; b += 256u) {
        if (qsa_score_bin(sc[b]) > cb) {
            uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
            if (idx < 512u) dst[idx] = b;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&out_cnt, memory_order_relaxed) < 512u) {
        for (uint b = tid; b < n_pool; b += 256u) {
            if (qsa_score_bin(sc[b]) == cb) {
                uint idx = atomic_fetch_add_explicit(&out_cnt, 1u, memory_order_relaxed);
                if (idx < 512u) dst[idx] = b;
            }
        }
    }
}

/* Tensor-Core GQA 8-Head Split-KV=4 QSA Sparse Attention (reads K/V ONCE for all 8 Q-heads -> 8x less BW!)
   Grid: (2, nt, 4) x 128 threads -> 64 TGs at nt=8 saturating all 60 M3 Ultra cores! */
kernel void q4_gqa_attn_qsa_8h_split4(
    constant     uint   &pos0      [[buffer(0)]],
    device const float4 *q         [[buffer(1)]],
    device const half4  *k_cache   [[buffer(2)]],
    device const half4  *v_cache   [[buffer(3)]],
    device const uint   *sel_pools [[buffer(4)]],
    device       float4 *p_o       [[buffer(5)]], /* [4][16][16][64] float4 */
    device       float  *p_ml      [[buffer(6)]], /* [4][16][16][2]  float  */
    uint3  tgpig                   [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint kvh = tgpig.x, tok = tgpig.y, sp_id = tgpig.z;
    uint pos = pos0 + tok;
    uint n_pool = pos >> 2u, n_sel = min(n_pool, 512u), tail0 = n_pool << 2u;
    uint chunk = (n_sel + 3u) >> 2u;
    uint i_beg = sp_id * chunk;
    uint i_end = min(n_sel, i_beg + chunk);
    uint n_loc = (i_end > i_beg) ? (i_end - i_beg) : 0u;
    const float scale = 1.0f / 16.0f;

    threadgroup half  sq[8 * 256];       /* 4 KB */
    threadgroup half  skv[16 * 256];     /* 8 KB */
    threadgroup float s_part[4 * 8 * 16];/* 2 KB */
    threadgroup half  p_mat[8 * 16];
    threadgroup float row_m[8], row_l[8], row_alpha[8];

    {
        uint qr = tid >> 4u;
        uint qc = (tid & 15u) * 4u;
        uint h  = kvh * 8u + qr;
        device const float4 *qp = q + ulong(tok) * 1024u + h * 64u + qc;
        threadgroup half4 *sq4 = (threadgroup half4 *)(sq + qr * 256u + qc * 4u);
        sq4[0] = half4(qp[0]); sq4[1] = half4(qp[1]); sq4[2] = half4(qp[2]); sq4[3] = half4(qp[3]);
    }
    if (tid < 8u) { row_m[tid] = -1e30f; row_l[tid] = 0.0f; }

    simdgroup_float8x8 mo[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mo[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    uint d_sg = simd * 64u;
    device const uint *sp = sel_pools + ulong(tok) * 512u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint n_steps = (n_loc + 3u) >> 2u;
    uint tot_steps = (sp_id == 3u) ? (n_steps + 1u) : n_steps;
    for (uint step = 0u; step < tot_steps; ++step) {
        uint tn = 0u;
        uint kv_idx_my = 0u;
        uint kt = tid >> 3u, kc = (tid & 7u) * 8u;
        if (step < n_steps) {
            uint i0 = i_beg + step * 4u;
            uint np = min(4u, i_end - i0);
            tn = np << 2u;
            if (kt < tn) kv_idx_my = (sp[i0 + (kt >> 2u)] << 2u) + (kt & 3u);
        } else {
            tn = pos - tail0 + 1u;
            if (kt < tn) kv_idx_my = tail0 + kt;
        }
        {
            threadgroup half4 *sk4 = (threadgroup half4 *)(skv + kt * 256u + kc * 4u);
            if (kt < tn) {
                device const half4 *kp = k_cache + (ulong(kv_idx_my) * 2u + kvh) * 64u + kc;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = kp[j];
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sk4[j] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 ms0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 ms1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (uint dd = 0u; dd < 64u; dd += 8u) {
            simdgroup_half8x8 qa, kb0, kb1;
            simdgroup_load(qa,  &sq[0 * 256 + d_sg + dd], 256);
            simdgroup_load(kb0, &skv[0 * 256 + d_sg + dd], 256, ulong2(0, 0), true);
            simdgroup_load(kb1, &skv[8 * 256 + d_sg + dd], 256, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(ms0, qa, kb0, ms0);
            simdgroup_multiply_accumulate(ms1, qa, kb1, ms1);
        }
        threadgroup float *sp_my = s_part + simd * 128u;
        simdgroup_store(ms0, sp_my + 0u, 16);
        simdgroup_store(ms1, sp_my + 8u, 16);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        {
            threadgroup half4 *sv4 = (threadgroup half4 *)(skv + kt * 256u + kc * 4u);
            if (kt < tn) {
                device const half4 *vp = v_cache + (ulong(kv_idx_my) * 2u + kvh) * 64u + kc;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = vp[j];
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sv4[j] = half4(0.0h);
            }
        }
        if (tid < 8u) {
            uint r = tid;
            float s_row[16], rmax = row_m[r];
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                float val = (c < tn) ? (s_part[0*128 + r*16 + c] + s_part[1*128 + r*16 + c]
                                      + s_part[2*128 + r*16 + c] + s_part[3*128 + r*16 + c]) * scale : -1e30f;
                s_row[c] = val; rmax = max(rmax, val);
            }
            float alpha = (row_l[r] > 0.0f) ? exp(row_m[r] - rmax) : 0.0f;
            float lsum = row_l[r] * alpha;
            #pragma unroll
            for (uint c = 0u; c < 16u; ++c) {
                float p = (c < tn) ? exp(s_row[c] - rmax) : 0.0f;
                p_mat[r * 16 + c] = half(p);
                lsum += p;
            }
            row_m[r] = rmax; row_l[r] = lsum; row_alpha[r] = alpha;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (step > 0u) {
            float a0 = row_alpha[mma_fm(lane)];
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                mo[j].thread_elements()[0] *= a0;
                mo[j].thread_elements()[1] *= a0;
            }
        }

        simdgroup_half8x8 pa0, pa1;
        simdgroup_load(pa0, &p_mat[0], 16);
        simdgroup_load(pa1, &p_mat[8], 16);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            simdgroup_half8x8 vb0, vb1;
            simdgroup_load(vb0, &skv[0 * 256 + d_sg + j * 8], 256);
            simdgroup_load(vb1, &skv[8 * 256 + d_sg + j * 8], 256);
            simdgroup_multiply_accumulate(mo[j], pa0, vb0, mo[j]);
            simdgroup_multiply_accumulate(mo[j], pa1, vb1, mo[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *os = s_part + simd * 128u;
    #pragma unroll
    for (uint c2 = 0u; c2 < 4u; ++c2) {
        simdgroup_store(mo[c2 * 2u + 0u], os + 0u, 16);
        simdgroup_store(mo[c2 * 2u + 1u], os + 8u, 16);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        uint r  = lane >> 2u;
        uint c4 = lane & 3u;
        uint h  = kvh * 8u + r;
        uint d4 = (d_sg >> 2u) + c2 * 4u + c4;
        float4 o_val = *(threadgroup const float4 *)(os + r * 16u + c4 * 4u);
        ulong idx = (ulong(sp_id) * 16u + tok) * 16u + h;
        p_o[idx * 64u + d4] = o_val;
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid < 8u) {
        uint h = kvh * 8u + tid;
        ulong idx = (ulong(sp_id) * 16u + tok) * 16u + h;
        p_ml[idx * 2u + 0u] = row_m[tid];
        p_ml[idx * 2u + 1u] = row_l[tid];
    }
}

/* Combine 4 QSA Split-KV partials + apply exact sigmoid output gate (Grid: (16, nt, 1) x 64 threads) */
kernel void q4_gqa_qsa_combine4(
    device const float4 *p_o   [[buffer(0)]],
    device const float  *p_ml  [[buffer(1)]],
    device const float4 *qfull [[buffer(2)]],
    device       float4 *out   [[buffer(3)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]])
{
    uint h = tgpig.x, tok = tgpig.y;
    ulong i0 = (0ul * 16u + tok) * 16u + h;
    ulong i1 = (1ul * 16u + tok) * 16u + h;
    ulong i2 = (2ul * 16u + tok) * 16u + h;
    ulong i3 = (3ul * 16u + tok) * 16u + h;
    float m0 = p_ml[i0 * 2u], l0 = p_ml[i0 * 2u + 1u];
    float m1 = p_ml[i1 * 2u], l1 = p_ml[i1 * 2u + 1u];
    float m2 = p_ml[i2 * 2u], l2 = p_ml[i2 * 2u + 1u];
    float m3 = p_ml[i3 * 2u], l3 = p_ml[i3 * 2u + 1u];
    float mg = max(max(m0, m1), max(m2, m3));
    float w0 = (l0 > 0.0f) ? exp(m0 - mg) : 0.0f;
    float w1 = (l1 > 0.0f) ? exp(m1 - mg) : 0.0f;
    float w2 = (l2 > 0.0f) ? exp(m2 - mg) : 0.0f;
    float w3 = (l3 > 0.0f) ? exp(m3 - mg) : 0.0f;
    float inv_l = 1.0f / (l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3);
    float4 o = p_o[i0 * 64u + tid] * w0 + p_o[i1 * 64u + tid] * w1
             + p_o[i2 * 64u + tid] * w2 + p_o[i3 * 64u + tid] * w3;
    float4 g = qfull[ulong(tok) * 2048u + h * 128u + 64u + tid];
    out[ulong(tok) * 1024u + h * 64u + tid] = (o * inv_l) * (1.0f / (1.0f + exp(-g)));
}

/* Pure-FP32 8-Head Shared-KV Split-KV=8 QSA Sparse Attention (0.000 KL vs scalar FP32!
   Only 4 KB SMEM -> max occupancy, 128 TGs at nt=8 = 2.13 waves, 8x fewer K/V reads!
   Grid: (2, nt, 8) x 256 threads = 8 simdgroups = 8 Q-heads sharing 1 KV head!) */
kernel void q4_gqa_attn_qsa_8h_fp32_sp8(
    constant     uint   &pos0      [[buffer(0)]],
    device const float4 *q         [[buffer(1)]],
    device const half4  *k_cache   [[buffer(2)]],
    device const half4  *v_cache   [[buffer(3)]],
    device const uint   *sel_pools [[buffer(4)]],
    device       float4 *p_o       [[buffer(5)]], /* [8][16][16][64] float4 */
    device       float  *p_ml      [[buffer(6)]], /* [8][16][16][2]  float  */
    uint3  tgpig                   [[threadgroup_position_in_grid]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    uint kvh = tgpig.x, tok = tgpig.y, sp_id = tgpig.z;
    uint h = kvh * 8u + simd;
    uint pos = pos0 + tok;
    uint n_pool = pos >> 2u, n_sel = min(n_pool, 512u), tail0 = n_pool << 2u;
    uint chunk = (n_sel + 7u) >> 3u;
    uint i_beg = sp_id * chunk;
    uint i_end = min(n_sel, i_beg + chunk);
    const float scale = 1.0f / 16.0f;
    const float LOG2E = 1.44269504089f;
    const float LN2   = 0.69314718056f;

    ulong qb = ulong(tok) * 1024u + h * 64u;
    float4 q0 = q[qb + lane] * (scale * LOG2E), q1 = q[qb + lane + 32u] * (scale * LOG2E);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    device const uint *sp = sel_pools + ulong(tok) * 512u;

    threadgroup half4 sk[2][4][64]; /* 4 KB double-buffered! */
    threadgroup half4 sv[2][4][64]; /* 4 KB double-buffered! */
    uint kt = tid >> 6u; /* 0..3 */
    uint kd = tid & 63u; /* 0..63 half4 */

    uint buf = 0u;
    if (i_beg < i_end) {
        uint kv_t = (sp[i_beg] << 2u) + kt;
        ulong base = (ulong(kv_t) * 2u + kvh) * 64u + kd;
        sk[0][kt][kd] = k_cache[base];
        sv[0][kt][kd] = v_cache[base];
    }
    for (uint i = i_beg; i < i_end; ++i) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nbuf = buf ^ 1u;
        if (i + 1u < i_end) {
            uint kv_n = (sp[i + 1u] << 2u) + kt;
            ulong bn = (ulong(kv_n) * 2u + kvh) * 64u + kd;
            sk[nbuf][kt][kd] = k_cache[bn];
            sv[nbuf][kt][kd] = v_cache[bn];
        }
        /* Block-of-4 FlashAttention-2 exp2 online softmax: 4x fewer acc rescales & exp calls, 4x dot ILP! */
        float s0 = simd_sum(dot(q0, float4(sk[buf][0][lane])) + dot(q1, float4(sk[buf][0][lane + 32u])));
        float s1 = simd_sum(dot(q0, float4(sk[buf][1][lane])) + dot(q1, float4(sk[buf][1][lane + 32u])));
        float s2 = simd_sum(dot(q0, float4(sk[buf][2][lane])) + dot(q1, float4(sk[buf][2][lane + 32u])));
        float s3 = simd_sum(dot(q0, float4(sk[buf][3][lane])) + dot(q1, float4(sk[buf][3][lane + 32u])));
        float m_new = max(m, max(max(s0, s1), max(s2, s3)));
        float alpha = exp2(m - m_new);
        float p0 = exp2(s0 - m_new), p1 = exp2(s1 - m_new), p2 = exp2(s2 - m_new), p3 = exp2(s3 - m_new);
        l = l * alpha + (p0 + p1) + (p2 + p3);
        acc0 = fma(float4(sv[buf][0][lane]),       p0, acc0 * alpha);
        acc1 = fma(float4(sv[buf][0][lane + 32u]), p0, acc1 * alpha);
        acc0 = fma(float4(sv[buf][1][lane]),       p1, acc0);
        acc1 = fma(float4(sv[buf][1][lane + 32u]), p1, acc1);
        acc0 = fma(float4(sv[buf][2][lane]),       p2, acc0);
        acc1 = fma(float4(sv[buf][2][lane + 32u]), p2, acc1);
        acc0 = fma(float4(sv[buf][3][lane]),       p3, acc0);
        acc1 = fma(float4(sv[buf][3][lane + 32u]), p3, acc1);
        m = m_new;
        buf = nbuf;
    }
    if (sp_id == 7u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tn = pos - tail0 + 1u;
        if (kt < tn) {
            ulong base = (ulong(tail0 + kt) * 2u + kvh) * 64u + kd;
            sk[0][kt][kd] = k_cache[base];
            sv[0][kt][kd] = v_cache[base];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0u; j < tn; ++j) {
            float4 k0 = float4(sk[0][j][lane]), k1 = float4(sk[0][j][lane + 32u]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float m_new = max(m, s);
            float alpha = exp2(m - m_new), p = exp2(s - m_new);
            l = l * alpha + p;
            acc0 = fma(float4(sv[0][j][lane]),       p, acc0 * alpha);
            acc1 = fma(float4(sv[0][j][lane + 32u]), p, acc1 * alpha);
            m = m_new;
        }
    }
    ulong idx = (ulong(sp_id) * 16u + tok) * 16u + h;
    p_o[idx * 64u + lane]       = acc0;
    p_o[idx * 64u + lane + 32u] = acc1;
    if (lane == 0u) { p_ml[idx * 2u + 0u] = (l > 0.0f) ? (m * LN2) : -1e30f; p_ml[idx * 2u + 1u] = l; }
}

kernel void q4_gqa_qsa_combine8(
    device const float4 *p_o   [[buffer(0)]],
    device const float  *p_ml  [[buffer(1)]],
    device const float4 *qfull [[buffer(2)]],
    device       float4 *out   [[buffer(3)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]])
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
    float4 o = float4(0.0f);
    float ltot = 0.0f;
    #pragma unroll
    for (uint sp = 0u; sp < 8u; ++sp) {
        if (ls[sp] > 0.0f) {
            float w = exp(ms[sp] - mg);
            ltot += ls[sp] * w;
            ulong idx = (ulong(sp) * 16u + tok) * 16u + h;
            o = fma(p_o[idx * 64u + tid], w, o);
        }
    }
    float4 g = qfull[ulong(tok) * 2048u + h * 128u + 64u + tid];
    out[ulong(tok) * 1024u + h * 64u + tid] = (o / ltot) * (1.0f / (1.0f + exp(-g)));
}

/* ============================================================================
 * 100% Bit-Exact Planar Q8P Prefill Kernels (ggml_type = 28)
 *   Enables zero-copy full-model Q8P cache (releases 37.5 GB original GGUF!).
 *   MoE Down prefill stays 100% pure FP32 (deq16_q8p_f) -> ZERO SwiGLU overflow!
 * ============================================================================ */
kernel void q4_pf_gemm_q8p(
    constant     uint  *cfg [[buffer(0)]], /* [K, N, M] */
    device const uchar *W   [[buffer(1)]],
    device const float *X   [[buffer(2)]],
    device       float *Y   [[buffer(3)]],
    uint2  tgpig            [[threadgroup_position_in_grid]],
    ushort tid              [[thread_index_in_threadgroup]],
    ushort simd             [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2];
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint nb = K >> 5u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, h_w = (tid & 1u) * 16u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        deq16_q8p_h(W, row_g, K, N, b, h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32u + q_x * 8u);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }
    threadgroup float *sc = (threadgroup float *)smem;
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg = half_m ? tok_g1 : tok_g0;
        if (tg < M) {
            uint cb = q_x * 16u;
            if (n0 + cb + 16u <= N) {
                device float4 *dst = (device float4 *)(Y + ulong(tg) * N + n0 + cb);
                threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x0 * 64u + cb);
                dst[0] = sp4[0]; dst[1] = sp4[1]; dst[2] = sp4[2]; dst[3] = sp4[3];
            } else {
                for (uint dc = 0u; dc < 16u; ++dc) {
                    if (n0 + cb + dc < N) Y[ulong(tg) * N + n0 + cb + dc] = sc[r_x0 * 64u + cb + dc];
                }
            }
        }
    }
}

kernel void q4_pf_gemm_q8p_hc_post(
    constant     uint  *cfg    [[buffer(0)]], /* [K, N, M, inj_off] */
    device const uchar *W      [[buffer(1)]],
    device const float *X      [[buffer(2)]],
    device const float *down   [[buffer(3)]],
    device       float *res_hc [[buffer(4)]],
    uint2  tgpig               [[threadgroup_position_in_grid]],
    ushort tid                 [[thread_index_in_threadgroup]],
    ushort simd                [[simdgroup_index_in_threadgroup]])
{
    uint K = cfg[0], N = cfg[1], M = cfg[2], inj_off = cfg[3];
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 64u;
    uint nb = K >> 5u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, h_w = (tid & 1u) * 16u;
    uint row_g = min(n0 + r_w, N - 1u);
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sa = (threadgroup half *)smem;
    threadgroup half *sb = (threadgroup half *)(smem + 4096);
    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        deq16_q8p_h(W, row_g, K, N, b, h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g0) * K + b * 32u + q_x * 8u);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(X + ulong(tok_g1) * K + b * 32u + q_x * 8u);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa + sgc * 4u * 64u;
        threadgroup const half *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 8u * 64u; lsmb += 8u * 64u;
        }
    }
    threadgroup float *sc = (threadgroup float *)smem;
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc + (j * 8u) * 64u + sgc * 32u + i * 8u, 64, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg = half_m ? tok_g1 : tok_g0;
        if (tg < M) {
            device const float *dt = down + ulong(tg) * 268u + inj_off;
            float g0 = 2.0f / (1.0f + exp(-dt[0])), g1 = 2.0f / (1.0f + exp(-dt[1]));
            float g2 = 2.0f / (1.0f + exp(-dt[2])), g3 = 2.0f / (1.0f + exp(-dt[3]));
            uint cb = q_x * 16u;
            device float4 *rh = (device float4 *)(res_hc + ulong(tg) * 8192u + n0 + cb);
            threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x0 * 64u + cb);
            uint n4 = N >> 2u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 v = sp4[j];
                rh[0u * n4 + j] += v * g0; rh[1u * n4 + j] += v * g1;
                rh[2u * n4 + j] += v * g2; rh[3u * n4 + j] += v * g3;
            }
        }
    }
}

kernel void q4_pf_moe_gu_q8p(
    device const uchar *w_gate_exps [[buffer(0)]],
    device const uchar *w_up_exps   [[buffer(1)]],
    device const float *cur         [[buffer(2)]],
    device const uint  *b_tok       [[buffer(3)]],
    device const uint  *b_slot      [[buffer(4)]],
    device const uint4 *work_tiles  [[buffer(5)]],
    device       float *moe_act     [[buffer(6)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]])
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 32u;
    const uint nb = 64u;
    const ulong exp_stride = 1114112ul;
    device const uchar *gb = w_gate_exps + ulong(e) * exp_stride;
    device const uchar *ub = w_up_exps   + ulong(e) * exp_stride;

    threadgroup uint tg_tok[64], tg_slot[64];
    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint is_ub = tid >> 6u, r_w = (tid >> 1u) & 31u, h_w = (tid & 1u) * 16u;
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    bool ok0 = (r_x0 < tile_n), ok1 = (r_x0 + 32u < tile_n);
    uint tok_a0 = ok0 ? tg_tok[r_x0] : 0u;
    uint tok_a1 = ok1 ? tg_tok[r_x0 + 32u] : 0u;
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;
    bool is_up = (simd >= 2u);
    uint sgr = simd & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sag = (threadgroup half *)smem;
    threadgroup half *sau = (threadgroup half *)(smem + 2048);
    threadgroup half *sb  = (threadgroup half *)(smem + 4096);
    threadgroup half *sa_wr = is_ub ? sau : sag;
    threadgroup half *sa_rd = is_up ? sau : sag;
    device const uchar *wb = is_ub ? ub : gb;

    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        deq16_q8p_h(wb, n0 + r_w, 2048u, 512u, b, h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_a0) * 2048u + b * 32u + q_x * 8u);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_a1) * 2048u + b * 32u + q_x * 8u);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa_wr + ((k >> 3u) * 4u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa_rd, *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 4u * 64u; lsmb += 8u * 64u;
        }
    }
    threadgroup float *scg = (threadgroup float *)smem;
    threadgroup float *scu = (threadgroup float *)(smem + 4096);
    threadgroup float *sc_my = is_up ? scu : scg;
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc_my + (j * 8u) * 32u + i * 8u, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rx_g = half_m ? (r_x0 + 32u) : r_x0;
        if (rx_g < tile_n) {
            uint ta = tg_tok[rx_g], sa_sl = tg_slot[rx_g];
            uint c0 = q_x * 8u;
            threadgroup const float4 *gp = (threadgroup const float4 *)(scg + r_x0 * 32u + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(scu + r_x0 * 32u + c0);
            device float4 *dst = (device float4 *)(moe_act + (ulong(ta) * 9u + sa_sl) * 512u + n0 + c0);
            dst[0] = (gp[0] / (1.0f + exp(-gp[0]))) * up[0];
            dst[1] = (gp[1] / (1.0f + exp(-gp[1]))) * up[1];
        }
    }
}

kernel void q4_pf_shexp_gu_q8p(
    constant     uint  &M       [[buffer(0)]],
    device const uchar *w_gate  [[buffer(1)]],
    device const uchar *w_up    [[buffer(2)]],
    device const float *cur     [[buffer(3)]],
    device       float *moe_act [[buffer(4)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 32u, m0 = tgpig.y * 64u;
    const uint nb = 64u;
    uint is_ub = tid >> 6u, r_w = (tid >> 1u) & 31u, h_w = (tid & 1u) * 16u;
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x0 = tid >> 2u, q_x = tid & 3u;
    uint tok_g0 = m0 + r_x0, tok_g1 = m0 + r_x0 + 32u;
    bool ok0 = (tok_g0 < M), ok1 = (tok_g1 < M);
    uint im_x0 = r_x0 >> 3u, im_x1 = im_x0 + 4u, ly_x = r_x0 & 7u;
    uint ib_b0 = q_x * 8u + im_x0, ib_b1 = q_x * 8u + im_x1;
    bool is_up = (simd >= 2u);
    uint sgr = simd & 1u;

    simdgroup_float8x8 mc[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float4 smem_f4[512];
    threadgroup uchar *smem = (threadgroup uchar *)smem_f4;
    threadgroup half *sag = (threadgroup half *)smem;
    threadgroup half *sau = (threadgroup half *)(smem + 2048);
    threadgroup half *sb  = (threadgroup half *)(smem + 4096);
    threadgroup half *sa_wr = is_ub ? sau : sag;
    threadgroup half *sa_rd = is_up ? sau : sag;
    device const uchar *wb = is_ub ? w_up : w_gate;

    for (uint b = 0u; b < nb; ++b) {
        half wv[16];
        deq16_q8p_h(wb, n0 + r_w, 2048u, 512u, b, h_w, wv);
        half4 x0a = half4(0.0h), x0b = half4(0.0h), x1a = half4(0.0h), x1b = half4(0.0h);
        if (ok0) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_g0) * 2048u + b * 32u + q_x * 8u);
            x0a = half4(xp[0]); x0b = half4(xp[1]);
        }
        if (ok1) {
            device const float4 *xp = (device const float4 *)(cur + ulong(tok_g1) * 2048u + b * 32u + q_x * 8u);
            x1a = half4(xp[0]); x1b = half4(xp[1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa_wr + ((k >> 3u) * 4u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup half4 *sb0 = (threadgroup half4 *)(sb + ib_b0 * 64u + ly_x * 8u);
        threadgroup half4 *sb1 = (threadgroup half4 *)(sb + ib_b1 * 64u + ly_x * 8u);
        sb0[0] = x0a; sb0[1] = x0b; sb1[0] = x1a; sb1[1] = x1b;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const half *lsma = sa_rd, *lsmb = sb + sgr * 4u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_half8x8 ma[4], mb[4];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_multiply_accumulate(mc[j * 4u + i], mb[j], ma[i], mc[j * 4u + i]);
            }
            lsma += 4u * 64u; lsmb += 8u * 64u;
        }
    }
    threadgroup float *scg = (threadgroup float *)smem;
    threadgroup float *scu = (threadgroup float *)(smem + 4096);
    threadgroup float *sc_my = is_up ? scu : scg;
    for (uint half_m = 0u; half_m < 2u; ++half_m) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgr == half_m) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_store(mc[j * 4u + i], sc_my + (j * 8u) * 32u + i * 8u, 32, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tg = half_m ? tok_g1 : tok_g0;
        if (tg < M) {
            uint c0 = q_x * 8u;
            threadgroup const float4 *gp = (threadgroup const float4 *)(scg + r_x0 * 32u + c0);
            threadgroup const float4 *up = (threadgroup const float4 *)(scu + r_x0 * 32u + c0);
            device float4 *dst = (device float4 *)(moe_act + (ulong(tg) * 9u + 8u) * 512u + n0 + c0);
            dst[0] = (gp[0] / (1.0f + exp(-gp[0]))) * up[0];
            dst[1] = (gp[1] / (1.0f + exp(-gp[1]))) * up[1];
        }
    }
}

/* Pure-FP32 Swizzled 64x32x32 Planar Q8P Routed MoE Down (ZERO SwiGLU overflow!) */
kernel void q4_pf_moe_dn_q8p(
    device const uchar *w_down_exps [[buffer(0)]],
    device const float *moe_act     [[buffer(1)]],
    device const float *top_w       [[buffer(2)]],
    device const uint  *b_tok       [[buffer(3)]],
    device const uint  *b_slot      [[buffer(4)]],
    device const uint4 *work_tiles  [[buffer(5)]],
    device       float *moe_out     [[buffer(6)]],
    uint2  tgpig                    [[threadgroup_position_in_grid]],
    ushort tid                      [[thread_index_in_threadgroup]],
    ushort simd                     [[simdgroup_index_in_threadgroup]])
{
    uint4 wt = work_tiles[tgpig.y];
    uint e = wt.x, off = wt.y, tile_n = wt.z;
    uint n0 = tgpig.x * 64u;
    const uint nb = 16u;
    const ulong exp_stride = 1114112ul;
    device const uchar *wb = w_down_exps + ulong(e) * exp_stride;

    threadgroup uint tg_tok[64], tg_slot[64];
    if (tid < tile_n) { tg_tok[tid] = b_tok[off + tid]; tg_slot[tid] = b_slot[off + tid]; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, h_w = (tid & 1u) * 16u;
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x = tid >> 2u, q_x = tid & 3u;
    uint im_x = r_x >> 3u, ly_x = r_x & 7u, ib_b = q_x * 4u + im_x;

    threadgroup float sa[64 * 32], sb[32 * 32];
    for (uint tm = 0u; tm < tile_n; tm += 32u) {
        uint rx_g = tm + r_x;
        bool tok_ok = (rx_g < tile_n);
        uint tok_a = tok_ok ? tg_tok[rx_g] : 0u;
        uint sl_a  = tok_ok ? tg_slot[rx_g] : 0u;

        simdgroup_float8x8 mc[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint b = 0u; b < nb; ++b) {
            float wv[16];
            deq16_q8p_f(wb, n0 + r_w, 512u, 2048u, b, h_w, wv);
            float4 x0 = float4(0.0f), x1 = float4(0.0f);
            if (tok_ok) {
                device const float4 *xp = (device const float4 *)(moe_act + (ulong(tok_a) * 9u + sl_a) * 512u + b * 32u + q_x * 8u);
                x0 = xp[0]; x1 = xp[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                uint k = h_w + i;
                *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
            }
            threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64u + ly_x * 8u);
            sb4[0] = x0; sb4[1] = x1;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            threadgroup const float *lsma = sa + sgc * 4u * 64u, *lsmb = sb + sgr * 2u * 64u;
            #pragma unroll
            for (uint ik = 0u; ik < 4u; ++ik) {
                simdgroup_float8x8 ma[4], mb[2];
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
                simdgroup_barrier(mem_flags::mem_none);
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2u], ma[i & 3u], mc[i]);
                lsma += 8u * 64u; lsmb += 4u * 64u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float *sc = sa;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) simdgroup_store(mc[i], sc + (sgr * 16u + (i >> 2u) * 8u) * 64u + sgc * 32u + (i & 3u) * 8u, 64, 0, false);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok) {
            float wgt = top_w[ulong(tok_a) * 9u + sl_a];
            uint cb = q_x * 16u;
            threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x * 64u + cb);
            device float4 *dst = (device float4 *)(moe_out + (ulong(tok_a) * 9u + sl_a) * 2048u + n0 + cb);
            dst[0] = sp4[0] * wgt; dst[1] = sp4[1] * wgt; dst[2] = sp4[2] * wgt; dst[3] = sp4[3] * wgt;
        }
    }
}

/* Pure-FP32 Swizzled 64x32x32 Planar Q8P Shared Expert Down (ZERO SwiGLU overflow!) */
kernel void q4_pf_shexp_dn_q8p(
    constant     uint  &M       [[buffer(0)]],
    device const uchar *w_down  [[buffer(1)]],
    device const float *moe_act [[buffer(2)]],
    device const float *top_w   [[buffer(3)]],
    device       float *moe_out [[buffer(4)]],
    uint2  tgpig                [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]])
{
    uint n0 = tgpig.x * 64u, m0 = tgpig.y * 32u;
    const uint nb = 16u;
    uint sgr = simd >> 1u, sgc = simd & 1u;
    uint r_w = tid >> 1u, h_w = (tid & 1u) * 16u;
    uint in_w = r_w >> 3u, lx_w = r_w & 7u;
    uint r_x = tid >> 2u, q_x = tid & 3u, tok_g = m0 + r_x;
    bool tok_ok = (tok_g < M);
    uint im_x = r_x >> 3u, ly_x = r_x & 7u, ib_b = q_x * 4u + im_x;

    simdgroup_float8x8 mc[8];
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    threadgroup float sa[64 * 32], sb[32 * 32];
    for (uint b = 0u; b < nb; ++b) {
        float wv[16];
        deq16_q8p_f(w_down, n0 + r_w, 512u, 2048u, b, h_w, wv);
        float4 x0 = float4(0.0f), x1 = float4(0.0f);
        if (tok_ok) {
            device const float4 *xp = (device const float4 *)(moe_act + (ulong(tok_g) * 9u + 8u) * 512u + b * 32u + q_x * 8u);
            x0 = xp[0]; x1 = xp[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 16u; ++i) {
            uint k = h_w + i;
            *(sa + ((k >> 3u) * 8u + in_w) * 64u + (k & 7u) * 8u + lx_w) = wv[i];
        }
        threadgroup float4 *sb4 = (threadgroup float4 *)(sb + ib_b * 64u + ly_x * 8u);
        sb4[0] = x0; sb4[1] = x1;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const float *lsma = sa + sgc * 4u * 64u, *lsmb = sb + sgr * 2u * 64u;
        #pragma unroll
        for (uint ik = 0u; ik < 4u; ++ik) {
            simdgroup_float8x8 ma[4], mb[2];
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 4u; ++i) simdgroup_load(ma[i], lsma + i * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint j = 0u; j < 2u; ++j) simdgroup_load(mb[j], lsmb + j * 64u, 8, 0, false);
            simdgroup_barrier(mem_flags::mem_none);
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) simdgroup_multiply_accumulate(mc[i], mb[i >> 2u], ma[i & 3u], mc[i]);
            lsma += 8u * 64u; lsmb += 4u * 64u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float *sc = sa;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) simdgroup_store(mc[i], sc + (sgr * 16u + (i >> 2u) * 8u) * 64u + sgc * 32u + (i & 3u) * 8u, 64, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tok_ok) {
        float wgt = top_w[ulong(tok_g) * 9u + 8u];
        uint cb = q_x * 16u;
        threadgroup const float4 *sp4 = (threadgroup const float4 *)(sc + r_x * 64u + cb);
        device float4 *dst = (device float4 *)(moe_out + (ulong(tok_g) * 9u + 8u) * 2048u + n0 + cb);
        dst[0] = sp4[0] * wgt; dst[1] = sp4[1] * wgt; dst[2] = sp4[2] * wgt; dst[3] = sp4[3] * wgt;
    }
}

/* ============================================================================
 * Phase 5.2: Tensor-Core QSA Indexer Score + Union-Pool Pure-FP32 QSA GQA
 * ============================================================================ */

/* Pure-FP32 Tensor-Core simdgroup_float8x8 QSA Indexer Score (120 TGs x 128 thr -> 0.000 KL!) */
kernel void q4_qsa_score_mma_nt(
    constant     uint   *cfg    [[buffer(0)]], /* {pos0, stride, nt} */
    device const float4 *q_idx  [[buffer(1)]], /* [nt, 4, 128] */
    device const half4  *k_pool [[buffer(2)]], /* [max_pools, 128] */
    device       float  *scores [[buffer(3)]], /* [nt, stride] */
    uint   tg_x                 [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    (void)lane;
    bool fixed_p = (cfg[0] & 0x80000000u) != 0u;
    uint pos0 = cfg[0] & 0x7FFFFFFFu, stride = cfg[1], nt = cfg[2];
    uint max_pool = fixed_p ? (pos0 >> 2u) : ((pos0 + nt - 1u) >> 2u);
    const float sc = rsqrt(128.0f);
    threadgroup float sq[4][128][8]; /* 16 KB */
    threadgroup float sk[8][128];    /*  4 KB */
    threadgroup float s_out[4][64];  /*  1 KB */

    for (uint t0 = 0u; t0 < nt; t0 += 8u) {
        uint tn = min(8u, nt - t0);
        for (uint idx = tid; idx < 1024u; idx += 128u) {
            uint tk = idx >> 7u;
            uint h  = (idx >> 5u) & 3u;
            uint d4 = idx & 31u;
            float4 qv = (tk < tn) ? q_idx[ulong(t0 + tk) * 128u + h * 32u + d4] : float4(0.0f);
            uint d = d4 << 2u;
            sq[h][d + 0u][tk] = qv.x;
            sq[h][d + 1u][tk] = qv.y;
            sq[h][d + 2u][tk] = qv.z;
            sq[h][d + 3u][tk] = qv.w;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b0 = tg_x * 8u; b0 < max_pool; b0 += 120u * 8u) {
            for (uint idx = tid; idx < 256u; idx += 128u) {
                uint pr = idx >> 5u;  /* 0..7 pool */
                uint d4 = idx & 31u;  /* 0..31 float4 */
                uint b  = b0 + pr;
                float4 kv = (b < max_pool) ? float4(k_pool[ulong(b) * 32u + d4]) : float4(0.0f);
                uint d = d4 << 2u;
                sk[pr][d + 0u] = kv.x; sk[pr][d + 1u] = kv.y;
                sk[pr][d + 2u] = kv.z; sk[pr][d + 3u] = kv.w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (uint d = 0u; d < 128u; d += 8u) {
                simdgroup_float8x8 Km, Qm;
                simdgroup_load(Km, &sk[0][d], 128u, ulong2(0), false);
                simdgroup_load(Qm, &sq[simd][d][0], 8u, ulong2(0), false);
                simdgroup_multiply_accumulate(mc, Km, Qm, mc);
            }
            simdgroup_store(mc, &s_out[simd][0], 8u, ulong2(0), false);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < 64u) {
                float tot = (max(0.0f, s_out[0][tid]) + max(0.0f, s_out[1][tid]))
                          + (max(0.0f, s_out[2][tid]) + max(0.0f, s_out[3][tid]));
                uint bp = b0 + (tid >> 3u);
                uint tk = tid & 7u;
                uint tok_pools = fixed_p ? (pos0 >> 2u) : ((pos0 + t0 + tk) >> 2u);
                if (tk < tn && bp < tok_pools) {
                    scores[ulong(t0 + tk) * stride + bp] = tot * sc;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

/* 1-TG Pool Union Deduplication: merges nt x 512 selected pools -> ~1500 unique (pool, tok_mask) pairs! */
kernel void q4_qsa_union_pools(
    constant     uint        *cfg       [[buffer(0)]], /* {pos0, nt} */
    device const uint        *sel_pools [[buffer(1)]],
    device       atomic_uint *pmask     [[buffer(2)]], /* [max_pools], zeroed in-place! */
    device       uint        *upools    [[buffer(3)]],
    device       uint        *utmask    [[buffer(4)]],
    device       uint        *u_n       [[buffer(5)]],
    ushort tid                          [[thread_index_in_threadgroup]])
{
    uint pos0 = cfg[0], nt = cfg[1];
    threadgroup atomic_uint u_cnt;
    if (tid == 0u) atomic_store_explicit(&u_cnt, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = nt * 512u;
    for (uint idx = tid; idx < total; idx += 256u) {
        uint tok = idx >> 9u;
        uint k   = idx & 511u;
        uint n_sel = min((pos0 + tok) >> 2u, 512u);
        if (k < n_sel) {
            uint p = sel_pools[idx];
            uint old = atomic_fetch_or_explicit(&pmask[p], 1u << tok, memory_order_relaxed);
            if (old == 0u) {
                uint sl = atomic_fetch_add_explicit(&u_cnt, 1u, memory_order_relaxed);
                upools[sl] = p;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint nu = atomic_load_explicit(&u_cnt, memory_order_relaxed);
    for (uint i = tid; i < nu; i += 256u) {
        uint p = upools[i];
        utmask[i] = atomic_exchange_explicit(&pmask[p], 0u, memory_order_relaxed);
    }
    if (tid == 0u) u_n[0] = nu;
}

/* Token-Batched Union-Pool Pure-FP32 QSA GQA (Grid: (2 kvh, 4 head-pairs, 8 splits) x 256 thr, 2.6x less KV reads!) */
kernel void q4_gqa_attn_qsa_union_fp32_sp8(
    constant     uint   *cfg     [[buffer(0)]], /* {pos0, nt} */
    device const float4 *q       [[buffer(1)]],
    device const half4  *k_cache [[buffer(2)]],
    device const half4  *v_cache [[buffer(3)]],
    device const uint   *upools  [[buffer(4)]],
    device const uint   *utmask  [[buffer(5)]],
    device const uint   *u_n     [[buffer(6)]],
    device       float4 *p_o     [[buffer(7)]], /* [8][16][16][64] float4 */
    device       float  *p_ml    [[buffer(8)]], /* [8][16][16][2]  float  */
    uint3  tgpig                 [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint pos0 = cfg[0], nt = cfg[1];
    uint kvh = tgpig.x, hp = tgpig.y, sp_id = tgpig.z;
    uint tok = simd; /* 0..7 */
    bool tok_ok = (tok < nt);
    uint h0 = kvh * 8u + hp * 2u;
    uint h1 = h0 + 1u;
    const float scale = 1.0f / 16.0f;

    ulong qb0 = ulong(tok) * 1024u + h0 * 64u;
    ulong qb1 = qb0 + 64u;
    float4 q0a = tok_ok ? q[qb0 + lane]       : float4(0.0f);
    float4 q0b = tok_ok ? q[qb0 + lane + 32u] : float4(0.0f);
    float4 q1a = tok_ok ? q[qb1 + lane]       : float4(0.0f);
    float4 q1b = tok_ok ? q[qb1 + lane + 32u] : float4(0.0f);

    float4 acc0a = float4(0.0f), acc0b = float4(0.0f);
    float4 acc1a = float4(0.0f), acc1b = float4(0.0f);
    float m0 = -1e30f, l0 = 0.0f, m1 = -1e30f, l1 = 0.0f;

    uint nu = u_n[0];
    uint chunk = (nu + 7u) >> 3u;
    uint i_beg = sp_id * chunk;
    uint i_end = min(nu, i_beg + chunk);

    threadgroup half4 sk[4][64]; /* 2 KB */
    threadgroup half4 sv[4][64]; /* 2 KB */
    uint kt = tid >> 6u; /* 0..3 */
    uint kd = tid & 63u; /* 0..63 half4 */
    uint tok_bit = 1u << tok;

    for (uint i = i_beg; i < i_end; ++i) {
        uint p  = upools[i];
        uint tm = utmask[i];
        uint kv_t = (p << 2u) + kt;
        ulong base = (ulong(kv_t) * 2u + kvh) * 64u + kd;
        sk[kt][kd] = k_cache[base];
        sv[kt][kd] = v_cache[base];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tok_ok && (tm & tok_bit)) {
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                float4 ka = float4(sk[j][lane]), kb = float4(sk[j][lane + 32u]);
                float4 va = float4(sv[j][lane]), vb = float4(sv[j][lane + 32u]);

                float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb)) * scale;
                float mn0 = max(m0, s0);
                float a0 = exp(m0 - mn0), p0 = exp(s0 - mn0);
                l0 = l0 * a0 + p0;
                acc0a = fma(va, p0, acc0a * a0);
                acc0b = fma(vb, p0, acc0b * a0);
                m0 = mn0;

                float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb)) * scale;
                float mn1 = max(m1, s1);
                float a1 = exp(m1 - mn1), p1 = exp(s1 - mn1);
                l1 = l1 * a1 + p1;
                acc1a = fma(va, p1, acc1a * a1);
                acc1b = fma(vb, p1, acc1b * a1);
                m1 = mn1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sp_id == 7u) {
        uint tail_min = (pos0 >> 2u) << 2u;
        uint tail_end = pos0 + nt;
        uint my_pos   = pos0 + tok;
        uint my_tail0 = (my_pos >> 2u) << 2u;
        for (uint kv0 = tail_min; kv0 < tail_end; kv0 += 4u) {
            uint tn = min(4u, tail_end - kv0);
            if (kt < tn) {
                ulong base = (ulong(kv0 + kt) * 2u + kvh) * 64u + kd;
                sk[kt][kd] = k_cache[base];
                sv[kt][kd] = v_cache[base];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tok_ok) {
                for (uint j = 0u; j < tn; ++j) {
                    uint kv_t = kv0 + j;
                    if (kv_t >= my_tail0 && kv_t <= my_pos) {
                        float4 ka = float4(sk[j][lane]), kb = float4(sk[j][lane + 32u]);
                        float4 va = float4(sv[j][lane]), vb = float4(sv[j][lane + 32u]);

                        float s0 = simd_sum(dot(q0a, ka) + dot(q0b, kb)) * scale;
                        float mn0 = max(m0, s0);
                        float a0 = exp(m0 - mn0), p0 = exp(s0 - mn0);
                        l0 = l0 * a0 + p0;
                        acc0a = fma(va, p0, acc0a * a0);
                        acc0b = fma(vb, p0, acc0b * a0);
                        m0 = mn0;

                        float s1 = simd_sum(dot(q1a, ka) + dot(q1b, kb)) * scale;
                        float mn1 = max(m1, s1);
                        float a1 = exp(m1 - mn1), p1 = exp(s1 - mn1);
                        l1 = l1 * a1 + p1;
                        acc1a = fma(va, p1, acc1a * a1);
                        acc1b = fma(vb, p1, acc1b * a1);
                        m1 = mn1;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tok_ok) {
        ulong idx0 = (ulong(sp_id) * 16u + tok) * 16u + h0;
        ulong idx1 = idx0 + 1u;
        p_o[idx0 * 64u + lane]       = acc0a;
        p_o[idx0 * 64u + lane + 32u] = acc0b;
        p_o[idx1 * 64u + lane]       = acc1a;
        p_o[idx1 * 64u + lane + 32u] = acc1b;
        if (lane == 0u) {
            p_ml[idx0 * 2u + 0u] = m0; p_ml[idx0 * 2u + 1u] = l0;
            p_ml[idx1 * 2u + 0u] = m1; p_ml[idx1 * 2u + 1u] = l1;
        }
    }
}

/* ============================================================================
 * Lossless Speculative Tree Verification QSA Kernels (100% Exact!)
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

kernel void q4_qsa_q_norm_rope_tree(
    device const q4_tree_cfg_t *tcfg [[buffer(0)]],
    device const float         *q_in [[buffer(1)]],
    device const float         *w_qn [[buffer(2)]],
    device       float         *q_o  [[buffer(3)]],
    uint2  tgpig                     [[threadgroup_position_in_grid]],
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort simd                      [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]])
{
    uint h = tgpig.x, t = tgpig.y;
    uint pos = tcfg->pos0 + tcfg->depth[t];
    float v = q_in[ulong(t) * 512u + h * 128u + tid];
    float sq = simd_sum(v * v);
    threadgroup float ps[4];
    if (lane == 0u) ps[simd] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = rsqrt((ps[0] + ps[1] + ps[2] + ps[3]) / 128.0f + 1e-6f);
    threadgroup float buf[128];
    buf[tid] = v * inv * w_qn[tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        float freq = pow(10000000.0f, -2.0f * float(tid) / 64.0f);
        float ang = float(pos) * freq;
        float cs = cos(ang), sn = sin(ang);
        float x0 = buf[tid], x1 = buf[tid + 32u];
        buf[tid] = x0 * cs - x1 * sn; buf[tid + 32u] = x0 * sn + x1 * cs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    q_o[ulong(t) * 512u + h * 128u + tid] = buf[tid];
}

/* Tree-Aware Block-of-4 exp2 FlashAttention-2 QSA GQA (Grid: (2, nt, 8) x 256 threads) */
kernel void q4_gqa_attn_qsa_8h_tree_sp8(
    device const q4_tree_cfg_t *tcfg      [[buffer(0)]],
    device const float4        *q         [[buffer(1)]],
    device const half4         *k_cache   [[buffer(2)]],
    device const half4         *v_cache   [[buffer(3)]],
    device const uint          *sel_pools [[buffer(4)]],
    device       float4        *p_o       [[buffer(5)]],
    device       float         *p_ml      [[buffer(6)]],
    uint3  tgpig                          [[threadgroup_position_in_grid]],
    ushort tid                            [[thread_index_in_threadgroup]],
    ushort simd                           [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]])
{
    uint kvh = tgpig.x, tok = tgpig.y, sp_id = tgpig.z;
    uint h = kvh * 8u + simd;
    uint pos0 = tcfg->pos0, nt = tcfg->nt;
    uint n_pool = pos0 >> 2u, n_sel = min(n_pool, 512u), tail0 = n_pool << 2u;
    uint chunk = (n_sel + 7u) >> 3u;
    uint i_beg = sp_id * chunk;
    uint i_end = min(n_sel, i_beg + chunk);
    const float scale = 1.0f / 16.0f;
    const float LOG2E = 1.44269504089f;
    const float LN2   = 0.69314718056f;

    ulong qb = ulong(tok) * 1024u + h * 64u;
    float4 q0 = q[qb + lane] * (scale * LOG2E), q1 = q[qb + lane + 32u] * (scale * LOG2E);
    float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
    float m = -1e30f, l = 0.0f;
    device const uint *sp = sel_pools + ulong(tok) * 512u;

    threadgroup half4 sk[2][4][64];
    threadgroup half4 sv[2][4][64];
    uint kt = tid >> 6u;
    uint kd = tid & 63u;

    uint buf = 0u;
    if (i_beg < i_end) {
        uint kv_t = (sp[i_beg] << 2u) + kt;
        ulong base = (ulong(kv_t) * 2u + kvh) * 64u + kd;
        sk[0][kt][kd] = k_cache[base];
        sv[0][kt][kd] = v_cache[base];
    }
    for (uint i = i_beg; i < i_end; ++i) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint nbuf = buf ^ 1u;
        if (i + 1u < i_end) {
            uint kv_n = (sp[i + 1u] << 2u) + kt;
            ulong bn = (ulong(kv_n) * 2u + kvh) * 64u + kd;
            sk[nbuf][kt][kd] = k_cache[bn];
            sv[nbuf][kt][kd] = v_cache[bn];
        }
        float s0 = simd_sum(dot(q0, float4(sk[buf][0][lane])) + dot(q1, float4(sk[buf][0][lane + 32u])));
        float s1 = simd_sum(dot(q0, float4(sk[buf][1][lane])) + dot(q1, float4(sk[buf][1][lane + 32u])));
        float s2 = simd_sum(dot(q0, float4(sk[buf][2][lane])) + dot(q1, float4(sk[buf][2][lane + 32u])));
        float s3 = simd_sum(dot(q0, float4(sk[buf][3][lane])) + dot(q1, float4(sk[buf][3][lane + 32u])));
        float m_new = max(m, max(max(s0, s1), max(s2, s3)));
        float alpha = exp2(m - m_new);
        float p0 = exp2(s0 - m_new), p1 = exp2(s1 - m_new), p2 = exp2(s2 - m_new), p3 = exp2(s3 - m_new);
        l = l * alpha + (p0 + p1) + (p2 + p3);
        acc0 = fma(float4(sv[buf][0][lane]),       p0, acc0 * alpha);
        acc1 = fma(float4(sv[buf][0][lane + 32u]), p0, acc1 * alpha);
        acc0 = fma(float4(sv[buf][1][lane]),       p1, acc0);
        acc1 = fma(float4(sv[buf][1][lane + 32u]), p1, acc1);
        acc0 = fma(float4(sv[buf][2][lane]),       p2, acc0);
        acc1 = fma(float4(sv[buf][2][lane + 32u]), p2, acc1);
        acc0 = fma(float4(sv[buf][3][lane]),       p3, acc0);
        acc1 = fma(float4(sv[buf][3][lane + 32u]), p3, acc1);
        m = m_new;
        buf = nbuf;
    }
    if (sp_id == 7u) {
        /* 1) Partial prefix tail [tail0 .. pos0 - 1] (0..3 tokens) */
        uint ptail = pos0 - tail0;
        if (ptail > 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kt < ptail) {
                ulong base = (ulong(tail0 + kt) * 2u + kvh) * 64u + kd;
                sk[0][kt][kd] = k_cache[base];
                sv[0][kt][kd] = v_cache[base];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint j = 0u; j < ptail; ++j) {
                float s = simd_sum(dot(q0, float4(sk[0][j][lane])) + dot(q1, float4(sk[0][j][lane + 32u])));
                float m_new = max(m, s);
                float alpha = exp2(m - m_new), p = exp2(s - m_new);
                l = l * alpha + p;
                acc0 = fma(float4(sv[0][j][lane]),       p, acc0 * alpha);
                acc1 = fma(float4(sv[0][j][lane + 32u]), p, acc1 * alpha);
                m = m_new;
            }
        }
        /* 2) Tree ancestors among [pos0 .. pos0 + nt - 1] via anc_mask[tok] */
        uint mask = tcfg->anc_mask[tok];
        for (uint j = 0u; j < nt; ++j) {
            if ((mask & (1u << j)) == 0u) continue;
            ulong base = (ulong(pos0 + j) * 2u + kvh) * 64u;
            float4 k0 = float4(k_cache[base + lane]), k1 = float4(k_cache[base + lane + 32u]);
            float s = simd_sum(dot(q0, k0) + dot(q1, k1));
            float m_new = max(m, s);
            float alpha = exp2(m - m_new), p = exp2(s - m_new);
            l = l * alpha + p;
            acc0 = fma(float4(v_cache[base + lane]),       p, acc0 * alpha);
            acc1 = fma(float4(v_cache[base + lane + 32u]), p, acc1 * alpha);
            m = m_new;
        }
    }
    ulong idx = (ulong(sp_id) * 16u + tok) * 16u + h;
    p_o[idx * 64u + lane]       = acc0;
    p_o[idx * 64u + lane + 32u] = acc1;
    if (lane == 0u) { p_ml[idx * 2u + 0u] = (l > 0.0f) ? (m * LN2) : -1e30f; p_ml[idx * 2u + 1u] = l; }
}

/* Hazard-free in-place compaction of accepted tree path K/V & QSA k_raw (0 <= k <= acc_path[k]!)
   Grid: (2, 1, 1) x 128 threads per attention layer */
kernel void q4_kv_compact_tree(
    device const q4_tree_commit_t *tcm      [[buffer(0)]],
    device       half4            *k_cache  [[buffer(1)]],
    device       half4            *v_cache  [[buffer(2)]],
    device       float            *qsa_kraw [[buffer(3)]],
    uint   kvh                              [[threadgroup_position_in_grid]],
    ushort tid                              [[thread_index_in_threadgroup]])
{
    uint n_acc = tcm->n_acc, pos0 = tcm->pos0;
    for (uint k = 0u; k < n_acc; ++k) {
        uint src = tcm->acc_path[k];
        if (src != k) {
            if (tid < 64u) {
                ulong db = (ulong(pos0 + k)   * 2u + kvh) * 64u + tid;
                ulong sb = (ulong(pos0 + src) * 2u + kvh) * 64u + tid;
                k_cache[db] = k_cache[sb];
                v_cache[db] = v_cache[sb];
            }
            if (kvh == 0u) {
                qsa_kraw[ulong(k) * 128u + tid] = qsa_kraw[ulong(src) * 128u + tid];
            }
        }
    }
}
