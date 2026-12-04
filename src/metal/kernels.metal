#include <metal_stdlib>
using namespace metal;

/* Native 34-byte GGUF Q8_0 block (zero-copy direct from mmap'd GGUF) */
struct block_q8_0 {
    half d;
    char qs[32];
};

struct matvec_params {
    uint rows;
    uint cols;
};

struct rmsnorm_params {
    uint n;
    float eps;
};

/*
 * 4-row-per-simdgroup F32 matvec.
 */
kernel void matvec_f32_kernel(
    device float *y                      [[buffer(0)]],
    device const float *W                [[buffer(1)]],
    device const float *x                [[buffer(2)]],
    constant matvec_params &p            [[buffer(3)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg_per_tg                       [[simdgroups_per_threadgroup]])
{
    uint row0 = (tg_id * sg_per_tg + sg_id) * 4;
    if (row0 >= p.rows) return;

    uint cols = p.cols;
    uint cols4 = cols / 4;
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    if ((cols & 3u) == 0u) {
        device const float4 *x4 = (device const float4 *)x;
        device const float4 *w0 = (device const float4 *)(W + (size_t)row0 * cols);
        device const float4 *w1 = has1 ? (device const float4 *)(W + (size_t)(row0 + 1) * cols) : w0;
        device const float4 *w2 = has2 ? (device const float4 *)(W + (size_t)(row0 + 2) * cols) : w0;
        device const float4 *w3 = has3 ? (device const float4 *)(W + (size_t)(row0 + 3) * cols) : w0;

        float4 s0 = float4(0.0f), s1 = float4(0.0f), s2 = float4(0.0f), s3 = float4(0.0f);
        for (uint i = lane; i < cols4; i += 32) {
            float4 xv = x4[i];
            s0 = fma(w0[i], xv, s0);
            if (has1) s1 = fma(w1[i], xv, s1);
            if (has2) s2 = fma(w2[i], xv, s2);
            if (has3) s3 = fma(w3[i], xv, s3);
        }
        acc0 = s0.x + s0.y + s0.z + s0.w;
        acc1 = s1.x + s1.y + s1.z + s1.w;
        acc2 = s2.x + s2.y + s2.z + s2.w;
        acc3 = s3.x + s3.y + s3.z + s3.w;
    } else {
        device const float *w0 = W + (size_t)row0 * cols;
        device const float *w1 = has1 ? (W + (size_t)(row0 + 1) * cols) : w0;
        device const float *w2 = has2 ? (W + (size_t)(row0 + 2) * cols) : w0;
        device const float *w3 = has3 ? (W + (size_t)(row0 + 3) * cols) : w0;
        for (uint i = lane; i < cols; i += 32) {
            float xv = x[i];
            acc0 = fma(w0[i], xv, acc0);
            if (has1) acc1 = fma(w1[i], xv, acc1);
            if (has2) acc2 = fma(w2[i], xv, acc2);
            if (has3) acc3 = fma(w3[i], xv, acc3);
        }
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
        if (has2) y[row0 + 2] = acc2;
        if (has3) y[row0 + 3] = acc3;
    }
}

/*
 * Helper: dot one 8-element quarter of a native 34-byte Q8_0 block against two float4s.
 */
static inline float q8_quarter_dot(device const block_q8_0 &blk, uint iq, float4 x0, float4 x1)
{
    device const short *qs = (device const short *)(blk.qs + iq * 8);
    char2 c0 = as_type<char2>(qs[0]);
    char2 c1 = as_type<char2>(qs[1]);
    char2 c2 = as_type<char2>(qs[2]);
    char2 c3 = as_type<char2>(qs[3]);
    float s = dot(float4(c0.x, c0.y, c1.x, c1.y), x0)
            + dot(float4(c2.x, c2.y, c3.x, c3.y), x1);
    return s * float(blk.d);
}

/*
 * Coalesced 4-row-per-simdgroup direct Q8_0 x F32 matvec.
 * 32 lanes = 8 blocks x 4 quarters (8 int8s/lane -> coalesced 128B/272B bursts).
 * Zero activation quantization needed on GPU!
 */
kernel void matvec_q8_0_f32_kernel(
    device float *y                      [[buffer(0)]],
    device const block_q8_0 *W           [[buffer(1)]],
    device const float *x                [[buffer(2)]],
    constant matvec_params &p            [[buffer(3)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg_per_tg                       [[simdgroups_per_threadgroup]])
{
    uint row0 = (tg_id * sg_per_tg + sg_id) * 4;
    if (row0 >= p.rows) return;

    uint nblocks = p.cols;
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;

    device const block_q8_0 *w0 = W + (size_t)row0 * nblocks;
    device const block_q8_0 *w1 = has1 ? (W + (size_t)(row0 + 1) * nblocks) : w0;
    device const block_q8_0 *w2 = has2 ? (W + (size_t)(row0 + 2) * nblocks) : w0;
    device const block_q8_0 *w3 = has3 ? (W + (size_t)(row0 + 3) * nblocks) : w0;
    device const float4 *x4 = (device const float4 *)x;

    uint ib = lane >> 2;
    uint iq = lane & 3u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint b = ib; b < nblocks; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = x4[xi];
        float4 x1 = x4[xi + 1];

        acc0 += q8_quarter_dot(w0[b], iq, x0, x1);
        if (has1) acc1 += q8_quarter_dot(w1[b], iq, x0, x1);
        if (has2) acc2 += q8_quarter_dot(w2[b], iq, x0, x1);
        if (has3) acc3 += q8_quarter_dot(w3[b], iq, x0, x1);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
        if (has2) y[row0 + 2] = acc2;
        if (has3) y[row0 + 3] = acc3;
    }
}

/*
 * Fused matvec + residual add: y[r] += W[r] . x  (eliminates residual_add dispatches)
 */
kernel void matvec_q8_0_f32_add_kernel(
    device float *y                      [[buffer(0)]],
    device const block_q8_0 *W           [[buffer(1)]],
    device const float *x                [[buffer(2)]],
    constant matvec_params &p            [[buffer(3)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg_per_tg                       [[simdgroups_per_threadgroup]])
{
    uint row0 = (tg_id * sg_per_tg + sg_id) * 4;
    if (row0 >= p.rows) return;

    uint nblocks = p.cols;
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;

    device const block_q8_0 *w0 = W + (size_t)row0 * nblocks;
    device const block_q8_0 *w1 = has1 ? (W + (size_t)(row0 + 1) * nblocks) : w0;
    device const block_q8_0 *w2 = has2 ? (W + (size_t)(row0 + 2) * nblocks) : w0;
    device const block_q8_0 *w3 = has3 ? (W + (size_t)(row0 + 3) * nblocks) : w0;
    device const float4 *x4 = (device const float4 *)x;

    uint ib = lane >> 2;
    uint iq = lane & 3u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint b = ib; b < nblocks; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = x4[xi];
        float4 x1 = x4[xi + 1];

        acc0 += q8_quarter_dot(w0[b], iq, x0, x1);
        if (has1) acc1 += q8_quarter_dot(w1[b], iq, x0, x1);
        if (has2) acc2 += q8_quarter_dot(w2[b], iq, x0, x1);
        if (has3) acc3 += q8_quarter_dot(w3[b], iq, x0, x1);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0) {
        y[row0] += acc0;
        if (has1) y[row0 + 1] += acc1;
        if (has2) y[row0 + 2] += acc2;
        if (has3) y[row0 + 3] += acc3;
    }
}

/*
 * Fused RMSNorm (staged in 4 KB threadgroup SRAM) + Q/K/V projection in ONE dispatch.
 * Eliminates attn rmsnorm dispatch + GPU pipeline drain AND serves xn from SRAM.
 */
struct qkv_rms_params {
    uint q_dim;
    uint kv_dim;
    uint nblocks;
    uint kv_dst_off;
    float eps;
};

kernel void matvec_qkv_rms_q8_0_f32_kernel(
    device float *q                      [[buffer(0)]],
    device float *k_cache                [[buffer(1)]],
    device float *v_cache                [[buffer(2)]],
    device const block_q8_0 *Wq          [[buffer(3)]],
    device const block_q8_0 *Wk          [[buffer(4)]],
    device const block_q8_0 *Wv          [[buffer(5)]],
    device const float *x                [[buffer(6)]],
    device const float *norm_w           [[buffer(7)]],
    constant qkv_rms_params &p           [[buffer(8)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg_per_tg                       [[simdgroups_per_threadgroup]],
    uint tg_size                         [[threads_per_threadgroup]])
{
    uint row0 = (tg_id * sg_per_tg + sg_id) * 4;
    uint total = p.q_dim + 2 * p.kv_dim;

    /* Fused RMSNorm -> stage normalized x as half4 in 2 KB threadgroup SRAM */
    threadgroup float4 xn4[256];
    threadgroup float s_ss[4];

    uint n4 = p.nblocks * 8;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *nw4 = (device const float4 *)norm_w;

    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 v = x4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) s_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float tot = simd_sum((lane < sg_per_tg) ? s_ss[lane] : 0.0f);
        if (lane == 0) s_ss[0] = rsqrt(tot / float(n4 * 4) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = s_ss[0];
    for (uint i = tid; i < n4; i += tg_size) {
        xn4[i] = x4[i] * scale * nw4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row0 >= total) return;

    device const block_q8_0 *W;
    device float *out;
    uint r;
    if (row0 < p.q_dim) {
        W = Wq; out = q; r = row0;
    } else if (row0 < p.q_dim + p.kv_dim) {
        W = Wk; out = k_cache + p.kv_dst_off; r = row0 - p.q_dim;
    } else {
        W = Wv; out = v_cache + p.kv_dst_off; r = row0 - p.q_dim - p.kv_dim;
    }

    uint nblocks = p.nblocks;
    device const block_q8_0 *w0 = W + (size_t)r * nblocks;
    device const block_q8_0 *w1 = W + (size_t)(r + 1) * nblocks;
    device const block_q8_0 *w2 = W + (size_t)(r + 2) * nblocks;
    device const block_q8_0 *w3 = W + (size_t)(r + 3) * nblocks;

    uint ib = lane >> 2;
    uint iq = lane & 3u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = ib; b < nblocks; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = xn4[xi];
        float4 x1 = xn4[xi + 1];
        acc0 += q8_quarter_dot(w0[b], iq, x0, x1);
        acc1 += q8_quarter_dot(w1[b], iq, x0, x1);
        acc2 += q8_quarter_dot(w2[b], iq, x0, x1);
        acc3 += q8_quarter_dot(w3[b], iq, x0, x1);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0) {
        out[r]     = acc0;
        out[r + 1] = acc1;
        out[r + 2] = acc2;
        out[r + 3] = acc3;
    }
}

/*
 * Fused RMSNorm (in SRAM) + FFN gate + up + SwiGLU in ONE dispatch!
 */
struct matvec_rms_params {
    uint rows;
    uint nblocks;
    float eps;
};

kernel void matvec_swiglu_rms_q8_0_f32_kernel(
    device float *out                    [[buffer(0)]],
    device const block_q8_0 *Wgate       [[buffer(1)]],
    device const block_q8_0 *Wup         [[buffer(2)]],
    device const float *x                [[buffer(3)]],
    device const float *norm_w           [[buffer(4)]],
    constant matvec_rms_params &p        [[buffer(5)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg_per_tg                       [[simdgroups_per_threadgroup]],
    uint tg_size                         [[threads_per_threadgroup]])
{
    uint row0 = (tg_id * sg_per_tg + sg_id) * 2;

    threadgroup float4 xn4[256];
    threadgroup float s_ss[4];

    uint n4 = p.nblocks * 8;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *nw4 = (device const float4 *)norm_w;

    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 v = x4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) s_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float tot = simd_sum((lane < sg_per_tg) ? s_ss[lane] : 0.0f);
        if (lane == 0) s_ss[0] = rsqrt(tot / float(n4 * 4) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = s_ss[0];
    for (uint i = tid; i < n4; i += tg_size) {
        xn4[i] = x4[i] * scale * nw4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row0 >= p.rows) return;

    uint nblocks = p.nblocks;
    bool has1 = (row0 + 1) < p.rows;

    device const block_q8_0 *wg0 = Wgate + (size_t)row0 * nblocks;
    device const block_q8_0 *wg1 = has1 ? (Wgate + (size_t)(row0 + 1) * nblocks) : wg0;
    device const block_q8_0 *wu0 = Wup   + (size_t)row0 * nblocks;
    device const block_q8_0 *wu1 = has1 ? (Wup   + (size_t)(row0 + 1) * nblocks) : wu0;

    uint ib = lane >> 2;
    uint iq = lane & 3u;

    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint b = ib; b < nblocks; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = xn4[xi];
        float4 x1 = xn4[xi + 1];
        g0 += q8_quarter_dot(wg0[b], iq, x0, x1);
        u0 += q8_quarter_dot(wu0[b], iq, x0, x1);
        if (has1) {
            g1 += q8_quarter_dot(wg1[b], iq, x0, x1);
            u1 += q8_quarter_dot(wu1[b], iq, x0, x1);
        }
    }

    g0 = simd_sum(g0);
    u0 = simd_sum(u0);
    g1 = simd_sum(g1);
    u1 = simd_sum(u1);

    if (lane == 0) {
        out[row0] = (g0 / (1.0f + exp(-g0))) * u0;
        if (has1) out[row0 + 1] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

/* Fused final RMSNorm + LM Head matvec */
kernel void matvec_rms_q8_0_f32_kernel(
    device float *y                      [[buffer(0)]],
    device const block_q8_0 *W           [[buffer(1)]],
    device const float *x                [[buffer(2)]],
    device const float *norm_w           [[buffer(3)]],
    constant matvec_rms_params &p        [[buffer(4)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg_per_tg                       [[simdgroups_per_threadgroup]],
    uint tg_size                         [[threads_per_threadgroup]])
{
    uint row0 = (tg_id * sg_per_tg + sg_id) * 4;

    threadgroup float4 xn4[256];
    threadgroup float s_ss[4];

    uint n4 = p.nblocks * 8;
    device const float4 *x4 = (device const float4 *)x;
    device const float4 *nw4 = (device const float4 *)norm_w;

    float ss = 0.0f;
    for (uint i = tid; i < n4; i += tg_size) {
        float4 v = x4[i];
        ss += dot(v, v);
    }
    ss = simd_sum(ss);
    if (lane == 0) s_ss[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        float tot = simd_sum((lane < sg_per_tg) ? s_ss[lane] : 0.0f);
        if (lane == 0) s_ss[0] = rsqrt(tot / float(n4 * 4) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = s_ss[0];
    for (uint i = tid; i < n4; i += tg_size) {
        xn4[i] = x4[i] * scale * nw4[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (row0 >= p.rows) return;

    uint nblocks = p.nblocks;
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;

    device const block_q8_0 *w0 = W + (size_t)row0 * nblocks;
    device const block_q8_0 *w1 = has1 ? (W + (size_t)(row0 + 1) * nblocks) : w0;
    device const block_q8_0 *w2 = has2 ? (W + (size_t)(row0 + 2) * nblocks) : w0;
    device const block_q8_0 *w3 = has3 ? (W + (size_t)(row0 + 3) * nblocks) : w0;

    uint ib = lane >> 2;
    uint iq = lane & 3u;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint b = ib; b < nblocks; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = xn4[xi];
        float4 x1 = xn4[xi + 1];
        acc0 += q8_quarter_dot(w0[b], iq, x0, x1);
        if (has1) acc1 += q8_quarter_dot(w1[b], iq, x0, x1);
        if (has2) acc2 += q8_quarter_dot(w2[b], iq, x0, x1);
        if (has3) acc3 += q8_quarter_dot(w3[b], iq, x0, x1);
    }

    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    acc2 = simd_sum(acc2);
    acc3 = simd_sum(acc3);

    if (lane == 0) {
        y[row0] = acc0;
        if (has1) y[row0 + 1] = acc1;
        if (has2) y[row0 + 2] = acc2;
        if (has3) y[row0 + 3] = acc3;
    }
}

/*
 * Single-threadgroup RMSNorm (256 threads = 8 simdgroups).
 */
kernel void rmsnorm_f32_kernel(
    device float *out                    [[buffer(0)]],
    device const float *x                [[buffer(1)]],
    device const float *weight           [[buffer(2)]],
    constant rmsnorm_params &p           [[buffer(3)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint tg_size                         [[threads_per_threadgroup]])
{
    threadgroup float partial[32];

    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += tg_size) {
        float v = x[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        uint n_sg = (tg_size + 31) / 32;
        float val = (lane < n_sg) ? partial[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0) partial[0] = rsqrt(total / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = partial[0];
    for (uint i = tid; i < p.n; i += tg_size) {
        out[i] = x[i] * scale * weight[i];
    }
}

struct embed_params {
    uint token_id;
    uint n_embd;
};

kernel void embed_q8_0_kernel(
    device float *out                    [[buffer(0)]],
    device const block_q8_0 *embd        [[buffer(1)]],
    constant embed_params &p             [[buffer(2)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= p.n_embd) return;
    uint nblocks = p.n_embd / 32;
    uint b = tid / 32;
    uint j = tid & 31;
    device const block_q8_0 &blk = embd[(size_t)p.token_id * nblocks + b];
    out[tid] = float(blk.qs[j]) * float(blk.d);
}

struct qk_both_params {
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos;
    float theta;
    float eps;
    uint has_q_norm;
    uint has_k_norm;
    uint k_offset;
};

/* Fused Q + K per-head RMSNorm + NeoX RoPE in ONE dispatch (24 threadgroups). */
kernel void qk_norm_rope_both_kernel(
    device float *q                      [[buffer(0)]],
    device float *k_cache                [[buffer(1)]],
    device const float *q_norm_w         [[buffer(2)]],
    device const float *k_norm_w         [[buffer(3)]],
    constant qk_both_params &p           [[buffer(4)]],
    uint h                               [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8];
    threadgroup float hbuf[256];

    bool is_q = (h < p.n_q_heads);
    device float *head = is_q
        ? (q + (size_t)h * p.head_dim)
        : (k_cache + p.k_offset + (size_t)(h - p.n_q_heads) * p.head_dim);
    device const float *nw = is_q ? q_norm_w : k_norm_w;
    bool has_norm = is_q ? (p.has_q_norm != 0u) : (p.has_k_norm != 0u);

    float val = head[tid];
    if (has_norm) {
        float ss = simd_sum(val * val);
        if (lane == 0) partial[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            uint n_sg = (p.head_dim + 31) / 32;
            float tot = simd_sum((lane < n_sg) ? partial[lane] : 0.0f);
            if (lane == 0) partial[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        val = val * partial[0] * nw[tid];
    }

    hbuf[tid] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint half_d = p.head_dim / 2;
    if (tid < half_d) {
        float freq = pow(p.theta, -2.0f * float(tid) / float(p.head_dim));
        float ang = float(p.pos) * freq;
        float c = cos(ang);
        float s = sin(ang);
        float v0 = hbuf[tid];
        float v1 = hbuf[tid + half_d];
        head[tid]          = v0 * c - v1 * s;
        head[tid + half_d] = v0 * s + v1 * c;
    }
}

/* Fast GPU argmax over vocab_size logits -> writes single int32_t winning token */
kernel void argmax_f32_kernel(
    device int *out_id                   [[buffer(0)]],
    device const float *logits           [[buffer(1)]],
    constant uint &n                     [[buffer(2)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint tg_size                         [[threads_per_threadgroup]])
{
    threadgroup float s_val[32];
    threadgroup int   s_idx[32];

    float best_v = -INFINITY;
    int   best_i = 0;
    for (uint i = tid; i < n; i += tg_size) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = (int)i; }
    }

    float sg_max = simd_max(best_v);
    int cand = (best_v == sg_max) ? best_i : 0x7fffffff;
    int sg_idx = simd_min(cand);
    if (lane == 0) {
        s_val[sg_id] = sg_max;
        s_idx[sg_id] = sg_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        uint n_sg = (tg_size + 31) / 32;
        float v = (lane < n_sg) ? s_val[lane] : -INFINITY;
        int idx = (lane < n_sg) ? s_idx[lane] : 0x7fffffff;
        float gmax = simd_max(v);
        int gidx = simd_min((v == gmax) ? idx : 0x7fffffff);
        if (lane == 0) out_id[0] = gidx;
    }
}

struct gqa_params {
    uint head_dim;
    uint kv_dim;
    uint kv_mul;
    uint pos;
    uint layer_offset;
    float scale;
};

/* Online FlashAttention GQA (one threadgroup per query head, threads == head_dim). */
kernel void gqa_attention_kernel(
    device float *attn_out               [[buffer(0)]],
    device const float *q                [[buffer(1)]],
    device const float *k_cache          [[buffer(2)]],
    device const float *v_cache          [[buffer(3)]],
    constant gqa_params &p               [[buffer(4)]],
    uint h                               [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8];
    uint kvh = h / p.kv_mul;
    uint k_head_off = p.layer_offset + kvh * p.head_dim;

    float qd = q[(size_t)h * p.head_dim + tid];
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    uint n_sg = (p.head_dim + 31) / 32;

    for (uint t = 0; t <= p.pos; t++) {
        uint idx = k_head_off + t * p.kv_dim + tid;
        float dot = simd_sum(qd * k_cache[idx]);
        if (lane == 0) partial[sg_id] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_id == 0) {
            float total = simd_sum((lane < n_sg) ? partial[lane] : 0.0f);
            if (lane == 0) partial[0] = total * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float score = partial[0];
        float m_new = max(m, score);
        float alpha = exp(m - m_new);
        float w = exp(score - m_new);
        l = l * alpha + w;
        acc = acc * alpha + w * v_cache[idx];
        m = m_new;
    }

    attn_out[(size_t)h * p.head_dim + tid] = acc / l;
}
