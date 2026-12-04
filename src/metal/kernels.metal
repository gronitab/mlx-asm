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

/* GPU-autonomous embed: reads token ID directly from argmax_out[0] for zero-sync pipelining! */
kernel void embed_q8_0_indirect_kernel(
    device float *out                    [[buffer(0)]],
    device const block_q8_0 *embd        [[buffer(1)]],
    device const int *tok_buf            [[buffer(2)]],
    constant uint &n_embd                [[buffer(3)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= n_embd) return;
    uint token_id = (uint)tok_buf[0];
    uint nblocks = n_embd / 32;
    uint b = tid / 32;
    uint j = tid & 31;
    device const block_q8_0 &blk = embd[(size_t)token_id * nblocks + b];
    out[tid] = float(blk.qs[j]) * float(blk.d);
}

/* Fast GPU argmax over vocab_size logits -> writes out_id[0] AND appends to history[step] */
struct argmax_params {
    uint n;
    uint hist_idx;
};

kernel void argmax_f32_kernel(
    device int *out_id                   [[buffer(0)]],
    device int *hist_out                 [[buffer(1)]],
    device const float *logits           [[buffer(2)]],
    constant argmax_params &p            [[buffer(3)]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint tg_size                         [[threads_per_threadgroup]])
{
    threadgroup float s_val[32];
    threadgroup int   s_idx[32];

    float best_v = -INFINITY;
    int   best_i = 0;
    for (uint i = tid; i < p.n; i += tg_size) {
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
        if (lane == 0) {
            out_id[0] = gidx;
            hist_out[p.hist_idx] = gidx;
        }
    }
}

/* ==================== Batched Prompt Prefill (simdgroup_float8x8 GEMM) ==================== */

struct mm_sg_params {
    uint M;          /* output rows */
    uint B;          /* batch tokens */
    uint nblocks;    /* K / 32 */
    uint y_stride;   /* stride between tokens in Y (in floats) */
    uint y_offset;   /* base float offset in Y (for k_cache / v_cache) */
    uint add_res;    /* 1 to accumulate into Y, 0 to overwrite */
};

/*
 * 32x32 hardware simdgroup_float8x8 Q8_0 x F32 GEMM.
 * Grid: (ceil(M/32), ceil(B/32), 1), Threadgroup: (128, 1, 1) = 4 simdgroups.
 * Streams each 34-byte Q8_0 weight block ONCE across up to 32 prompt tokens!
 */
kernel void matmul_q8_0_f32_sg_kernel(
    device float *Y                      [[buffer(0)]],
    device const block_q8_0 *W           [[buffer(1)]],
    device const float *X                [[buffer(2)]],
    constant mm_sg_params &p             [[buffer(3)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tg_id.x * 32;
    uint t0 = tg_id.y * 32;
    uint K  = p.nblocks * 32;

    threadgroup float sW[32][32];
    threadgroup float sX[32][32];

    simdgroup_float8x8 acc[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    uint r_loc = tid >> 2;         /* 0..31 */
    uint q_loc = tid & 3u;         /* 0..3 (8 elements per thread) */
    uint k_off = q_loc * 8;

    for (uint b = 0; b < p.nblocks; b++) {
        /* Cooperatively dequantize 32x32 tile of W */
        if (r0 + r_loc < p.M) {
            device const block_q8_0 &blk = W[(size_t)(r0 + r_loc) * p.nblocks + b];
            float d = float(blk.d);
            device const short *qs = (device const short *)(blk.qs + k_off);
            char2 c0 = as_type<char2>(qs[0]);
            char2 c1 = as_type<char2>(qs[1]);
            char2 c2 = as_type<char2>(qs[2]);
            char2 c3 = as_type<char2>(qs[3]);
            sW[r_loc][k_off + 0] = float(c0.x) * d;
            sW[r_loc][k_off + 1] = float(c0.y) * d;
            sW[r_loc][k_off + 2] = float(c1.x) * d;
            sW[r_loc][k_off + 3] = float(c1.y) * d;
            sW[r_loc][k_off + 4] = float(c2.x) * d;
            sW[r_loc][k_off + 5] = float(c2.y) * d;
            sW[r_loc][k_off + 6] = float(c3.x) * d;
            sW[r_loc][k_off + 7] = float(c3.y) * d;
        } else {
            #pragma unroll
            for (uint j = 0; j < 8; j++) sW[r_loc][k_off + j] = 0.0f;
        }

        /* Cooperatively load & transpose 32x32 tile of X: sX[k][t] = X[t0 + t, b*32 + k] */
        if (t0 + r_loc < p.B) {
            device const float *xp = X + (size_t)(t0 + r_loc) * K + b * 32 + k_off;
            #pragma unroll
            for (uint j = 0; j < 8; j++) sX[k_off + j][r_loc] = xp[j];
        } else {
            #pragma unroll
            for (uint j = 0; j < 8; j++) sX[k_off + j][r_loc] = 0.0f;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 4 x (8x8) matrix multiply-accumulate along K=32 */
        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_float8x8 a;
            simdgroup_load(a, &sW[sg_id * 8][kk], 32);
            #pragma unroll
            for (uint tj = 0; tj < 4; tj++) {
                simdgroup_float8x8 bmat;
                simdgroup_load(bmat, &sX[kk][tj * 8], 32);
                simdgroup_multiply_accumulate(acc[tj], a, bmat, acc[tj]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Stage output tile into sW and scatter to Y */
    #pragma unroll
    for (uint tj = 0; tj < 4; tj++) {
        simdgroup_store(acc[tj], &sW[sg_id * 8][tj * 8], 32);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r0 + r_loc < p.M) {
        for (uint j = 0; j < 8; j++) {
            uint t_loc = k_off + j;
            if (t0 + t_loc < p.B) {
                float val = sW[r_loc][t_loc];
                uint idx = p.y_offset + (t0 + t_loc) * p.y_stride + (r0 + r_loc);
                if (p.add_res != 0u) Y[idx] += val;
                else                 Y[idx]  = val;
            }
        }
    }
}

struct embed_batch_params {
    uint B;
    uint n_embd;
};

kernel void embed_q8_0_batch_kernel(
    device float *out                    [[buffer(0)]],
    device const block_q8_0 *embd        [[buffer(1)]],
    device const int *tokens             [[buffer(2)]],
    constant embed_batch_params &p       [[buffer(3)]],
    uint2 gid                            [[thread_position_in_grid]])
{
    uint d = gid.x;
    uint t = gid.y;
    if (d >= p.n_embd || t >= p.B) return;
    uint nblocks = p.n_embd / 32;
    uint b = d / 32;
    uint j = d & 31;
    uint tok = (uint)tokens[t];
    device const block_q8_0 &blk = embd[(size_t)tok * nblocks + b];
    out[(size_t)t * p.n_embd + d] = float(blk.qs[j]) * float(blk.d);
}

kernel void rmsnorm_f32_batch_kernel(
    device float *out                    [[buffer(0)]],
    device const float *x                [[buffer(1)]],
    device const float *weight           [[buffer(2)]],
    constant rmsnorm_params &p           [[buffer(3)]],
    uint t                               [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint tg_size                         [[threads_per_threadgroup]])
{
    threadgroup float partial[32];
    device const float *xt = x + (size_t)t * p.n;
    device float *ot = out + (size_t)t * p.n;

    float ss = 0.0f;
    for (uint i = tid; i < p.n; i += tg_size) {
        float v = xt[i];
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) partial[sg_id] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        uint n_sg = (tg_size + 31) / 32;
        float total = simd_sum((lane < n_sg) ? partial[lane] : 0.0f);
        if (lane == 0) partial[0] = rsqrt(total / float(p.n) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = partial[0];
    for (uint i = tid; i < p.n; i += tg_size) {
        ot[i] = xt[i] * scale * weight[i];
    }
}

struct qk_batch_params {
    uint n_q_heads;
    uint n_kv_heads;
    uint head_dim;
    uint pos0;
    uint q_dim;
    uint kv_dim;
    float theta;
    float eps;
    uint has_q_norm;
    uint has_k_norm;
    uint k_base_offset;
};

/* Grid: (n_q_heads + n_kv_heads, B, 1), TG: (head_dim, 1, 1) */
kernel void qk_norm_rope_both_batch_kernel(
    device float *q                      [[buffer(0)]],
    device float *k_cache                [[buffer(1)]],
    device const float *q_norm_w         [[buffer(2)]],
    device const float *k_norm_w         [[buffer(3)]],
    constant qk_batch_params &p          [[buffer(4)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8];
    threadgroup float hbuf[256];

    uint h = tg_id.x;
    uint b = tg_id.y;
    uint pos = p.pos0 + b;
    bool is_q = (h < p.n_q_heads);

    device float *head = is_q
        ? (q + (size_t)b * p.q_dim + (size_t)h * p.head_dim)
        : (k_cache + p.k_base_offset + (size_t)b * p.kv_dim + (size_t)(h - p.n_q_heads) * p.head_dim);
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
        float ang = float(pos) * freq;
        float c = cos(ang);
        float s = sin(ang);
        float v0 = hbuf[tid];
        float v1 = hbuf[tid + half_d];
        head[tid]          = v0 * c - v1 * s;
        head[tid + half_d] = v0 * s + v1 * c;
    }
}

struct gqa_batch_params {
    uint head_dim;
    uint q_dim;
    uint kv_dim;
    uint kv_mul;
    uint pos0;
    uint layer_offset;
    float scale;
};

/* Grid: (n_heads, B, 1), TG: (head_dim, 1, 1) — causal online FlashAttention */
kernel void gqa_attention_batch_kernel(
    device float *attn_out               [[buffer(0)]],
    device const float *q                [[buffer(1)]],
    device const float *k_cache          [[buffer(2)]],
    device const float *v_cache          [[buffer(3)]],
    constant gqa_batch_params &p         [[buffer(4)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8];
    uint h = tg_id.x;
    uint b = tg_id.y;
    uint pos = p.pos0 + b;
    uint kvh = h / p.kv_mul;
    uint k_head_off = p.layer_offset + kvh * p.head_dim;

    float qd = q[(size_t)b * p.q_dim + (size_t)h * p.head_dim + tid];
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    uint n_sg = (p.head_dim + 31) / 32;

    for (uint t = 0; t <= pos; t++) {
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

    attn_out[(size_t)b * p.q_dim + (size_t)h * p.head_dim + tid] = acc / l;
}

kernel void silu_mul_batch_kernel(
    device float *gate                   [[buffer(0)]],
    device const float *up               [[buffer(1)]],
    constant uint &total                 [[buffer(2)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= total) return;
    float g = gate[tid];
    gate[tid] = (g / (1.0f + exp(-g))) * up[tid];
}

/* ==================== 2-Stage Split-KV FlashDecoding (Long-Context Decode) ==================== */

struct flash_dec_params {
    uint head_dim;
    uint kv_dim;
    uint kv_mul;
    uint pos;
    uint layer_offset;
    uint n_splits;
    float scale;
};

/*
 * Stage 1: Grid = (n_heads, n_splits, 1) -> e.g. 16 x 16 = 256 threadgroups!
 * Saturates all GPU cores on M5 (10 cores) & M3 Ultra (60 cores) at long context.
 */
kernel void flash_decode_stage1_kernel(
    device float *partial_acc            [[buffer(0)]],
    device float *partial_ml             [[buffer(1)]],
    device const float *q                [[buffer(2)]],
    device const float *k_cache          [[buffer(3)]],
    device const float *v_cache          [[buffer(4)]],
    constant flash_dec_params &p         [[buffer(5)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8];
    uint h = tg_id.x;
    uint s = tg_id.y;
    uint slot = h * p.n_splits + s;

    uint seq_len = p.pos + 1;
    uint chunk = (seq_len + p.n_splits - 1) / p.n_splits;
    uint t_start = s * chunk;
    uint t_end = min(t_start + chunk, seq_len);

    if (t_start >= t_end) {
        partial_acc[(size_t)slot * p.head_dim + tid] = 0.0f;
        if (tid == 0) {
            partial_ml[slot * 2 + 0] = -INFINITY;
            partial_ml[slot * 2 + 1] = 0.0f;
        }
        return;
    }

    uint kvh = h / p.kv_mul;
    uint k_head_off = p.layer_offset + kvh * p.head_dim;
    float qd = q[(size_t)h * p.head_dim + tid];

    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    uint n_sg = (p.head_dim + 31) / 32;

    for (uint t = t_start; t < t_end; t++) {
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

    partial_acc[(size_t)slot * p.head_dim + tid] = acc;
    if (tid == 0) {
        partial_ml[slot * 2 + 0] = m;
        partial_ml[slot * 2 + 1] = l;
    }
}

/*
 * Stage 2: Grid = (n_heads, 1, 1), TG = (head_dim, 1, 1), ZERO threadgroup barriers!
 */
kernel void flash_decode_reduce_kernel(
    device float *attn_out               [[buffer(0)]],
    device const float *partial_acc      [[buffer(1)]],
    device const float *partial_ml       [[buffer(2)]],
    constant flash_dec_params &p         [[buffer(3)]],
    uint h                               [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]])
{
    uint base = h * p.n_splits;
    float m_global = -INFINITY;
    for (uint s = 0; s < p.n_splits; s++) {
        float ms = partial_ml[(base + s) * 2 + 0];
        if (ms > m_global) m_global = ms;
    }

    float l_tot = 0.0f;
    float acc_tot = 0.0f;
    for (uint s = 0; s < p.n_splits; s++) {
        float ms = partial_ml[(base + s) * 2 + 0];
        float ls = partial_ml[(base + s) * 2 + 1];
        if (ls > 0.0f) {
            float w = exp(ms - m_global);
            l_tot += w * ls;
            acc_tot += w * partial_acc[(size_t)(base + s) * p.head_dim + tid];
        }
    }

    attn_out[(size_t)h * p.head_dim + tid] = acc_tot / l_tot;
}

/*
 * High-throughput 64x64 Q8_0 GEMM using simdgroup_half8x8 inputs -> simdgroup_float8x8 accumulators.
 * Grid: (ceil(M/64), ceil(B/64), 1), Threadgroup: (256, 1, 1) = 8 simdgroups (2x4 layout).
 * Each simdgroup computes a 32x16 output sub-tile (4x2 = 8 float8x8 accumulators).
 * Streams each 34-byte Q8_0 weight block ONCE across 64 prompt tokens!
 */
kernel void matmul_q8_0_h64_sg_kernel(
    device float *Y                      [[buffer(0)]],
    device const block_q8_0 *W           [[buffer(1)]],
    device const float *X                [[buffer(2)]],
    constant mm_sg_params &p             [[buffer(3)]],
    uint2 tg_id                          [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]])
{
    uint r0 = tg_id.x * 64;
    uint t0 = tg_id.y * 64;
    uint K  = p.nblocks * 32;

    /* 64x32 half tiles = 4 KB each (8 KB total SRAM, high occupancy!) */
    threadgroup half sW[64][32];
    threadgroup half sX[32][64];

    /* 8 simdgroups arranged as 2 along M (32 rows each) x 4 along B (16 tokens each) */
    uint sg_m = sg_id >> 2;        /* 0..1 -> rows sg_m*32 .. +31 */
    uint sg_n = sg_id & 3u;        /* 0..3 -> toks sg_n*16 .. +15 */

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    /* 256 threads cooperatively load 64x32 sW (8 elems/thread) and 32x64 sX (8 elems/thread) */
    uint row_loc = tid >> 2;       /* 0..63 */
    uint q_loc   = tid & 3u;       /* 0..3 */
    uint k_off   = q_loc * 8;

    for (uint b = 0; b < p.nblocks; b++) {
        if (r0 + row_loc < p.M) {
            device const block_q8_0 &blk = W[(size_t)(r0 + row_loc) * p.nblocks + b];
            half d = blk.d;
            device const short *qs = (device const short *)(blk.qs + k_off);
            char2 c0 = as_type<char2>(qs[0]);
            char2 c1 = as_type<char2>(qs[1]);
            char2 c2 = as_type<char2>(qs[2]);
            char2 c3 = as_type<char2>(qs[3]);
            sW[row_loc][k_off + 0] = half(c0.x) * d;
            sW[row_loc][k_off + 1] = half(c0.y) * d;
            sW[row_loc][k_off + 2] = half(c1.x) * d;
            sW[row_loc][k_off + 3] = half(c1.y) * d;
            sW[row_loc][k_off + 4] = half(c2.x) * d;
            sW[row_loc][k_off + 5] = half(c2.y) * d;
            sW[row_loc][k_off + 6] = half(c3.x) * d;
            sW[row_loc][k_off + 7] = half(c3.y) * d;
        } else {
            #pragma unroll
            for (uint j = 0; j < 8; j++) sW[row_loc][k_off + j] = half(0.0h);
        }

        if (t0 + row_loc < p.B) {
            device const float *xp = X + (size_t)(t0 + row_loc) * K + b * 32 + k_off;
            #pragma unroll
            for (uint j = 0; j < 8; j++) sX[k_off + j][row_loc] = half(xp[j]);
        } else {
            #pragma unroll
            for (uint j = 0; j < 8; j++) sX[k_off + j][row_loc] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_half8x8 a[4], bmat[2];
            #pragma unroll
            for (int i = 0; i < 4; i++) simdgroup_load(a[i], &sW[sg_m * 32 + i * 8][kk], 32);
            #pragma unroll
            for (int j = 0; j < 2; j++) simdgroup_load(bmat[j], &sX[kk][sg_n * 16 + j * 8], 64);
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], bmat[j], acc[i][j]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    /* Stage 64x64 float outputs in 2 passes through a 32x64 float staging buffer (reusing 8 KB) */
    threadgroup float sOut[32][64];
    for (uint pass = 0; pass < 2; pass++) {
        if (sg_m == pass) {
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                #pragma unroll
                for (int j = 0; j < 2; j++) {
                    simdgroup_store(acc[i][j], &sOut[i * 8][sg_n * 16 + j * 8], 64);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 256 threads write 32x64 = 2048 floats (8 floats/thread) */
        uint lr = tid >> 3;        /* 0..31 */
        uint lc = (tid & 7u) * 8;  /* 0,8,16..56 */
        uint gr = r0 + pass * 32 + lr;
        if (gr < p.M) {
            for (uint j = 0; j < 8; j++) {
                uint gt = t0 + lc + j;
                if (gt < p.B) {
                    float val = sOut[lr][lc + j];
                    uint idx = p.y_offset + gt * p.y_stride + gr;
                    if (p.add_res != 0u) Y[idx] += val;
                    else                 Y[idx]  = val;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
