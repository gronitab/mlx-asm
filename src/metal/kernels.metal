#include <metal_stdlib>
using namespace metal;

struct block_q8_0 {
    float d;
    char4 qs[8]; /* 32 int8 weights, 4-byte aligned -> 36 bytes total */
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
 * Each 32-thread simdgroup computes 4 consecutive rows while reading x once.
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
    if (row0 >= p.rows) {
        return;
    }

    uint cols = p.cols;
    uint cols4 = cols / 4;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;

    if ((cols & 3u) == 0u) {
        device const float4 *x4 = (device const float4 *)x;
        device const float4 *w0 = (device const float4 *)(W + (size_t)row0 * cols);
        device const float4 *w1 = has1 ? (device const float4 *)(W + (size_t)(row0 + 1) * cols) : w0;
        device const float4 *w2 = has2 ? (device const float4 *)(W + (size_t)(row0 + 2) * cols) : w0;
        device const float4 *w3 = has3 ? (device const float4 *)(W + (size_t)(row0 + 3) * cols) : w0;

        float4 s0 = float4(0.0f);
        float4 s1 = float4(0.0f);
        float4 s2 = float4(0.0f);
        float4 s3 = float4(0.0f);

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

static inline int dot_q8_block(thread const char4 *w, thread const char4 *x)
{
    int sum = 0;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int4 wi = int4(w[i]);
        int4 xi = int4(x[i]);
        sum += wi.x * xi.x + wi.y * xi.y + wi.z * xi.z + wi.w * xi.w;
    }
    return sum;
}

/*
 * 4-row-per-simdgroup Q8_0 quantized matvec.
 * Each lane loads one x block (32 int8s) and reuses it across 4 rows of W.
 */
kernel void matvec_q8_0_kernel(
    device float *y                      [[buffer(0)]],
    device const block_q8_0 *W           [[buffer(1)]],
    device const block_q8_0 *x           [[buffer(2)]],
    constant matvec_params &p            [[buffer(3)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]],
    uint sg_per_tg                       [[simdgroups_per_threadgroup]])
{
    uint row0 = (tg_id * sg_per_tg + sg_id) * 4;
    if (row0 >= p.rows) {
        return;
    }

    uint nblocks = p.cols;
    bool has1 = (row0 + 1) < p.rows;
    bool has2 = (row0 + 2) < p.rows;
    bool has3 = (row0 + 3) < p.rows;

    device const block_q8_0 *w0 = W + (size_t)row0 * nblocks;
    device const block_q8_0 *w1 = has1 ? (W + (size_t)(row0 + 1) * nblocks) : w0;
    device const block_q8_0 *w2 = has2 ? (W + (size_t)(row0 + 2) * nblocks) : w0;
    device const block_q8_0 *w3 = has3 ? (W + (size_t)(row0 + 3) * nblocks) : w0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint b = lane; b < nblocks; b += 32) {
        float dx = x[b].d;
        char4 xq[8];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            xq[i] = x[b].qs[i];
        }

        {
            char4 wq[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) wq[i] = w0[b].qs[i];
            acc0 = fma(float(dot_q8_block(wq, xq)), w0[b].d * dx, acc0);
        }
        if (has1) {
            char4 wq[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) wq[i] = w1[b].qs[i];
            acc1 = fma(float(dot_q8_block(wq, xq)), w1[b].d * dx, acc1);
        }
        if (has2) {
            char4 wq[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) wq[i] = w2[b].qs[i];
            acc2 = fma(float(dot_q8_block(wq, xq)), w2[b].d * dx, acc2);
        }
        if (has3) {
            char4 wq[8];
            #pragma unroll
            for (int i = 0; i < 8; i++) wq[i] = w3[b].qs[i];
            acc3 = fma(float(dot_q8_block(wq, xq)), w3[b].d * dx, acc3);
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
    if (lane == 0) {
        partial[sg_id] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_id == 0) {
        uint n_sg = (tg_size + 31) / 32;
        float val = (lane < n_sg) ? partial[lane] : 0.0f;
        float total = simd_sum(val);
        if (lane == 0) {
            partial[0] = rsqrt(total / float(p.n) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = partial[0];
    for (uint i = tid; i < p.n; i += tg_size) {
        out[i] = x[i] * scale * weight[i];
    }
}

/* ==================== End-to-End Model Kernels ==================== */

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
    device const char *qs = (device const char *)blk.qs;
    out[tid] = float(qs[j]) * blk.d;
}

kernel void quantize_q8_0_kernel(
    device block_q8_0 *dst               [[buffer(0)]],
    device const float *src              [[buffer(1)]],
    constant uint &nblocks               [[buffer(2)]],
    uint tg_id                           [[threadgroup_position_in_grid]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    if (tg_id >= nblocks) return;
    float v = src[tg_id * 32 + lane];
    float amax = simd_max(fabs(v));
    float d = amax / 127.0f;
    float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    int q = clamp(int(rint(v * id)), -127, 127);
    if (lane == 0) {
        dst[tg_id].d = d;
    }
    device char *qs = (device char *)dst[tg_id].qs;
    qs[lane] = char(q);
}

struct qk_norm_rope_params {
    uint head_dim;
    uint pos;
    float theta;
    float eps;
    uint has_norm;
};

/* One threadgroup per head, threads_per_threadgroup == head_dim (e.g. 128). */
kernel void qk_norm_rope_kernel(
    device float *vec                    [[buffer(0)]],
    device const float *norm_w           [[buffer(1)]],
    constant qk_norm_rope_params &p      [[buffer(2)]],
    uint h                               [[threadgroup_position_in_grid]],
    uint tid                             [[thread_index_in_threadgroup]],
    uint sg_id                           [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8];
    threadgroup float hbuf[256];

    device float *head = vec + (size_t)h * p.head_dim;
    float val = head[tid];

    if (p.has_norm != 0u) {
        float ss = simd_sum(val * val);
        if (lane == 0) partial[sg_id] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_id == 0) {
            uint n_sg = (p.head_dim + 31) / 32;
            float tot = simd_sum((lane < n_sg) ? partial[lane] : 0.0f);
            if (lane == 0) partial[0] = rsqrt(tot / float(p.head_dim) + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        val = val * partial[0] * norm_w[tid];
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

struct kv_copy_params {
    uint kv_dim;
    uint dst_offset;
};

kernel void kv_copy_kernel(
    device float *k_cache                [[buffer(0)]],
    device float *v_cache                [[buffer(1)]],
    device const float *k                [[buffer(2)]],
    device const float *v                [[buffer(3)]],
    constant kv_copy_params &p           [[buffer(4)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= p.kv_dim) return;
    k_cache[p.dst_offset + tid] = k[tid];
    v_cache[p.dst_offset + tid] = v[tid];
}

struct gqa_params {
    uint head_dim;
    uint kv_dim;
    uint kv_mul;
    uint pos;
    uint layer_offset;
    float scale;
};

/* One threadgroup per query head; threads_per_threadgroup == head_dim (128).
   Uses online FlashAttention reduction across t = 0..pos (zero score buffer). */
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

kernel void residual_add_kernel(
    device float *x                      [[buffer(0)]],
    device const float *tmp              [[buffer(1)]],
    constant uint &n                     [[buffer(2)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= n) return;
    x[tid] += tmp[tid];
}

kernel void silu_mul_kernel(
    device float *gate                   [[buffer(0)]],
    device const float *up               [[buffer(1)]],
    constant uint &n                     [[buffer(2)]],
    uint tid                             [[thread_position_in_grid]])
{
    if (tid >= n) return;
    float g = gate[tid];
    gate[tid] = (g / (1.0f + exp(-g))) * up[tid];
}
