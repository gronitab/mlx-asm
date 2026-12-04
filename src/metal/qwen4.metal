#include <metal_stdlib>
using namespace metal;

/* Native 34-byte GGUF Q8_0 block (zero-copy directly from mmap'd shards) */
struct block_q8_0 {
    half d;
    char qs[32];
};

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

/* 1. Token embedding init -> replicate into all 4 Hyper-Connection streams */
kernel void q4_embed_init_q8(
    device const int        *tok_in  [[buffer(0)]],
    device const block_q8_0 *embd    [[buffer(1)]],
    device       float      *res_hc  [[buffer(2)]],
    uint gid                         [[thread_position_in_grid]])
{
    if (gid >= 2048) return;
    uint tok = (uint)tok_in[0];
    uint b = gid >> 5;
    uint j = gid & 31u;
    device const block_q8_0 &blk = embd[(ulong)tok * 64 + b];
    float v = float(blk.qs[j]) * float(blk.d);
    res_hc[0 * 2048 + gid] = v;
    res_hc[1 * 2048 + gid] = v;
    res_hc[2 * 2048 + gid] = v;
    res_hc[3 * 2048 + gid] = v;
}

/* 2. Per-Layer Embedding (PLE) gated dilated conv1d at layer 1 */
kernel void q4_ple_apply(
    constant     uint   &hist_pos [[buffer(0)]],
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
    const uint base = c * 2048;
    float sq_k = 0.0f, sq_q = 0.0f, sq_v = 0.0f;
    for (uint i = tid; i < 2048; i += 128) {
        float kv = key[base + i];
        float qv = res_hc[base + i];
        float vv = val[i];
        sq_k += kv * kv;
        sq_q += qv * qv;
        sq_v += vv * vv;
    }
    sq_k = simd_sum(sq_k);
    sq_q = simd_sum(sq_q);
    sq_v = simd_sum(sq_v);
    threadgroup float pk[4], pq[4], pv[4], ps[4];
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
        dot_s += (key[base + i] * inv_k * w_nk[base + i]) * (res_hc[base + i] * inv_q * w_nq[base + i]);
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
    uint s3 = hist_pos & 31u;
    uint s2 = (hist_pos - 3u) & 31u;
    uint s1 = (hist_pos - 6u) & 31u;
    uint s0 = (hist_pos - 9u) & 31u;
    for (uint i = tid; i < 2048; i += 128) {
        uint ch = base + i;
        float gated = val[i] * gate;
        float norm_x = gated * inv_g * w_nc[ch];
        ple_hist[ulong(s3) * 8192 + ch] = norm_x;
        float c0 = (hist_pos >= 9) ? ple_hist[ulong(s0) * 8192 + ch] : 0.0f;
        float c1 = (hist_pos >= 6) ? ple_hist[ulong(s1) * 8192 + ch] : 0.0f;
        float c2 = (hist_pos >= 3) ? ple_hist[ulong(s2) * 8192 + ch] : 0.0f;
        float cv = c0 * float(w_conv[ch * 4 + 0]) + c1 * float(w_conv[ch * 4 + 1]) +
                   c2 * float(w_conv[ch * 4 + 2]) + norm_x * float(w_conv[ch * 4 + 3]);
        float co = cv / (1.0f + exp(-cv));
        res_hc[ch] = res_hc[ch] + gated + co;
    }
}

/* 3a. Hyper-Connection Down (native Q8_0: 1 row per TG -> 260 TGs across 60 cores) */
kernel void q4_hc_down_q8(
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
    uint nb_c = n_embd / 32;  /* 64 blocks per stream */
    uint nb_all = nb_c * 4;   /* 256 blocks per row */
    uint c = simd;            /* 4 simdgroups = 4 streams */

    device const float4 *xc = x + c * (n_embd / 4);
    device const float4 *nc = w_norm + c * (n_embd / 4);
    device const block_q8_0 *w0 = w_down + ulong(row) * nb_all + c * nb_c;

    uint ib = lane >> 2;
    uint iq = lane & 3u;
    float sq = 0.0f, a0 = 0.0f;
    for (uint b = ib; b < nb_c; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 xv0 = xc[xi], xv1 = xc[xi + 1];
        sq += dot(xv0, xv0) + dot(xv1, xv1);
        float4 xn0 = xv0 * nc[xi], xn1 = xv1 * nc[xi + 1];
        a0 += q8_quarter_dot(w0[b], iq, xn0, xn1);
    }
    float inv = rsqrt(simd_sum(sq) / float(n_embd) + 1e-6f);
    a0 = simd_sum(a0) * inv;
    threadgroup float part[4];
    if (lane == 0) {
        part[c] = a0;
        if (row == 0) out[n_rows + c] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float v = 0.25f * (part[0] + part[1] + part[2] + part[3]);
        out[row] = (row < n_lo) ? (v / (1.0f + exp(-v))) : v;
    }
}

/* 3b. Hyper-Connection Down (BF16 for hc_ffn_down_inject & output_hc_down) */
kernel void q4_hc_down_bf16(
    constant     uint    *cfg    [[buffer(0)]],
    device const float4  *x      [[buffer(1)]],
    device const float4  *w_norm [[buffer(2)]],
    device const bfloat4 *w_down [[buffer(3)]],
    device       float   *out    [[buffer(4)]],
    uint   grp                   [[threadgroup_position_in_grid]],
    ushort tid                   [[thread_index_in_threadgroup]],
    ushort simd                  [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint n_embd = cfg[0], n_rows = cfg[1], n_lo = cfg[2];
    uint row0 = grp * 2;
    if (row0 >= n_rows) return;
    uint n4 = n_embd / 4;
    uint c = simd;
    device const float4  *xc = x + c * n4;
    device const float4  *nc = w_norm + c * n4;
    device const bfloat4 *w0 = w_down + (ulong(row0) * 4 + c) * n4;
    device const bfloat4 *w1 = (row0 + 1 < n_rows) ? (w_down + (ulong(row0 + 1) * 4 + c) * n4) : w0;
    float sq = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (uint base = lane * 4; base < n4; base += 128) {
        for (uint k = 0; k < 4; ++k) {
            uint i = base + k;
            float4 xv = xc[i];
            float4 xn = xv * nc[i];
            sq += dot(xv, xv);
            a0 += dot(float4(w0[i]), xn);
            if (row0 + 1 < n_rows) a1 += dot(float4(w1[i]), xn);
        }
    }
    float inv = rsqrt(simd_sum(sq) / float(n_embd) + 1e-6f);
    a0 = simd_sum(a0) * inv;
    a1 = simd_sum(a1) * inv;
    threadgroup float part[2][4];
    if (lane == 0) {
        part[0][c] = a0; part[1][c] = a1;
        if (row0 == 0) out[n_rows + c] = inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 2 && row0 + tid < n_rows) {
        float v = 0.25f * (part[tid][0] + part[tid][1] + part[tid][2] + part[tid][3]);
        uint r = row0 + tid;
        out[r] = (r < n_lo) ? (v / (1.0f + exp(-v))) : v;
    }
}

/* 4a. Hyper-Connection Up + Pre-Mix (native Q8_0 for hc_attn_up, [256, 8192]) */
kernel void q4_hc_up_pre_q8(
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
    uint ib = lane >> 2;   /* 0..7 -> covers all 8 blocks of 256! */
    uint iq = lane & 3u;   /* 0..3 -> 8 elements per lane */
    device const float4 *lo4 = (device const float4 *)down;
    float4 l0 = lo4[ib * 8 + iq * 2];
    float4 l1 = lo4[ib * 8 + iq * 2 + 1];

    float d0[4], d1[4];
    for (uint c = 0; c < 4; ++c) {
        ulong r0 = ulong(c) * n_embd + i0;
        ulong r1 = r0 + 1;
        d0[c] = q8_quarter_dot(w_up[r0 * 8 + ib], iq, l0, l1);
        d1[c] = q8_quarter_dot(w_up[r1 * 8 + ib], iq, l0, l1);
    }
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = 0; c < 4; ++c) {
        float g0 = simd_sum(d0[c]);
        float g1 = simd_sum(d1[c]);
        if (lane == 0) {
            float inv = down[n_rows + c];
            uint r0 = c * n_embd + i0;
            uint r1 = r0 + 1;
            a0 = fma(x[r0] * inv * w_norm[r0], 1.0f / (1.0f + exp(-g0)), a0);
            a1 = fma(x[r1] * inv * w_norm[r1], 1.0f / (1.0f + exp(-g1)), a1);
        }
    }
    if (lane == 0) {
        dst[i0] = 0.25f * a0;
        dst[i1] = 0.25f * a1;
    }
}

/* 4b. Hyper-Connection Up + Pre-Mix (BF16 for hc_ffn_up & output_hc_up) */
kernel void q4_hc_up_pre_bf16(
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
    uint i0 = (group * 2 + simd) * 2;
    if (i0 >= n_embd) return;
    uint i1 = i0 + 1;
    device const float4 *lo4 = (device const float4 *)down;
    float4 l0 = lo4[lane * 2];
    float4 l1 = lo4[lane * 2 + 1];
    float d0[4], d1[4];
    for (uint c = 0; c < 4; ++c) {
        ulong r0 = ulong(c) * n_embd + i0;
        ulong r1 = r0 + 1;
        device const bfloat4 *wa = w_up + r0 * 64 + lane * 2;
        device const bfloat4 *wb = w_up + r1 * 64 + lane * 2;
        d0[c] = dot(float4(wa[0]), l0) + dot(float4(wa[1]), l1);
        d1[c] = dot(float4(wb[0]), l0) + dot(float4(wb[1]), l1);
    }
    float a0 = 0.0f, a1 = 0.0f;
    for (uint c = 0; c < 4; ++c) {
        float g0 = simd_sum(d0[c]);
        float g1 = simd_sum(d1[c]);
        if (lane == 0) {
            float inv = down[n_rows + c];
            uint r0 = c * n_embd + i0;
            uint r1 = r0 + 1;
            a0 = fma(x[r0] * inv * w_norm[r0], 1.0f / (1.0f + exp(-g0)), a0);
            a1 = fma(x[r1] * inv * w_norm[r1], 1.0f / (1.0f + exp(-g1)), a1);
        }
    }
    if (lane == 0) {
        dst[i0] = 0.25f * a0;
        dst[i1] = 0.25f * a1;
    }
}

/* 5. High-bandwidth coalesced Q8_0 GEMV (4 rows per simdgroup) */
kernel void q4_gemv_q8(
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
    uint row0 = (tg_id * sg_per_tg + sg_id) * 4;
    if (row0 >= n) return;
    uint nb = k / 32;
    bool h1 = (row0 + 1) < n, h2 = (row0 + 2) < n, h3 = (row0 + 3) < n;
    device const block_q8_0 *w0 = w + ulong(row0) * nb;
    device const block_q8_0 *w1 = h1 ? (w + ulong(row0 + 1) * nb) : w0;
    device const block_q8_0 *w2 = h2 ? (w + ulong(row0 + 2) * nb) : w0;
    device const block_q8_0 *w3 = h3 ? (w + ulong(row0 + 3) * nb) : w0;
    device const float4 *x4 = (device const float4 *)x;
    uint ib = lane >> 2, iq = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = x4[xi], x1 = x4[xi + 1];
        a0 += q8_quarter_dot(w0[b], iq, x0, x1);
        if (h1) a1 += q8_quarter_dot(w1[b], iq, x0, x1);
        if (h2) a2 += q8_quarter_dot(w2[b], iq, x0, x1);
        if (h3) a3 += q8_quarter_dot(w3[b], iq, x0, x1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
    if (lane == 0) {
        dst[row0] = a0;
        if (h1) dst[row0 + 1] = a1;
        if (h2) dst[row0 + 2] = a2;
        if (h3) dst[row0 + 3] = a3;
    }
}

/* 6. Fused Q8_0 GEMV + 4-stream Hyper-Connection post-residual update (2 rows/sg -> 1024 sgs) */
kernel void q4_gemv_q8_hc_post(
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
    uint nb = k / 32;
    bool h1 = (row0 + 1) < n;
    device const block_q8_0 *w0 = w + ulong(row0) * nb;
    device const block_q8_0 *w1 = h1 ? (w + ulong(row0 + 1) * nb) : w0;
    device const float4 *x4 = (device const float4 *)x;
    uint ib = lane >> 2, iq = lane & 3u;
    float a0 = 0.0f, a1 = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = x4[xi], x1 = x4[xi + 1];
        a0 += q8_quarter_dot(w0[b], iq, x0, x1);
        if (h1) a1 += q8_quarter_dot(w1[b], iq, x0, x1);
    }
    a0 = simd_sum(a0); a1 = simd_sum(a1);
    if (lane == 0) {
        float p0 = 2.0f / (1.0f + exp(-down[inj_off + 0]));
        float p1 = 2.0f / (1.0f + exp(-down[inj_off + 1]));
        float p2 = 2.0f / (1.0f + exp(-down[inj_off + 2]));
        float p3 = 2.0f / (1.0f + exp(-down[inj_off + 3]));
        res_hc[0 * n + row0] += a0 * p0; res_hc[1 * n + row0] += a0 * p1;
        res_hc[2 * n + row0] += a0 * p2; res_hc[3 * n + row0] += a0 * p3;
        if (h1) {
            res_hc[0 * n + row0 + 1] += a1 * p0; res_hc[1 * n + row0 + 1] += a1 * p1;
            res_hc[2 * n + row0 + 1] += a1 * p2; res_hc[3 * n + row0 + 1] += a1 * p3;
        }
    }
}

/* 7. GDN (Gated DeltaNet) kernels — 30 of 40 layers */
kernel void q4_gdn_ba_gates(
    device const bfloat4 *w_ba  [[buffer(0)]],
    device const float4  *cur   [[buffer(1)]],
    device const float   *dt    [[buffer(2)]],
    device const float   *ssm_a [[buffer(3)]],
    device       float   *bg    [[buffer(4)]],
    uint   row                  [[threadgroup_position_in_grid]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    device const bfloat4 *wr = w_ba + ulong(row) * 512;
    float acc = 0.0f;
    for (uint i = lane; i < 512; i += 32) acc += dot(float4(wr[i]), cur[i]);
    acc = simd_sum(acc);
    if (lane == 0) {
        if (row < 32) bg[row] = 1.0f / (1.0f + exp(-acc));
        else {
            uint h = row - 32;
            float av = acc + dt[h];
            float sp = av > 20.0f ? av : log(1.0f + exp(av));
            bg[row] = ssm_a[h] * sp;
        }
    }
}

kernel void q4_conv_step_l2(
    device const float  *qkvz       [[buffer(0)]],
    device const float4 *w          [[buffer(1)]],
    device       float  *conv_state [[buffer(2)]],
    device       float  *out        [[buffer(3)]],
    uint   group                    [[threadgroup_position_in_grid]],
    ushort lane                     [[thread_index_in_simdgroup]])
{
    uint head = group;
    if (head >= 64) return;
    uint c0 = head * 128 + lane * 4;
    float4 vals;
    for (uint k = 0; k < 4; ++k) {
        uint c = c0 + k;
        float4 win = float4(conv_state[3*c], conv_state[3*c+1], conv_state[3*c+2], qkvz[c]);
        float v = dot(win, w[c]);
        vals[k] = v / (1.0f + exp(-v));
        conv_state[3*c]   = win.y;
        conv_state[3*c+1] = win.z;
        conv_state[3*c+2] = win.w;
    }
    if (head < 32) {
        float sq = simd_sum(dot(vals, vals));
        vals *= rsqrt(sq + 1e-6f);
    }
    *(device float4 *)(out + c0) = vals;
}

kernel void q4_gdn_step_wide(
    device const float *conv_out  [[buffer(0)]],
    device const float *bg        [[buffer(1)]],
    device       float *ssm_state [[buffer(2)]],
    device       float *gdn_raw   [[buffer(3)]],
    uint2  tgpig                  [[threadgroup_position_in_grid]],
    ushort simd                   [[simdgroup_index_in_threadgroup]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    uint head = tgpig.y;
    uint row  = tgpig.x * 4 + simd;
    uint kh   = head & 15u;
    device const float4 *q4 = (device const float4 *)(conv_out + kh * 128);
    device const float4 *k4 = (device const float4 *)(conv_out + (16 + kh) * 128);
    float v_r   = conv_out[(32 + head) * 128 + row];
    float beta  = bg[head];
    float g_exp = exp(bg[32 + head]);
    float scale = rsqrt(128.0f);
    device float4 *sr4 = (device float4 *)(ssm_state + ulong(head) * 128 * 128 + row * 128);
    float4 ls = sr4[lane] * g_exp;
    float4 kv = k4[lane];
    float4 qv = q4[lane];
    float s_k = simd_sum(dot(ls, kv));
    float d   = (v_r - s_k) * beta;
    ls += kv * d;
    sr4[lane] = ls;
    float y = simd_sum(dot(ls, qv));
    if (lane == 0) gdn_raw[head * 128 + row] = y * scale;
}

kernel void q4_norm_gated(
    device const float4 *x   [[buffer(0)]],
    device const float4 *w   [[buffer(1)]],
    device const float4 *z   [[buffer(2)]],
    device       float4 *dst [[buffer(3)]],
    uint   group             [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]])
{
    uint head = group;
    if (head >= 32) return;
    float4 xv = x[head * 32 + lane];
    float inv = rsqrt(simd_sum(dot(xv, xv)) / 128.0f + 1e-6f);
    float4 wv = w[lane];
    float4 zv = z[2048 + head * 32 + lane];
    dst[head * 32 + lane] = (xv * inv) * wv * (1.0f / (1.0f + exp(-zv)));
}

/* 8. Full-Attention kernels — 10 of 40 layers (partial RoPE dim=64, head_dim=256, output gate) */
kernel void q4_qk_norm_rope_kv(
    constant     uint  &pos     [[buffer(0)]],
    device const float *qfull   [[buffer(1)]],
    device const float *k_in    [[buffer(2)]],
    device const float *v_in    [[buffer(3)]],
    device const float *w_qn    [[buffer(4)]],
    device const float *w_kn    [[buffer(5)]],
    device       float *q_out   [[buffer(6)]],
    device       half  *k_cache [[buffer(7)]],
    device       half  *v_cache [[buffer(8)]],
    uint   h                    [[threadgroup_position_in_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    bool is_k = (h >= 16);
    uint hh = is_k ? (h - 16) : h;
    device const float *src = is_k ? (k_in + hh * 256) : (qfull + hh * 512);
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
        q_out[hh * 256 + tid]       = buf[tid];
        q_out[hh * 256 + tid + 128] = buf[tid + 128];
    } else {
        device half *kd = k_cache + (ulong(pos) * 2 + hh) * 256;
        device half *vd = v_cache + (ulong(pos) * 2 + hh) * 256;
        kd[tid]       = half(buf[tid]);
        kd[tid + 128] = half(buf[tid + 128]);
        vd[tid]       = half(v_in[hh * 256 + tid]);
        vd[tid + 128] = half(v_in[hh * 256 + tid + 128]);
    }
}

kernel void q4_gqa_attn_gate(
    constant     uint   &n_kv    [[buffer(0)]],
    device const float4 *q       [[buffer(1)]],
    device const float4 *qfull   [[buffer(2)]],
    device const half4  *k_cache [[buffer(3)]],
    device const half4  *v_cache [[buffer(4)]],
    device       float4 *out     [[buffer(5)]],
    uint   h                     [[threadgroup_position_in_grid]],
    ushort sgitg                 [[simdgroup_index_in_threadgroup]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
    uint kvh = h / 8;
    float scale = 1.0f / 16.0f;
    float4 q0 = q[h * 64 + lane];
    float4 q1 = q[h * 64 + lane + 32];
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
        float4 g0 = qfull[h * 128 + 64 + lane];
        float4 g1 = qfull[h * 128 + 64 + lane + 32];
        out[h * 64 + lane]      = (o0 * inv_l) * (1.0f / (1.0f + exp(-g0)));
        out[h * 64 + lane + 32] = (o1 * inv_l) * (1.0f / (1.0f + exp(-g1)));
    }
}

/* 9. Sparse MoE Router (256 experts + shared expert) */
kernel void q4_router_gemv(
    device const float4 *w_gate   [[buffer(0)]],
    device const float4 *w_shexp  [[buffer(1)]],
    device const float4 *cur      [[buffer(2)]],
    device       float  *r_logits [[buffer(3)]],
    uint   row                    [[threadgroup_position_in_grid]],
    ushort lane                   [[thread_index_in_simdgroup]])
{
    device const float4 *wr = (row == 256) ? w_shexp : (w_gate + ulong(row) * 512);
    float acc = 0.0f;
    for (uint i = lane; i < 512; i += 32) acc += dot(wr[i], cur[i]);
    acc = simd_sum(acc);
    if (lane == 0) r_logits[row] = acc;
}

kernel void q4_router_topk8(
    device const float   *r_logits [[buffer(0)]],
    device       int32_t *top_ids  [[buffer(1)]],
    device       float   *top_w    [[buffer(2)]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort simd                    [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]])
{
    float val = r_logits[tid];
    float mx = simd_max(val);
    threadgroup float pm[8], ps[8];
    threadgroup int   pi[8];
    if (lane == 0) pm[simd] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx = max(max(max(pm[0], pm[1]), max(pm[2], pm[3])), max(max(pm[4], pm[5]), max(pm[6], pm[7])));
    val = exp(val - mx);
    float sm = simd_sum(val);
    if (lane == 0) ps[simd] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    val /= (ps[0] + ps[1] + ps[2] + ps[3] + ps[4] + ps[5] + ps[6] + ps[7]);

    threadgroup float out_w[8];
    threadgroup int   out_i[8];
    for (uint k = 0; k < 8; ++k) {
        float smx = simd_max(val);
        uint win_lane = ctz(uint((simd_vote::vote_t)simd_ballot(val == smx)));
        if (lane == win_lane) { pm[simd] = val; pi[simd] = int(tid); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            int bi = pi[0]; float bv = pm[0];
            for (uint s = 1; s < 8; ++s) { if (pm[s] > bv) { bv = pm[s]; bi = pi[s]; } }
            out_i[k] = bi; out_w[k] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (int(tid) == out_i[k]) val = -2.0f;
    }
    if (tid == 0) {
        float wsum = 0.0f;
        for (uint k = 0; k < 8; ++k) wsum += out_w[k];
        float inv_w = 1.0f / wsum;
        for (uint k = 0; k < 8; ++k) { top_ids[k] = out_i[k]; top_w[k] = out_w[k] * inv_w; }
        top_w[8] = 1.0f / (1.0f + exp(-r_logits[256]));
    }
}

/* 10. Fused Top-8 MoE + Shared Expert Gate/Up/SwiGLU in native Q8_0!
   Grid: (64, 9, 1) -> 576 threadgroups of 128 threads (4 simdgroups, 2 rows/sg = 8 rows/TG -> 512 rows). */
kernel void q4_moe_gate_up_swiglu_q8(
    device const block_q8_0 *w_gate_exps  [[buffer(0)]],
    device const block_q8_0 *w_up_exps    [[buffer(1)]],
    device const block_q8_0 *w_gate_shexp [[buffer(2)]],
    device const block_q8_0 *w_up_shexp   [[buffer(3)]],
    device const float      *cur          [[buffer(4)]],
    device const int32_t    *top_ids      [[buffer(5)]],
    device       float      *moe_act      [[buffer(6)]],
    uint2  tgpig                          [[threadgroup_position_in_grid]],
    ushort sg_id                          [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]])
{
    uint slot = tgpig.y; /* 0..7 active experts, 8 = shared expert */
    uint r0 = (tgpig.x * 4 + sg_id) * 2;
    if (r0 >= 512) return;

    const uint nb = 64; /* 2048 / 32 */
    device const block_q8_0 *wg_base;
    device const block_q8_0 *wu_base;
    if (slot < 8) {
        ulong exp_off = ulong(top_ids[slot]) * 512 * nb;
        wg_base = w_gate_exps + exp_off;
        wu_base = w_up_exps   + exp_off;
    } else {
        wg_base = w_gate_shexp;
        wu_base = w_up_shexp;
    }

    device const block_q8_0 *wg0 = wg_base + ulong(r0) * nb;
    device const block_q8_0 *wg1 = wg_base + ulong(r0 + 1) * nb;
    device const block_q8_0 *wu0 = wu_base + ulong(r0) * nb;
    device const block_q8_0 *wu1 = wu_base + ulong(r0 + 1) * nb;
    device const float4 *x4 = (device const float4 *)cur;

    uint ib = lane >> 2, iq = lane & 3u;
    float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
    for (uint b = ib; b < nb; b += 8) {
        uint xi = b * 8 + iq * 2;
        float4 x0 = x4[xi], x1 = x4[xi + 1];
        g0 += q8_quarter_dot(wg0[b], iq, x0, x1);
        g1 += q8_quarter_dot(wg1[b], iq, x0, x1);
        u0 += q8_quarter_dot(wu0[b], iq, x0, x1);
        u1 += q8_quarter_dot(wu1[b], iq, x0, x1);
    }
    g0 = simd_sum(g0); g1 = simd_sum(g1);
    u0 = simd_sum(u0); u1 = simd_sum(u1);
    if (lane == 0) {
        moe_act[slot * 512 + r0]     = (g0 / (1.0f + exp(-g0))) * u0;
        moe_act[slot * 512 + r0 + 1] = (g1 / (1.0f + exp(-g1))) * u1;
    }
}

/* 11. Fused Top-8 MoE + Shared Expert Down + Weighted Sum + 4-Stream HC Post in native Q8_0!
   Grid: (512, 1, 1) -> 512 TGs of 64 threads (2 simdgroups, 2 rows/sg = 4 rows/TG -> 2048 rows). */
kernel void q4_moe_down_shexp_hc_post_q8(
    device const block_q8_0 *w_down_exps  [[buffer(0)]],
    device const block_q8_0 *w_down_shexp [[buffer(1)]],
    device const float      *moe_act      [[buffer(2)]],
    device const int32_t    *top_ids      [[buffer(3)]],
    device const float      *top_w        [[buffer(4)]],
    device const float      *down         [[buffer(5)]],
    device       float      *res_hc       [[buffer(6)]],
    uint   tg_id                          [[threadgroup_position_in_grid]],
    ushort sg_id                          [[simdgroup_index_in_threadgroup]],
    ushort lane                           [[thread_index_in_simdgroup]])
{
    uint row0 = (tg_id * 2 + sg_id) * 2;
    if (row0 >= 2048) return;
    const uint nb = 16; /* 512 / 32 */
    uint ib = lane >> 2, iq = lane & 3u;

    float tot0 = 0.0f, tot1 = 0.0f;

    for (uint slot = 0; slot < 9; ++slot) {
        float wgt = top_w[slot];
        device const float4 *x4 = (device const float4 *)(moe_act + slot * 512);
        device const block_q8_0 *wb = (slot < 8)
            ? (w_down_exps + ulong(top_ids[slot]) * 2048 * nb)
            : w_down_shexp;
        device const block_q8_0 *w0 = wb + ulong(row0 + 0) * nb;
        device const block_q8_0 *w1 = wb + ulong(row0 + 1) * nb;

        float a0 = 0.0f, a1 = 0.0f;
        /* nb=16 -> exactly 2 iterations of b += 8! */
        for (uint b = ib; b < nb; b += 8) {
            uint xi = b * 8 + iq * 2;
            float4 x0 = x4[xi], x1 = x4[xi + 1];
            a0 += q8_quarter_dot(w0[b], iq, x0, x1);
            a1 += q8_quarter_dot(w1[b], iq, x0, x1);
        }
        tot0 += a0 * wgt;
        tot1 += a1 * wgt;
    }

    tot0 = simd_sum(tot0); tot1 = simd_sum(tot1);
    if (lane == 0) {
        float p0 = 2.0f / (1.0f + exp(-down[256 + 0]));
        float p1 = 2.0f / (1.0f + exp(-down[256 + 1]));
        float p2 = 2.0f / (1.0f + exp(-down[256 + 2]));
        float p3 = 2.0f / (1.0f + exp(-down[256 + 3]));
        res_hc[0 * 2048 + row0 + 0] += tot0 * p0; res_hc[1 * 2048 + row0 + 0] += tot0 * p1;
        res_hc[2 * 2048 + row0 + 0] += tot0 * p2; res_hc[3 * 2048 + row0 + 0] += tot0 * p3;
        res_hc[0 * 2048 + row0 + 1] += tot1 * p0; res_hc[1 * 2048 + row0 + 1] += tot1 * p1;
        res_hc[2 * 2048 + row0 + 1] += tot1 * p2; res_hc[3 * 2048 + row0 + 1] += tot1 * p3;
    }
}

/* 12. 2-Stage Parallel Argmax over 248,320 vocab logits (64 TGs -> 1 TG) */
kernel void q4_argmax_stage1(
    constant     uint  &n       [[buffer(0)]],
    device const float *logits  [[buffer(1)]],
    device       float *p_vals  [[buffer(2)]],
    device       int   *p_idxs  [[buffer(3)]],
    uint   tg_id                [[threadgroup_position_in_grid]],
    uint   n_tgs                [[threadgroups_per_grid]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]],
    ushort tg_size              [[threads_per_threadgroup]])
{
    uint chunk = (n + n_tgs - 1) / n_tgs;
    uint start = tg_id * chunk;
    uint end   = min(start + chunk, n);
    float bv = -INFINITY; int bi = 0;
    for (uint i = start + tid; i < end; i += tg_size) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = (int)i; }
    }
    threadgroup float s_val[32];
    threadgroup int   s_idx[32];
    float sm = simd_max(bv);
    int si = simd_min((bv == sm) ? bi : 0x7fffffff);
    if (lane == 0) { s_val[simd] = sm; s_idx[simd] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        uint n_sg = (tg_size + 31) / 32;
        float v = (lane < n_sg) ? s_val[lane] : -INFINITY;
        int idx = (lane < n_sg) ? s_idx[lane] : 0x7fffffff;
        float gm = simd_max(v);
        int gi = simd_min((v == gm) ? idx : 0x7fffffff);
        if (lane == 0) { p_vals[tg_id] = gm; p_idxs[tg_id] = gi; }
    }
}

kernel void q4_argmax_stage2(
    constant     uint  &n_tgs   [[buffer(0)]],
    device const float *p_vals  [[buffer(1)]],
    device const int   *p_idxs  [[buffer(2)]],
    device       int   *out_id  [[buffer(3)]],
    ushort tid                  [[thread_index_in_threadgroup]],
    ushort simd                 [[simdgroup_index_in_threadgroup]],
    ushort lane                 [[thread_index_in_simdgroup]])
{
    float v = (tid < n_tgs) ? p_vals[tid] : -INFINITY;
    int idx = (tid < n_tgs) ? p_idxs[tid] : 0x7fffffff;
    threadgroup float s_val[4];
    threadgroup int   s_idx[4];
    float sm = simd_max(v);
    int si = simd_min((v == sm) ? idx : 0x7fffffff);
    if (lane == 0) { s_val[simd] = sm; s_idx[simd] = si; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd == 0) {
        float fv = (lane < 2) ? s_val[lane] : -INFINITY;
        int fidx = (lane < 2) ? s_idx[lane] : 0x7fffffff;
        float gm = simd_max(fv);
        int gi = simd_min((fv == gm) ? fidx : 0x7fffffff);
        if (lane == 0) out_id[0] = gi;
    }
}
