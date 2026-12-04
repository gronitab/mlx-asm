#include "model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static size_t align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

static size_t q8_tensor_bytes(const gguf_tensor_t *t)
{
    uint64_t ne = 1;
    for (uint32_t d = 0; d < t->ndims; d++) ne *= t->dims[d];
    return (size_t)(ne / AI_QK8_0) * sizeof(ai_block_q8_0);
}

static size_t f32_tensor_bytes(const gguf_tensor_t *t)
{
    uint64_t ne = 1;
    for (uint32_t d = 0; d < t->ndims; d++) ne *= t->dims[d];
    return (size_t)ne * sizeof(float);
}

static const gguf_tensor_t *must_find(const gguf_file_t *g, const char *name, uint32_t expect_type)
{
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) {
        fprintf(stderr, "model: missing tensor %s\n", name);
        return NULL;
    }
    if (t->ggml_type != expect_type) {
        fprintf(stderr, "model: tensor %s has type %u (expected %u)\n", name, t->ggml_type, expect_type);
        return NULL;
    }
    return t;
}

static void *place_q8(const gguf_file_t *g, const gguf_tensor_t *t, uint8_t *arena, size_t *cursor, size_t *out_off)
{
    size_t off = align256(*cursor);
    uint64_t ne = 1;
    for (uint32_t d = 0; d < t->ndims; d++) ne *= t->dims[d];
    size_t nblocks = (size_t)(ne / AI_QK8_0);
    ai_block_q8_0 *dst = (ai_block_q8_0 *)(arena + off);
    gguf_repack_q8_0(dst, gguf_tensor_data(g, t), nblocks);
    *out_off = off;
    *cursor = off + nblocks * sizeof(ai_block_q8_0);
    return dst;
}

static const float *place_f32(const gguf_file_t *g, const gguf_tensor_t *t, uint8_t *arena, size_t *cursor, size_t *out_off)
{
    size_t off = align256(*cursor);
    size_t bytes = f32_tensor_bytes(t);
    float *dst = (float *)(arena + off);
    memcpy(dst, gguf_tensor_data(g, t), bytes);
    *out_off = off;
    *cursor = off + bytes;
    return dst;
}

int ai_model_init(ai_model_t *m, const gguf_file_t *g, uint32_t max_seq)
{
    memset(m, 0, sizeof(*m));
    m->g = g;
    m->n_layers = g->n_layers;
    m->n_embd = g->n_embd;
    m->n_ff = g->n_ff;
    m->n_heads = g->n_heads;
    m->n_kv_heads = g->n_kv_heads;
    m->head_dim = g->head_dim;
    m->q_dim = m->n_heads * m->head_dim;
    m->kv_dim = m->n_kv_heads * m->head_dim;
    m->vocab_size = g->vocab_size;
    m->max_seq = max_seq;
    m->rope_theta = g->rope_theta;
    m->rms_eps = g->rms_eps;

    /* Pass 1: compute total Q8_0 and F32 arena sizes */
    const gguf_tensor_t *t_embd = must_find(g, "token_embd.weight", GGUF_TYPE_Q8_0);
    const gguf_tensor_t *t_out_norm = must_find(g, "output_norm.weight", GGUF_TYPE_F32);
    const gguf_tensor_t *t_lm = gguf_find_tensor(g, "output.weight");
    if (!t_embd || !t_out_norm) return -1;

    size_t q8_bytes = align256(q8_tensor_bytes(t_embd));
    if (t_lm && t_lm->ggml_type == GGUF_TYPE_Q8_0) {
        q8_bytes += align256(q8_tensor_bytes(t_lm));
    }
    size_t f32_bytes = align256(f32_tensor_bytes(t_out_norm));

    char name[64];
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const char *q8_names[] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
        };
        for (int i = 0; i < 7; i++) {
            snprintf(name, sizeof(name), "blk.%u.%s", l, q8_names[i]);
            const gguf_tensor_t *t = must_find(g, name, GGUF_TYPE_Q8_0);
            if (!t) return -1;
            q8_bytes += align256(q8_tensor_bytes(t));
        }
        const char *f32_names[] = { "attn_norm.weight", "ffn_norm.weight" };
        for (int i = 0; i < 2; i++) {
            snprintf(name, sizeof(name), "blk.%u.%s", l, f32_names[i]);
            const gguf_tensor_t *t = must_find(g, name, GGUF_TYPE_F32);
            if (!t) return -1;
            f32_bytes += align256(f32_tensor_bytes(t));
        }
        snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
        const gguf_tensor_t *tq = gguf_find_tensor(g, name);
        if (tq) f32_bytes += align256(f32_tensor_bytes(tq));
        snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
        const gguf_tensor_t *tk = gguf_find_tensor(g, name);
        if (tk) f32_bytes += align256(f32_tensor_bytes(tk));
    }

    m->q8_arena = calloc(1, q8_bytes + 256);
    m->f32_arena = calloc(1, f32_bytes + 256);
    m->q8_arena_bytes = q8_bytes + 256;
    m->f32_arena_bytes = f32_bytes + 256;
    m->layers = calloc(m->n_layers, sizeof(ai_layer_t));
    if (!m->q8_arena || !m->f32_arena || !m->layers) {
        ai_model_free(m);
        return -1;
    }

    /* Pass 2: repack Q8_0 tensors & copy F32 norms into aligned arenas */
    size_t q8_cur = 0, f32_cur = 0;
    m->tok_embd = place_q8(g, t_embd, m->q8_arena, &q8_cur, &m->off_tok_embd);
    if (t_lm && t_lm->ggml_type == GGUF_TYPE_Q8_0) {
        m->lm_head = place_q8(g, t_lm, m->q8_arena, &q8_cur, &m->off_lm_head);
    } else {
        m->lm_head = m->tok_embd;
        m->off_lm_head = m->off_tok_embd;
    }
    m->output_norm = place_f32(g, t_out_norm, m->f32_arena, &f32_cur, &m->off_output_norm);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        ai_layer_t *L = &m->layers[l];
        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        L->attn_norm = place_f32(g, gguf_find_tensor(g, name), m->f32_arena, &f32_cur, &L->off_attn_norm);
        snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        L->ffn_norm = place_f32(g, gguf_find_tensor(g, name), m->f32_arena, &f32_cur, &L->off_ffn_norm);

        snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
        const gguf_tensor_t *tqn = gguf_find_tensor(g, name);
        if (tqn) L->attn_q_norm = place_f32(g, tqn, m->f32_arena, &f32_cur, &L->off_q_norm);
        snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
        const gguf_tensor_t *tkn = gguf_find_tensor(g, name);
        if (tkn) L->attn_k_norm = place_f32(g, tkn, m->f32_arena, &f32_cur, &L->off_k_norm);

        snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
        L->wq = place_q8(g, gguf_find_tensor(g, name), m->q8_arena, &q8_cur, &L->off_wq);
        snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
        L->wk = place_q8(g, gguf_find_tensor(g, name), m->q8_arena, &q8_cur, &L->off_wk);
        snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
        L->wv = place_q8(g, gguf_find_tensor(g, name), m->q8_arena, &q8_cur, &L->off_wv);
        snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        L->wo = place_q8(g, gguf_find_tensor(g, name), m->q8_arena, &q8_cur, &L->off_wo);
        snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
        L->wgate = place_q8(g, gguf_find_tensor(g, name), m->q8_arena, &q8_cur, &L->off_wgate);
        snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
        L->wup = place_q8(g, gguf_find_tensor(g, name), m->q8_arena, &q8_cur, &L->off_wup);
        snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
        L->wdown = place_q8(g, gguf_find_tensor(g, name), m->q8_arena, &q8_cur, &L->off_wdown);
    }

    /* Scratch buffers & KV cache */
    uint32_t max_q8_dim = m->n_ff;
    if (m->q_dim > max_q8_dim) max_q8_dim = m->q_dim;
    if (m->n_embd > max_q8_dim) max_q8_dim = m->n_embd;

    m->x        = calloc(m->n_embd, sizeof(float));
    m->xn       = calloc(m->n_embd, sizeof(float));
    m->q        = calloc(m->q_dim, sizeof(float));
    m->k        = calloc(m->kv_dim, sizeof(float));
    m->v        = calloc(m->kv_dim, sizeof(float));
    m->attn_out = calloc(m->q_dim, sizeof(float));
    m->gate     = calloc(m->n_ff, sizeof(float));
    m->up       = calloc(m->n_ff, sizeof(float));
    m->tmp      = calloc(m->n_embd, sizeof(float));
    m->scores   = calloc(m->max_seq, sizeof(float));
    m->logits   = calloc(m->vocab_size, sizeof(float));
    m->xq8      = calloc(max_q8_dim / AI_QK8_0, sizeof(ai_block_q8_0));

    size_t kv_elems = (size_t)m->n_layers * m->max_seq * m->kv_dim;
    m->k_cache = calloc(kv_elems, sizeof(float));
    m->v_cache = calloc(kv_elems, sizeof(float));
    return 0;
}

void ai_model_free(ai_model_t *m)
{
    if (!m) return;
#ifdef AI_HAS_METAL
    ai_metal_model_free(m);
#endif
    free(m->q8_arena);
    free(m->f32_arena);
    free(m->layers);
    free(m->x); free(m->xn); free(m->q); free(m->k); free(m->v);
    free(m->attn_out); free(m->gate); free(m->up); free(m->tmp);
    free(m->scores); free(m->logits); free(m->xq8);
    free(m->k_cache); free(m->v_cache);
    memset(m, 0, sizeof(*m));
}

void ai_model_reset_kv(ai_model_t *m)
{
    if (!m || !m->k_cache) return;
    size_t kv_bytes = (size_t)m->n_layers * m->max_seq * m->kv_dim * sizeof(float);
    memset(m->k_cache, 0, kv_bytes);
    memset(m->v_cache, 0, kv_bytes);
}

static void dequant_row_q8_0(float *out, const ai_block_q8_0 *row, size_t nblocks)
{
    for (size_t b = 0; b < nblocks; b++) {
        float d = row[b].d;
        for (int i = 0; i < AI_QK8_0; i++) {
            out[b * AI_QK8_0 + (size_t)i] = (float)row[b].qs[i] * d;
        }
    }
}

static void rope_neox_f32(float *vec, uint32_t n_heads, uint32_t head_dim, uint32_t pos, float theta)
{
    uint32_t half = head_dim / 2;
    for (uint32_t h = 0; h < n_heads; h++) {
        float *head = vec + (size_t)h * head_dim;
        for (uint32_t i = 0; i < half; i++) {
            float freq = powf(theta, -2.0f * (float)i / (float)head_dim);
            float ang = (float)pos * freq;
            float c = cosf(ang);
            float s = sinf(ang);
            float v0 = head[i];
            float v1 = head[i + half];
            head[i]        = v0 * c - v1 * s;
            head[i + half] = v0 * s + v1 * c;
        }
    }
}

static void softmax_f32(float *x, uint32_t n)
{
    float mx = x[0];
    for (uint32_t i = 1; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = expf(x[i] - mx);
        sum += x[i];
    }
    float inv = 1.0f / sum;
    for (uint32_t i = 0; i < n; i++) x[i] *= inv;
}

static void silu_mul_f32(float *gate, const float *up, uint32_t n)
{
    for (uint32_t i = 0; i < n; i++) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

static void run_matvec_q8(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x,
                          size_t rows, size_t nblocks, ai_backend_t backend, int nthreads)
{
    switch (backend) {
        case AI_BACKEND_REF:  c_matvec_q8_0(y, W, x, rows, nblocks); break;
        case AI_BACKEND_CVEC: cvec_matvec_q8_0(y, W, x, rows, nblocks); break;
        case AI_BACKEND_ASM:
        default:
            if (nthreads > 1) ai_matvec_q8_0_mt(y, W, x, rows, nblocks, nthreads);
            else ai_matvec_q8_0(y, W, x, rows, nblocks);
            break;
    }
}

static void run_rmsnorm(float *out, const float *x, const float *w, size_t n, float eps, ai_backend_t backend)
{
    switch (backend) {
        case AI_BACKEND_REF:  c_rmsnorm_f32(out, x, w, n, eps); break;
        case AI_BACKEND_CVEC: cvec_rmsnorm_f32(out, x, w, n, eps); break;
        case AI_BACKEND_ASM:
        default:              ai_rmsnorm_f32(out, x, w, n, eps); break;
    }
}

static float run_dot(const float *a, const float *b, size_t n, ai_backend_t backend)
{
    switch (backend) {
        case AI_BACKEND_REF:  return c_dot_f32(a, b, n);
        case AI_BACKEND_CVEC: return cvec_dot_f32(a, b, n);
        case AI_BACKEND_ASM:
        default:              return ai_dot_f32(a, b, n);
    }
}

const float *ai_model_forward(ai_model_t *m, int32_t token_id, uint32_t pos,
                              ai_backend_t backend, int nthreads)
{
#ifdef AI_HAS_METAL
    if (backend == AI_BACKEND_METAL) {
        return ai_metal_model_forward(m, token_id, pos);
    }
#endif
    if (pos >= m->max_seq) return NULL;
    size_t nb_embd = m->n_embd / AI_QK8_0;
    size_t nb_q    = m->q_dim / AI_QK8_0;
    size_t nb_ff   = m->n_ff / AI_QK8_0;

    /* 1. Embedding lookup */
    dequant_row_q8_0(m->x, m->tok_embd + (size_t)token_id * nb_embd, nb_embd);

    uint32_t kv_mul = m->n_heads / m->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);

    /* 2. Transformer layers */
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const ai_layer_t *L = &m->layers[l];

        run_rmsnorm(m->xn, m->x, L->attn_norm, m->n_embd, m->rms_eps, backend);
        ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);

        run_matvec_q8(m->q, L->wq, m->xq8, m->q_dim, nb_embd, backend, nthreads);
        run_matvec_q8(m->k, L->wk, m->xq8, m->kv_dim, nb_embd, backend, nthreads);
        run_matvec_q8(m->v, L->wv, m->xq8, m->kv_dim, nb_embd, backend, nthreads);

        /* Qwen3 QK-Norm (per head, before RoPE) */
        if (L->attn_q_norm) {
            for (uint32_t h = 0; h < m->n_heads; h++) {
                float *qh = m->q + (size_t)h * m->head_dim;
                run_rmsnorm(qh, qh, L->attn_q_norm, m->head_dim, m->rms_eps, backend);
            }
        }
        if (L->attn_k_norm) {
            for (uint32_t h = 0; h < m->n_kv_heads; h++) {
                float *kh = m->k + (size_t)h * m->head_dim;
                run_rmsnorm(kh, kh, L->attn_k_norm, m->head_dim, m->rms_eps, backend);
            }
        }

        rope_neox_f32(m->q, m->n_heads, m->head_dim, pos, m->rope_theta);
        rope_neox_f32(m->k, m->n_kv_heads, m->head_dim, pos, m->rope_theta);

        /* Store into KV cache */
        size_t layer_off = (size_t)l * m->max_seq * m->kv_dim;
        float *kc_pos = m->k_cache + layer_off + (size_t)pos * m->kv_dim;
        float *vc_pos = m->v_cache + layer_off + (size_t)pos * m->kv_dim;
        memcpy(kc_pos, m->k, m->kv_dim * sizeof(float));
        memcpy(vc_pos, m->v, m->kv_dim * sizeof(float));

        /* GQA Attention */
        for (uint32_t h = 0; h < m->n_heads; h++) {
            uint32_t kvh = h / kv_mul;
            const float *qh = m->q + (size_t)h * m->head_dim;
            float *oh = m->attn_out + (size_t)h * m->head_dim;

            for (uint32_t t = 0; t <= pos; t++) {
                const float *kt = m->k_cache + layer_off + (size_t)t * m->kv_dim + (size_t)kvh * m->head_dim;
                m->scores[t] = run_dot(qh, kt, m->head_dim, backend) * attn_scale;
            }
            softmax_f32(m->scores, pos + 1);

            memset(oh, 0, m->head_dim * sizeof(float));
            for (uint32_t t = 0; t <= pos; t++) {
                float a = m->scores[t];
                const float *vt = m->v_cache + layer_off + (size_t)t * m->kv_dim + (size_t)kvh * m->head_dim;
                for (uint32_t d = 0; d < m->head_dim; d++) {
                    oh[d] += a * vt[d];
                }
            }
        }

        /* Output projection + residual */
        ai_quantize_q8_0(m->attn_out, m->xq8, m->q_dim);
        run_matvec_q8(m->tmp, L->wo, m->xq8, m->n_embd, nb_q, backend, nthreads);
        for (uint32_t i = 0; i < m->n_embd; i++) m->x[i] += m->tmp[i];

        /* FFN SwiGLU + residual */
        run_rmsnorm(m->xn, m->x, L->ffn_norm, m->n_embd, m->rms_eps, backend);
        ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);

        run_matvec_q8(m->gate, L->wgate, m->xq8, m->n_ff, nb_embd, backend, nthreads);
        run_matvec_q8(m->up,   L->wup,   m->xq8, m->n_ff, nb_embd, backend, nthreads);
        silu_mul_f32(m->gate, m->up, m->n_ff);

        ai_quantize_q8_0(m->gate, m->xq8, m->n_ff);
        run_matvec_q8(m->tmp, L->wdown, m->xq8, m->n_embd, nb_ff, backend, nthreads);
        for (uint32_t i = 0; i < m->n_embd; i++) m->x[i] += m->tmp[i];
    }

    /* 3. Final RMSNorm + LM Head */
    run_rmsnorm(m->xn, m->x, m->output_norm, m->n_embd, m->rms_eps, backend);
    ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);
    run_matvec_q8(m->logits, m->lm_head, m->xq8, m->vocab_size, nb_embd, backend, nthreads);
    return m->logits;
}

int32_t ai_argmax(const float *logits, uint32_t n)
{
    int32_t best = 0;
    float best_v = logits[0];
    for (uint32_t i = 1; i < n; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = (int32_t)i;
        }
    }
    return best;
}
