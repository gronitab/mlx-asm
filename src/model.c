#include "model.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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

static int is_supported_weight_type(uint32_t t)
{
    return t == GGUF_TYPE_Q8_0 || t == GGUF_TYPE_Q4_0 ||
           t == GGUF_TYPE_F16  || t == GGUF_TYPE_BF16 || t == GGUF_TYPE_F32;
}

static const gguf_tensor_t *must_find_weight(const gguf_file_t *g, const char *name)
{
    const gguf_tensor_t *t = gguf_find_tensor(g, name);
    if (!t) {
        fprintf(stderr, "model: missing tensor %s\n", name);
        return NULL;
    }
    if (!is_supported_weight_type(t->ggml_type)) {
        fprintf(stderr, "model: tensor %s has unsupported type %u\n", name, t->ggml_type);
        return NULL;
    }
    return t;
}

static size_t weight_bytes_of(const gguf_tensor_t *t)
{
    uint64_t ne = 1;
    for (uint32_t d = 0; d < t->ndims; d++) ne *= t->dims[d];
    switch (t->ggml_type) {
        case GGUF_TYPE_Q8_0: return (size_t)(ne / AI_QK8_0) * sizeof(ai_block_q8_0);
        case GGUF_TYPE_Q4_0: return (size_t)(ne / AI_QK4_0) * sizeof(ai_block_q4_0);
        case GGUF_TYPE_F16:
        case GGUF_TYPE_BF16: return (size_t)ne * 2;
        case GGUF_TYPE_F32:  return (size_t)ne * 4;
        default:             return 0;
    }
}

static ai_weight_t bind_weight(const gguf_file_t *g, const gguf_tensor_t *t, size_t *out_off, size_t *acc_bytes, int *all_q8)
{
    *out_off = g->data_offset + (size_t)t->offset;
    if (acc_bytes) *acc_bytes += weight_bytes_of(t);
    if (all_q8 && t->ggml_type != GGUF_TYPE_Q8_0) *all_q8 = 0;
    ai_weight_t w = { gguf_tensor_data(g, t), t->ggml_type };
    return w;
}

static const float *bind_f32(const gguf_file_t *g, const gguf_tensor_t *t, size_t *out_off)
{
    *out_off = g->data_offset + (size_t)t->offset;
    return (const float *)gguf_tensor_data(g, t);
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

    m->all_q8_0 = 1;
    const gguf_tensor_t *t_embd = must_find_weight(g, "token_embd.weight");
    const gguf_tensor_t *t_out_norm = must_find(g, "output_norm.weight", GGUF_TYPE_F32);
    const gguf_tensor_t *t_lm = gguf_find_tensor(g, "output.weight");
    if (!t_embd || !t_out_norm) return -1;

    m->tok_embd_g = bind_weight(g, t_embd, &m->off_tok_embd, &m->total_q8_bytes, &m->all_q8_0);
    m->tok_embd = (const ai_block_q8_0 *)m->tok_embd_g.data;
    if (t_lm && is_supported_weight_type(t_lm->ggml_type)) {
        m->lm_head_g = bind_weight(g, t_lm, &m->off_lm_head, &m->total_q8_bytes, &m->all_q8_0);
        m->lm_head = (const ai_block_q8_0 *)m->lm_head_g.data;
    } else {
        m->lm_head_g = m->tok_embd_g;
        m->lm_head = m->tok_embd;
        m->off_lm_head = m->off_tok_embd;
    }
    m->output_norm = bind_f32(g, t_out_norm, &m->off_output_norm);

    m->layers = calloc(m->n_layers, sizeof(ai_layer_t));
    if (!m->layers) return -1;

    char name[64];
    for (uint32_t l = 0; l < m->n_layers; l++) {
        ai_layer_t *L = &m->layers[l];
        const gguf_tensor_t *t;

        snprintf(name, sizeof(name), "blk.%u.attn_norm.weight", l);
        if (!(t = must_find(g, name, GGUF_TYPE_F32))) goto fail;
        L->attn_norm = bind_f32(g, t, &L->off_attn_norm);

        snprintf(name, sizeof(name), "blk.%u.ffn_norm.weight", l);
        if (!(t = must_find(g, name, GGUF_TYPE_F32))) goto fail;
        L->ffn_norm = bind_f32(g, t, &L->off_ffn_norm);

        snprintf(name, sizeof(name), "blk.%u.attn_q_norm.weight", l);
        if ((t = gguf_find_tensor(g, name)) != NULL) L->attn_q_norm = bind_f32(g, t, &L->off_q_norm);
        snprintf(name, sizeof(name), "blk.%u.attn_k_norm.weight", l);
        if ((t = gguf_find_tensor(g, name)) != NULL) L->attn_k_norm = bind_f32(g, t, &L->off_k_norm);

        snprintf(name, sizeof(name), "blk.%u.attn_q.weight", l);
        if (!(t = must_find_weight(g, name))) goto fail;
        L->wq_g = bind_weight(g, t, &L->off_wq, &m->total_q8_bytes, &m->all_q8_0);
        L->wq = (const ai_block_q8_0 *)L->wq_g.data;

        snprintf(name, sizeof(name), "blk.%u.attn_k.weight", l);
        if (!(t = must_find_weight(g, name))) goto fail;
        L->wk_g = bind_weight(g, t, &L->off_wk, &m->total_q8_bytes, &m->all_q8_0);
        L->wk = (const ai_block_q8_0 *)L->wk_g.data;

        snprintf(name, sizeof(name), "blk.%u.attn_v.weight", l);
        if (!(t = must_find_weight(g, name))) goto fail;
        L->wv_g = bind_weight(g, t, &L->off_wv, &m->total_q8_bytes, &m->all_q8_0);
        L->wv = (const ai_block_q8_0 *)L->wv_g.data;

        snprintf(name, sizeof(name), "blk.%u.attn_output.weight", l);
        if (!(t = must_find_weight(g, name))) goto fail;
        L->wo_g = bind_weight(g, t, &L->off_wo, &m->total_q8_bytes, &m->all_q8_0);
        L->wo = (const ai_block_q8_0 *)L->wo_g.data;

        snprintf(name, sizeof(name), "blk.%u.ffn_gate.weight", l);
        if (!(t = must_find_weight(g, name))) goto fail;
        L->wgate_g = bind_weight(g, t, &L->off_wgate, &m->total_q8_bytes, &m->all_q8_0);
        L->wgate = (const ai_block_q8_0 *)L->wgate_g.data;

        snprintf(name, sizeof(name), "blk.%u.ffn_up.weight", l);
        if (!(t = must_find_weight(g, name))) goto fail;
        L->wup_g = bind_weight(g, t, &L->off_wup, &m->total_q8_bytes, &m->all_q8_0);
        L->wup = (const ai_block_q8_0 *)L->wup_g.data;

        snprintf(name, sizeof(name), "blk.%u.ffn_down.weight", l);
        if (!(t = must_find_weight(g, name))) goto fail;
        L->wdown_g = bind_weight(g, t, &L->off_wdown, &m->total_q8_bytes, &m->all_q8_0);
        L->wdown = (const ai_block_q8_0 *)L->wdown_g.data;
    }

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

    uint32_t half = m->head_dim / 2;
    m->rope_inv_freq = malloc(half * sizeof(float));
    m->rope_cos      = malloc(half * sizeof(float));
    m->rope_sin      = malloc(half * sizeof(float));
    for (uint32_t i = 0; i < half; i++) {
        m->rope_inv_freq[i] = powf(m->rope_theta, -2.0f * (float)i / (float)m->head_dim);
    }

    size_t kv_elems = (size_t)m->n_layers * m->max_seq * m->kv_dim;
    m->k_cache = calloc(kv_elems, sizeof(float));
    m->v_cache = calloc(kv_elems, sizeof(float));
    return 0;

fail:
    ai_model_free(m);
    return -1;
}

void ai_model_free(ai_model_t *m)
{
    if (!m) return;
#ifdef AI_HAS_METAL
    ai_metal_model_free(m);
#endif
    free(m->layers);
    free(m->x); free(m->xn); free(m->q); free(m->k); free(m->v);
    free(m->attn_out); free(m->gate); free(m->up); free(m->tmp);
    free(m->scores); free(m->logits); free(m->xq8);
    free(m->rope_inv_freq); free(m->rope_cos); free(m->rope_sin);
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

static void dequant_embed_row(float *out, ai_weight_t w, int32_t token_id, size_t cols)
{
    size_t nb = cols / AI_QK8_0;
    if (w.type == GGUF_TYPE_Q8_0) {
        const ai_block_q8_0 *row = (const ai_block_q8_0 *)w.data + (size_t)token_id * nb;
        for (size_t b = 0; b < nb; b++) {
            float d = ai_fp16_to_f32(row[b].d);
            for (int i = 0; i < AI_QK8_0; i++) out[b * AI_QK8_0 + (size_t)i] = (float)row[b].qs[i] * d;
        }
    } else if (w.type == GGUF_TYPE_Q4_0) {
        const ai_block_q4_0 *row = (const ai_block_q4_0 *)w.data + (size_t)token_id * nb;
        for (size_t b = 0; b < nb; b++) {
            float d = ai_fp16_to_f32(row[b].d);
            for (int j = 0; j < 16; j++) {
                uint8_t byte = row[b].qs[j];
                out[b * 32 + (size_t)j]      = (float)((int)(byte & 0x0fu) - 8) * d;
                out[b * 32 + (size_t)j + 16] = (float)((int)(byte >> 4) - 8) * d;
            }
        }
    } else if (w.type == GGUF_TYPE_F16) {
        const uint16_t *row = (const uint16_t *)w.data + (size_t)token_id * cols;
        for (size_t i = 0; i < cols; i++) out[i] = ai_fp16_to_f32(row[i]);
    } else if (w.type == GGUF_TYPE_BF16) {
        const uint16_t *row = (const uint16_t *)w.data + (size_t)token_id * cols;
        for (size_t i = 0; i < cols; i++) {
            uint32_t u = ((uint32_t)row[i]) << 16;
            memcpy(&out[i], &u, 4);
        }
    } else {
        memcpy(out, (const float *)w.data + (size_t)token_id * cols, cols * sizeof(float));
    }
}

static void run_matvec_q8(float *y, const ai_block_q8_0 *W, const ai_block_q8_0 *x,
                          size_t rows, size_t nblocks, ai_backend_t backend, int nthreads);

static void run_matvec_weight(float *y, ai_weight_t w, const float *xf, const ai_block_q8_0 *xq,
                              size_t rows, size_t cols, ai_backend_t backend, int nthreads)
{
    size_t nb = cols / AI_QK8_0;
    if (w.type == GGUF_TYPE_Q8_0) {
        run_matvec_q8(y, (const ai_block_q8_0 *)w.data, xq, rows, nb, backend, nthreads);
    } else if (w.type == GGUF_TYPE_Q4_0) {
        if (backend == AI_BACKEND_REF) c_matvec_q4_0(y, (const ai_block_q4_0 *)w.data, xq, rows, nb);
        else if (nthreads > 1) ai_matvec_q4_0_mt(y, (const ai_block_q4_0 *)w.data, xq, rows, nb, nthreads);
        else ai_matvec_q4_0(y, (const ai_block_q4_0 *)w.data, xq, rows, nb);
    } else if (w.type == GGUF_TYPE_F16) {
        ai_matvec_f16(y, (const uint16_t *)w.data, xf, rows, cols);
    } else if (w.type == GGUF_TYPE_BF16) {
        ai_matvec_bf16(y, (const uint16_t *)w.data, xf, rows, cols);
    } else {
        if (backend == AI_BACKEND_REF) c_matvec_f32(y, (const float *)w.data, xf, rows, cols);
        else if (backend == AI_BACKEND_CVEC) cvec_matvec_f32(y, (const float *)w.data, xf, rows, cols);
        else ai_matvec_f32_mt(y, (const float *)w.data, xf, rows, cols, nthreads);
    }
}

static void rope_prepare_pos(ai_model_t *m, uint32_t pos)
{
    uint32_t half = m->head_dim / 2;
    for (uint32_t i = 0; i < half; i++) {
        float ang = (float)pos * m->rope_inv_freq[i];
        m->rope_cos[i] = cosf(ang);
        m->rope_sin[i] = sinf(ang);
    }
}

static void rope_neox_fast(const ai_model_t *m, float *vec, uint32_t n_heads, ai_backend_t backend)
{
    uint32_t half = m->head_dim / 2;
    for (uint32_t h = 0; h < n_heads; h++) {
        float *head = vec + (size_t)h * m->head_dim;
        if (backend == AI_BACKEND_ASM) {
            ai_rope_apply_f32(head, m->rope_cos, m->rope_sin, half);
        } else {
            for (uint32_t i = 0; i < half; i++) {
                float c = m->rope_cos[i], s = m->rope_sin[i];
                float v0 = head[i], v1 = head[i + half];
                head[i]        = v0 * c - v1 * s;
                head[i + half] = v0 * s + v1 * c;
            }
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

static void run_matvec_q8_multi(const ai_q8_proj_t *projs, int n_projs,
                                const ai_block_q8_0 *x, size_t nblocks,
                                ai_backend_t backend, int nthreads)
{
    if (backend == AI_BACKEND_ASM && nthreads > 1) {
        ai_matvec_q8_0_multi_mt(projs, n_projs, x, nblocks, nthreads);
    } else {
        for (int i = 0; i < n_projs; i++) {
            run_matvec_q8(projs[i].y, projs[i].W, x, projs[i].rows, nblocks, backend, nthreads);
        }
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

    dequant_embed_row(m->x, m->tok_embd_g, token_id, m->n_embd);

    uint32_t kv_mul = m->n_heads / m->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);
    rope_prepare_pos(m, pos);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const ai_layer_t *L = &m->layers[l];
        size_t layer_off = (size_t)l * m->max_seq * m->kv_dim;
        float *kc_pos = m->k_cache + layer_off + (size_t)pos * m->kv_dim;
        float *vc_pos = m->v_cache + layer_off + (size_t)pos * m->kv_dim;

        run_rmsnorm(m->xn, m->x, L->attn_norm, m->n_embd, m->rms_eps, backend);
        if (m->all_q8_0) {
            ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);
            ai_q8_proj_t qkv[3] = {
                { m->q,   L->wq, m->q_dim  },
                { kc_pos, L->wk, m->kv_dim },
                { vc_pos, L->wv, m->kv_dim },
            };
            run_matvec_q8_multi(qkv, 3, m->xq8, nb_embd, backend, nthreads);
        } else {
            ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);
            run_matvec_weight(m->q,   L->wq_g, m->xn, m->xq8, m->q_dim,  m->n_embd, backend, nthreads);
            run_matvec_weight(kc_pos, L->wk_g, m->xn, m->xq8, m->kv_dim, m->n_embd, backend, nthreads);
            run_matvec_weight(vc_pos, L->wv_g, m->xn, m->xq8, m->kv_dim, m->n_embd, backend, nthreads);
        }

        if (L->attn_q_norm) {
            for (uint32_t h = 0; h < m->n_heads; h++) {
                float *qh = m->q + (size_t)h * m->head_dim;
                run_rmsnorm(qh, qh, L->attn_q_norm, m->head_dim, m->rms_eps, backend);
            }
        }
        if (L->attn_k_norm) {
            for (uint32_t h = 0; h < m->n_kv_heads; h++) {
                float *kh = kc_pos + (size_t)h * m->head_dim;
                run_rmsnorm(kh, kh, L->attn_k_norm, m->head_dim, m->rms_eps, backend);
            }
        }

        rope_neox_fast(m, m->q, m->n_heads, backend);
        rope_neox_fast(m, kc_pos, m->n_kv_heads, backend);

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
                if (backend == AI_BACKEND_ASM) ai_axpy_f32(oh, vt, a, m->head_dim);
                else for (uint32_t d = 0; d < m->head_dim; d++) oh[d] += a * vt[d];
            }
        }

        ai_quantize_q8_0(m->attn_out, m->xq8, m->q_dim);
        run_matvec_weight(m->tmp, L->wo_g, m->attn_out, m->xq8, m->n_embd, m->q_dim, backend, nthreads);
        if (backend == AI_BACKEND_ASM) ai_add_f32(m->x, m->tmp, m->n_embd);
        else for (uint32_t i = 0; i < m->n_embd; i++) m->x[i] += m->tmp[i];

        run_rmsnorm(m->xn, m->x, L->ffn_norm, m->n_embd, m->rms_eps, backend);
        ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);

        if (m->all_q8_0) {
            ai_q8_proj_t gu[2] = {
                { m->gate, L->wgate, m->n_ff },
                { m->up,   L->wup,   m->n_ff },
            };
            run_matvec_q8_multi(gu, 2, m->xq8, nb_embd, backend, nthreads);
        } else {
            run_matvec_weight(m->gate, L->wgate_g, m->xn, m->xq8, m->n_ff, m->n_embd, backend, nthreads);
            run_matvec_weight(m->up,   L->wup_g,   m->xn, m->xq8, m->n_ff, m->n_embd, backend, nthreads);
        }
        silu_mul_f32(m->gate, m->up, m->n_ff);

        ai_quantize_q8_0(m->gate, m->xq8, m->n_ff);
        run_matvec_weight(m->tmp, L->wdown_g, m->gate, m->xq8, m->n_embd, m->n_ff, backend, nthreads);
        if (backend == AI_BACKEND_ASM) ai_add_f32(m->x, m->tmp, m->n_embd);
        else for (uint32_t i = 0; i < m->n_embd; i++) m->x[i] += m->tmp[i];
    }

    run_rmsnorm(m->xn, m->x, m->output_norm, m->n_embd, m->rms_eps, backend);
    ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);
    run_matvec_weight(m->logits, m->lm_head_g, m->xn, m->xq8, m->vocab_size, m->n_embd, backend, nthreads);
    (void)nb_q; (void)nb_ff;
    return m->logits;
}

/* Forward pass for 1 token skipping the LM head (used for non-final prompt tokens) */
static void forward_no_logits(ai_model_t *m, int32_t token_id, uint32_t pos,
                              ai_backend_t backend, int nthreads)
{
    size_t nb_embd = m->n_embd / AI_QK8_0;
    size_t nb_q    = m->q_dim / AI_QK8_0;
    size_t nb_ff   = m->n_ff / AI_QK8_0;

    dequant_embed_row(m->x, m->tok_embd_g, token_id, m->n_embd);

    uint32_t kv_mul = m->n_heads / m->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);
    rope_prepare_pos(m, pos);

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const ai_layer_t *L = &m->layers[l];
        size_t layer_off = (size_t)l * m->max_seq * m->kv_dim;
        float *kc_pos = m->k_cache + layer_off + (size_t)pos * m->kv_dim;
        float *vc_pos = m->v_cache + layer_off + (size_t)pos * m->kv_dim;

        run_rmsnorm(m->xn, m->x, L->attn_norm, m->n_embd, m->rms_eps, backend);
        ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);

        if (m->all_q8_0) {
            ai_q8_proj_t qkv[3] = {
                { m->q,   L->wq, m->q_dim  },
                { kc_pos, L->wk, m->kv_dim },
                { vc_pos, L->wv, m->kv_dim },
            };
            run_matvec_q8_multi(qkv, 3, m->xq8, nb_embd, backend, nthreads);
        } else {
            run_matvec_weight(m->q,   L->wq_g, m->xn, m->xq8, m->q_dim,  m->n_embd, backend, nthreads);
            run_matvec_weight(kc_pos, L->wk_g, m->xn, m->xq8, m->kv_dim, m->n_embd, backend, nthreads);
            run_matvec_weight(vc_pos, L->wv_g, m->xn, m->xq8, m->kv_dim, m->n_embd, backend, nthreads);
        }

        if (L->attn_q_norm) {
            for (uint32_t h = 0; h < m->n_heads; h++) {
                float *qh = m->q + (size_t)h * m->head_dim;
                run_rmsnorm(qh, qh, L->attn_q_norm, m->head_dim, m->rms_eps, backend);
            }
        }
        if (L->attn_k_norm) {
            for (uint32_t h = 0; h < m->n_kv_heads; h++) {
                float *kh = kc_pos + (size_t)h * m->head_dim;
                run_rmsnorm(kh, kh, L->attn_k_norm, m->head_dim, m->rms_eps, backend);
            }
        }

        rope_neox_fast(m, m->q, m->n_heads, backend);
        rope_neox_fast(m, kc_pos, m->n_kv_heads, backend);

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
                for (uint32_t d = 0; d < m->head_dim; d++) oh[d] += a * vt[d];
            }
        }

        ai_quantize_q8_0(m->attn_out, m->xq8, m->q_dim);
        run_matvec_weight(m->tmp, L->wo_g, m->attn_out, m->xq8, m->n_embd, m->q_dim, backend, nthreads);
        for (uint32_t i = 0; i < m->n_embd; i++) m->x[i] += m->tmp[i];

        run_rmsnorm(m->xn, m->x, L->ffn_norm, m->n_embd, m->rms_eps, backend);
        ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);

        if (m->all_q8_0) {
            ai_q8_proj_t gu[2] = {
                { m->gate, L->wgate, m->n_ff },
                { m->up,   L->wup,   m->n_ff },
            };
            run_matvec_q8_multi(gu, 2, m->xq8, nb_embd, backend, nthreads);
        } else {
            run_matvec_weight(m->gate, L->wgate_g, m->xn, m->xq8, m->n_ff, m->n_embd, backend, nthreads);
            run_matvec_weight(m->up,   L->wup_g,   m->xn, m->xq8, m->n_ff, m->n_embd, backend, nthreads);
        }
        silu_mul_f32(m->gate, m->up, m->n_ff);

        ai_quantize_q8_0(m->gate, m->xq8, m->n_ff);
        run_matvec_weight(m->tmp, L->wdown_g, m->gate, m->xq8, m->n_embd, m->n_ff, backend, nthreads);
        (void)nb_q; (void)nb_ff;
        for (uint32_t i = 0; i < m->n_embd; i++) m->x[i] += m->tmp[i];
    }
}

/* 4-token batched CPU prefill step using ARM64 4-token SDOT assembly */
static void prefill_b4_asm(ai_model_t *m, const int32_t *tokens, uint32_t pos0,
                           int compute_last_logits, int nthreads)
{
    size_t nb_embd = m->n_embd / AI_QK8_0;
    size_t nb_q    = m->q_dim / AI_QK8_0;
    size_t nb_ff   = m->n_ff / AI_QK8_0;
    uint32_t kv_mul = m->n_heads / m->n_kv_heads;
    float attn_scale = 1.0f / sqrtf((float)m->head_dim);

    uint32_t max_q8 = m->n_ff > m->q_dim ? m->n_ff : m->q_dim;
    if (m->n_embd > max_q8) max_q8 = m->n_embd;

    float *bx    = malloc(4 * (size_t)m->n_embd * sizeof(float));
    float *bxn   = malloc(4 * (size_t)m->n_embd * sizeof(float));
    float *bq    = malloc(4 * (size_t)m->q_dim  * sizeof(float));
    float *bao   = malloc(4 * (size_t)m->q_dim  * sizeof(float));
    float *bgate = malloc(4 * (size_t)m->n_ff   * sizeof(float));
    float *bup   = malloc(4 * (size_t)m->n_ff   * sizeof(float));
    float *btmp  = malloc(4 * (size_t)m->n_embd * sizeof(float));
    ai_block_q8_0 *bxq = malloc(4 * (size_t)(max_q8 / AI_QK8_0) * sizeof(ai_block_q8_0));

    for (int t = 0; t < 4; t++) {
        dequant_embed_row(bx + (size_t)t * m->n_embd, m->tok_embd_g, tokens[t], m->n_embd);
    }

    for (uint32_t l = 0; l < m->n_layers; l++) {
        const ai_layer_t *L = &m->layers[l];
        size_t layer_off = (size_t)l * m->max_seq * m->kv_dim;
        float *kc_base = m->k_cache + layer_off + (size_t)pos0 * m->kv_dim;
        float *vc_base = m->v_cache + layer_off + (size_t)pos0 * m->kv_dim;

        for (int t = 0; t < 4; t++) {
            ai_rmsnorm_f32(bxn + (size_t)t * m->n_embd, bx + (size_t)t * m->n_embd,
                           L->attn_norm, m->n_embd, m->rms_eps);
            ai_quantize_q8_0(bxn + (size_t)t * m->n_embd, bxq + (size_t)t * nb_embd, m->n_embd);
        }

        /* Each weight matrix read ONCE across all 4 tokens! */
        ai_matmul_q8_0_b4_mt(bq,      L->wq, bxq, m->q_dim,  nb_embd, m->q_dim,  nthreads);
        ai_matmul_q8_0_b4_mt(kc_base, L->wk, bxq, m->kv_dim, nb_embd, m->kv_dim, nthreads);
        ai_matmul_q8_0_b4_mt(vc_base, L->wv, bxq, m->kv_dim, nb_embd, m->kv_dim, nthreads);

        for (int t = 0; t < 4; t++) {
            uint32_t pos = pos0 + (uint32_t)t;
            float *qt = bq + (size_t)t * m->q_dim;
            float *kt = kc_base + (size_t)t * m->kv_dim;
            if (L->attn_q_norm) {
                for (uint32_t h = 0; h < m->n_heads; h++) {
                    ai_rmsnorm_f32(qt + h * m->head_dim, qt + h * m->head_dim,
                                   L->attn_q_norm, m->head_dim, m->rms_eps);
                }
            }
            if (L->attn_k_norm) {
                for (uint32_t h = 0; h < m->n_kv_heads; h++) {
                    ai_rmsnorm_f32(kt + h * m->head_dim, kt + h * m->head_dim,
                                   L->attn_k_norm, m->head_dim, m->rms_eps);
                }
            }
            rope_prepare_pos(m, pos);
            rope_neox_fast(m, qt, m->n_heads, AI_BACKEND_ASM);
            rope_neox_fast(m, kt, m->n_kv_heads, AI_BACKEND_ASM);

            float *aot = bao + (size_t)t * m->q_dim;
            for (uint32_t h = 0; h < m->n_heads; h++) {
                uint32_t kvh = h / kv_mul;
                const float *qh = qt + (size_t)h * m->head_dim;
                float *oh = aot + (size_t)h * m->head_dim;
                for (uint32_t s = 0; s <= pos; s++) {
                    const float *ks = m->k_cache + layer_off + (size_t)s * m->kv_dim + (size_t)kvh * m->head_dim;
                    m->scores[s] = ai_dot_f32(qh, ks, m->head_dim) * attn_scale;
                }
                softmax_f32(m->scores, pos + 1);
                memset(oh, 0, m->head_dim * sizeof(float));
                for (uint32_t s = 0; s <= pos; s++) {
                    float a = m->scores[s];
                    const float *vs = m->v_cache + layer_off + (size_t)s * m->kv_dim + (size_t)kvh * m->head_dim;
                    ai_axpy_f32(oh, vs, a, m->head_dim);
                }
            }
            ai_quantize_q8_0(aot, bxq + (size_t)t * nb_q, m->q_dim);
        }

        ai_matmul_q8_0_b4_mt(btmp, L->wo, bxq, m->n_embd, nb_q, m->n_embd, nthreads);
        ai_add_f32(bx, btmp, 4 * (size_t)m->n_embd);

        for (int t = 0; t < 4; t++) {
            ai_rmsnorm_f32(bxn + (size_t)t * m->n_embd, bx + (size_t)t * m->n_embd,
                           L->ffn_norm, m->n_embd, m->rms_eps);
            ai_quantize_q8_0(bxn + (size_t)t * m->n_embd, bxq + (size_t)t * nb_embd, m->n_embd);
        }

        ai_matmul_q8_0_b4_mt(bgate, L->wgate, bxq, m->n_ff, nb_embd, m->n_ff, nthreads);
        ai_matmul_q8_0_b4_mt(bup,   L->wup,   bxq, m->n_ff, nb_embd, m->n_ff, nthreads);
        silu_mul_f32(bgate, bup, 4 * m->n_ff);

        for (int t = 0; t < 4; t++) {
            ai_quantize_q8_0(bgate + (size_t)t * m->n_ff, bxq + (size_t)t * nb_ff, m->n_ff);
        }
        ai_matmul_q8_0_b4_mt(btmp, L->wdown, bxq, m->n_embd, nb_ff, m->n_embd, nthreads);
        ai_add_f32(bx, btmp, 4 * (size_t)m->n_embd);
    }

    if (compute_last_logits) {
        ai_rmsnorm_f32(m->xn, bx + 3 * (size_t)m->n_embd, m->output_norm, m->n_embd, m->rms_eps);
        ai_quantize_q8_0(m->xn, m->xq8, m->n_embd);
        run_matvec_q8(m->logits, m->lm_head, m->xq8, m->vocab_size, nb_embd, AI_BACKEND_ASM, nthreads);
    }

    free(bx); free(bxn); free(bq); free(bao); free(bgate); free(bup); free(btmp); free(bxq);
}

const float *ai_model_prefill(ai_model_t *m, const int32_t *tokens, size_t n_tokens,
                              uint32_t pos0, ai_backend_t backend, int nthreads)
{
    if (n_tokens == 0 || pos0 + n_tokens > m->max_seq) return NULL;
#ifdef AI_HAS_METAL
    if (backend == AI_BACKEND_METAL) {
        return ai_metal_model_prefill(m, tokens, n_tokens, pos0);
    }
#endif
    size_t i = 0;
    if (backend == AI_BACKEND_ASM && m->all_q8_0) {
        while (i + 4 <= n_tokens) {
            int is_last = (i + 4 == n_tokens);
            prefill_b4_asm(m, tokens + i, pos0 + (uint32_t)i, is_last, nthreads);
            i += 4;
            if (is_last) return m->logits;
        }
    }
    for (; i + 1 < n_tokens; i++) {
        forward_no_logits(m, tokens[i], pos0 + (uint32_t)i, backend, nthreads);
    }
    return ai_model_forward(m, tokens[n_tokens - 1], pos0 + (uint32_t)(n_tokens - 1), backend, nthreads);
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
