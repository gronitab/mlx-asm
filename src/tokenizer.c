#include "tokenizer.h"
#include "unicode_tables.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a(const char *s, size_t len)
{
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static uint32_t next_pow2(uint32_t x)
{
    uint32_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

static void init_gpt2_byte_maps(ai_tokenizer_t *tok)
{
    for (int i = 0; i < 512; i++) tok->cp_to_byte[i] = -1;
    int extra = 256;
    for (int b = 0; b < 256; b++) {
        int cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = b;
        } else {
            cp = extra++;
        }
        tok->cp_to_byte[cp] = (int16_t)b;
        if (cp < 0x80) {
            tok->byte_to_utf8[b][0] = (char)cp;
            tok->byte_to_utf8_len[b] = 1;
        } else {
            tok->byte_to_utf8[b][0] = (char)(0xC0 | (cp >> 6));
            tok->byte_to_utf8[b][1] = (char)(0x80 | (cp & 0x3F));
            tok->byte_to_utf8_len[b] = 2;
        }
    }
}

static int32_t vocab_lookup(const ai_tokenizer_t *tok, const char *s, size_t len)
{
    uint32_t mask = tok->vocab_cap - 1;
    uint32_t slot = (uint32_t)fnv1a(s, len) & mask;
    for (;;) {
        int32_t id = tok->vocab_tab[slot];
        if (id < 0) return -1;
        if (tok->g->token_lens[id] == len && memcmp(tok->g->token_ptrs[id], s, len) == 0) {
            return id;
        }
        slot = (slot + 1) & mask;
    }
}

static int32_t vocab_lookup_normal(const ai_tokenizer_t *tok, const char *s, size_t len)
{
    int32_t id = vocab_lookup(tok, s, len);
    if (id < 0) return -1;
    if (tok->g->token_types) {
        int32_t tt = tok->g->token_types[id];
        if (tt == 3 || tt == 5) return -1;
    }
    return id;
}

static int32_t merge_lookup(const ai_tokenizer_t *tok, const char *a, size_t alen,
                            const char *b, size_t blen)
{
    size_t total = alen + 1 + blen;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < alen; i++) { h ^= (uint8_t)a[i]; h *= 1099511628211ULL; }
    h ^= (uint8_t)' '; h *= 1099511628211ULL;
    for (size_t i = 0; i < blen; i++) { h ^= (uint8_t)b[i]; h *= 1099511628211ULL; }

    uint32_t mask = tok->merge_cap - 1;
    uint32_t slot = (uint32_t)h & mask;
    for (;;) {
        int32_t rank = tok->merge_tab[slot];
        if (rank < 0) return -1;
        if (tok->g->merge_lens[rank] == total) {
            const char *m = tok->g->merge_ptrs[rank];
            if (m[alen] == ' ' && memcmp(m, a, alen) == 0 && memcmp(m + alen + 1, b, blen) == 0) {
                return rank;
            }
        }
        slot = (slot + 1) & mask;
    }
}

static int cmp_special_desc(const void *a, const void *b)
{
    const ai_special_tok_t *sa = (const ai_special_tok_t *)a;
    const ai_special_tok_t *sb = (const ai_special_tok_t *)b;
    if (sb->len != sa->len) return (sb->len > sa->len) ? 1 : -1;
    return (sa->id < sb->id) ? -1 : (sa->id > sb->id ? 1 : 0);
}

int ai_tokenizer_init(ai_tokenizer_t *tok, const gguf_file_t *g)
{
    memset(tok, 0, sizeof(*tok));
    tok->g = g;
    init_gpt2_byte_maps(tok);

    /* Qwen4 uses ignore_merges=true (check whole pre-tokenized word in vocab first) */
    tok->ignore_merges = (strcmp(g->tok_pre, "qwen4") == 0) ? 1 : 0;

    tok->vocab_cap = next_pow2(g->vocab_size * 2 + 16);
    tok->vocab_tab = malloc(tok->vocab_cap * sizeof(int32_t));
    for (uint32_t i = 0; i < tok->vocab_cap; i++) tok->vocab_tab[i] = -1;

    uint32_t vmask = tok->vocab_cap - 1;
    for (uint32_t id = 0; id < g->vocab_size; id++) {
        uint32_t slot = (uint32_t)fnv1a(g->token_ptrs[id], g->token_lens[id]) & vmask;
        while (tok->vocab_tab[slot] >= 0) slot = (slot + 1) & vmask;
        tok->vocab_tab[slot] = (int32_t)id;
    }

    tok->merge_cap = next_pow2(g->n_merges * 2 + 16);
    tok->merge_tab = malloc(tok->merge_cap * sizeof(int32_t));
    for (uint32_t i = 0; i < tok->merge_cap; i++) tok->merge_tab[i] = -1;

    uint32_t mmask = tok->merge_cap - 1;
    for (uint32_t rank = 0; rank < g->n_merges; rank++) {
        uint32_t slot = (uint32_t)fnv1a(g->merge_ptrs[rank], g->merge_lens[rank]) & mmask;
        while (tok->merge_tab[slot] >= 0) slot = (slot + 1) & mmask;
        tok->merge_tab[slot] = (int32_t)rank;
    }

    /* Collect all control/special tokens (token_type == 3 in GGUF) sorted longest-first */
    if (g->token_types) {
        size_t n_sp = 0;
        for (uint32_t id = 0; id < g->vocab_size; id++) {
            if (g->token_types[id] == 3 && g->token_lens[id] > 0) n_sp++;
        }
        if (n_sp > 0) {
            tok->specials = malloc(n_sp * sizeof(ai_special_tok_t));
            size_t k = 0;
            for (uint32_t id = 0; id < g->vocab_size; id++) {
                if (g->token_types[id] == 3 && g->token_lens[id] > 0) {
                    tok->specials[k].str = g->token_ptrs[id];
                    tok->specials[k].len = g->token_lens[id];
                    tok->specials[k].id  = (int32_t)id;
                    tok->special_first[(uint8_t)g->token_ptrs[id][0]] = 1;
                    k++;
                }
            }
            tok->n_specials = k;
            qsort(tok->specials, tok->n_specials, sizeof(ai_special_tok_t), cmp_special_desc);
        }
    } else {
        static const char *FALLBACK_SPECIALS[] = {
            "<|im_start|>", "<|im_end|>", "<|endoftext|>",
            "<think>", "</think>",
            "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>",
            "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
            "<|image_pad|>", "<|video_pad|>",
            "<|audio_start|>", "<|audio_end|>", "<|audio_pad|>"
        };
        size_t max_sp = sizeof(FALLBACK_SPECIALS) / sizeof(FALLBACK_SPECIALS[0]);
        tok->specials = malloc(max_sp * sizeof(ai_special_tok_t));
        size_t k = 0;
        for (size_t i = 0; i < max_sp; i++) {
            uint32_t slen = (uint32_t)strlen(FALLBACK_SPECIALS[i]);
            int32_t id = vocab_lookup(tok, FALLBACK_SPECIALS[i], slen);
            if (id >= 0) {
                tok->specials[k].str = g->token_ptrs[id];
                tok->specials[k].len = slen;
                tok->specials[k].id  = id;
                tok->special_first[(uint8_t)FALLBACK_SPECIALS[i][0]] = 1;
                k++;
            }
        }
        tok->n_specials = k;
        qsort(tok->specials, tok->n_specials, sizeof(ai_special_tok_t), cmp_special_desc);
    }

    return 0;
}

void ai_tokenizer_free(ai_tokenizer_t *tok)
{
    if (!tok) return;
    free(tok->vocab_tab);
    free(tok->merge_tab);
    free(tok->specials);
    memset(tok, 0, sizeof(*tok));
}

/* ============================================================================
 * Fast GPT-2 Byte-Level BPE with ignore_merges + O(n log n) Priority Queue
 * ============================================================================ */

typedef struct {
    uint32_t off;
    uint32_t len;
    int32_t  prev;
    int32_t  next;
    uint8_t  alive;
} bpe_sym_t;

typedef struct {
    int32_t  rank;
    int32_t  left;
    int32_t  right;
    uint32_t left_len;
    uint32_t right_len;
} bpe_pair_t;

typedef struct {
    bpe_pair_t *data;
    size_t      len;
    size_t      cap;
    int         is_heap;
} bpe_pq_t;

static inline int pair_less(const bpe_pair_t *a, const bpe_pair_t *b)
{
    if (a->rank != b->rank) return a->rank < b->rank;
    return a->left < b->left;
}

static void pq_push(bpe_pq_t *pq, bpe_pair_t item)
{
    if (pq->len >= pq->cap) {
        size_t ncap = pq->cap * 2;
        bpe_pair_t *nd = malloc(ncap * sizeof(bpe_pair_t));
        memcpy(nd, pq->data, pq->len * sizeof(bpe_pair_t));
        if (pq->is_heap) free(pq->data);
        pq->data = nd;
        pq->cap = ncap;
        pq->is_heap = 1;
    }
    size_t i = pq->len++;
    pq->data[i] = item;
    while (i > 0) {
        size_t p = (i - 1) >> 1;
        if (!pair_less(&pq->data[i], &pq->data[p])) break;
        bpe_pair_t tmp = pq->data[p];
        pq->data[p] = pq->data[i];
        pq->data[i] = tmp;
        i = p;
    }
}

static bpe_pair_t pq_pop(bpe_pq_t *pq)
{
    bpe_pair_t top = pq->data[0];
    pq->len--;
    if (pq->len > 0) {
        pq->data[0] = pq->data[pq->len];
        size_t i = 0;
        for (;;) {
            size_t l = (i << 1) + 1;
            size_t r = l + 1;
            size_t best = i;
            if (l < pq->len && pair_less(&pq->data[l], &pq->data[best])) best = l;
            if (r < pq->len && pair_less(&pq->data[r], &pq->data[best])) best = r;
            if (best == i) break;
            bpe_pair_t tmp = pq->data[i];
            pq->data[i] = pq->data[best];
            pq->data[best] = tmp;
            i = best;
        }
    }
    return top;
}

/* Run GPT-2 byte-level BPE on a single pre-tokenized chunk */
static size_t encode_chunk(const ai_tokenizer_t *tok, const char *chunk, size_t clen,
                           int32_t *out, size_t max_out)
{
    if (clen == 0 || max_out == 0) return 0;

    char stack_map[1024];
    char *mapped = (clen <= 512) ? stack_map : malloc(clen * 2);
    size_t mlen = 0;
    for (size_t i = 0; i < clen; i++) {
        uint8_t b = (uint8_t)chunk[i];
        uint8_t ulen = tok->byte_to_utf8_len[b];
        memcpy(mapped + mlen, tok->byte_to_utf8[b], ulen);
        mlen += ulen;
    }

    /* Fast path: single byte OR Qwen4 ignore_merges whole-word vocab hit */
    if (clen == 1 || tok->ignore_merges) {
        int32_t id = vocab_lookup_normal(tok, mapped, mlen);
        if (id >= 0) {
            out[0] = id;
            if (mapped != stack_map) free(mapped);
            return 1;
        }
        if (clen == 1) {
            if (mapped != stack_map) free(mapped);
            return 0;
        }
    }

    bpe_sym_t stack_syms[512];
    bpe_sym_t *syms = (clen <= 512) ? stack_syms : malloc(clen * sizeof(bpe_sym_t));
    uint32_t off = 0;
    for (size_t i = 0; i < clen; i++) {
        uint8_t ulen = tok->byte_to_utf8_len[(uint8_t)chunk[i]];
        syms[i].off   = off;
        syms[i].len   = ulen;
        syms[i].prev  = (int32_t)i - 1;
        syms[i].next  = (i + 1 < clen) ? (int32_t)(i + 1) : -1;
        syms[i].alive = 1;
        off += ulen;
    }

    if (clen <= 32) {
        /* Tight linear scan for tiny words (zero PQ overhead) */
        for (;;) {
            int32_t best_rank = 0x7fffffff;
            int32_t best_l = -1;
            for (int32_t i = 0; i >= 0; i = syms[i].next) {
                int32_t r = syms[i].next;
                if (r < 0) break;
                int32_t rank = merge_lookup(tok, mapped + syms[i].off, syms[i].len,
                                            mapped + syms[r].off, syms[r].len);
                if (rank >= 0 && rank < best_rank) {
                    best_rank = rank;
                    best_l = i;
                }
            }
            if (best_l < 0) break;
            int32_t r = syms[best_l].next;
            int32_t nxt = syms[r].next;
            syms[best_l].len += syms[r].len;
            syms[best_l].next = nxt;
            if (nxt >= 0) syms[nxt].prev = best_l;
            syms[r].alive = 0;
        }
    } else {
        /* O(n log n) lazy-deletion min-heap for longer chunks (e.g. minified code / banners) */
        bpe_pair_t stack_pq[256];
        bpe_pq_t pq = { stack_pq, 0, 256, 0 };
        for (size_t i = 0; i + 1 < clen; i++) {
            int32_t rank = merge_lookup(tok, mapped + syms[i].off, syms[i].len,
                                        mapped + syms[i + 1].off, syms[i + 1].len);
            if (rank >= 0) {
                bpe_pair_t item = { rank, (int32_t)i, (int32_t)(i + 1), syms[i].len, syms[i + 1].len };
                pq_push(&pq, item);
            }
        }
        while (pq.len > 0) {
            bpe_pair_t top = pq_pop(&pq);
            int32_t l = top.left, r = top.right;
            if (!syms[l].alive || !syms[r].alive || syms[l].next != r ||
                syms[l].len != top.left_len || syms[r].len != top.right_len) {
                continue;
            }
            int32_t nxt = syms[r].next;
            syms[l].len += syms[r].len;
            syms[l].next = nxt;
            if (nxt >= 0) syms[nxt].prev = l;
            syms[r].alive = 0;

            int32_t prv = syms[l].prev;
            if (prv >= 0) {
                int32_t rk = merge_lookup(tok, mapped + syms[prv].off, syms[prv].len,
                                          mapped + syms[l].off, syms[l].len);
                if (rk >= 0) {
                    bpe_pair_t item = { rk, prv, l, syms[prv].len, syms[l].len };
                    pq_push(&pq, item);
                }
            }
            if (nxt >= 0) {
                int32_t rk = merge_lookup(tok, mapped + syms[l].off, syms[l].len,
                                          mapped + syms[nxt].off, syms[nxt].len);
                if (rk >= 0) {
                    bpe_pair_t item = { rk, l, nxt, syms[l].len, syms[nxt].len };
                    pq_push(&pq, item);
                }
            }
        }
        if (pq.is_heap) free(pq.data);
    }

    size_t written = 0;
    for (int32_t i = 0; i >= 0 && written < max_out; i = syms[i].next) {
        int32_t id = vocab_lookup_normal(tok, mapped + syms[i].off, syms[i].len);
        if (id >= 0) out[written++] = id;
    }

    if (syms != stack_syms) free(syms);
    if (mapped != stack_map) free(mapped);
    return written;
}

/* ============================================================================
 * Exact Qwen4 Pre-Tokenizer (matches tokenizer.json Split Regex 1:1):
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   | [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
 *   | \p{N}
 *   |  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 * ============================================================================ */

static inline uint32_t utf8_decode(const char *s, size_t pos, size_t len, size_t *out_clen)
{
    unsigned char c = (unsigned char)s[pos];
    if (c < 0x80u) {
        *out_clen = 1;
        return (uint32_t)c;
    }
    if ((c & 0xE0u) == 0xC0u && pos + 1 < len && ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((unsigned char)s[pos + 1] & 0x3Fu);
        if (cp >= 0x80u) { *out_clen = 2; return cp; }
    } else if ((c & 0xF0u) == 0xE0u && pos + 2 < len &&
               ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u &&
               ((unsigned char)s[pos + 2] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c & 0x0Fu) << 12) |
                      ((uint32_t)((unsigned char)s[pos + 1] & 0x3Fu) << 6) |
                      (uint32_t)((unsigned char)s[pos + 2] & 0x3Fu);
        if (cp >= 0x800u) { *out_clen = 3; return cp; }
    } else if ((c & 0xF8u) == 0xF0u && pos + 3 < len &&
               ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u &&
               ((unsigned char)s[pos + 2] & 0xC0u) == 0x80u &&
               ((unsigned char)s[pos + 3] & 0xC0u) == 0x80u) {
        uint32_t cp = ((uint32_t)(c & 0x07u) << 18) |
                      ((uint32_t)((unsigned char)s[pos + 1] & 0x3Fu) << 12) |
                      ((uint32_t)((unsigned char)s[pos + 2] & 0x3Fu) << 6) |
                      (uint32_t)((unsigned char)s[pos + 3] & 0x3Fu);
        if (cp >= 0x10000u && cp <= 0x10FFFFu) { *out_clen = 4; return cp; }
    }
    /* Invalid UTF-8 byte: treat as single non-letter/non-number/non-ws byte */
    *out_clen = 1;
    return 0xFFFDu;
}

static inline int is_ascii_ci(char a, char lower_b)
{
    if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
    return a == lower_b;
}

static inline int is_LM(uint32_t cp) { return ucp_is_L(cp) || ucp_is_M(cp); }
static inline int is_punct_or_sym(uint32_t cp) { return !ucp_is_ws(cp) && !ucp_is_L(cp) && !ucp_is_M(cp) && !ucp_is_N(cp); }

static size_t qwen4_next_chunk(const char *s, size_t pos, size_t len)
{
    /* 1. (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[pos] == '\'' && pos + 1 < len) {
        char c1 = s[pos + 1];
        if (is_ascii_ci(c1, 's') || is_ascii_ci(c1, 't') ||
            is_ascii_ci(c1, 'm') || is_ascii_ci(c1, 'd')) {
            return pos + 2;
        }
        if (pos + 2 < len) {
            char c2 = s[pos + 2];
            if ((is_ascii_ci(c1, 'r') && is_ascii_ci(c2, 'e')) ||
                (is_ascii_ci(c1, 'v') && is_ascii_ci(c2, 'e')) ||
                (is_ascii_ci(c1, 'l') && is_ascii_ci(c2, 'l'))) {
                return pos + 3;
            }
        }
    }

    size_t clen0 = 0;
    uint32_t cp0 = utf8_decode(s, pos, len, &clen0);

    /* 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (is_LM(cp0)) {
        size_t p = pos + clen0;
        while (p < len) {
            size_t cl = 0;
            uint32_t cp = utf8_decode(s, p, len, &cl);
            if (!is_LM(cp)) break;
            p += cl;
        }
        return p;
    }
    if (cp0 != '\r' && cp0 != '\n' && !ucp_is_N(cp0) && pos + clen0 < len) {
        size_t clen1 = 0;
        uint32_t cp1 = utf8_decode(s, pos + clen0, len, &clen1);
        if (is_LM(cp1)) {
            size_t p = pos + clen0 + clen1;
            while (p < len) {
                size_t cl = 0;
                uint32_t cp = utf8_decode(s, p, len, &cl);
                if (!is_LM(cp)) break;
                p += cl;
            }
            return p;
        }
    }

    /* 3. \p{N} */
    if (ucp_is_N(cp0)) {
        return pos + clen0;
    }

    /* 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    if (cp0 == ' ' && pos + 1 < len) {
        size_t clen1 = 0;
        uint32_t cp1 = utf8_decode(s, pos + 1, len, &clen1);
        if (is_punct_or_sym(cp1)) {
            size_t p = pos + 1 + clen1;
            while (p < len) {
                size_t cl = 0;
                uint32_t cp = utf8_decode(s, p, len, &cl);
                if (!is_punct_or_sym(cp)) break;
                p += cl;
            }
            while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
            return p;
        }
    }
    if (is_punct_or_sym(cp0)) {
        size_t p = pos + clen0;
        while (p < len) {
            size_t cl = 0;
            uint32_t cp = utf8_decode(s, p, len, &cl);
            if (!is_punct_or_sym(cp)) break;
            p += cl;
        }
        while (p < len && (s[p] == '\r' || s[p] == '\n')) p++;
        return p;
    }

    /* Remaining branches all start with \s:
       5. \s*[\r\n]+
       6. \s+(?!\S)
       7. \s+ */
    size_t p = pos;
    size_t last_nl_end = 0;
    size_t last_ws_start = pos;
    while (p < len) {
        size_t cl = 0;
        uint32_t cp = utf8_decode(s, p, len, &cl);
        if (!ucp_is_ws(cp)) break;
        last_ws_start = p;
        p += cl;
        if (cp == '\r' || cp == '\n') last_nl_end = p;
    }

    /* 5. \s*[\r\n]+ matches up through the last \r or \n in the contiguous \s run */
    if (last_nl_end > pos) {
        return last_nl_end;
    }

    /* 6. \s+(?!\S): at end of segment consume all ws; before \S leave the last ws char */
    if (p == len) {
        return p;
    }
    if (last_ws_start > pos) {
        return last_ws_start;
    }

    /* 7. \s+ (single whitespace char followed by \S) */
    return (p > pos) ? p : (pos + clen0);
}

static size_t encode_plain_segment(const ai_tokenizer_t *tok, const char *s, size_t len,
                                   int32_t *out_ids, size_t max_out)
{
    size_t pos = 0, out_n = 0;
    while (pos < len && out_n < max_out) {
        size_t end = qwen4_next_chunk(s, pos, len);
        if (end <= pos) end = pos + 1;
        out_n += encode_chunk(tok, s + pos, end - pos, out_ids + out_n, max_out - out_n);
        pos = end;
    }
    return out_n;
}

static int32_t match_special_at(const ai_tokenizer_t *tok, const char *s, size_t pos, size_t len,
                                size_t *out_slen)
{
    if (!tok->special_first[(uint8_t)s[pos]]) return -1;
    for (size_t i = 0; i < tok->n_specials; i++) {
        uint32_t slen = tok->specials[i].len;
        if (pos + slen <= len && memcmp(s + pos, tok->specials[i].str, slen) == 0) {
            *out_slen = slen;
            return tok->specials[i].id;
        }
    }
    return -1;
}

size_t ai_tokenizer_encode_ex(const ai_tokenizer_t *tok, const char *text, size_t len,
                              int32_t *out_ids, size_t max_out, int allow_special)
{
    if (!tok || !text || len == 0 || max_out == 0) return 0;
    if (!allow_special || tok->n_specials == 0) {
        return encode_plain_segment(tok, text, len, out_ids, max_out);
    }

    /* Split on special tokens FIRST (matching HF tokenizers AddedVocabulary splitting),
       then run Qwen4 pre-tokenization + BPE independently on each plain span. */
    size_t out_n = 0;
    size_t seg_start = 0;
    size_t pos = 0;
    while (pos < len && out_n < max_out) {
        size_t slen = 0;
        int32_t sp_id = match_special_at(tok, text, pos, len, &slen);
        if (sp_id >= 0) {
            if (pos > seg_start) {
                out_n += encode_plain_segment(tok, text + seg_start, pos - seg_start,
                                              out_ids + out_n, max_out - out_n);
            }
            if (out_n < max_out) out_ids[out_n++] = sp_id;
            pos += slen;
            seg_start = pos;
        } else {
            pos++;
        }
    }
    if (seg_start < len && out_n < max_out) {
        out_n += encode_plain_segment(tok, text + seg_start, len - seg_start,
                                      out_ids + out_n, max_out - out_n);
    }
    return out_n;
}

size_t ai_tokenizer_encode(const ai_tokenizer_t *tok, const char *text,
                           int32_t *out_ids, size_t max_out)
{
    if (!text) return 0;
    return ai_tokenizer_encode_ex(tok, text, strlen(text), out_ids, max_out, 1);
}

size_t ai_tokenizer_decode_piece(const ai_tokenizer_t *tok, int32_t id,
                                 char *buf, size_t buf_cap)
{
    if (id < 0 || (uint32_t)id >= tok->g->vocab_size) return 0;
    /* Control/special tokens (token_type == 3 in GGUF) print raw */
    const char *s = tok->g->token_ptrs[id];
    uint32_t len = tok->g->token_lens[id];
    if (tok->g->token_types && tok->g->token_types[id] == 3) {
        size_t n = len < buf_cap ? len : buf_cap;
        memcpy(buf, s, n);
        return n;
    }

    size_t out = 0;
    uint32_t i = 0;
    while (i < len && out < buf_cap) {
        unsigned char c = (unsigned char)s[i];
        int cp = -1;
        if (c < 0x80) {
            cp = c;
            i += 1;
        } else if ((c & 0xE0) == 0xC0 && i + 1 < len) {
            cp = ((c & 0x1F) << 6) | ((unsigned char)s[i + 1] & 0x3F);
            i += 2;
        } else {
            buf[out++] = (char)c;
            i += 1;
            continue;
        }
        if (cp >= 0 && cp < 512 && tok->cp_to_byte[cp] >= 0) {
            buf[out++] = (char)tok->cp_to_byte[cp];
        } else if (cp < 0x80) {
            buf[out++] = (char)cp;
        }
    }
    return out;
}
