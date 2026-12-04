#include "tokenizer.h"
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

int ai_tokenizer_init(ai_tokenizer_t *tok, const gguf_file_t *g)
{
    memset(tok, 0, sizeof(*tok));
    tok->g = g;
    init_gpt2_byte_maps(tok);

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
    return 0;
}

void ai_tokenizer_free(ai_tokenizer_t *tok)
{
    if (!tok) return;
    free(tok->vocab_tab);
    free(tok->merge_tab);
    memset(tok, 0, sizeof(*tok));
}

typedef struct {
    char *s;
    size_t len;
} sym_t;

/* Run GPT-2 byte-level BPE on a chunk of plain text */
static size_t encode_chunk(const ai_tokenizer_t *tok, const char *chunk, size_t clen,
                           int32_t *out, size_t max_out)
{
    if (clen == 0 || max_out == 0) return 0;

    sym_t *syms = malloc(clen * sizeof(sym_t));
    size_t n = clen;
    for (size_t i = 0; i < clen; i++) {
        uint8_t b = (uint8_t)chunk[i];
        uint8_t ulen = tok->byte_to_utf8_len[b];
        syms[i].s = malloc(ulen);
        memcpy(syms[i].s, tok->byte_to_utf8[b], ulen);
        syms[i].len = ulen;
    }

    while (n >= 2) {
        int32_t best_rank = 0x7fffffff;
        size_t best_i = (size_t)-1;
        for (size_t i = 0; i + 1 < n; i++) {
            int32_t rank = merge_lookup(tok, syms[i].s, syms[i].len, syms[i + 1].s, syms[i + 1].len);
            if (rank >= 0 && rank < best_rank) {
                best_rank = rank;
                best_i = i;
            }
        }
        if (best_i == (size_t)-1) break;

        size_t new_len = syms[best_i].len + syms[best_i + 1].len;
        char *merged = malloc(new_len);
        memcpy(merged, syms[best_i].s, syms[best_i].len);
        memcpy(merged + syms[best_i].len, syms[best_i + 1].s, syms[best_i + 1].len);
        free(syms[best_i].s);
        free(syms[best_i + 1].s);
        syms[best_i].s = merged;
        syms[best_i].len = new_len;
        memmove(&syms[best_i + 1], &syms[best_i + 2], (n - best_i - 2) * sizeof(sym_t));
        n--;
    }

    size_t written = 0;
    for (size_t i = 0; i < n && written < max_out; i++) {
        int32_t id = vocab_lookup(tok, syms[i].s, syms[i].len);
        if (id >= 0) out[written++] = id;
        free(syms[i].s);
    }
    for (size_t i = written; i < n; i++) free(syms[i].s);
    free(syms);
    return written;
}

static int is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
static int is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }

/* Minimal Qwen2/GPT-2-style pre-tokenizer + special token matcher */
size_t ai_tokenizer_encode(const ai_tokenizer_t *tok, const char *text,
                           int32_t *out_ids, size_t max_out)
{
    static const char *SPECIALS[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"
    };
    size_t len = strlen(text);
    size_t pos = 0, out_n = 0;

    while (pos < len && out_n < max_out) {
        /* 1. Check special tokens */
        int matched_special = 0;
        if (text[pos] == '<') {
            for (size_t s = 0; s < sizeof(SPECIALS) / sizeof(SPECIALS[0]); s++) {
                size_t slen = strlen(SPECIALS[s]);
                if (pos + slen <= len && memcmp(text + pos, SPECIALS[s], slen) == 0) {
                    int32_t id = vocab_lookup(tok, SPECIALS[s], slen);
                    if (id >= 0) {
                        out_ids[out_n++] = id;
                        pos += slen;
                        matched_special = 1;
                        break;
                    }
                }
            }
        }
        if (matched_special) continue;

        /* 2. Minimal pre-tokenization chunking (matches Qwen2/GPT-2 word/space/number/newline splits) */
        size_t start = pos;
        unsigned char c = (unsigned char)text[pos];
        if (c == '\n' || c == '\r') {
            pos++;
        } else if (is_ascii_digit(c)) {
            pos++; /* Qwen2 splits digits individually */
        } else if (c == ' ' && pos + 1 < len && is_ascii_letter((unsigned char)text[pos + 1])) {
            pos += 2;
            while (pos < len && is_ascii_letter((unsigned char)text[pos])) pos++;
        } else if (is_ascii_letter(c)) {
            pos++;
            while (pos < len && is_ascii_letter((unsigned char)text[pos])) pos++;
        } else if (c == ' ') {
            pos++;
            while (pos < len && text[pos] == ' ') pos++;
        } else if (c >= 0x80) {
            /* Consume UTF-8 multi-byte sequence */
            pos++;
            while (pos < len && ((unsigned char)text[pos] & 0xC0) == 0x80) pos++;
        } else {
            pos++;
        }

        out_n += encode_chunk(tok, text + start, pos - start, out_ids + out_n, max_out - out_n);
    }
    return out_n;
}

size_t ai_tokenizer_decode_piece(const ai_tokenizer_t *tok, int32_t id,
                                 char *buf, size_t buf_cap)
{
    if (id < 0 || (uint32_t)id >= tok->g->vocab_size) return 0;
    /* Control/special tokens (token_type == 3 in GGUF) print raw or empty */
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
