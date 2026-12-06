#ifndef ASSEMBLY_INFER_TOKENIZER_H
#define ASSEMBLY_INFER_TOKENIZER_H

#include <stddef.h>
#include <stdint.h>
#include "gguf.h"

typedef struct {
    const char *str;
    uint32_t    len;
    int32_t     id;
} ai_special_tok_t;

typedef struct {
    const gguf_file_t *g;
    /* Open-addressing hash tables for fast O(1) vocab & BPE merge lookup */
    uint32_t vocab_cap;
    int32_t *vocab_tab;     /* index into g->token_ptrs, or -1 */

    uint32_t merge_cap;
    int32_t *merge_tab;     /* index into g->merge_ptrs (which IS the merge rank), or -1 */

    /* Special / control tokens sorted by descending length for longest-first match */
    ai_special_tok_t *specials;
    size_t            n_specials;
    uint8_t           special_first[256];

    /* Whole-word vocab shortcut before BPE merges (true for Qwen4 tokenizer) */
    int ignore_merges;

    /* GPT-2 byte-level unicode tables */
    char byte_to_utf8[256][4];
    uint8_t byte_to_utf8_len[256];
    int16_t cp_to_byte[512];
} ai_tokenizer_t;

int ai_tokenizer_init(ai_tokenizer_t *tok, const gguf_file_t *g);
void ai_tokenizer_free(ai_tokenizer_t *tok);

/* Encode UTF-8 text of explicit byte length `len` into token IDs.
   When `allow_special` is non-zero, control/special tokens (e.g. <|im_start|>,
   <tool_call>, <think>) are split out before pre-tokenization. When zero, text
   is encoded strictly as data (anti-injection, matching Qwen4's encoder). */
size_t ai_tokenizer_encode_ex(const ai_tokenizer_t *tok, const char *text, size_t len,
                              int32_t *out_ids, size_t max_out, int allow_special);

/* Convenience wrapper for null-terminated text with allow_special = 1. */
size_t ai_tokenizer_encode(const ai_tokenizer_t *tok, const char *text,
                           int32_t *out_ids, size_t max_out);

/* Decode a single token ID to raw UTF-8 bytes in buf (not null-terminated). Returns byte length. */
size_t ai_tokenizer_decode_piece(const ai_tokenizer_t *tok, int32_t id,
                                 char *buf, size_t buf_cap);

#endif
