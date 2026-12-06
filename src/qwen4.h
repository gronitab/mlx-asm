#ifndef MLX_ASM_QWEN4_H
#define MLX_ASM_QWEN4_H

#include <stddef.h>
#include <stdint.h>

#ifdef AI_HAS_METAL

typedef struct q4_engine q4_engine_t;

typedef struct {
    float    temperature;      /* 0.0 = greedy; Thinking: 1.0; Non-thinking: 0.7 */
    float    top_p;            /* Thinking: 0.95; Non-thinking: 0.80 */
    int      top_k;            /* Qwen4 official: 20 (0 = disabled) */
    float    presence_penalty; /* Thinking: 0.0; Non-thinking: 1.5 */
    int      max_tokens;       /* Max new tokens to generate */
    uint64_t seed;             /* 0 = time-based random */
} q4_gen_params_t;

typedef struct {
    size_t prompt_tokens;
    size_t cached_tokens;
    int    gen_tokens;
    double prefill_sec;
    double decode_sec;
    double prefill_tps;
    double decode_tps;
    double gpu_decode_tps;
    double accept_rate;
    double mean_accept;
    int    stop_reason;        /* 0 = length, 1 = eos, 2 = aborted */
} q4_gen_stats_t;

/* Called for every generated token. Return non-zero to abort generation early. */
typedef int (*q4_token_cb)(int32_t token_id, const char *piece, size_t piece_len,
                           int n_gen, double elapsed_sec, void *user_ctx);

/* Persistent engine lifecycle (loads weights & allocates 500K QSA/KV/GDN once) */
q4_engine_t *q4_engine_create(const char *shard0_path, const char *spec_shader_path,
                              const char *draft_path, uint32_t max_ctx, int n_draft);
void         q4_engine_destroy(q4_engine_t *eng);

uint32_t     q4_engine_max_ctx(const q4_engine_t *eng);
const char  *q4_engine_device_name(const q4_engine_t *eng);
const char  *q4_engine_quant_name(const q4_engine_t *eng);
int          q4_engine_quant_bits(const q4_engine_t *eng);
size_t       q4_engine_tokenize(const q4_engine_t *eng, const char *text,
                                int32_t *out_ids, size_t max_out);
size_t       q4_engine_tokenize_ex(const q4_engine_t *eng, const char *text, size_t len,
                                   int32_t *out_ids, size_t max_out, int allow_special);
size_t       q4_engine_detokenize(const q4_engine_t *eng, int32_t id,
                                  char *buf, size_t cap);

/* Run prefill (with prefix/KV/GDN cache reuse!) + lossless speculative decode */
int          q4_engine_generate(q4_engine_t *eng, const int32_t *prompt_ids, size_t n_prompt,
                                const q4_gen_params_t *params, q4_token_cb cb, void *user_ctx,
                                q4_gen_stats_t *out_stats);

/* CLI convenience entry point */
int mlxasm_run_qwen4(const char *shard0_path, const char *shader_path,
                     const char *spec_shader_path, const char *draft_path,
                     int n_draft, const char *prompt, int max_new, int raw);

/* Pure C11 zero-dependency HTTP/SSE production server (OpenAI + Anthropic + Live SVG/Chat UI) */
int mlxasm_serve_qwen4(const char *shard0_path, const char *spec_shader_path,
                       const char *draft_path, const char *host, int port,
                       uint32_t max_ctx, int n_draft);

#endif /* AI_HAS_METAL */

#endif
