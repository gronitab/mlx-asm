#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "gguf.h"
#include "model.h"
#include "qwen4.h"
#include "tokenizer.h"

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

typedef struct {
    const char *label;
    ai_backend_t backend;
    int threads;
    double prefill_tps;
    double decode_tps;
    double decode_ms;
    double gpu_decode_tps;
    double gpu_decode_ms;
    int n_gen;
    float max_logit_diff;
    int token_matches;
    int32_t *gen_tokens;
} run_result_t;

static int run_once(ai_model_t *m, const ai_tokenizer_t *tok,
                    const int32_t *prompt_ids, size_t n_prompt, int max_new,
                    ai_backend_t backend, int threads, int stream,
                    const float *ref_first_logits, float *out_first_logits,
                    run_result_t *res)
{
    ai_model_reset_kv(m);
    res->gen_tokens = calloc((size_t)max_new, sizeof(int32_t));
    res->n_gen = 0;
    res->max_logit_diff = 0.0f;

    /* Batched prefill of prompt tokens (skips LM head on all non-final prompt tokens) */
    double t0 = now_sec();
    const float *logits = ai_model_prefill(m, prompt_ids, n_prompt, 0, backend, threads);
    if (!logits) return -1;
    double t_prefill = now_sec() - t0;
    res->prefill_tps = (double)n_prompt / (t_prefill > 0 ? t_prefill : 1e-9);

    if (out_first_logits) {
        memcpy(out_first_logits, logits, m->vocab_size * sizeof(float));
    }
    if (ref_first_logits) {
        float md = 0.0f;
        for (uint32_t i = 0; i < m->vocab_size; i++) {
            float d = fabsf(logits[i] - ref_first_logits[i]);
            if (d > md) md = d;
        }
        res->max_logit_diff = md;
    }

    /* Autoregressive greedy decode */
    double t_dec_start = now_sec();
    double gpu_dec_acc = 0.0;
    int32_t next;
#ifdef AI_HAS_METAL
    if (backend == AI_BACKEND_METAL) {
        next = ai_metal_model_last_argmax(m);
        res->n_gen = ai_metal_model_generate(m, next, (uint32_t)n_prompt, max_new,
                                             (int32_t)m->g->eos_id, res->gen_tokens, &gpu_dec_acc);
        if (stream) {
            char piece[256];
            for (int s = 0; s < res->n_gen; s++) {
                size_t plen = ai_tokenizer_decode_piece(tok, res->gen_tokens[s], piece, sizeof(piece));
                fwrite(piece, 1, plen, stdout);
            }
            fflush(stdout);
        }
    } else
#endif
    {
        next = ai_argmax(logits, m->vocab_size);
        char piece[256];
        for (int step = 0; step < max_new; step++) {
            if ((uint32_t)next == m->g->eos_id) break;
            res->gen_tokens[res->n_gen++] = next;
            if (stream) {
                size_t plen = ai_tokenizer_decode_piece(tok, next, piece, sizeof(piece));
                fwrite(piece, 1, plen, stdout);
                fflush(stdout);
            }
            if (step + 1 >= max_new) break;
            uint32_t pos = (uint32_t)(n_prompt + (size_t)step);
            if (pos >= m->max_seq) break;
            logits = ai_model_forward(m, next, pos, backend, threads);
            if (!logits) return -1;
            next = ai_argmax(logits, m->vocab_size);
        }
    }
    double t_dec = now_sec() - t_dec_start;
    int dec_steps = res->n_gen > 1 ? (res->n_gen - 1) : 1;
    res->decode_tps = (double)dec_steps / (t_dec > 0 ? t_dec : 1e-9);
    res->decode_ms  = (t_dec * 1e3) / (double)dec_steps;
    if (gpu_dec_acc > 0.0) {
        res->gpu_decode_tps = (double)dec_steps / gpu_dec_acc;
        res->gpu_decode_ms  = (gpu_dec_acc * 1e3) / (double)dec_steps;
    }
    if (stream) printf("\n");
    return 0;
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s <model.gguf> [options]\n"
        "  -p <prompt>     Prompt text\n"
        "  -n <tokens>     Max new tokens (default: 48)\n"
        "  --backend <B>   ref | cvec | asm | metal (default: asm)\n"
        "  --threads <N>   CPU threads for asm backend (default: 4)\n"
        "  --draft <path>  Optional DFlash2 Q8_0 draft GGUF for speculative decode\n"
        "  --draft-n <N>   Draft tokens per step (1..7, default: 7)\n"
        "  --serve         Start HTTP/SSE API + Live SVG Studio & Chat web UI\n"
        "  --host <ip>     Bind address for --serve (default: 0.0.0.0)\n"
        "  --port <port>   Port for --serve (default: 8080)\n"
        "  --ctx <tokens>  Context window size for --serve (default: 500000)\n"
        "  --raw           Do not wrap prompt in Qwen3 chat template\n"
        "  --compare       Run side-by-side comparison across all backends\n",
        prog);
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *prompt = "Explain why assembly language is fast in two short sentences.";
    const char *draft_path = NULL;
    const char *host = "0.0.0.0";
    int port = 8080;
    uint32_t max_ctx = 500000;
    int serve = 0;
    int n_draft = 7;
    int max_new = 48;
    int threads = 4;
    int raw = 0;
    int compare = 0;
    ai_backend_t backend = AI_BACKEND_ASM;

    for (int i = 2; i < argc; i++) {
        if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            prompt = argv[++i];
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            max_new = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            threads = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--draft") == 0 && i + 1 < argc) {
            draft_path = argv[++i];
        } else if (strcmp(argv[i], "--draft-n") == 0 && i + 1 < argc) {
            n_draft = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--serve") == 0) {
            serve = 1;
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) {
            max_ctx = (uint32_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--raw") == 0) {
            raw = 1;
        } else if (strcmp(argv[i], "--compare") == 0) {
            compare = 1;
        } else if (strcmp(argv[i], "--backend") == 0 && i + 1 < argc) {
            const char *b = argv[++i];
            if (strcmp(b, "ref") == 0) backend = AI_BACKEND_REF;
            else if (strcmp(b, "cvec") == 0) backend = AI_BACKEND_CVEC;
            else if (strcmp(b, "asm") == 0) backend = AI_BACKEND_ASM;
            else if (strcmp(b, "metal") == 0) backend = AI_BACKEND_METAL;
            else { fprintf(stderr, "Unknown backend: %s\n", b); return 1; }
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    double t_load0 = now_sec();
    gguf_file_t g;
    if (gguf_open(&g, model_path) != 0) return 1;

#ifdef AI_HAS_METAL
    if (strcmp(g.arch, "qwen4exp") == 0) {
        gguf_close(&g);
        if (serve) {
            return mlxasm_serve_qwen4(model_path, "src/metal/qwen4_spec.metal",
                                      draft_path, host, port, max_ctx, n_draft) == 0 ? 0 : 1;
        }
        return mlxasm_run_qwen4(model_path, "src/metal/qwen4.metal", "src/metal/qwen4_spec.metal",
                                draft_path, n_draft, prompt, max_new, raw) == 0 ? 0 : 1;
    }
#else
    (void)draft_path;
    (void)n_draft;
    (void)host;
    (void)port;
    (void)max_ctx;
    if (serve) {
        fprintf(stderr, "--serve is currently only supported on macOS Metal backend.\n");
        gguf_close(&g);
        return 1;
    }
#endif

    ai_tokenizer_t tok;
    ai_tokenizer_init(&tok, &g);

    uint32_t max_seq = 1024;
    ai_model_t m;
    if (ai_model_init(&m, &g, max_seq) != 0) {
        ai_tokenizer_free(&tok);
        gguf_close(&g);
        return 1;
    }
    double t_load = now_sec() - t_load0;

    fprintf(stderr, "Loaded %s: arch=%s layers=%u dim=%u ff=%u heads=%u/%u vocab=%u (%.3fs, %.1f MB Q8_0 zero-copy)\n",
            model_path, g.arch, m.n_layers, m.n_embd, m.n_ff, m.n_heads, m.n_kv_heads, m.vocab_size,
            t_load, (double)m.total_q8_bytes / 1e6);

    char formatted[4096];
    if (raw) {
        snprintf(formatted, sizeof(formatted), "%s", prompt);
    } else {
        snprintf(formatted, sizeof(formatted),
                 "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                 prompt);
    }

    int32_t prompt_ids[512];
    size_t n_prompt = ai_tokenizer_encode(&tok, formatted, prompt_ids, 512);
    fprintf(stderr, "Prompt tokens: %zu | Max new: %d\n", n_prompt, max_new);

#ifdef AI_HAS_METAL
    if (compare || backend == AI_BACKEND_METAL) {
        if (ai_metal_model_init(&m, "src/metal/kernels.metal") != 0) {
            fprintf(stderr, "Metal init failed!\n");
            ai_model_free(&m); ai_tokenizer_free(&tok); gguf_close(&g);
            return 1;
        }
        fprintf(stderr, "Metal GPU ready: %s\n", ai_metal_model_device_name(&m));
    }
#else
    if (backend == AI_BACKEND_METAL) {
        fprintf(stderr, "Metal backend is only available on macOS.\n");
        return 1;
    }
#endif

    if (!compare) {
        run_result_t r = {0};
        if (run_once(&m, &tok, prompt_ids, n_prompt, max_new, backend, threads, 1, NULL, NULL, &r) != 0) {
            return 1;
        }
        fprintf(stderr, "\n[perf] prefill: %.1f tok/s | decode: %.1f tok/s (%.2f ms/tok, %d tokens)",
                r.prefill_tps, r.decode_tps, r.decode_ms, r.n_gen);
        if (r.gpu_decode_tps > 0.0) {
            fprintf(stderr, " | GPU active: %.1f tok/s (%.2f ms/tok)", r.gpu_decode_tps, r.gpu_decode_ms);
        }
        fprintf(stderr, "\n");
        free(r.gen_tokens);
    } else {
        float *ref_logits = malloc(m.vocab_size * sizeof(float));
        run_result_t runs[4] = {0};
        int n_runs = 0;

        char mt_label[32];
        snprintf(mt_label, sizeof(mt_label), "Raw Asm %dT", threads);
        runs[n_runs++] = (run_result_t){ .label = "C -O3 (1T)",  .backend = AI_BACKEND_CVEC, .threads = 1 };
        runs[n_runs++] = (run_result_t){ .label = "Raw Asm 1T",  .backend = AI_BACKEND_ASM,  .threads = 1 };
        runs[n_runs++] = (run_result_t){ .label = mt_label,      .backend = AI_BACKEND_ASM,  .threads = threads };
#ifdef AI_HAS_METAL
        runs[n_runs++] = (run_result_t){ .label = "Metal GPU",   .backend = AI_BACKEND_METAL, .threads = 1 };
#endif

        printf("\n--- Output (%s) ---\n", runs[0].label);
        for (int i = 0; i < n_runs; i++) {
            /* Warmup 1 token on Metal so shader pipeline caches are hot before timing */
            if (runs[i].backend == AI_BACKEND_METAL) {
                ai_model_forward(&m, prompt_ids[0], 0, AI_BACKEND_METAL, 1);
            }
            int rc = run_once(&m, &tok, prompt_ids, n_prompt, max_new,
                              runs[i].backend, runs[i].threads, (i == 0),
                              (i == 0) ? NULL : ref_logits,
                              (i == 0) ? ref_logits : NULL,
                              &runs[i]);
            if (rc != 0) return 1;
            int match = (runs[i].n_gen == runs[0].n_gen);
            for (int k = 0; match && k < runs[i].n_gen; k++) {
                if (runs[i].gen_tokens[k] != runs[0].gen_tokens[k]) match = 0;
            }
            runs[i].token_matches = match;
        }

        printf("\n=== End-to-End Side-by-Side Comparison (%s, %d tokens) ===\n", g.arch, runs[0].n_gen);
        printf("%-14s | %12s | %12s | %10s | %12s | %s\n",
               "Backend", "Prefill", "Decode", "ms/tok", "MaxLogitDiff", "Tokens");
        printf("------------------------------------------------------------------------------------\n");
        for (int i = 0; i < n_runs; i++) {
            printf("%-14s | %7.1f t/s | %7.1f t/s | %7.2f ms | %12.2e | %s\n",
                   runs[i].label, runs[i].prefill_tps, runs[i].decode_tps, runs[i].decode_ms,
                   runs[i].max_logit_diff, runs[i].token_matches ? "EXACT MATCH" : "DIFF");
            free(runs[i].gen_tokens);
        }
        free(ref_logits);
    }

    ai_model_free(&m);
    ai_tokenizer_free(&tok);
    gguf_close(&g);
    return 0;
}
