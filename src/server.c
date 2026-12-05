#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#ifdef AI_HAS_METAL

#include "qwen4.h"
#include "web_ui.h"

/* ============================================================================
 * Dynamic String Builder & JSON Helpers (Zero external dependencies!)
 * ============================================================================ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sbuf_t;

static void sb_init(sbuf_t *b, size_t cap)
{
    b->cap = cap < 64 ? 64 : cap;
    b->data = malloc(b->cap);
    b->len = 0;
    if (b->data) b->data[0] = '\0';
}

static void sb_free(sbuf_t *b)
{
    free(b->data);
    b->data = NULL; b->len = b->cap = 0;
}

static void sb_reserve(sbuf_t *b, size_t extra)
{
    if (b->len + extra + 1 <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2 : 256;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *nd = realloc(b->data, ncap);
    if (!nd) return;
    b->data = nd; b->cap = ncap;
}

static void sb_append_n(sbuf_t *b, const char *s, size_t n)
{
    if (!s || n == 0) return;
    sb_reserve(b, n);
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_append(sbuf_t *b, const char *s)
{
    if (s) sb_append_n(b, s, strlen(s));
}

static void sb_append_json_str(sbuf_t *b, const char *s, size_t n)
{
    sb_append_n(b, "\"", 1);
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '\"': sb_append_n(b, "\\\"", 2); break;
            case '\\': sb_append_n(b, "\\\\", 2); break;
            case '\b': sb_append_n(b, "\\b", 2);  break;
            case '\f': sb_append_n(b, "\\f", 2);  break;
            case '\n': sb_append_n(b, "\\n", 2);  break;
            case '\r': sb_append_n(b, "\\r", 2);  break;
            case '\t': sb_append_n(b, "\\t", 2);  break;
            default:
                if (c < 0x20) {
                    char esc[8];
                    snprintf(esc, sizeof(esc), "\\u%04x", c);
                    sb_append_n(b, esc, 6);
                } else {
                    sb_append_n(b, (const char *)&c, 1);
                }
                break;
        }
    }
    sb_append_n(b, "\"", 1);
}

/* ============================================================================
 * Minimal Recursive JSON Scanner (Zero dependencies, handles UTF-8 & escapes)
 * ============================================================================ */

static const char *js_skip_ws(const char *p)
{
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static int hex_val(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

static void sb_append_utf8(sbuf_t *b, uint32_t cp)
{
    char u[4];
    if (cp < 0x80) { u[0] = (char)cp; sb_append_n(b, u, 1); }
    else if (cp < 0x800) { u[0] = (char)(0xC0 | (cp >> 6)); u[1] = (char)(0x80 | (cp & 0x3F)); sb_append_n(b, u, 2); }
    else if (cp < 0x10000) {
        u[0] = (char)(0xE0 | (cp >> 12)); u[1] = (char)(0x80 | ((cp >> 6) & 0x3F));
        u[2] = (char)(0x80 | (cp & 0x3F)); sb_append_n(b, u, 3);
    } else {
        u[0] = (char)(0xF0 | (cp >> 18)); u[1] = (char)(0x80 | ((cp >> 12) & 0x3F));
        u[2] = (char)(0x80 | ((cp >> 6) & 0x3F)); u[3] = (char)(0x80 | (cp & 0x3F));
        sb_append_n(b, u, 4);
    }
}

static const char *js_parse_str(const char *p, sbuf_t *out)
{
    p = js_skip_ws(p);
    if (*p != '\"') return NULL;
    p++;
    while (*p && *p != '\"') {
        if (*p == '\\') {
            p++;
            if (!*p) return NULL;
            switch (*p) {
                case '\"': if (out) sb_append_n(out, "\"", 1); p++; break;
                case '\\': if (out) sb_append_n(out, "\\", 1); p++; break;
                case '/':  if (out) sb_append_n(out, "/", 1);  p++; break;
                case 'b':  if (out) sb_append_n(out, "\b", 1); p++; break;
                case 'f':  if (out) sb_append_n(out, "\f", 1); p++; break;
                case 'n':  if (out) sb_append_n(out, "\n", 1); p++; break;
                case 'r':  if (out) sb_append_n(out, "\r", 1); p++; break;
                case 't':  if (out) sb_append_n(out, "\t", 1); p++; break;
                case 'u': {
                    p++;
                    uint32_t cp = 0;
                    for (int k = 0; k < 4 && *p; k++, p++) {
                        int hv = hex_val(*p);
                        if (hv < 0) return NULL;
                        cp = (cp << 4) | (uint32_t)hv;
                    }
                    /* UTF-16 surrogate pair */
                    if (cp >= 0xD800 && cp <= 0xDBFF && p[0] == '\\' && p[1] == 'u') {
                        p += 2;
                        uint32_t lo = 0;
                        for (int k = 0; k < 4 && *p; k++, p++) {
                            int hv = hex_val(*p);
                            if (hv < 0) return NULL;
                            lo = (lo << 4) | (uint32_t)hv;
                        }
                        if (lo >= 0xDC00 && lo <= 0xDFFF) {
                            cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                        }
                    }
                    if (out) sb_append_utf8(out, cp);
                    break;
                }
                default: if (out) sb_append_n(out, p, 1); p++; break;
            }
        } else {
            const char *start = p;
            while (*p && *p != '\"' && *p != '\\') p++;
            if (out) sb_append_n(out, start, (size_t)(p - start));
        }
    }
    if (*p != '\"') return NULL;
    return p + 1;
}

static const char *js_skip_val(const char *p);

static const char *js_skip_val(const char *p)
{
    p = js_skip_ws(p);
    if (*p == '\"') return js_parse_str(p, NULL);
    if (*p == '{') {
        p++;
        p = js_skip_ws(p);
        if (*p == '}') return p + 1;
        while (*p) {
            p = js_parse_str(p, NULL); if (!p) return NULL;
            p = js_skip_ws(p); if (*p != ':') return NULL; p++;
            p = js_skip_val(p); if (!p) return NULL;
            p = js_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == '}') return p + 1;
            return NULL;
        }
        return NULL;
    }
    if (*p == '[') {
        p++;
        p = js_skip_ws(p);
        if (*p == ']') return p + 1;
        while (*p) {
            p = js_skip_val(p); if (!p) return NULL;
            p = js_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == ']') return p + 1;
            return NULL;
        }
        return NULL;
    }
    while (*p && *p != ',' && *p != '}' && *p != ']' && !isspace((unsigned char)*p)) p++;
    return p;
}

/* ============================================================================
 * Chat Request Parser (Supports BOTH OpenAI & Anthropic JSON schemas!)
 * ============================================================================ */

typedef struct {
    char *role;
    char *content;
} chat_msg_t;

typedef struct {
    chat_msg_t *msgs;
    size_t      n_msgs;
    size_t      cap_msgs;
    char       *top_system;
    int         stream;
    int         enable_thinking; /* -1 = auto/default(1), 0 = off, 1 = on */
    char        reasoning_effort[16]; /* "", "off", "low", "high", "xhigh" */
    int         has_temp;
    float       temperature;
    int         has_top_p;
    float       top_p;
    int         has_top_k;
    int         top_k;
    int         has_pp;
    float       presence_penalty;
    int         has_max_tokens;
    int         max_tokens;
    uint64_t    seed;
    char        model[128];
} chat_req_t;

static void chat_req_free(chat_req_t *r)
{
    for (size_t i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
    }
    free(r->msgs);
    free(r->top_system);
}

static void chat_req_add_msg(chat_req_t *r, const char *role, const char *content)
{
    if (r->n_msgs == r->cap_msgs) {
        size_t nc = r->cap_msgs ? r->cap_msgs * 2 : 16;
        r->msgs = realloc(r->msgs, nc * sizeof(chat_msg_t));
        r->cap_msgs = nc;
    }
    r->msgs[r->n_msgs].role    = strdup(role ? role : "user");
    r->msgs[r->n_msgs].content = strdup(content ? content : "");
    r->n_msgs++;
}

static const char *parse_content_field(const char *p, sbuf_t *out)
{
    p = js_skip_ws(p);
    if (*p == '\"') return js_parse_str(p, out);
    if (*p == '[') {
        /* Anthropic / OpenAI multi-part content array: concatenate text blocks */
        p++;
        p = js_skip_ws(p);
        if (*p == ']') return p + 1;
        while (*p) {
            p = js_skip_ws(p);
            if (*p == '{') {
                p++;
                p = js_skip_ws(p);
                while (*p && *p != '}') {
                    sbuf_t k; sb_init(&k, 32);
                    p = js_parse_str(p, &k); if (!p) { sb_free(&k); return NULL; }
                    p = js_skip_ws(p); if (*p != ':') { sb_free(&k); return NULL; } p++;
                    if (strcmp(k.data, "text") == 0 || strcmp(k.data, "content") == 0) {
                        p = parse_content_field(p, out);
                    } else {
                        p = js_skip_val(p);
                    }
                    sb_free(&k);
                    if (!p) return NULL;
                    p = js_skip_ws(p);
                    if (*p == ',') { p++; continue; }
                }
                if (*p == '}') p++;
            } else {
                p = js_skip_val(p);
            }
            if (!p) return NULL;
            p = js_skip_ws(p);
            if (*p == ',') { p++; continue; }
            if (*p == ']') return p + 1;
            return NULL;
        }
        return NULL;
    }
    return js_skip_val(p);
}

static int parse_chat_req(const char *json, chat_req_t *r)
{
    memset(r, 0, sizeof(*r));
    r->enable_thinking = -1;
    r->max_tokens = 8192;
    snprintf(r->model, sizeof(r->model), "qwen4-35b-a3b");

    const char *p = js_skip_ws(json);
    if (*p != '{') return -1;
    p++;
    while (*p) {
        p = js_skip_ws(p);
        if (*p == '}') return 0;
        sbuf_t key; sb_init(&key, 64);
        p = js_parse_str(p, &key);
        if (!p) { sb_free(&key); return -1; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&key); return -1; }
        p = js_skip_ws(p + 1);

        if (strcmp(key.data, "messages") == 0 && *p == '[') {
            p++;
            p = js_skip_ws(p);
            if (*p == ']') { p++; }
            else {
                while (*p) {
                    p = js_skip_ws(p);
                    if (*p != '{') { sb_free(&key); return -1; }
                    p++;
                    sbuf_t role, content;
                    sb_init(&role, 16); sb_init(&content, 256);
                    while (*p) {
                        p = js_skip_ws(p);
                        if (*p == '}') { p++; break; }
                        sbuf_t mk; sb_init(&mk, 32);
                        p = js_parse_str(p, &mk); if (!p) { sb_free(&mk); sb_free(&role); sb_free(&content); sb_free(&key); return -1; }
                        p = js_skip_ws(p); if (*p != ':') { sb_free(&mk); sb_free(&role); sb_free(&content); sb_free(&key); return -1; }
                        p = js_skip_ws(p + 1);
                        if (strcmp(mk.data, "role") == 0) {
                            role.len = 0; p = js_parse_str(p, &role);
                        } else if (strcmp(mk.data, "content") == 0) {
                            p = parse_content_field(p, &content);
                        } else {
                            p = js_skip_val(p);
                        }
                        sb_free(&mk);
                        if (!p) { sb_free(&role); sb_free(&content); sb_free(&key); return -1; }
                        p = js_skip_ws(p);
                        if (*p == ',') p++;
                    }
                    chat_req_add_msg(r, role.data, content.data);
                    sb_free(&role); sb_free(&content);
                    p = js_skip_ws(p);
                    if (*p == ',') { p++; continue; }
                    if (*p == ']') { p++; break; }
                    sb_free(&key); return -1;
                }
            }
        } else if (strcmp(key.data, "system") == 0) {
            sbuf_t sys; sb_init(&sys, 256);
            p = parse_content_field(p, &sys);
            if (!p) { sb_free(&sys); sb_free(&key); return -1; }
            free(r->top_system);
            r->top_system = strdup(sys.data);
            sb_free(&sys);
        } else if (strcmp(key.data, "stream") == 0) {
            r->stream = (strncmp(p, "true", 4) == 0);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "enable_thinking") == 0) {
            r->enable_thinking = (strncmp(p, "true", 4) == 0) ? 1 : 0;
            p = js_skip_val(p);
        } else if (strcmp(key.data, "reasoning_effort") == 0 && *p == '\"') {
            sbuf_t ef; sb_init(&ef, 16);
            p = js_parse_str(p, &ef);
            if (ef.len > 0) {
                snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "%s", ef.data);
                if (strcmp(ef.data, "off") == 0 || strcmp(ef.data, "none") == 0) {
                    r->enable_thinking = 0;
                } else if (r->enable_thinking < 0) {
                    r->enable_thinking = 1;
                }
            }
            sb_free(&ef);
        } else if (strcmp(key.data, "chat_template_kwargs") == 0 && *p == '{') {
            const char *end = js_skip_val(p);
            if (!end) { sb_free(&key); return -1; }
            const char *et = strstr(p, "\"enable_thinking\"");
            if (et && et < end) {
                const char *c = strchr(et + 17, ':');
                if (c && c < end) {
                    c = js_skip_ws(c + 1);
                    if (strncmp(c, "true", 4) == 0) r->enable_thinking = 1;
                    else if (strncmp(c, "false", 5) == 0) r->enable_thinking = 0;
                }
            }
            const char *re = strstr(p, "\"reasoning_effort\"");
            if (re && re < end) {
                const char *c = strchr(re + 18, ':');
                if (c && c < end) {
                    c = js_skip_ws(c + 1);
                    if (*c == '\"') {
                        sbuf_t ef; sb_init(&ef, 16);
                        js_parse_str(c, &ef);
                        if (ef.len > 0) snprintf(r->reasoning_effort, sizeof(r->reasoning_effort), "%s", ef.data);
                        sb_free(&ef);
                    }
                }
            }
            p = end;
        } else if (strcmp(key.data, "thinking") == 0 && *p == '{') {
            /* Anthropic thinking: {"type":"enabled"|"disabled"} */
            const char *end = js_skip_val(p);
            if (!end) { sb_free(&key); return -1; }
            if (strstr(p, "disabled") && strstr(p, "disabled") < end) r->enable_thinking = 0;
            else if (strstr(p, "enabled") && strstr(p, "enabled") < end) r->enable_thinking = 1;
            p = end;
        } else if (strcmp(key.data, "temperature") == 0) {
            r->has_temp = 1; r->temperature = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "top_p") == 0) {
            r->has_top_p = 1; r->top_p = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "top_k") == 0) {
            r->has_top_k = 1; r->top_k = atoi(p);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "presence_penalty") == 0) {
            r->has_pp = 1; r->presence_penalty = (float)strtod(p, NULL);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "max_tokens") == 0 || strcmp(key.data, "max_completion_tokens") == 0) {
            int mt = atoi(p);
            if (mt > 0) { r->max_tokens = mt; r->has_max_tokens = 1; }
            p = js_skip_val(p);
        } else if (strcmp(key.data, "seed") == 0) {
            r->seed = (uint64_t)strtoull(p, NULL, 10);
            p = js_skip_val(p);
        } else if (strcmp(key.data, "model") == 0 && *p == '\"') {
            sbuf_t ms; sb_init(&ms, 64);
            p = js_parse_str(p, &ms);
            if (ms.len > 0) snprintf(r->model, sizeof(r->model), "%s", ms.data);
            sb_free(&ms);
        } else {
            p = js_skip_val(p);
        }
        sb_free(&key);
        if (!p) return -1;
        p = js_skip_ws(p);
        if (*p == ',') p++;
    }
    return 0;
}

/* Format messages into canonical Qwen4 ChatML template */
static void format_qwen4_prompt(const chat_req_t *r, int enable_thinking, sbuf_t *out)
{
    /* Official Qwen4 chat_template ALWAYS begins with a dedicated Reasoning effort block.
       Without it, Qwen4 Thinking runs unbounded and exhausts max_tokens before closing </think>. */
    const char *effort = "off";
    if (enable_thinking) {
        if (strcmp(r->reasoning_effort, "low") == 0 ||
            strcmp(r->reasoning_effort, "high") == 0 ||
            strcmp(r->reasoning_effort, "xhigh") == 0) {
            effort = r->reasoning_effort;
        } else {
            /* Default to "low" so Thinking reasons concisely and closes </think> inside token budget */
            effort = "low";
        }
    }
    sb_append(out, "<|im_start|>system\nReasoning effort is set to ");
    sb_append(out, effort);
    sb_append(out, ".<|im_end|>\n");

    int has_sys = 0;
    for (size_t i = 0; i < r->n_msgs; i++) {
        if (strcmp(r->msgs[i].role, "system") == 0 || strcmp(r->msgs[i].role, "developer") == 0) {
            has_sys = 1; break;
        }
    }
    if (!has_sys && r->top_system && r->top_system[0]) {
        sb_append(out, "<|im_start|>system\n");
        sb_append(out, r->top_system);
        sb_append(out, "<|im_end|>\n");
    }
    for (size_t i = 0; i < r->n_msgs; i++) {
        const char *role = r->msgs[i].role;
        if (strcmp(role, "developer") == 0) role = "system";
        sb_append(out, "<|im_start|>");
        sb_append(out, role);
        sb_append(out, "\n");
        if (strcmp(role, "assistant") == 0 && r->msgs[i].content[0] != '\0' &&
            strncmp(r->msgs[i].content, "<think>", 7) != 0) {
            sb_append(out, "<think></think>");
        }
        sb_append(out, r->msgs[i].content);
        sb_append(out, "<|im_end|>\n");
    }
    if (enable_thinking) {
        sb_append(out, "<|im_start|>assistant\n<think>");
    } else {
        sb_append(out, "<|im_start|>assistant\n<think></think>");
    }
}

/* ============================================================================
 * Network I/O & Server Metrics
 * ============================================================================ */

static int send_all(int fd, const char *buf, size_t len)
{
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        sent += (size_t)n;
    }
    return 0;
}

static void send_http_resp(int fd, int status, const char *status_txt,
                           const char *ctype, const char *body, size_t body_len)
{
    char hdr[512];
    int hl = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n"
        "Connection: close\r\n\r\n",
        status, status_txt, ctype, body_len);
    if (send_all(fd, hdr, (size_t)hl) == 0 && body_len > 0) {
        send_all(fd, body, body_len);
    }
}

typedef struct {
    q4_engine_t    *eng;
    pthread_mutex_t stats_mu;
    uint64_t        req_count;
    uint64_t        total_prompt_toks;
    uint64_t        total_cached_toks;
    uint64_t        total_gen_toks;
    double          last_prefill_tps;
    double          last_decode_tps;
} srv_ctx_t;

/* Streaming state for both OpenAI SSE and Anthropic SSE + <think>...</think> splitting */
typedef struct {
    int        fd;
    int        is_anthropic;
    int        stream;
    int        in_think;
    int        strip_post_think_nl;
    int        anth_block_idx;
    int        anth_block_open;
    int        anth_block_is_think;
    char       req_id[48];
    char       model[128];
    long       created;
    char       tag_buf[16];
    size_t     tag_len;
    sbuf_t     acc_think;
    sbuf_t     acc_content;
    int        write_err;
} stream_state_t;

static int emit_chunk(stream_state_t *st, int is_think, const char *txt, size_t len)
{
    if (len == 0) return 0;
    if (st->strip_post_think_nl && !is_think) {
        while (len > 0 && (*txt == '\n' || *txt == '\r')) { txt++; len--; }
        if (len > 0) st->strip_post_think_nl = 0;
        if (len == 0) return 0;
    }
    if (is_think) sb_append_n(&st->acc_think, txt, len);
    else          sb_append_n(&st->acc_content, txt, len);

    if (!st->stream) return 0;

    sbuf_t ev; sb_init(&ev, len + 256);
    if (!st->is_anthropic) {
        char head[256];
        snprintf(head, sizeof(head),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"%s\":",
            st->req_id, st->created, st->model,
            is_think ? "reasoning_content" : "content");
        sb_append(&ev, head);
        sb_append_json_str(&ev, txt, len);
        sb_append(&ev, "},\"finish_reason\":null}]}\n\n");
    } else {
        if (st->anth_block_open && st->anth_block_is_think != is_think) {
            char stop_ev[128];
            snprintf(stop_ev, sizeof(stop_ev),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                st->anth_block_idx);
            sb_append(&ev, stop_ev);
            st->anth_block_idx++;
            st->anth_block_open = 0;
        }
        if (!st->anth_block_open) {
            char start_ev[192];
            if (is_think) {
                snprintf(start_ev, sizeof(start_ev),
                    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%d,"
                    "\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
                    st->anth_block_idx);
            } else {
                snprintf(start_ev, sizeof(start_ev),
                    "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%d,"
                    "\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                    st->anth_block_idx);
            }
            sb_append(&ev, start_ev);
            st->anth_block_open = 1;
            st->anth_block_is_think = is_think;
        }
        char dhead[160];
        snprintf(dhead, sizeof(dhead),
            "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%d,"
            "\"delta\":{\"type\":\"%s\",\"%s\":",
            st->anth_block_idx,
            is_think ? "thinking_delta" : "text_delta",
            is_think ? "thinking" : "text");
        sb_append(&ev, dhead);
        sb_append_json_str(&ev, txt, len);
        sb_append(&ev, "}}\n\n");
    }
    int rc = send_all(st->fd, ev.data, ev.len);
    sb_free(&ev);
    if (rc != 0) { st->write_err = 1; return 1; }
    return 0;
}

static int stream_token_cb(int32_t token_id, const char *piece, size_t piece_len,
                           int n_gen, double elapsed_sec, void *user_ctx)
{
    (void)token_id; (void)n_gen; (void)elapsed_sec;
    stream_state_t *st = (stream_state_t *)user_ctx;
    if (!st->in_think) {
        return emit_chunk(st, 0, piece, piece_len);
    }

    /* Fast path: while inside <think> with no partial "</think>" match buffered and no '<'
       in this token piece, emit the entire token as ONE SSE chunk (1 SSE event == 1 token!). */
    if (st->tag_len == 0 && memchr(piece, '<', piece_len) == NULL) {
        return emit_chunk(st, 1, piece, piece_len);
    }

    /* Slow path: detect "</think>" cleanly even if split across token pieces, while batching
       contiguous non-'<' runs so we don't emit 1 SSE event per byte. */
    static const char END_TAG[] = "</think>";
    size_t i = 0;
    while (i < piece_len) {
        if (!st->in_think) {
            return emit_chunk(st, 0, piece + i, piece_len - i);
        }
        if (st->tag_len == 0) {
            const char *lt = memchr(piece + i, '<', piece_len - i);
            size_t run = lt ? (size_t)(lt - (piece + i)) : (piece_len - i);
            if (run > 0) {
                if (emit_chunk(st, 1, piece + i, run) != 0) return 1;
                i += run;
                continue;
            }
        }
        char c = piece[i++];
        st->tag_buf[st->tag_len++] = c;
        if (st->tag_len == 8 && memcmp(st->tag_buf, END_TAG, 8) == 0) {
            st->tag_len = 0;
            st->in_think = 0;
            st->strip_post_think_nl = 1;
        } else if (memcmp(st->tag_buf, END_TAG, st->tag_len) != 0) {
            /* Flush non-matching prefix, preserving a trailing '<' that may begin "</think>"! */
            if (st->tag_len > 1 && c == '<') {
                if (emit_chunk(st, 1, st->tag_buf, st->tag_len - 1) != 0) return 1;
                st->tag_buf[0] = '<';
                st->tag_len = 1;
            } else {
                if (emit_chunk(st, 1, st->tag_buf, st->tag_len) != 0) return 1;
                st->tag_len = 0;
            }
        }
    }
    return 0;
}

static void handle_generation(srv_ctx_t *srv, int fd, const char *body, int is_anthropic)
{
    chat_req_t req;
    if (parse_chat_req(body, &req) != 0) {
        const char *err = "{\"error\":{\"message\":\"Invalid JSON request body\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }

    int enable_think = (req.enable_thinking < 0) ? 1 : req.enable_thinking;
    q4_gen_params_t gp = {0};
    gp.temperature      = req.has_temp  ? req.temperature      : (enable_think ? 1.0f  : 0.7f);
    gp.top_p            = req.has_top_p ? req.top_p            : (enable_think ? 0.95f : 0.80f);
    gp.top_k            = req.has_top_k ? req.top_k            : 20;
    gp.presence_penalty = req.has_pp         ? req.presence_penalty : 0.0f;
    gp.max_tokens       = req.has_max_tokens ? req.max_tokens       : (enable_think ? 16384 : 8192);
    gp.seed             = req.seed;

    sbuf_t prompt_str; sb_init(&prompt_str, 4096);
    format_qwen4_prompt(&req, enable_think, &prompt_str);

    uint32_t max_ctx = q4_engine_max_ctx(srv->eng);
    int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
    size_t n_prompt = q4_engine_tokenize(srv->eng, prompt_str.data, prompt_ids, max_ctx);
    sb_free(&prompt_str);

    stream_state_t st;
    memset(&st, 0, sizeof(st));
    st.fd = fd;
    st.is_anthropic = is_anthropic;
    st.stream = req.stream;
    st.in_think = enable_think;
    st.created = (long)time(NULL);
    snprintf(st.req_id, sizeof(st.req_id), "chatcmpl-%lx", (unsigned long)st.created ^ (unsigned long)(uintptr_t)&st);
    snprintf(st.model, sizeof(st.model), "%s", req.model);
    sb_init(&st.acc_think, 512);
    sb_init(&st.acc_content, 2048);

    if (req.stream) {
        const char *sse_hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream; charset=utf-8\r\n"
            "Cache-Control: no-cache\r\n"
            "X-Accel-Buffering: no\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Connection: close\r\n\r\n";
        send_all(fd, sse_hdr, strlen(sse_hdr));
        if (is_anthropic) {
            char ms[320];
            snprintf(ms, sizeof(ms),
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"%s\","
                "\"type\":\"message\",\"role\":\"assistant\",\"content\":[],\"model\":\"%s\","
                "\"usage\":{\"input_tokens\":%zu,\"output_tokens\":0}}}\n\n",
                st.req_id, st.model, n_prompt);
            send_all(fd, ms, strlen(ms));
        }
    }

    q4_gen_stats_t gs = {0};
    int rc = q4_engine_generate(srv->eng, prompt_ids, n_prompt, &gp, stream_token_cb, &st, &gs);
    free(prompt_ids);

    /* Flush any partial buffered bytes inside tag_buf */
    if (st.tag_len > 0 && !st.write_err) {
        emit_chunk(&st, st.in_think, st.tag_buf, st.tag_len);
        st.tag_len = 0;
    }

    pthread_mutex_lock(&srv->stats_mu);
    srv->req_count++;
    srv->total_prompt_toks += gs.prompt_tokens;
    srv->total_cached_toks += gs.cached_tokens;
    srv->total_gen_toks    += (uint64_t)gs.gen_tokens;
    srv->last_prefill_tps   = gs.prefill_tps;
    srv->last_decode_tps    = gs.decode_tps;
    pthread_mutex_unlock(&srv->stats_mu);

    const char *fin = (gs.stop_reason == 1) ? (is_anthropic ? "end_turn" : "stop")
                                            : (is_anthropic ? "max_tokens" : "length");

    if (rc != 0 && !req.stream) {
        const char *err = "{\"error\":{\"message\":\"Inference engine error\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
    } else if (req.stream && !st.write_err) {
        if (!is_anthropic) {
            char tail[512];
            snprintf(tail, sizeof(tail),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}\n\n"
                "data: [DONE]\n\n",
                st.req_id, st.created, st.model, fin,
                gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
                gs.prefill_tps, gs.decode_tps, gs.accept_rate);
            send_all(fd, tail, strlen(tail));
        } else {
            char tail[512];
            sbuf_t at; sb_init(&at, 512);
            if (st.anth_block_open) {
                snprintf(tail, sizeof(tail),
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                    st.anth_block_idx);
                sb_append(&at, tail);
            }
            snprintf(tail, sizeof(tail),
                "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\"},"
                "\"usage\":{\"output_tokens\":%d}}\n\n"
                "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
                fin, gs.gen_tokens);
            sb_append(&at, tail);
            send_all(fd, at.data, at.len);
            sb_free(&at);
        }
    } else if (!req.stream) {
        sbuf_t resp; sb_init(&resp, st.acc_content.len + st.acc_think.len + 512);
        if (!is_anthropic) {
            char h[256];
            snprintf(h, sizeof(h),
                "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
                st.req_id, st.created, st.model);
            sb_append(&resp, h);
            sb_append_json_str(&resp, st.acc_content.data, st.acc_content.len);
            if (st.acc_think.len > 0) {
                sb_append(&resp, ",\"reasoning_content\":");
                sb_append_json_str(&resp, st.acc_think.data, st.acc_think.len);
            }
            char t[384];
            snprintf(t, sizeof(t),
                "},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}",
                fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
                gs.prefill_tps, gs.decode_tps, gs.accept_rate);
            sb_append(&resp, t);
        } else {
            char h[256];
            snprintf(h, sizeof(h),
                "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"%s\",\"content\":[",
                st.req_id, st.model);
            sb_append(&resp, h);
            if (st.acc_think.len > 0) {
                sb_append(&resp, "{\"type\":\"thinking\",\"thinking\":");
                sb_append_json_str(&resp, st.acc_think.data, st.acc_think.len);
                sb_append(&resp, "},");
            }
            sb_append(&resp, "{\"type\":\"text\",\"text\":");
            sb_append_json_str(&resp, st.acc_content.data, st.acc_content.len);
            char t[256];
            snprintf(t, sizeof(t),
                "}],\"stop_reason\":\"%s\",\"usage\":{\"input_tokens\":%zu,\"output_tokens\":%d}}",
                fin, gs.prompt_tokens, gs.gen_tokens);
            sb_append(&resp, t);
        }
        send_http_resp(fd, 200, "OK", "application/json", resp.data, resp.len);
        sb_free(&resp);
    }

    sb_free(&st.acc_think);
    sb_free(&st.acc_content);
    chat_req_free(&req);
}

typedef struct {
    srv_ctx_t *srv;
    int        fd;
} conn_arg_t;

static void *conn_thread(void *arg)
{
    conn_arg_t *ca = (conn_arg_t *)arg;
    srv_ctx_t *srv = ca->srv;
    int fd = ca->fd;
    free(ca);

    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    /* Read HTTP headers + Content-Length body (up to 16 MB for 500K-context prompts!) */
    size_t cap = 65536, len = 0;
    char *buf = malloc(cap);
    if (!buf) { close(fd); return NULL; }

    char *hdr_end = NULL;
    while (!hdr_end) {
        if (len + 4096 >= cap) {
            if (cap >= 1024 * 1024) break;
            cap *= 2;
            char *nb = realloc(buf, cap);
            if (!nb) break;
            buf = nb;
        }
        ssize_t n = recv(fd, buf + len, cap - len - 1, 0);
        if (n <= 0) break;
        len += (size_t)n;
        buf[len] = '\0';
        hdr_end = strstr(buf, "\r\n\r\n");
    }
    if (!hdr_end) { free(buf); close(fd); return NULL; }

    size_t hdr_len = (size_t)(hdr_end - buf) + 4;
    size_t content_len = 0;
    const char *cl = buf;
    while (cl < hdr_end) {
        if (strncasecmp(cl, "Content-Length:", 15) == 0) {
            content_len = (size_t)strtoull(cl + 15, NULL, 10);
            break;
        }
        const char *nl = strchr(cl, '\n');
        if (!nl) break;
        cl = nl + 1;
    }
    if (content_len > 16 * 1024 * 1024) {
        const char *e = "{\"error\":\"Payload too large\"}";
        send_http_resp(fd, 413, "Payload Too Large", "application/json", e, strlen(e));
        free(buf); close(fd); return NULL;
    }

    /* Honor Expect: 100-continue */
    if (strstr(buf, "100-continue") && strstr(buf, "100-continue") < hdr_end) {
        const char *c100 = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(fd, c100, strlen(c100));
    }

    size_t total_need = hdr_len + content_len;
    if (total_need + 1 > cap) {
        char *nb = realloc(buf, total_need + 1);
        if (!nb) { free(buf); close(fd); return NULL; }
        buf = nb; cap = total_need + 1;
    }
    while (len < total_need) {
        ssize_t n = recv(fd, buf + len, total_need - len, 0);
        if (n <= 0) break;
        len += (size_t)n;
    }
    buf[len] = '\0';

    char method[16] = {0}, path[256] = {0};
    sscanf(buf, "%15s %255s", method, path);
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_resp(fd, 204, "No Content", "text/plain", "", 0);
    } else if (strcmp(method, "GET") == 0 && (strcmp(path, "/") == 0 || strcmp(path, "/index.html") == 0)) {
        sbuf_t html; sb_init(&html, 20000);
        for (size_t i = 0; i < MLXASM_WEB_UI_NUM_PARTS; i++) sb_append(&html, MLXASM_WEB_UI_PARTS[i]);
        send_http_resp(fd, 200, "OK", "text/html; charset=utf-8", html.data, html.len);
        sb_free(&html);
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/health") == 0) {
        char out[384];
        snprintf(out, sizeof(out),
            "{\"status\":\"ok\",\"engine\":\"mlx-asm\",\"model\":\"qwen4-35b-a3b\","
            "\"max_ctx\":%u,\"device\":\"%s\"}",
            q4_engine_max_ctx(srv->eng), q4_engine_device_name(srv->eng));
        send_http_resp(fd, 200, "OK", "application/json", out, strlen(out));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        const char *out =
            "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\","
            "\"owned_by\":\"mlx-asm\"}]}";
        send_http_resp(fd, 200, "OK", "application/json", out, strlen(out));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/metrics") == 0) {
        char out[512];
        pthread_mutex_lock(&srv->stats_mu);
        snprintf(out, sizeof(out),
            "mlxasm_requests_total %llu\n"
            "mlxasm_prompt_tokens_total %llu\n"
            "mlxasm_cached_tokens_total %llu\n"
            "mlxasm_generated_tokens_total %llu\n"
            "mlxasm_last_prefill_tps %.2f\n"
            "mlxasm_last_decode_tps %.2f\n",
            (unsigned long long)srv->req_count,
            (unsigned long long)srv->total_prompt_toks,
            (unsigned long long)srv->total_cached_toks,
            (unsigned long long)srv->total_gen_toks,
            srv->last_prefill_tps, srv->last_decode_tps);
        pthread_mutex_unlock(&srv->stats_mu);
        send_http_resp(fd, 200, "OK", "text/plain; charset=utf-8", out, strlen(out));
    } else if (strcmp(method, "POST") == 0 &&
               (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0)) {
        handle_generation(srv, fd, buf + hdr_len, 0);
    } else if (strcmp(method, "POST") == 0 && strcmp(path, "/v1/messages") == 0) {
        handle_generation(srv, fd, buf + hdr_len, 1);
    } else {
        const char *nf = "{\"error\":\"Not Found\"}";
        send_http_resp(fd, 404, "Not Found", "application/json", nf, strlen(nf));
    }

    free(buf);
    close(fd);
    return NULL;
}

int mlxasm_serve_qwen4(const char *shard0_path, const char *spec_shader_path,
                       const char *draft_path, const char *host, int port,
                       uint32_t max_ctx, int n_draft)
{
    signal(SIGPIPE, SIG_IGN);
    q4_engine_t *eng = q4_engine_create(shard0_path, spec_shader_path, draft_path, max_ctx, n_draft);
    if (!eng) {
        fprintf(stderr, "mlx-asm serve: failed to initialize Qwen4 engine\n");
        return -1;
    }

    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) { perror("socket"); q4_engine_destroy(eng); return -1; }
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (!host || !host[0] || strcmp(host, "0.0.0.0") == 0) {
        addr.sin_addr.s_addr = INADDR_ANY;
    } else {
        inet_pton(AF_INET, host, &addr.sin_addr);
    }
    if (bind(sfd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(sfd); q4_engine_destroy(eng); return -1;
    }
    if (listen(sfd, 64) != 0) {
        perror("listen");
        close(sfd); q4_engine_destroy(eng); return -1;
    }

    srv_ctx_t srv;
    memset(&srv, 0, sizeof(srv));
    srv.eng = eng;
    pthread_mutex_init(&srv.stats_mu, NULL);

    fprintf(stderr,
            "========================================================================\n"
            "  mlx-asm Production Server READY (ZERO Python, Pure C11 + ASM + Metal)\n"
            "  Web Studio & Chat UI : http://%s:%d/\n"
            "  OpenAI API           : http://%s:%d/v1/chat/completions\n"
            "  Anthropic API        : http://%s:%d/v1/messages\n"
            "  Context Window       : %u tokens (Native QSA Sparse Attention)\n"
            "  GPU Device           : %s\n"
            "========================================================================\n",
            host ? host : "0.0.0.0", port,
            host ? host : "0.0.0.0", port,
            host ? host : "0.0.0.0", port,
            q4_engine_max_ctx(eng), q4_engine_device_name(eng));

    while (1) {
        int cfd = accept(sfd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        conn_arg_t *ca = malloc(sizeof(conn_arg_t));
        ca->srv = &srv;
        ca->fd  = cfd;
        pthread_t th;
        if (pthread_create(&th, NULL, conn_thread, ca) == 0) {
            pthread_detach(th);
        } else {
            free(ca);
            close(cfd);
        }
    }

    close(sfd);
    pthread_mutex_destroy(&srv.stats_mu);
    q4_engine_destroy(eng);
    return 0;
}

#endif /* AI_HAS_METAL */
