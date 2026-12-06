#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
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
 * Chat Request Parser (Supports BOTH OpenAI & Anthropic JSON schemas + Tools!)
 * ============================================================================ */

typedef struct {
    char *id;
    char *name;
    char *arguments_json;
} chat_tool_call_t;

typedef struct {
    char *func_name;
    char *param_name;
    int   is_non_string; /* 1 if integer/number/boolean/array/object */
} tool_param_schema_t;

typedef struct {
    char             *role;
    char             *content;
    char             *reasoning;
    char             *tool_call_id;
    chat_tool_call_t *tool_calls;
    size_t            n_tool_calls;
    size_t            cap_tool_calls;
} chat_msg_t;

typedef struct {
    chat_msg_t          *msgs;
    size_t               n_msgs;
    size_t               cap_msgs;
    char               **tools_json;
    size_t               n_tools;
    size_t               cap_tools;
    tool_param_schema_t *param_schemas;
    size_t               n_param_schemas;
    size_t               cap_param_schemas;
    char                *top_system;
    int                  has_images;
    int                  stream;
    int                  enable_thinking; /* -1 = auto/default(1), 0 = off, 1 = on */
    char                 reasoning_effort[16]; /* "", "off", "low", "high", "xhigh" */
    int                  has_temp;
    float                temperature;
    int                  has_top_p;
    float                top_p;
    int                  has_top_k;
    int                  top_k;
    int                  has_pp;
    float                presence_penalty;
    int                  has_max_tokens;
    int                  max_tokens;
    uint64_t             seed;
    char                 model[128];
} chat_req_t;

static void chat_req_free(chat_req_t *r)
{
    for (size_t i = 0; i < r->n_msgs; i++) {
        free(r->msgs[i].role);
        free(r->msgs[i].content);
        free(r->msgs[i].reasoning);
        free(r->msgs[i].tool_call_id);
        for (size_t j = 0; j < r->msgs[i].n_tool_calls; j++) {
            free(r->msgs[i].tool_calls[j].id);
            free(r->msgs[i].tool_calls[j].name);
            free(r->msgs[i].tool_calls[j].arguments_json);
        }
        free(r->msgs[i].tool_calls);
    }
    free(r->msgs);
    for (size_t i = 0; i < r->n_tools; i++) free(r->tools_json[i]);
    free(r->tools_json);
    for (size_t i = 0; i < r->n_param_schemas; i++) {
        free(r->param_schemas[i].func_name);
        free(r->param_schemas[i].param_name);
    }
    free(r->param_schemas);
    free(r->top_system);
}

static chat_msg_t *chat_req_push_msg(chat_req_t *r)
{
    if (r->n_msgs == r->cap_msgs) {
        size_t nc = r->cap_msgs ? r->cap_msgs * 2 : 16;
        r->msgs = realloc(r->msgs, nc * sizeof(chat_msg_t));
        r->cap_msgs = nc;
    }
    chat_msg_t *m = &r->msgs[r->n_msgs++];
    memset(m, 0, sizeof(*m));
    return m;
}

static void chat_msg_add_tool_call(chat_msg_t *m, const char *id, const char *name, const char *args_json)
{
    if (m->n_tool_calls == m->cap_tool_calls) {
        size_t nc = m->cap_tool_calls ? m->cap_tool_calls * 2 : 4;
        m->tool_calls = realloc(m->tool_calls, nc * sizeof(chat_tool_call_t));
        m->cap_tool_calls = nc;
    }
    chat_tool_call_t *tc = &m->tool_calls[m->n_tool_calls++];
    tc->id             = strdup(id ? id : "");
    tc->name           = strdup(name ? name : "");
    tc->arguments_json = strdup(args_json ? args_json : "{}");
}

static void chat_req_add_param_schema(chat_req_t *r, const char *fname, const char *pname, int is_non_string)
{
    if (!fname || !fname[0] || !pname || !pname[0]) return;
    if (r->n_param_schemas == r->cap_param_schemas) {
        size_t nc = r->cap_param_schemas ? r->cap_param_schemas * 2 : 32;
        r->param_schemas = realloc(r->param_schemas, nc * sizeof(tool_param_schema_t));
        r->cap_param_schemas = nc;
    }
    tool_param_schema_t *ps = &r->param_schemas[r->n_param_schemas++];
    ps->func_name     = strdup(fname);
    ps->param_name    = strdup(pname);
    ps->is_non_string = is_non_string;
}

static int chat_req_lookup_param_non_string(const chat_req_t *r, const char *fname, const char *pname)
{
    if (!r || !fname || !pname) return -1;
    for (size_t i = 0; i < r->n_param_schemas; i++) {
        if (strcmp(r->param_schemas[i].func_name, fname) == 0 &&
            strcmp(r->param_schemas[i].param_name, pname) == 0) {
            return r->param_schemas[i].is_non_string;
        }
    }
    return -1;
}

/* Parse a JSON schema "properties" object to record parameter types for a function */
static void parse_tool_properties_schema(chat_req_t *r, const char *fname, const char *p)
{
    p = js_skip_ws(p);
    if (*p != '{') return;
    p++;
    while (*p) {
        p = js_skip_ws(p);
        if (*p == '}') return;
        sbuf_t pname; sb_init(&pname, 32);
        p = js_parse_str(p, &pname);
        if (!p) { sb_free(&pname); return; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&pname); return; }
        p = js_skip_ws(p + 1);
        const char *vend = js_skip_val(p);
        if (!vend) { sb_free(&pname); return; }
        if (*p == '{') {
            int is_non_str = 0;
            const char *q = p + 1;
            while (q < vend) {
                q = js_skip_ws(q);
                if (q >= vend || *q == '}') break;
                sbuf_t pk; sb_init(&pk, 16);
                q = js_parse_str(q, &pk);
                if (!q) { sb_free(&pk); break; }
                q = js_skip_ws(q);
                if (*q != ':') { sb_free(&pk); break; }
                q = js_skip_ws(q + 1);
                if (strcmp(pk.data, "type") == 0 && *q == '\"') {
                    sbuf_t tv; sb_init(&tv, 16);
                    q = js_parse_str(q, &tv);
                    if (strcmp(tv.data, "integer") == 0 || strcmp(tv.data, "number") == 0 ||
                        strcmp(tv.data, "boolean") == 0 || strcmp(tv.data, "array") == 0 ||
                        strcmp(tv.data, "object") == 0 || strcmp(tv.data, "null") == 0) {
                        is_non_str = 1;
                    }
                    sb_free(&tv);
                } else {
                    q = js_skip_val(q);
                }
                sb_free(&pk);
                if (!q) break;
                q = js_skip_ws(q);
                if (*q == ',') q++;
            }
            chat_req_add_param_schema(r, fname, pname.data, is_non_str);
        }
        sb_free(&pname);
        p = js_skip_ws(vend);
        if (*p == ',') p++;
    }
}

/* Extract function name and parameter schemas from a tool object slice [start..end) */
static void index_tool_schema(chat_req_t *r, const char *start, const char *end)
{
    const char *p = js_skip_ws(start);
    if (p >= end || *p != '{') return;
    p++;
    sbuf_t fname; sb_init(&fname, 64);
    const char *params_ptr = NULL;
    const char *func_obj_start = NULL;
    const char *func_obj_end = NULL;
    while (p < end) {
        p = js_skip_ws(p);
        if (p >= end || *p == '}') break;
        sbuf_t k; sb_init(&k, 32);
        p = js_parse_str(p, &k);
        if (!p) { sb_free(&k); break; }
        p = js_skip_ws(p);
        if (*p != ':') { sb_free(&k); break; }
        p = js_skip_ws(p + 1);
        const char *ve = js_skip_val(p);
        if (!ve) { sb_free(&k); break; }
        if (strcmp(k.data, "function") == 0 && *p == '{') {
            func_obj_start = p; func_obj_end = ve;
        } else if (strcmp(k.data, "name") == 0 && *p == '\"') {
            fname.len = 0; js_parse_str(p, &fname);
        } else if ((strcmp(k.data, "parameters") == 0 || strcmp(k.data, "input_schema") == 0) && *p == '{') {
            params_ptr = p;
        }
        sb_free(&k);
        p = js_skip_ws(ve);
        if (*p == ',') p++;
    }
    if (func_obj_start && func_obj_end) {
        sb_free(&fname);
        index_tool_schema(r, func_obj_start, func_obj_end);
        return;
    }
    if (fname.len > 0 && params_ptr) {
        const char *q = params_ptr + 1;
        while (*q) {
            q = js_skip_ws(q);
            if (*q == '}') break;
            sbuf_t pk; sb_init(&pk, 32);
            q = js_parse_str(q, &pk);
            if (!q) { sb_free(&pk); break; }
            q = js_skip_ws(q);
            if (*q != ':') { sb_free(&pk); break; }
            q = js_skip_ws(q + 1);
            const char *ve = js_skip_val(q);
            if (!ve) { sb_free(&pk); break; }
            if (strcmp(pk.data, "properties") == 0 && *q == '{') {
                parse_tool_properties_schema(r, fname.data, q);
            }
            sb_free(&pk);
            q = js_skip_ws(ve);
            if (*q == ',') q++;
        }
    }
    sb_free(&fname);
}

static void chat_req_add_tool_raw(chat_req_t *r, const char *start, size_t len)
{
    if (r->n_tools == r->cap_tools) {
        size_t nc = r->cap_tools ? r->cap_tools * 2 : 16;
        r->tools_json = realloc(r->tools_json, nc * sizeof(char *));
        r->cap_tools = nc;
    }
    char *copy = malloc(len + 1);
    memcpy(copy, start, len);
    copy[len] = '\0';
    r->tools_json[r->n_tools++] = copy;
    index_tool_schema(r, copy, copy + len);
}

static const char *parse_content_field(const char *p, sbuf_t *out, int *has_images)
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
                        p = parse_content_field(p, out, has_images);
                    } else if (strcmp(k.data, "type") == 0) {
                        sbuf_t tv; sb_init(&tv, 16);
                        p = js_parse_str(p, &tv);
                        if (strcmp(tv.data, "image_url") == 0 || strcmp(tv.data, "image") == 0) {
                            if (has_images) *has_images = 1;
                            if (out) sb_append(out, "[image omitted: mlx-asm text-only backend]");
                        }
                        sb_free(&tv);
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

static const char *parse_msg_tool_calls(const char *p, chat_msg_t *m)
{
    p = js_skip_ws(p);
    if (*p != '[') return js_skip_val(p);
    p++;
    p = js_skip_ws(p);
    if (*p == ']') return p + 1;
    while (*p) {
        p = js_skip_ws(p);
        if (*p != '{') return NULL;
        p++;
        sbuf_t tcid, tcname, tcargs;
        sb_init(&tcid, 32); sb_init(&tcname, 64); sb_init(&tcargs, 256);
        while (*p) {
            p = js_skip_ws(p);
            if (*p == '}') { p++; break; }
            sbuf_t k; sb_init(&k, 32);
            p = js_parse_str(p, &k); if (!p) { sb_free(&k); goto tc_fail; }
            p = js_skip_ws(p); if (*p != ':') { sb_free(&k); goto tc_fail; }
            p = js_skip_ws(p + 1);
            if (strcmp(k.data, "id") == 0 && *p == '\"') {
                tcid.len = 0; p = js_parse_str(p, &tcid);
            } else if (strcmp(k.data, "name") == 0 && *p == '\"') {
                tcname.len = 0; p = js_parse_str(p, &tcname);
            } else if (strcmp(k.data, "arguments") == 0) {
                tcargs.len = 0;
                if (*p == '\"') { p = js_parse_str(p, &tcargs); }
                else {
                    const char *ve = js_skip_val(p);
                    if (!ve) { sb_free(&k); goto tc_fail; }
                    sb_append_n(&tcargs, p, (size_t)(ve - p));
                    p = ve;
                }
            } else if (strcmp(k.data, "function") == 0 && *p == '{') {
                p++;
                while (*p) {
                    p = js_skip_ws(p);
                    if (*p == '}') { p++; break; }
                    sbuf_t fk; sb_init(&fk, 32);
                    p = js_parse_str(p, &fk); if (!p) { sb_free(&fk); sb_free(&k); goto tc_fail; }
                    p = js_skip_ws(p); if (*p != ':') { sb_free(&fk); sb_free(&k); goto tc_fail; }
                    p = js_skip_ws(p + 1);
                    if (strcmp(fk.data, "name") == 0 && *p == '\"') {
                        tcname.len = 0; p = js_parse_str(p, &tcname);
                    } else if (strcmp(fk.data, "arguments") == 0) {
                        tcargs.len = 0;
                        if (*p == '\"') { p = js_parse_str(p, &tcargs); }
                        else {
                            const char *ve = js_skip_val(p);
                            if (!ve) { sb_free(&fk); sb_free(&k); goto tc_fail; }
                            sb_append_n(&tcargs, p, (size_t)(ve - p));
                            p = ve;
                        }
                    } else {
                        p = js_skip_val(p);
                    }
                    sb_free(&fk);
                    if (!p) { sb_free(&k); goto tc_fail; }
                    p = js_skip_ws(p);
                    if (*p == ',') p++;
                }
            } else {
                p = js_skip_val(p);
            }
            sb_free(&k);
            if (!p) goto tc_fail;
            p = js_skip_ws(p);
            if (*p == ',') p++;
        }
        chat_msg_add_tool_call(m, tcid.data, tcname.data, tcargs.len ? tcargs.data : "{}");
        sb_free(&tcid); sb_free(&tcname); sb_free(&tcargs);
        p = js_skip_ws(p);
        if (*p == ',') { p++; continue; }
        if (*p == ']') return p + 1;
        return NULL;
    tc_fail:
        sb_free(&tcid); sb_free(&tcname); sb_free(&tcargs);
        return NULL;
    }
    return NULL;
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
                    chat_msg_t *m = chat_req_push_msg(r);
                    sbuf_t role, content, reasoning, tcid;
                    sb_init(&role, 16); sb_init(&content, 256);
                    sb_init(&reasoning, 64); sb_init(&tcid, 32);
                    while (*p) {
                        p = js_skip_ws(p);
                        if (*p == '}') { p++; break; }
                        sbuf_t mk; sb_init(&mk, 32);
                        p = js_parse_str(p, &mk);
                        if (!p) { sb_free(&mk); goto msg_fail; }
                        p = js_skip_ws(p);
                        if (*p != ':') { sb_free(&mk); goto msg_fail; }
                        p = js_skip_ws(p + 1);
                        if (strcmp(mk.data, "role") == 0) {
                            role.len = 0; p = js_parse_str(p, &role);
                        } else if (strcmp(mk.data, "content") == 0) {
                            p = parse_content_field(p, &content, &r->has_images);
                        } else if (strcmp(mk.data, "reasoning_content") == 0 || strcmp(mk.data, "reasoning") == 0) {
                            p = parse_content_field(p, &reasoning, NULL);
                        } else if (strcmp(mk.data, "tool_call_id") == 0 && *p == '\"') {
                            tcid.len = 0; p = js_parse_str(p, &tcid);
                        } else if (strcmp(mk.data, "tool_calls") == 0) {
                            p = parse_msg_tool_calls(p, m);
                        } else {
                            p = js_skip_val(p);
                        }
                        sb_free(&mk);
                        if (!p) goto msg_fail;
                        p = js_skip_ws(p);
                        if (*p == ',') p++;
                    }
                    m->role         = strdup(role.len ? role.data : "user");
                    m->content      = strdup(content.data);
                    m->reasoning    = reasoning.len ? strdup(reasoning.data) : NULL;
                    m->tool_call_id = tcid.len ? strdup(tcid.data) : NULL;
                    sb_free(&role); sb_free(&content); sb_free(&reasoning); sb_free(&tcid);
                    p = js_skip_ws(p);
                    if (*p == ',') { p++; continue; }
                    if (*p == ']') { p++; break; }
                    sb_free(&key); return -1;
                msg_fail:
                    sb_free(&role); sb_free(&content); sb_free(&reasoning); sb_free(&tcid);
                    sb_free(&key); return -1;
                }
            }
        } else if (strcmp(key.data, "tools") == 0 && *p == '[') {
            p++;
            p = js_skip_ws(p);
            if (*p == ']') { p++; }
            else {
                while (*p) {
                    p = js_skip_ws(p);
                    const char *tstart = p;
                    const char *tend = js_skip_val(p);
                    if (!tend) { sb_free(&key); return -1; }
                    if (*tstart == '{') {
                        chat_req_add_tool_raw(r, tstart, (size_t)(tend - tstart));
                    }
                    p = js_skip_ws(tend);
                    if (*p == ',') { p++; continue; }
                    if (*p == ']') { p++; break; }
                    sb_free(&key); return -1;
                }
            }
        } else if (strcmp(key.data, "system") == 0) {
            sbuf_t sys; sb_init(&sys, 256);
            p = parse_content_field(p, &sys, &r->has_images);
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

static void sb_append_trimmed_n(sbuf_t *out, const char *s, size_t len)
{
    if (!s || len == 0) return;
    while (len > 0 && (*s == ' ' || *s == '\t' || *s == '\r' || *s == '\n')) { s++; len--; }
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\t' || s[len - 1] == '\r' || s[len - 1] == '\n')) len--;
    if (len > 0) sb_append_n(out, s, len);
}

static void sb_append_trimmed(sbuf_t *out, const char *s)
{
    if (s) sb_append_trimmed_n(out, s, strlen(s));
}

typedef struct {
    const q4_engine_t *eng;
    int32_t           *ids;
    size_t             len;
    size_t             cap;
} tok_buf_t;

static void tb_flush_plain(tok_buf_t *tb, sbuf_t *plain)
{
    if (plain->len == 0) return;
    if (tb->len < tb->cap) {
        tb->len += q4_engine_tokenize_ex(tb->eng, plain->data, plain->len,
                                         tb->ids + tb->len, tb->cap - tb->len, 0);
    }
    plain->len = 0;
    if (plain->data) plain->data[0] = '\0';
}

static void tb_special(tok_buf_t *tb, sbuf_t *plain, const char *tag)
{
    tb_flush_plain(tb, plain);
    if (tb->len < tb->cap) {
        tb->len += q4_engine_tokenize_ex(tb->eng, tag, strlen(tag),
                                         tb->ids + tb->len, tb->cap - tb->len, 1);
    }
}

/* Render one assistant tool_call in canonical Qwen4 XML format with special <tool_call> tokens */
static void tokenize_tool_call_xml(tok_buf_t *tb, sbuf_t *plain, const chat_tool_call_t *tc)
{
    tb_special(tb, plain, "<tool_call>");
    sb_append(plain, "\n<function=");
    sb_append(plain, tc->name ? tc->name : "");
    sb_append(plain, ">\n");
    const char *p = tc->arguments_json ? js_skip_ws(tc->arguments_json) : "";
    if (*p == '{') {
        p++;
        while (*p) {
            p = js_skip_ws(p);
            if (*p == '}') break;
            sbuf_t ak; sb_init(&ak, 32);
            p = js_parse_str(p, &ak);
            if (!p) { sb_free(&ak); break; }
            p = js_skip_ws(p);
            if (*p != ':') { sb_free(&ak); break; }
            p = js_skip_ws(p + 1);
            sb_append(plain, "<parameter=");
            sb_append_n(plain, ak.data, ak.len);
            sb_append(plain, ">\n");
            if (*p == '\"') {
                sbuf_t av; sb_init(&av, 128);
                p = js_parse_str(p, &av);
                sb_append_n(plain, av.data, av.len);
                sb_free(&av);
            } else {
                const char *ve = js_skip_val(p);
                if (!ve) { sb_free(&ak); break; }
                sb_append_n(plain, p, (size_t)(ve - p));
                p = ve;
            }
            sb_append(plain, "\n</parameter>\n");
            sb_free(&ak);
            if (!p) break;
            p = js_skip_ws(p);
            if (*p == ',') p++;
        }
    }
    sb_append(plain, "</function>\n");
    tb_special(tb, plain, "</tool_call>");
}

/* Tokenize messages into canonical Qwen4 ChatML token IDs with anti-injection:
   template control tokens (<|im_start|>, <|im_end|>, <think>, </think>, <tool_call>, </tool_call>)
   are encoded with allow_special=1 while all message/tool payloads use allow_special=0! */
static size_t tokenize_qwen4_prompt(const q4_engine_t *eng, const chat_req_t *r,
                                    int enable_thinking, int32_t *out_ids, size_t max_out)
{
    tok_buf_t tb = { eng, out_ids, 0, max_out };
    sbuf_t plain; sb_init(&plain, 4096);

    const char *effort = "off";
    if (enable_thinking) {
        if (strcmp(r->reasoning_effort, "low") == 0 ||
            strcmp(r->reasoning_effort, "high") == 0 ||
            strcmp(r->reasoning_effort, "xhigh") == 0) {
            effort = r->reasoning_effort;
        } else if (strcmp(r->reasoning_effort, "max") == 0) {
            effort = "xhigh";
        } else {
            effort = "high";
        }
    }
    tb_special(&tb, &plain, "<|im_start|>");
    sb_append(&plain, "system\nReasoning effort is set to ");
    sb_append(&plain, effort);
    sb_append(&plain, ".");
    if (r->n_tools > 0) {
        sb_append(&plain,
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
        for (size_t i = 0; i < r->n_tools; i++) {
            sb_append(&plain, r->tools_json[i]);
            sb_append(&plain, "\n");
        }
        sb_append(&plain, "</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        tb_special(&tb, &plain, "<tool_call>");
        sb_append(&plain, "\n<function={function-name}>\n<parameter={parameter-name}>\n"
                          "{parameter-value}\n</parameter>\n</function>\n");
        tb_special(&tb, &plain, "</tool_call>");
    }
    tb_special(&tb, &plain, "<|im_end|>");
    sb_append(&plain, "\n");

    int has_sys = 0;
    for (size_t i = 0; i < r->n_msgs; i++) {
        if (strcmp(r->msgs[i].role, "system") == 0 || strcmp(r->msgs[i].role, "developer") == 0) {
            has_sys = 1; break;
        }
    }
    if (!has_sys && r->top_system && r->top_system[0]) {
        tb_special(&tb, &plain, "<|im_start|>");
        sb_append(&plain, "system\n");
        sb_append(&plain, r->top_system);
        tb_special(&tb, &plain, "<|im_end|>");
        sb_append(&plain, "\n");
    }

    /* Reorder consecutive tool-result runs to match preceding assistant's tool_calls[].id */
    size_t *order = malloc((r->n_msgs + 1) * sizeof(size_t));
    for (size_t i = 0; i < r->n_msgs; i++) order[i] = i;
    const chat_msg_t *last_asst = NULL;
    for (size_t i = 0; i < r->n_msgs; ) {
        if (strcmp(r->msgs[i].role, "assistant") == 0) {
            last_asst = &r->msgs[i];
            i++;
        } else if (strcmp(r->msgs[i].role, "tool") == 0) {
            size_t j = i;
            while (j < r->n_msgs && strcmp(r->msgs[j].role, "tool") == 0) j++;
            size_t run_len = j - i;
            if (run_len > 1 && last_asst && last_asst->n_tool_calls > 0) {
                int all_ok = 1;
                size_t *pos_arr = malloc(run_len * sizeof(size_t));
                for (size_t k = 0; k < run_len; k++) {
                    const char *cid = r->msgs[i + k].tool_call_id;
                    size_t found = (size_t)-1;
                    if (cid && cid[0]) {
                        for (size_t c = 0; c < last_asst->n_tool_calls; c++) {
                            if (last_asst->tool_calls[c].id && strcmp(last_asst->tool_calls[c].id, cid) == 0) {
                                found = c; break;
                            }
                        }
                    }
                    if (found == (size_t)-1) { all_ok = 0; break; }
                    pos_arr[k] = found;
                }
                if (all_ok) {
                    /* Stable insertion sort by tool_call_id position */
                    for (size_t a = 1; a < run_len; a++) {
                        size_t key_pos = pos_arr[a], key_idx = order[i + a];
                        size_t b = a;
                        while (b > 0 && pos_arr[b - 1] > key_pos) {
                            pos_arr[b] = pos_arr[b - 1];
                            order[i + b] = order[i + b - 1];
                            b--;
                        }
                        pos_arr[b] = key_pos;
                        order[i + b] = key_idx;
                    }
                }
                free(pos_arr);
            }
            i = j;
        } else {
            i++;
        }
    }

    for (size_t oi = 0; oi < r->n_msgs; oi++) {
        const chat_msg_t *m = &r->msgs[order[oi]];
        const char *role = m->role;
        if (strcmp(role, "developer") == 0) role = "system";
        if (strcmp(role, "system") == 0 || strcmp(role, "user") == 0) {
            tb_special(&tb, &plain, "<|im_start|>");
            sb_append(&plain, role);
            sb_append(&plain, "\n");
            sb_append(&plain, m->content);
            tb_special(&tb, &plain, "<|im_end|>");
            sb_append(&plain, "\n");
        } else if (strcmp(role, "assistant") == 0) {
            tb_special(&tb, &plain, "<|im_start|>");
            sb_append(&plain, "assistant\n");
            tb_special(&tb, &plain, "<think>");
            if (m->reasoning && m->reasoning[0]) {
                sb_append_trimmed(&plain, m->reasoning);
                tb_special(&tb, &plain, "</think>");
                sb_append_trimmed(&plain, m->content);
            } else if (m->content && strncmp(m->content, "<think>", 7) == 0) {
                /* Caller embedded <think>...</think> directly in content */
                const char *after = m->content + 7;
                const char *end_th = strstr(after, "</think>");
                if (end_th) {
                    sb_append_trimmed_n(&plain, after, (size_t)(end_th - after));
                    tb_special(&tb, &plain, "</think>");
                    sb_append_trimmed(&plain, end_th + 8);
                } else {
                    sb_append_trimmed(&plain, after);
                }
            } else {
                tb_special(&tb, &plain, "</think>");
                sb_append_trimmed(&plain, m->content);
            }
            for (size_t t = 0; t < m->n_tool_calls; t++) {
                tokenize_tool_call_xml(&tb, &plain, &m->tool_calls[t]);
            }
            tb_special(&tb, &plain, "<|im_end|>");
            sb_append(&plain, "\n");
        } else if (strcmp(role, "tool") == 0) {
            tb_special(&tb, &plain, "<|im_start|>");
            sb_append(&plain, "tool\n");
            sb_append(&plain, m->content);
            sb_append(&plain, "\n");
            tb_special(&tb, &plain, "<|im_end|>");
            sb_append(&plain, "\n");
        }
    }
    free(order);

    tb_special(&tb, &plain, "<|im_start|>");
    sb_append(&plain, "assistant\n");
    tb_special(&tb, &plain, "<think>");
    if (!enable_thinking) {
        tb_special(&tb, &plain, "</think>");
    }
    tb_flush_plain(&tb, &plain);
    sb_free(&plain);
    return tb.len;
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

static int socket_peer_closed(int fd)
{
    struct pollfd pfd;
    pfd.fd = fd;
    pfd.events = POLLIN;
    pfd.revents = 0;
    if (poll(&pfd, 1, 0) <= 0) return 0;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return 1;
    if (pfd.revents & POLLIN) {
        char b;
        int flags = MSG_PEEK;
#ifdef MSG_DONTWAIT
        flags |= MSG_DONTWAIT;
#endif
        ssize_t n = recv(fd, &b, 1, flags);
        if (n == 0) return 1;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return 1;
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

/* Streaming state for both OpenAI SSE and Anthropic SSE + <think> + <tool_call> splitting */
typedef struct {
    int               fd;
    int               is_anthropic;
    int               stream;
    const chat_req_t *req;
    int               in_think;
    int               strip_post_think_nl;
    int               in_tool_call;
    int               anth_block_idx;
    int               anth_block_open;
    int               anth_block_is_think;
    char              req_id[48];
    char              model[128];
    long              created;
    char              tag_buf[16];
    size_t            tag_len;
    char              tc_tag_buf[16];
    size_t            tc_tag_len;
    sbuf_t            tc_body;
    int               n_tool_calls;
    sbuf_t            acc_tool_calls_json;
    sbuf_t            acc_think;
    sbuf_t            acc_content;
    int               write_err;
    /* Exact server-side token counter & ~1.5s rolling decode TPS window */
    int               cur_n_gen;
    double            cur_elapsed;
    int               win_n[16];
    double            win_t[16];
    int               win_head;
    int               win_count;
    double            last_live_t;
    double            last_ka_t;
} stream_state_t;

/* Strict validator for raw JSON values (true/false/null/number/object/array) */
static int is_valid_json_value(const char *s, size_t len)
{
    if (!s || len == 0) return 0;
    char *tmp = malloc(len + 1);
    if (!tmp) return 0;
    memcpy(tmp, s, len);
    tmp[len] = '\0';
    const char *p = js_skip_ws(tmp);
    int ok = 0;
    if (*p == '{' || *p == '[') {
        const char *e = js_skip_val(p);
        if (e && *js_skip_ws(e) == '\0') ok = 1;
    } else if (strcmp(p, "true") == 0 || strcmp(p, "false") == 0 || strcmp(p, "null") == 0) {
        ok = 1;
    } else if (*p == '-' || (*p >= '0' && *p <= '9')) {
        const char *q = p;
        if (*q == '-') q++;
        if (*q == '0') { q++; }
        else if (*q >= '1' && *q <= '9') { while (*q >= '0' && *q <= '9') q++; }
        else { q = NULL; }
        if (q) {
            if (*q == '.') {
                q++;
                if (*q < '0' || *q > '9') q = NULL;
                else while (*q >= '0' && *q <= '9') q++;
            }
            if (q && (*q == 'e' || *q == 'E')) {
                q++;
                if (*q == '+' || *q == '-') q++;
                if (*q < '0' || *q > '9') q = NULL;
                else while (*q >= '0' && *q <= '9') q++;
            }
            if (q && *js_skip_ws(q) == '\0') ok = 1;
        }
    }
    free(tmp);
    return ok;
}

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

    sbuf_t ev; sb_init(&ev, len + 320);
    if (!st->is_anthropic) {
        char head[256];
        snprintf(head, sizeof(head),
            "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
            "\"choices\":[{\"index\":0,\"delta\":{\"%s\":",
            st->req_id, st->created, st->model,
            is_think ? "reasoning_content" : "content");
        sb_append(&ev, head);
        sb_append_json_str(&ev, txt, len);
        if (st->cur_n_gen > 0 && (st->win_count == 0 || st->cur_elapsed - st->last_live_t >= 0.15)) {
            int slot = st->win_head;
            st->win_n[slot] = st->cur_n_gen;
            st->win_t[slot] = st->cur_elapsed;
            st->win_head = (st->win_head + 1) & 15;
            if (st->win_count < 16) st->win_count++;
            st->last_live_t = st->cur_elapsed;

            double avg_tps = (st->cur_n_gen > 1 && st->cur_elapsed > 0.001)
                ? ((double)(st->cur_n_gen - 1) / st->cur_elapsed) : 0.0;
            /* Pick sample ~1.0-1.5s ago from ring buffer for smooth instantaneous speed */
            double roll_tps = avg_tps;
            int oldest = (st->win_count == 16) ? st->win_head : 0;
            int best_idx = oldest;
            for (int k = 0; k < st->win_count; k++) {
                int idx = (oldest + k) & 15;
                double dt = st->cur_elapsed - st->win_t[idx];
                if (dt >= 0.45 && dt <= 1.8) { best_idx = idx; break; }
            }
            double rdt = st->cur_elapsed - st->win_t[best_idx];
            int rdn = st->cur_n_gen - st->win_n[best_idx];
            if (rdt >= 0.15 && rdn > 0) roll_tps = (double)rdn / rdt;

            char live[160];
            snprintf(live, sizeof(live),
                "},\"finish_reason\":null}],\"mlx_asm_live\":{\"n_gen\":%d,\"tps\":%.1f,\"avg_tps\":%.1f}}\n\n",
                st->cur_n_gen, roll_tps, avg_tps);
            sb_append(&ev, live);
        } else {
            sb_append(&ev, "},\"finish_reason\":null}]}\n\n");
        }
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

/* Parse Qwen4 XML (<function=NAME><parameter=K>\nV\n</parameter></function>) or JSON fallback
   inside <tool_call>...</tool_call>, and emit OpenAI/Anthropic tool call events. */
static int emit_parsed_tool_call(stream_state_t *st, const char *body, size_t body_len)
{
    sbuf_t fname; sb_init(&fname, 64);
    sbuf_t args;  sb_init(&args, 256);
    int parsed = 0;

    /* 1. Try canonical Qwen4 XML format: <function=NAME> ... <parameter=KEY>\nVAL\n</parameter> ... </function> */
    const char *fn_tag = strstr(body, "<function=");
    if (fn_tag) {
        const char *fn_start = fn_tag + 10;
        const char *fn_end = strchr(fn_start, '>');
        if (fn_end && fn_end > fn_start) {
            const char *ns = fn_start, *ne = fn_end;
            while (ns < ne && isspace((unsigned char)*ns)) ns++;
            while (ne > ns && isspace((unsigned char)ne[-1])) ne--;
            sb_append_n(&fname, ns, (size_t)(ne - ns));
            sb_append(&args, "{");
            int n_params = 0;
            const char *cur = fn_end + 1;
            const char *fn_close = strstr(cur, "</function>");
            const char *limit = fn_close ? fn_close : (body + body_len);
            while (cur < limit) {
                const char *ptag = strstr(cur, "<parameter=");
                if (!ptag || ptag >= limit) break;
                const char *pk_start = ptag + 11;
                const char *pk_end = strchr(pk_start, '>');
                if (!pk_end || pk_end >= limit) break;
                const char *ks = pk_start, *ke = pk_end;
                while (ks < ke && isspace((unsigned char)*ks)) ks++;
                while (ke > ks && isspace((unsigned char)ke[-1])) ke--;
                sbuf_t pk; sb_init(&pk, 32);
                sb_append_n(&pk, ks, (size_t)(ke - ks));

                const char *vs = pk_end + 1;
                const char *pend = strstr(vs, "</parameter>");
                const char *next_cur = limit;
                if (pend && pend < limit) {
                    next_cur = pend + 12;
                } else {
                    pend = limit;
                }
                /* Guard against missing </parameter> before a sibling <parameter=KEY> */
                const char *scan = vs;
                while (scan < pend) {
                    const char *np = strstr(scan, "<parameter=");
                    if (!np || np >= pend) break;
                    if (np == vs || np[-1] == '\n') {
                        const char *nks = np + 11;
                        const char *nke = nks;
                        while (nke < pend && (isalnum((unsigned char)*nke) || *nke == '_' || *nke == '-')) nke++;
                        if (nke > nks && nke < pend && *nke == '>') {
                            pend = np;
                            next_cur = np;
                            break;
                        }
                    }
                    scan = np + 11;
                }
                const char *ve = pend;
                /* Qwen4 wraps parameter values with one leading \n and one trailing \n */
                if (vs < ve && *vs == '\r') vs++;
                if (vs < ve && *vs == '\n') vs++;
                if (ve > vs && ve[-1] == '\n') ve--;
                if (ve > vs && ve[-1] == '\r') ve--;

                if (n_params > 0) sb_append(&args, ",");
                sb_append_json_str(&args, pk.data, pk.len);
                sb_append(&args, ":");

                /* Check parameter schema type so numbers/booleans/objects/arrays stay typed JSON */
                const char *ts = vs, *te = ve;
                while (ts < te && isspace((unsigned char)*ts)) ts++;
                while (te > ts && isspace((unsigned char)te[-1])) te--;
                int schema_ns = chat_req_lookup_param_non_string(st->req, fname.data, pk.data);
                size_t tlen = (size_t)(te - ts);
                int emit_raw = 0;
                const char *raw_override = NULL;
                if (schema_ns == 1) {
                    if (tlen == 4 && strncasecmp(ts, "true", 4) == 0) raw_override = "true";
                    else if (tlen == 5 && strncasecmp(ts, "false", 5) == 0) raw_override = "false";
                    else if (is_valid_json_value(ts, tlen)) emit_raw = 1;
                } else if (schema_ns < 0 && te > ts &&
                           (*ts == '{' || *ts == '[' ||
                            (tlen == 4 && memcmp(ts, "true", 4) == 0) ||
                            (tlen == 5 && memcmp(ts, "false", 5) == 0) ||
                            (tlen == 4 && memcmp(ts, "null", 4) == 0)) &&
                           is_valid_json_value(ts, tlen)) {
                    emit_raw = 1;
                }
                if (raw_override) sb_append(&args, raw_override);
                else if (emit_raw) sb_append_n(&args, ts, tlen);
                else               sb_append_json_str(&args, vs, (size_t)(ve - vs));

                sb_free(&pk);
                n_params++;
                cur = next_cur;
            }
            sb_append(&args, "}");
            if (fname.len > 0) parsed = 1;
        }
    }

    /* 2. Fallback: JSON inside <tool_call>{"name":"...","arguments":{...}}</tool_call> */
    if (!parsed) {
        const char *p = js_skip_ws(body);
        if (*p == '{') {
            p++;
            while (*p) {
                p = js_skip_ws(p);
                if (*p == '}') break;
                sbuf_t k; sb_init(&k, 32);
                p = js_parse_str(p, &k);
                if (!p) { sb_free(&k); break; }
                p = js_skip_ws(p);
                if (*p != ':') { sb_free(&k); break; }
                p = js_skip_ws(p + 1);
                if (strcmp(k.data, "name") == 0 && *p == '\"') {
                    fname.len = 0; p = js_parse_str(p, &fname);
                } else if (strcmp(k.data, "arguments") == 0) {
                    args.len = 0;
                    if (*p == '\"') { p = js_parse_str(p, &args); }
                    else {
                        const char *ve = js_skip_val(p);
                        if (!ve) { sb_free(&k); break; }
                        sb_append_n(&args, p, (size_t)(ve - p));
                        p = ve;
                    }
                } else {
                    p = js_skip_val(p);
                }
                sb_free(&k);
                if (!p) break;
                p = js_skip_ws(p);
                if (*p == ',') p++;
            }
            if (fname.len > 0) {
                if (args.len == 0) sb_append(&args, "{}");
                parsed = 1;
            }
        }
    }

    if (!parsed) {
        /* Malformed tag: emit raw text back as content so nothing is silently lost */
        sb_free(&fname); sb_free(&args);
        sbuf_t raw; sb_init(&raw, body_len + 32);
        sb_append(&raw, "<tool_call>");
        sb_append_n(&raw, body, body_len);
        sb_append(&raw, "</tool_call>");
        int rc = emit_chunk(st, 0, raw.data, raw.len);
        sb_free(&raw);
        return rc;
    }

    int idx = st->n_tool_calls++;
    char call_id[64];
    snprintf(call_id, sizeof(call_id), "call_%lx_%d",
             (unsigned long)st->created ^ (unsigned long)(uintptr_t)st, idx);

    /* Accumulate for non-streaming response */
    if (st->acc_tool_calls_json.len > 0) sb_append(&st->acc_tool_calls_json, ",");
    if (!st->is_anthropic) {
        sb_append(&st->acc_tool_calls_json, "{\"id\":");
        sb_append_json_str(&st->acc_tool_calls_json, call_id, strlen(call_id));
        sb_append(&st->acc_tool_calls_json, ",\"type\":\"function\",\"function\":{\"name\":");
        sb_append_json_str(&st->acc_tool_calls_json, fname.data, fname.len);
        sb_append(&st->acc_tool_calls_json, ",\"arguments\":");
        sb_append_json_str(&st->acc_tool_calls_json, args.data, args.len);
        sb_append(&st->acc_tool_calls_json, "}}");
    } else {
        sb_append(&st->acc_tool_calls_json, "{\"type\":\"tool_use\",\"id\":");
        sb_append_json_str(&st->acc_tool_calls_json, call_id, strlen(call_id));
        sb_append(&st->acc_tool_calls_json, ",\"name\":");
        sb_append_json_str(&st->acc_tool_calls_json, fname.data, fname.len);
        sb_append(&st->acc_tool_calls_json, ",\"input\":");
        sb_append_n(&st->acc_tool_calls_json, args.data, args.len);
        sb_append(&st->acc_tool_calls_json, "}");
    }

    int rc = 0;
    if (st->stream) {
        sbuf_t ev; sb_init(&ev, fname.len + args.len + 320);
        if (!st->is_anthropic) {
            char head[256];
            snprintf(head, sizeof(head),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":%d,\"id\":\"%s\","
                "\"type\":\"function\",\"function\":{\"name\":",
                st->req_id, st->created, st->model, idx, call_id);
            sb_append(&ev, head);
            sb_append_json_str(&ev, fname.data, fname.len);
            sb_append(&ev, ",\"arguments\":");
            sb_append_json_str(&ev, args.data, args.len);
            sb_append(&ev, "}}]},\"finish_reason\":null}]}\n\n");
        } else {
            if (st->anth_block_open) {
                char stop_ev[128];
                snprintf(stop_ev, sizeof(stop_ev),
                    "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                    st->anth_block_idx);
                sb_append(&ev, stop_ev);
                st->anth_block_idx++;
                st->anth_block_open = 0;
            }
            char s_ev[256];
            snprintf(s_ev, sizeof(s_ev),
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":%d,"
                "\"content_block\":{\"type\":\"tool_use\",\"id\":\"%s\",\"name\":",
                st->anth_block_idx, call_id);
            sb_append(&ev, s_ev);
            sb_append_json_str(&ev, fname.data, fname.len);
            sb_append(&ev, ",\"input\":{}}}\n\n");
            char d_ev[160];
            snprintf(d_ev, sizeof(d_ev),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":%d,"
                "\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":",
                st->anth_block_idx);
            sb_append(&ev, d_ev);
            sb_append_json_str(&ev, args.data, args.len);
            sb_append(&ev, "}}\n\n");
            char e_ev[128];
            snprintf(e_ev, sizeof(e_ev),
                "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":%d}\n\n",
                st->anth_block_idx);
            sb_append(&ev, e_ev);
            st->anth_block_idx++;
        }
        if (send_all(st->fd, ev.data, ev.len) != 0) { st->write_err = 1; rc = 1; }
        sb_free(&ev);
    }

    sb_free(&fname);
    sb_free(&args);
    return rc;
}

/* Process post-thinking content bytes, intercepting <tool_call>...</tool_call> when tools are active */
static int process_content_bytes(stream_state_t *st, const char *piece, size_t piece_len)
{
    if (piece_len == 0) return 0;
    if (!st->req || st->req->n_tools == 0) {
        return emit_chunk(st, 0, piece, piece_len);
    }
    /* Fast path: not in tool_call, no partial tag, no '<' in piece */
    if (!st->in_tool_call && st->tc_tag_len == 0 && memchr(piece, '<', piece_len) == NULL) {
        return emit_chunk(st, 0, piece, piece_len);
    }
    static const char OPEN_TAG[]  = "<tool_call>";
    static const char CLOSE_TAG[] = "</tool_call>";
    sbuf_t out_batch; sb_init(&out_batch, piece_len + 16);
    int rc = 0;
    size_t i = 0;
    while (i < piece_len) {
        if (!st->in_tool_call) {
            if (st->tc_tag_len == 0) {
                const char *lt = memchr(piece + i, '<', piece_len - i);
                size_t run = lt ? (size_t)(lt - (piece + i)) : (piece_len - i);
                if (run > 0) {
                    sb_append_n(&out_batch, piece + i, run);
                    i += run;
                    continue;
                }
            }
            char c = piece[i++];
            st->tc_tag_buf[st->tc_tag_len++] = c;
            if (st->tc_tag_len == 11 && memcmp(st->tc_tag_buf, OPEN_TAG, 11) == 0) {
                if (out_batch.len > 0) {
                    rc = emit_chunk(st, 0, out_batch.data, out_batch.len);
                    out_batch.len = 0;
                    if (rc != 0) break;
                }
                st->tc_tag_len = 0;
                st->in_tool_call = 1;
                st->last_ka_t = st->cur_elapsed;
                st->tc_body.len = 0;
                if (st->tc_body.data) st->tc_body.data[0] = '\0';
            } else if (memcmp(st->tc_tag_buf, OPEN_TAG, st->tc_tag_len) != 0) {
                if (st->tc_tag_len > 1 && c == '<') {
                    sb_append_n(&out_batch, st->tc_tag_buf, st->tc_tag_len - 1);
                    st->tc_tag_buf[0] = '<';
                    st->tc_tag_len = 1;
                } else {
                    sb_append_n(&out_batch, st->tc_tag_buf, st->tc_tag_len);
                    st->tc_tag_len = 0;
                }
            }
        } else {
            if (st->tc_tag_len == 0) {
                const char *lt = memchr(piece + i, '<', piece_len - i);
                size_t run = lt ? (size_t)(lt - (piece + i)) : (piece_len - i);
                if (run > 0) {
                    sb_append_n(&st->tc_body, piece + i, run);
                    i += run;
                    continue;
                }
            }
            char c = piece[i++];
            st->tc_tag_buf[st->tc_tag_len++] = c;
            if (st->tc_tag_len == 12 && memcmp(st->tc_tag_buf, CLOSE_TAG, 12) == 0) {
                st->tc_tag_len = 0;
                st->in_tool_call = 0;
                rc = emit_parsed_tool_call(st, st->tc_body.data, st->tc_body.len);
                st->tc_body.len = 0;
                st->strip_post_think_nl = 1;
                if (rc != 0) break;
            } else if (st->tc_tag_len == 11 && memcmp(st->tc_tag_buf, OPEN_TAG, 11) == 0) {
                /* Recovery: model opened a new <tool_call> without closing the previous one */
                st->tc_tag_len = 0;
                if (st->tc_body.len > 0) {
                    rc = emit_parsed_tool_call(st, st->tc_body.data, st->tc_body.len);
                    st->tc_body.len = 0;
                    if (st->tc_body.data) st->tc_body.data[0] = '\0';
                    if (rc != 0) break;
                }
                st->last_ka_t = st->cur_elapsed;
            } else {
                int match_close = (st->tc_tag_len <= 12 && memcmp(st->tc_tag_buf, CLOSE_TAG, st->tc_tag_len) == 0);
                int match_open  = (st->tc_tag_len <= 11 && memcmp(st->tc_tag_buf, OPEN_TAG, st->tc_tag_len) == 0);
                if (!match_close && !match_open) {
                    if (st->tc_tag_len > 1 && c == '<') {
                        sb_append_n(&st->tc_body, st->tc_tag_buf, st->tc_tag_len - 1);
                        st->tc_tag_buf[0] = '<';
                        st->tc_tag_len = 1;
                    } else {
                        sb_append_n(&st->tc_body, st->tc_tag_buf, st->tc_tag_len);
                        st->tc_tag_len = 0;
                    }
                }
            }
        }
    }
    if (rc == 0 && out_batch.len > 0) {
        rc = emit_chunk(st, 0, out_batch.data, out_batch.len);
    }
    sb_free(&out_batch);
    return rc;
}

static int stream_token_cb(int32_t token_id, const char *piece, size_t piece_len,
                           int n_gen, double elapsed_sec, void *user_ctx)
{
    (void)token_id;
    stream_state_t *st = (stream_state_t *)user_ctx;
    st->cur_n_gen = n_gen;
    st->cur_elapsed = elapsed_sec;

    /* Immediately abort GPU generation if client closed the socket (e.g. Stop button / timeout) */
    if ((n_gen & 15) == 0 && socket_peer_closed(st->fd)) {
        st->write_err = 1;
        return 1;
    }

    /* Send periodic SSE keepalive while buffering large <tool_call> payloads so HTTP idle
       timeouts never fire and dead peers are detected promptly */
    if (st->in_tool_call && st->stream && elapsed_sec - st->last_ka_t >= 1.0) {
        if (send_all(st->fd, ": keepalive\n\n", 13) != 0) {
            st->write_err = 1;
            return 1;
        }
        st->last_ka_t = elapsed_sec;
    }

    if (!st->in_think) {
        return process_content_bytes(st, piece, piece_len);
    }

    /* Fast path: while inside <think> with no partial "</think>" match buffered and no '<'
       in this token piece, emit the entire token as ONE SSE chunk (1 SSE event == 1 token!). */
    if (st->tag_len == 0 && memchr(piece, '<', piece_len) == NULL) {
        return emit_chunk(st, 1, piece, piece_len);
    }

    /* Slow path: detect "</think>" cleanly even if split across token pieces, batching all
       think bytes produced by this token into ONE single SSE chunk (never splitting on '<'). */
    static const char END_TAG[] = "</think>";
    sbuf_t th_batch; sb_init(&th_batch, piece_len + 16);
    int rc = 0;
    size_t i = 0;
    while (i < piece_len) {
        if (!st->in_think) {
            if (th_batch.len > 0) {
                rc = emit_chunk(st, 1, th_batch.data, th_batch.len);
                th_batch.len = 0;
                if (rc != 0) break;
            }
            rc = process_content_bytes(st, piece + i, piece_len - i);
            break;
        }
        if (st->tag_len == 0) {
            const char *lt = memchr(piece + i, '<', piece_len - i);
            size_t run = lt ? (size_t)(lt - (piece + i)) : (piece_len - i);
            if (run > 0) {
                sb_append_n(&th_batch, piece + i, run);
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
            /* Flush non-matching prefix into batch, preserving a trailing '<' that may begin "</think>"! */
            if (st->tag_len > 1 && c == '<') {
                sb_append_n(&th_batch, st->tag_buf, st->tag_len - 1);
                st->tag_buf[0] = '<';
                st->tag_len = 1;
            } else {
                sb_append_n(&th_batch, st->tag_buf, st->tag_len);
                st->tag_len = 0;
            }
        }
    }
    if (rc == 0 && th_batch.len > 0) {
        rc = emit_chunk(st, 1, th_batch.data, th_batch.len);
    }
    sb_free(&th_batch);
    return rc;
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

    uint32_t max_ctx = q4_engine_max_ctx(srv->eng);
    int32_t *prompt_ids = malloc((size_t)max_ctx * sizeof(int32_t));
    size_t n_prompt = tokenize_qwen4_prompt(srv->eng, &req, enable_think, prompt_ids, max_ctx);
    if (n_prompt == 0 || n_prompt + 4 >= max_ctx) {
        free(prompt_ids);
        const char *err = "{\"error\":{\"message\":\"Prompt exceeds context window or is empty\"}}";
        send_http_resp(fd, 400, "Bad Request", "application/json", err, strlen(err));
        chat_req_free(&req);
        return;
    }

    stream_state_t st;
    memset(&st, 0, sizeof(st));
    st.fd = fd;
    st.is_anthropic = is_anthropic;
    st.stream = req.stream;
    st.req = &req;
    st.in_think = enable_think;
    st.created = (long)time(NULL);
    snprintf(st.req_id, sizeof(st.req_id), "chatcmpl-%lx", (unsigned long)st.created ^ (unsigned long)(uintptr_t)&st);
    snprintf(st.model, sizeof(st.model), "%s", req.model);
    sb_init(&st.acc_think, 512);
    sb_init(&st.acc_content, 2048);
    sb_init(&st.tc_body, 256);
    sb_init(&st.acc_tool_calls_json, 256);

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

    /* Flush any partial buffered bytes inside tag_buf / tc_tag_buf / incomplete tc_body */
    if (st.tag_len > 0 && !st.write_err) {
        emit_chunk(&st, st.in_think, st.tag_buf, st.tag_len);
        st.tag_len = 0;
    }
    if (!st.write_err) {
        if (st.in_tool_call) {
            if (st.tc_tag_len > 0) sb_append_n(&st.tc_body, st.tc_tag_buf, st.tc_tag_len);
            if (st.tc_body.len > 0) emit_parsed_tool_call(&st, st.tc_body.data, st.tc_body.len);
            st.in_tool_call = 0; st.tc_tag_len = 0; st.tc_body.len = 0;
        } else if (st.tc_tag_len > 0) {
            emit_chunk(&st, 0, st.tc_tag_buf, st.tc_tag_len);
            st.tc_tag_len = 0;
        }
    }

    pthread_mutex_lock(&srv->stats_mu);
    srv->req_count++;
    srv->total_prompt_toks += gs.prompt_tokens;
    srv->total_cached_toks += gs.cached_tokens;
    srv->total_gen_toks    += (uint64_t)gs.gen_tokens;
    srv->last_prefill_tps   = gs.prefill_tps;
    srv->last_decode_tps    = gs.decode_tps;
    pthread_mutex_unlock(&srv->stats_mu);

    const char *fin;
    if (st.n_tool_calls > 0 && gs.stop_reason == 1) {
        fin = is_anthropic ? "tool_use" : "tool_calls";
    } else if (gs.stop_reason == 1) {
        fin = is_anthropic ? "end_turn" : "stop";
    } else {
        fin = is_anthropic ? "max_tokens" : "length";
    }

    if (rc != 0 && !req.stream) {
        const char *err = "{\"error\":{\"message\":\"Inference engine error\"}}";
        send_http_resp(fd, 500, "Internal Server Error", "application/json", err, strlen(err));
    } else if (req.stream && !st.write_err) {
        if (!is_anthropic) {
            char tail[640];
            snprintf(tail, sizeof(tail),
                "data: {\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}\n\n"
                "data: [DONE]\n\n",
                st.req_id, st.created, st.model, fin,
                gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.cached_tokens,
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
        sbuf_t resp; sb_init(&resp, st.acc_content.len + st.acc_think.len + st.acc_tool_calls_json.len + 640);
        if (!is_anthropic) {
            char h[256];
            snprintf(h, sizeof(h),
                "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":\"%s\","
                "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":",
                st.req_id, st.created, st.model);
            sb_append(&resp, h);
            if (st.acc_content.len > 0 || st.n_tool_calls == 0) {
                sb_append_json_str(&resp, st.acc_content.data, st.acc_content.len);
            } else {
                sb_append(&resp, "null");
            }
            if (st.acc_think.len > 0) {
                sb_append(&resp, ",\"reasoning_content\":");
                sb_append_json_str(&resp, st.acc_think.data, st.acc_think.len);
            }
            if (st.n_tool_calls > 0) {
                sb_append(&resp, ",\"tool_calls\":[");
                sb_append_n(&resp, st.acc_tool_calls_json.data, st.acc_tool_calls_json.len);
                sb_append(&resp, "]");
            }
            char t[448];
            snprintf(t, sizeof(t),
                "},\"finish_reason\":\"%s\"}],"
                "\"usage\":{\"prompt_tokens\":%zu,\"completion_tokens\":%d,\"total_tokens\":%zu,"
                "\"prompt_tokens_details\":{\"cached_tokens\":%zu}},"
                "\"mlx_asm_stats\":{\"prompt_tokens\":%zu,\"cached_tokens\":%zu,\"gen_tokens\":%d,"
                "\"prefill_tps\":%.2f,\"decode_tps\":%.2f,\"accept_rate\":%.1f}}",
                fin, gs.prompt_tokens, gs.gen_tokens, gs.prompt_tokens + (size_t)gs.gen_tokens,
                gs.cached_tokens,
                gs.prompt_tokens, gs.cached_tokens, gs.gen_tokens,
                gs.prefill_tps, gs.decode_tps, gs.accept_rate);
            sb_append(&resp, t);
        } else {
            char h[256];
            snprintf(h, sizeof(h),
                "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"%s\",\"content\":[",
                st.req_id, st.model);
            sb_append(&resp, h);
            int need_comma = 0;
            if (st.acc_think.len > 0) {
                sb_append(&resp, "{\"type\":\"thinking\",\"thinking\":");
                sb_append_json_str(&resp, st.acc_think.data, st.acc_think.len);
                sb_append(&resp, "}");
                need_comma = 1;
            }
            if (st.acc_content.len > 0 || st.n_tool_calls == 0) {
                if (need_comma) sb_append(&resp, ",");
                sb_append(&resp, "{\"type\":\"text\",\"text\":");
                sb_append_json_str(&resp, st.acc_content.data, st.acc_content.len);
                sb_append(&resp, "}");
                need_comma = 1;
            }
            if (st.n_tool_calls > 0) {
                if (need_comma) sb_append(&resp, ",");
                sb_append_n(&resp, st.acc_tool_calls_json.data, st.acc_tool_calls_json.len);
            }
            char t[256];
            snprintf(t, sizeof(t),
                "],\"stop_reason\":\"%s\",\"usage\":{\"input_tokens\":%zu,\"output_tokens\":%d}}",
                fin, gs.prompt_tokens, gs.gen_tokens);
            sb_append(&resp, t);
        }
        send_http_resp(fd, 200, "OK", "application/json", resp.data, resp.len);
        sb_free(&resp);
    }

    sb_free(&st.acc_think);
    sb_free(&st.acc_content);
    sb_free(&st.tc_body);
    sb_free(&st.acc_tool_calls_json);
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
        char out[512];
        snprintf(out, sizeof(out),
            "{\"status\":\"ok\",\"engine\":\"mlx-asm\",\"model\":\"qwen4-35b-a3b\","
            "\"quant\":\"%s\",\"bits\":%d,\"draft\":\"DFlash2-Q8_0\",\"tools\":true,\"vision\":false,"
            "\"max_ctx\":%u,\"device\":\"%s\"}",
            q4_engine_quant_name(srv->eng), q4_engine_quant_bits(srv->eng),
            q4_engine_max_ctx(srv->eng), q4_engine_device_name(srv->eng));
        send_http_resp(fd, 200, "OK", "application/json", out, strlen(out));
    } else if (strcmp(method, "GET") == 0 && strcmp(path, "/v1/models") == 0) {
        char out[512];
        snprintf(out, sizeof(out),
            "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\","
            "\"owned_by\":\"mlx-asm\",\"meta\":{\"n_ctx\":%u,\"ftype\":\"%s\",\"bits\":%d}}]}",
            q4_engine_max_ctx(srv->eng), q4_engine_quant_name(srv->eng), q4_engine_quant_bits(srv->eng));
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
