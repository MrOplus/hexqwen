// Minimal GGUF v3 reader (POSIX mmap).
#define _GNU_SOURCE
#include "gguf.h"

#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "quants.h"

enum { T_U8, T_I8, T_U16, T_I16, T_U32, T_I32, T_F32, T_BOOL, T_STR, T_ARR, T_U64, T_I64, T_F64 };

static const int scalar_size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

typedef struct {
    const uint8_t *p, *end;
} cursor;

static void need(cursor *c, size_t n) {
    if ((size_t) (c->end - c->p) < n) {
        fprintf(stderr, "gguf: truncated header\n");
        exit(1);
    }
}
static uint32_t rd_u32(cursor *c) { uint32_t v; need(c, 4); memcpy(&v, c->p, 4); c->p += 4; return v; }
static uint64_t rd_u64(cursor *c) { uint64_t v; need(c, 8); memcpy(&v, c->p, 8); c->p += 8; return v; }

static char *rd_str(cursor *c, size_t *len_out) {
    uint64_t n = rd_u64(c);
    need(c, n);
    char *s = malloc(n + 1);
    memcpy(s, c->p, n);
    s[n] = 0;
    c->p += n;
    if (len_out) *len_out = n;
    return s;
}

static int64_t rd_scalar_int(const uint8_t *p, int t) {
    switch (t) {
        case T_U8: return *p;
        case T_I8: return (int8_t) *p;
        case T_BOOL: return *p != 0;
        case T_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
        case T_I16: { int16_t v; memcpy(&v, p, 2); return v; }
        case T_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
        case T_I32: { int32_t v; memcpy(&v, p, 4); return v; }
        case T_U64: { uint64_t v; memcpy(&v, p, 8); return (int64_t) v; }
        case T_I64: { int64_t v; memcpy(&v, p, 8); return v; }
        default: return 0;
    }
}

static void skip_value(cursor *c, int t) {
    if (t == T_STR) {
        uint64_t n = rd_u64(c);
        need(c, n);
        c->p += n;
    } else if (t == T_ARR) {
        int et = rd_u32(c);
        uint64_t n = rd_u64(c);
        if (et == T_STR || et == T_ARR) {
            for (uint64_t i = 0; i < n; i++) skip_value(c, et);
        } else {
            need(c, n * scalar_size[et]);
            c->p += n * scalar_size[et];
        }
    } else {
        need(c, scalar_size[t]);
        c->p += scalar_size[t];
    }
}

static int parse_file(gguf_ctx *g, int fi) {
    cursor c = {g->maps[fi], g->maps[fi] + g->map_sizes[fi]};
    need(&c, 4);
    if (memcmp(c.p, "GGUF", 4) != 0) {
        fprintf(stderr, "gguf: %s is not a GGUF file\n", g->paths[fi]);
        return -1;
    }
    c.p += 4;
    uint32_t version = rd_u32(&c);
    if (version != 3) {
        fprintf(stderr, "gguf: unsupported version %u\n", version);
        return -1;
    }
    uint64_t n_tensors = rd_u64(&c), n_kv = rd_u64(&c);
    uint64_t alignment = 32;

    g->kv = realloc(g->kv, sizeof(gguf_kv) * (g->n_kv + n_kv));
    for (uint64_t i = 0; i < n_kv; i++) {
        char *key = rd_str(&c, NULL);
        int t = rd_u32(&c);
        gguf_kv *kv = &g->kv[g->n_kv++];
        memset(kv, 0, sizeof(*kv));
        snprintf(kv->key, sizeof(kv->key), "%s", key);
        if (t == T_STR) {
            kv->kind = GV_STR;
            kv->s = rd_str(&c, NULL);
        } else if (t == T_ARR) {
            kv->kind = GV_ARR;
            kv->arr_type = rd_u32(&c);
            kv->arr_n = rd_u64(&c);
            kv->arr_data = c.p;
            if (kv->arr_type == T_STR || kv->arr_type == T_ARR) {
                for (uint64_t j = 0; j < kv->arr_n; j++) skip_value(&c, kv->arr_type);
            } else {
                need(&c, kv->arr_n * scalar_size[kv->arr_type]);
                c.p += kv->arr_n * scalar_size[kv->arr_type];
            }
        } else if (t == T_F32 || t == T_F64) {
            kv->kind = GV_FLOAT;
            if (t == T_F32) { float f; need(&c, 4); memcpy(&f, c.p, 4); kv->f = f; c.p += 4; }
            else { need(&c, 8); memcpy(&kv->f, c.p, 8); c.p += 8; }
        } else {
            kv->kind = t == T_BOOL ? GV_BOOL : GV_INT;
            need(&c, scalar_size[t]);
            kv->i = rd_scalar_int(c.p, t);
            c.p += scalar_size[t];
        }
        if (!strcmp(key, "general.alignment")) alignment = kv->i;
        free(key);
    }

    int base = g->n_tensors;
    g->tensors = realloc(g->tensors, sizeof(gguf_tensor) * (g->n_tensors + n_tensors));
    for (uint64_t i = 0; i < n_tensors; i++) {
        gguf_tensor *t = &g->tensors[g->n_tensors++];
        memset(t, 0, sizeof(*t));
        char *name = rd_str(&c, NULL);
        snprintf(t->name, sizeof(t->name), "%s", name);
        free(name);
        t->n_dims = rd_u32(&c);
        for (int d = 0; d < GGUF_MAX_DIMS; d++) t->ne[d] = 1;
        for (int d = 0; d < t->n_dims; d++) t->ne[d] = rd_u64(&c);
        t->type = rd_u32(&c);
        t->file_offset = rd_u64(&c);  // relative to data start, fixed below
        t->file = fi;
        t->npu_kind = -1;
    }
    uint64_t hdr = (uint64_t) (c.p - g->maps[fi]);
    uint64_t data_start = (hdr + alignment - 1) / alignment * alignment;
    for (int i = base; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        int64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
        if (!hq_block_elems(t->type)) {
            fprintf(stderr, "gguf: tensor %s has unsupported type %d\n", t->name, t->type);
            return -1;
        }
        t->nbytes = hq_row_bytes(t->type, t->ne[0]) * (n / t->ne[0]);
        t->file_offset += data_start;
        if (t->file_offset + t->nbytes > g->map_sizes[fi]) {
            fprintf(stderr, "gguf: tensor %s runs past the end of %s\n", t->name, g->paths[fi]);
            return -1;
        }
        t->data = g->maps[fi] + t->file_offset;
    }
    return 0;
}

static int map_file(gguf_ctx *g, const char *path) {
    int fi = g->n_files;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    fstat(fd, &st);
    void *m = mmap(NULL, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) {
        perror("mmap");
        close(fd);
        return -1;
    }
    g->fds[fi] = fd;
    g->maps[fi] = m;
    g->map_sizes[fi] = st.st_size;
    snprintf(g->paths[fi], sizeof(g->paths[fi]), "%s", path);
    g->n_files++;
    return fi;
}

gguf_ctx *gguf_open(const char *path) {
    gguf_ctx *g = calloc(1, sizeof(*g));
    if (map_file(g, path) < 0 || parse_file(g, 0) < 0) {
        fprintf(stderr, "gguf: cannot open %s\n", path);
        gguf_close(g);
        return NULL;
    }
    int n_split = (int) gguf_get_int(g, "split.count", 1);
    const char *pat = strstr(path, "-00001-of-");
    for (int s = 2; s <= n_split && pat; s++) {
        char p2[1024];
        snprintf(p2, sizeof(p2), "%s", path);
        char num[16];
        snprintf(num, sizeof(num), "%05d", s);
        memcpy(p2 + (pat - path) + 1, num, 5);
        int fi = map_file(g, p2);
        if (fi < 0 || parse_file(g, fi) < 0) {
            fprintf(stderr, "gguf: cannot open split %s\n", p2);
            gguf_close(g);
            return NULL;
        }
    }
    return g;
}

void gguf_close(gguf_ctx *g) {
    if (!g) return;
    for (int i = 0; i < g->n_files; i++) {
        munmap((void *) g->maps[i], g->map_sizes[i]);
        close(g->fds[i]);
    }
    free(g->kv);
    free(g->tensors);
    free(g);
}

const gguf_kv *gguf_find_kv(const gguf_ctx *g, const char *key) {
    for (int i = 0; i < g->n_kv; i++)
        if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

int64_t gguf_get_int(const gguf_ctx *g, const char *key, int64_t def) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    return kv && (kv->kind == GV_INT || kv->kind == GV_BOOL) ? kv->i : def;
}

double gguf_get_float(const gguf_ctx *g, const char *key, double def) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv) return def;
    return kv->kind == GV_FLOAT ? kv->f : (double) kv->i;
}

int gguf_get_arr_i64(const gguf_ctx *g, const char *key, int64_t *out, int max) {
    const gguf_kv *kv = gguf_find_kv(g, key);
    if (!kv || kv->kind != GV_ARR || kv->arr_type == T_STR || kv->arr_type == T_ARR) return 0;
    int n = (int) (kv->arr_n < (uint64_t) max ? kv->arr_n : (uint64_t) max);
    for (int i = 0; i < n; i++) out[i] = rd_scalar_int(kv->arr_data + i * scalar_size[kv->arr_type], kv->arr_type);
    return n;
}

int gguf_get_arr_bool(const gguf_ctx *g, const char *key, int *out, int max) {
    int64_t tmp[1024];
    int n = gguf_get_arr_i64(g, key, tmp, max < 1024 ? max : 1024);
    for (int i = 0; i < n; i++) out[i] = tmp[i] != 0;
    return n;
}

const gguf_tensor *gguf_find_tensor(const gguf_ctx *g, const char *name) {
    for (int i = 0; i < g->n_tensors; i++)
        if (!strcmp(g->tensors[i].name, name)) return &g->tensors[i];
    return NULL;
}

const gguf_tensor *gguf_tensorf(const gguf_ctx *g, const char *fmt, ...) {
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof(name), fmt, ap);
    va_end(ap);
    return gguf_find_tensor(g, name);
}
