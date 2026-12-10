// Byte-level BPE tokenizer (see tokenizer.h).
// Pre-tokenizer: hand-written matcher for the Qwen 3.5 / 4 regex
//   (?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}
//   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// Unicode classes are exact for ASCII and approximated above it (see is_letter).
#include "tokenizer.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const char *key;
    int32_t val;
} hent;

typedef struct {
    hent *e;
    uint32_t cap;
} htab;

static uint32_t fnv(const char *s, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) { h ^= (uint8_t) s[i]; h *= 16777619u; }
    return h;
}

static void ht_init(htab *t, uint32_t n) {
    t->cap = 1;
    while (t->cap < n * 2) t->cap <<= 1;
    t->e = calloc(t->cap, sizeof(hent));
}

static void ht_put(htab *t, const char *k, int32_t v) {
    uint32_t i = fnv(k, strlen(k)) & (t->cap - 1);
    while (t->e[i].key) {
        if (!strcmp(t->e[i].key, k)) return;  // keep the first (lowest id / rank)
        i = (i + 1) & (t->cap - 1);
    }
    t->e[i].key = k;
    t->e[i].val = v;
}

static int32_t ht_get(const htab *t, const char *k, size_t n) {
    uint32_t i = fnv(k, n) & (t->cap - 1);
    while (t->e[i].key) {
        if (!strncmp(t->e[i].key, k, n) && t->e[i].key[n] == 0) return t->e[i].val;
        i = (i + 1) & (t->cap - 1);
    }
    return -1;
}

struct hq_tokenizer {
    int n_vocab;
    char **tok;      // token strings (GPT-2 byte-unicode form)
    int *type;       // gguf token types (3 = control, 4 = user defined)
    htab vocab, merges;
    char *byte_enc[256];  // byte -> UTF-8 of its byte-unicode char
    int byte_dec[0x200];  // byte-unicode codepoint -> byte
    int32_t *special;     // ids of control / user-defined tokens, longest first
    int n_special;
};

static const uint8_t *read_str(const uint8_t *p, char **out) {
    uint64_t n;
    memcpy(&n, p, 8);
    *out = malloc(n + 1);
    memcpy(*out, p + 8, n);
    (*out)[n] = 0;
    return p + 8 + n;
}

static int utf8_put(uint32_t cp, char *o) {
    if (cp < 0x80) { o[0] = (char) cp; return 1; }
    if (cp < 0x800) { o[0] = (char) (0xC0 | cp >> 6); o[1] = (char) (0x80 | (cp & 63)); return 2; }
    o[0] = (char) (0xE0 | cp >> 12); o[1] = (char) (0x80 | ((cp >> 6) & 63)); o[2] = (char) (0x80 | (cp & 63));
    return 3;
}

static int utf8_get(const char *s, uint32_t *cp) {
    const uint8_t *u = (const uint8_t *) s;
    if (u[0] < 0x80) { *cp = u[0]; return 1; }
    if ((u[0] & 0xE0) == 0xC0 && u[1]) { *cp = (u[0] & 31) << 6 | (u[1] & 63); return 2; }
    if ((u[0] & 0xF0) == 0xE0 && u[1] && u[2]) { *cp = (u[0] & 15) << 12 | (u[1] & 63) << 6 | (u[2] & 63); return 3; }
    if ((u[0] & 0xF8) == 0xF0 && u[1] && u[2] && u[3]) {
        *cp = (u[0] & 7) << 18 | (u[1] & 63) << 12 | (u[2] & 63) << 6 | (u[3] & 63);
        return 4;
    }
    *cp = u[0];
    return 1;
}


hq_tokenizer *hq_tok_load(const gguf_ctx *g) {
    const gguf_kv *kt = gguf_find_kv(g, "tokenizer.ggml.tokens");
    const gguf_kv *km = gguf_find_kv(g, "tokenizer.ggml.merges");
    const gguf_kv *ky = gguf_find_kv(g, "tokenizer.ggml.token_type");
    if (!kt || !km) return NULL;
    hq_tokenizer *t = calloc(1, sizeof(*t));
    t->n_vocab = (int) kt->arr_n;
    t->tok = malloc(sizeof(char *) * t->n_vocab);
    t->type = calloc(t->n_vocab, sizeof(int));
    ht_init(&t->vocab, t->n_vocab);
    const uint8_t *p = kt->arr_data;
    for (int i = 0; i < t->n_vocab; i++) {
        p = read_str(p, &t->tok[i]);
        ht_put(&t->vocab, t->tok[i], i);
    }
    if (ky) {
        int64_t *ty = malloc(sizeof(int64_t) * t->n_vocab);
        gguf_get_arr_i64(g, "tokenizer.ggml.token_type", ty, t->n_vocab);
        for (int i = 0; i < t->n_vocab; i++) t->type[i] = (int) ty[i];
        free(ty);
    }
    ht_init(&t->merges, (uint32_t) km->arr_n);
    p = km->arr_data;
    for (uint64_t i = 0; i < km->arr_n; i++) {
        char *m;
        p = read_str(p, &m);
        ht_put(&t->merges, m, (int32_t) i);
    }
    // GPT-2 byte <-> unicode map
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int printable = (b >= '!' && b <= '~') || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF);
        uint32_t cp = printable ? (uint32_t) b : 256u + n++;
        char buf[4];
        int l = utf8_put(cp, buf);
        t->byte_enc[b] = calloc(1, 4);
        memcpy(t->byte_enc[b], buf, l);
        t->byte_dec[cp] = b;
    }
    t->special = malloc(sizeof(int32_t) * t->n_vocab);
    for (int i = 0; i < t->n_vocab; i++)
        if (t->type[i] == 3 || t->type[i] == 4) t->special[t->n_special++] = i;
    for (int i = 1; i < t->n_special; i++) {  // longest first, so the longest special token wins
        int32_t v = t->special[i];
        size_t lv = strlen(t->tok[v]);
        int j = i - 1;
        while (j >= 0 && strlen(t->tok[t->special[j]]) < lv) { t->special[j + 1] = t->special[j]; j--; }
        t->special[j + 1] = v;
    }
    return t;
}

void hq_tok_free(hq_tokenizer *t) {
    if (!t) return;
    for (int i = 0; i < t->n_vocab; i++) free(t->tok[i]);
    free(t->tok);
    free(t->type);
    free(t->vocab.e);
    free(t->merges.e);  // merge strings are leaked (owned by the table keys); fine at exit
    free(t->special);
    free(t);
}

int hq_tok_n_vocab(const hq_tokenizer *t) { return t->n_vocab; }
int32_t hq_tok_find(const hq_tokenizer *t, const char *s) { return ht_get(&t->vocab, s, strlen(s)); }

// ---------------------------------------------------------------- character classes

static int is_space(uint32_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f' || c == 0x85 || c == 0xA0 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}
static int is_number(uint32_t c) {
    return (c >= '0' && c <= '9') || (c >= 0x660 && c <= 0x669) || (c >= 0xFF10 && c <= 0xFF19);
}
static int is_mark(uint32_t c) {
    return (c >= 0x300 && c <= 0x36F) || (c >= 0x1AB0 && c <= 0x1AFF) || (c >= 0x20D0 && c <= 0x20FF) || (c >= 0xFE20 && c <= 0xFE2F);
}
// approximation: ASCII letters exact; above ASCII anything that is not space/number/mark/punctuation-ish
static int is_letter(uint32_t c) {
    if (c < 0x80) return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    if (is_space(c) || is_number(c) || is_mark(c)) return 0;
    if (c < 0xC0) return c == 0xAA || c == 0xB5 || c == 0xBA;
    if (c == 0xD7 || c == 0xF7) return 0;
    if ((c >= 0x2000 && c <= 0x2BFF) || (c >= 0x3000 && c <= 0x303F) || (c >= 0xFE30 && c <= 0xFE4F) ||
        (c >= 0xFF00 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) || (c >= 0xFF3B && c <= 0xFF40) ||
        (c >= 0xFF5B && c <= 0xFF65) || (c >= 0x1F000 && c <= 0x1FAFF) || (c >= 0xE000 && c <= 0xF8FF))
        return 0;
    return 1;
}

// ---------------------------------------------------------------- pre-tokenizer

typedef struct {
    uint32_t cp[8192];
    int off[8193];  // byte offset of each codepoint
    int n;
} cps;

static void decode_all(const char *s, int len, cps *c) {
    c->n = 0;
    int i = 0;
    while (i < len && c->n < 8192) {
        c->off[c->n] = i;
        i += utf8_get(s + i, &c->cp[c->n]);
        c->n++;
    }
    c->off[c->n] = i;
}

// length (in codepoints) of the pre-token starting at i
static int match_at(const cps *c, int i) {
    const uint32_t *p = c->cp;
    int n = c->n;
    // contractions
    if (p[i] == '\'' && i + 1 < n) {
        uint32_t a = p[i + 1] | 0x20, b = i + 2 < n ? (p[i + 2] | 0x20) : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
    // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
    {
        int j = i;
        if (!(p[j] == '\r' || p[j] == '\n' || is_letter(p[j]) || is_number(p[j]))) j++;
        int k = j;
        while (k < n && (is_letter(p[k]) || is_mark(p[k]))) k++;
        if (k > j) return k - i;
    }
    if (is_number(p[i])) return 1;
    // " ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    {
        int j = i;
        if (p[j] == ' ') j++;
        int k = j;
        while (k < n && !is_space(p[k]) && !is_letter(p[k]) && !is_mark(p[k]) && !is_number(p[k])) k++;
        if (k > j) {
            while (k < n && (p[k] == '\r' || p[k] == '\n')) k++;
            return k - i;
        }
    }
    // \s*[\r\n]+
    {
        int k = i, last_nl = -1;
        while (k < n && is_space(p[k])) {
            if (p[k] == '\r' || p[k] == '\n') last_nl = k;
            k++;
        }
        if (last_nl >= 0) {
            int e = last_nl + 1;
            return e - i;
        }
        // \s+(?!\S) then \s+
        if (k > i) {
            if (k < n && k - i > 1) return k - 1 - i;  // leave the last space to prefix the next word
            return k - i;
        }
    }
    return 1;
}

// ---------------------------------------------------------------- BPE

static int bpe_word(const hq_tokenizer *t, const char *bytes, int len, int32_t *ids, int max) {
    // symbols: byte-unicode encoded strings
    char sym[1024][64];
    int ns = 0;
    for (int i = 0; i < len && ns < 1024; i++) strcpy(sym[ns++], t->byte_enc[(uint8_t) bytes[i]]);
    char key[160];
    for (;;) {
        int best = -1;
        int32_t best_rank = INT32_MAX;
        for (int i = 0; i + 1 < ns; i++) {
            size_t a = strlen(sym[i]), b = strlen(sym[i + 1]);
            if (a + b + 2 > sizeof(key)) continue;
            memcpy(key, sym[i], a);
            key[a] = ' ';
            memcpy(key + a + 1, sym[i + 1], b);
            int32_t r = ht_get(&t->merges, key, a + 1 + b);
            if (r >= 0 && r < best_rank) { best_rank = r; best = i; }
        }
        if (best < 0) break;
        if (strlen(sym[best]) + strlen(sym[best + 1]) >= 64) break;
        strcat(sym[best], sym[best + 1]);
        memmove(sym[best + 1], sym[best + 2], sizeof(sym[0]) * (ns - best - 2));
        ns--;
    }
    int n = 0;
    for (int i = 0; i < ns && n < max; i++) {
        int32_t id = ht_get(&t->vocab, sym[i], strlen(sym[i]));
        if (id >= 0) {
            ids[n++] = id;
        } else {  // fall back to single bytes
            for (const char *s = sym[i]; *s && n < max;) {
                uint32_t cp;
                s += utf8_get(s, &cp);
                char one[8] = {0};
                strcpy(one, t->byte_enc[t->byte_dec[cp & 0x1FF]]);
                int32_t bid = ht_get(&t->vocab, one, strlen(one));
                if (bid >= 0) ids[n++] = bid;
            }
        }
    }
    return n;
}

static int encode_plain(const hq_tokenizer *t, const char *s, int len, int32_t *ids, int max) {
    static cps c;
    int n = 0;
    int base = 0;
    while (base < len) {
        // process in chunks of at most 8192 codepoints
        int chunk = len - base;
        decode_all(s + base, chunk, &c);
        int i = 0;
        while (i < c.n && n < max) {
            int l = match_at(&c, i);
            int b0 = c.off[i], b1 = c.off[i + l];
            n += bpe_word(t, s + base + b0, b1 - b0, ids + n, max - n);
            i += l;
        }
        base += c.off[c.n];
        if (c.off[c.n] == 0) break;
    }
    return n;
}

int hq_tok_encode(const hq_tokenizer *t, const char *text, int32_t *ids, int max) {
    int n = 0, len = (int) strlen(text), start = 0, i = 0;
    while (i < len && n < max) {
        int found = -1;
        if (text[i] == '<') {
            for (int k = 0; k < t->n_special; k++) {
                const char *sp = t->tok[t->special[k]];
                size_t sl = strlen(sp);
                if (sl > 1 && !strncmp(text + i, sp, sl)) { found = t->special[k]; break; }
            }
        }
        if (found >= 0) {
            n += encode_plain(t, text + start, i - start, ids + n, max - n);
            if (n < max) ids[n++] = found;
            i += (int) strlen(t->tok[found]);
            start = i;
        } else {
            i++;
        }
    }
    n += encode_plain(t, text + start, len - start, ids + n, max - n);
    return n;
}

int hq_tok_piece(const hq_tokenizer *t, int32_t id, char *out, int max) {
    if (id < 0 || id >= t->n_vocab) return 0;
    const char *s = t->tok[id];
    if (t->type[id] == 3 || t->type[id] == 4) {
        int l = (int) strlen(s);
        if (l > max) l = max;
        memcpy(out, s, l);
        return l;
    }
    int n = 0;
    while (*s && n < max) {
        uint32_t cp;
        s += utf8_get(s, &cp);
        out[n++] = (char) (cp < 0x200 ? t->byte_dec[cp] : '?');
    }
    return n;
}
