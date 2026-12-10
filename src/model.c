// Qwen4-35B-A3B ("qwen4exp") CPU reference forward pass.
// Follows llama.cpp src/models/qwen4exp.cpp; one token per call, batch 1.
#include "model.h"
#ifdef HQ_GPU
#include "hq_vk.h"
#endif

#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "npu.h"
#include "quants.h"
#ifdef HQ_GGML_KERNELS
#include "ggml-cpu.h"
#include "ggml.h"
#endif

void (*hq_dump)(const char *name, int layer, const float *x, int n) = NULL;

// coarse profiler: seconds per stage, printed by hq_print_profile
double hq_prof[8];
double hq_prof_dn[4];  // deltanet: in-proj matvecs, conv+norm, recurrence, out-proj
const char *hq_prof_names[8] = {"hc_mix", "deltanet", "attention", "moe_router+shexp", "experts", "ple", "head", "other"};
#include <time.h>
static double prof_now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec * 1e-9; }
#define PROF_START() double _pt0 = prof_now()
#define PROF_ADD(i) do { double _pt1 = prof_now(); hq_prof[i] += _pt1 - _pt0; _pt0 = _pt1; } while (0)
#define DUMP(name, il, x, n) do { if (hq_dump) hq_dump(name, il, x, n); } while (0)

// ---------------------------------------------------------------- helpers

// small tensors (norms, biases, conv kernels) as fp32; non-F32 ones are converted once and cached
static const float *f32(const gguf_tensor *t) {
    if (t->type == HQ_F32) return (const float *) t->data;
    static struct { const gguf_tensor *t; float *f; } cache[512];
    static int n_cache = 0;
    for (int i = 0; i < n_cache; i++) if (cache[i].t == t) return cache[i].f;
    int64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
    float *f = malloc(sizeof(float) * n);
    hq_dequant_row(t->type, t->data, f, n);
    if (n_cache < 512) cache[n_cache++] = (typeof(cache[0])){t, f};
    return f;
}

static float dotf(const float *a, const float *b, int n) {
    float s = 0;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
}

static float sigmoidf(float x) { return 1.0f / (1.0f + expf(-x)); }
static float siluf(float x) { return x / (1.0f + expf(-x)); }
static float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

static void rmsnorm(float *out, const float *x, const float *w, int n, float eps) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double) x[i] * x[i];
    float r = 1.0f / sqrtf((float) (ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * r * (w ? w[i] : 1.0f);
}

// Validation aid: ggml's CPU matmul quantizes the activation to the weight's vec_dot type
// (Q8_K for K/IQ quants, Q8_0 for Q8_0, BF16 for BF16) before the dot product. Rounding x the
// same way reproduces its results closely, which separates rounding noise from real bugs.
int hq_emulate_ggml = 0;

static int nearest_int(float f) { return (int) lrintf(f); }

static void roundtrip_act(int type, const float *x, float *out, int n) {
    if (type == HQ_Q8_0 || type == HQ_Q4_0 || type == HQ_IQ4_NL) {
        for (int b = 0; b < n; b += 32) {
            float amax = 0;
            for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[b + j]));
            float d = amax / 127.0f, id = d ? 1.0f / d : 0.0f;
            uint16_t dh;  // ggml stores d as fp16
            { _Float16 h = (_Float16) d; memcpy(&dh, &h, 2); }
            float dd = hq_fp16_to_fp32(dh);
            for (int j = 0; j < 32; j++) out[b + j] = roundf(x[b + j] * id) * dd;
        }
    } else if (type == HQ_BF16) {
        for (int i = 0; i < n; i++) {
            uint32_t u;
            memcpy(&u, &x[i], 4);
            u = (u + (0x7fff + ((u >> 16) & 1))) & 0xffff0000u;
            memcpy(&out[i], &u, 4);
        }
    } else if (type == HQ_F32 || type == HQ_F16) {
        memcpy(out, x, sizeof(float) * n);
    } else {  // Q8_K
        for (int b = 0; b < n; b += 256) {
            float max = 0, amax = 0;
            for (int j = 0; j < 256; j++) {
                float ax = fabsf(x[b + j]);
                if (ax > amax) { amax = ax; max = x[b + j]; }
            }
            if (!amax) { memset(out + b, 0, sizeof(float) * 256); continue; }
            float iscale = -127.f / max;
            for (int j = 0; j < 256; j++) {
                int v = nearest_int(iscale * x[b + j]);
                out[b + j] = (v > 127 ? 127 : v) / iscale;
            }
        }
    }
}

// y[r] = row r of a raw weight block . x
#if defined(__aarch64__)
#include <arm_neon.h>
// BF16 weights x fp32 activations with NEON (ggml's BF16 dot has no ARM path: scalar, double accumulator).
// Widening bf16 -> fp32 is a 16-bit shift; activations stay fp32.
static void matvec_bf16_neon(const uint8_t *base, const float *x, float *y, int n_in, int n_out) {
#pragma omp parallel for schedule(runtime)
    for (int r = 0; r < n_out; r++) {
        const uint16_t *w = (const uint16_t *) (base + (size_t) r * n_in * 2);
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        int i = 0;
        for (; i + 16 <= n_in; i += 16) {
            uint16x8_t u0 = vld1q_u16(w + i), u1 = vld1q_u16(w + i + 8);
            a0 = vfmaq_f32(a0, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u0), 16)), vld1q_f32(x + i));
            a1 = vfmaq_f32(a1, vreinterpretq_f32_u32(vshll_high_n_u16(u0, 16)), vld1q_f32(x + i + 4));
            a2 = vfmaq_f32(a2, vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(u1), 16)), vld1q_f32(x + i + 8));
            a3 = vfmaq_f32(a3, vreinterpretq_f32_u32(vshll_high_n_u16(u1, 16)), vld1q_f32(x + i + 12));
        }
        float s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
        for (; i < n_in; i++) {
            uint32_t b = (uint32_t) w[i] << 16;
            float f;
            memcpy(&f, &b, 4);
            s += f * x[i];
        }
        y[r] = s;
    }
}
#endif

static void matvec_raw(int type, const uint8_t *base, const float *x_in, float *y, int n_in, int n_out) {
    size_t rb = hq_row_bytes(type, n_in);
#if defined(__aarch64__)
    static int bf16_ggml = -1;
    if (bf16_ggml < 0) bf16_ggml = getenv("HQ_BF16_GGML") != NULL;
    if (type == HQ_BF16 && !hq_emulate_ggml && !bf16_ggml) {
        matvec_bf16_neon(base, x_in, y, n_in, n_out);
        return;
    }
#endif
#ifdef HQ_GGML_KERNELS
    // ggml CPU kernels (MIT, ggml authors): quantize x once to the vec_dot type, then integer dot products
    {
        const struct ggml_type_traits_cpu *tt = ggml_get_type_traits_cpu((enum ggml_type) type);
        enum ggml_type vt = tt->vec_dot_type;
        static _Thread_local uint8_t xq_buf[8192 * 4 + 1024];
        const void *xv = x_in;
        if (vt != GGML_TYPE_F32) {
            ggml_get_type_traits_cpu(vt)->from_float(x_in, xq_buf, n_in);
            xv = xq_buf;
        }
        static int small_chunks = -1;
        if (small_chunks < 0) small_chunks = !getenv("HQ_NO_SMALL_CHUNKS");
        if (small_chunks && n_out <= 512) {
            // few rows (hyper-connection down 260, router 256): 32-row chunks would give 6 threads 8-9
            // chunks, i.e. some threads twice the work; 4-row chunks balance them (same results)
#pragma omp parallel for schedule(dynamic, 4)
            for (int r = 0; r < n_out; r++) tt->vec_dot(n_in, &y[r], 0, base + (size_t) r * rb, 0, xv, 0, 1);
            return;
        }
#pragma omp parallel for schedule(runtime)
        for (int r = 0; r < n_out; r++) tt->vec_dot(n_in, &y[r], 0, base + (size_t) r * rb, 0, xv, 0, 1);
        return;
    }
#endif
    float xq[8192];
    const float *x = x_in;
    if (hq_emulate_ggml) {
        roundtrip_act(type, x_in, xq, n_in);
        x = xq;
    }
#pragma omp parallel
    {
        float buf[8192];
#pragma omp for schedule(static)
        for (int r = 0; r < n_out; r++) {
            hq_dequant_row(type, base + (size_t) r * rb, buf, n_in);
            y[r] = dotf(buf, x, n_in);
        }
    }
}

// Several independent matvecs with the same shape and type in one parallel loop:
// ys[m][r] = row r of bases[m] . xs[m]. Avoids one parallel region per small matrix.
static void matvec_batch(int type, const uint8_t *const *bases, const float *const *xs, float **ys, int n_mats, int n_in, int n_out) {
    size_t rb = hq_row_bytes(type, n_in);
#ifdef HQ_GGML_KERNELS
    const struct ggml_type_traits_cpu *tt = ggml_get_type_traits_cpu((enum ggml_type) type);
    enum ggml_type vt = tt->vec_dot_type;
    static uint8_t xq_all[32][8192 * 4 + 1024];
    const void *xv[32];
    for (int m = 0; m < n_mats; m++) {
        if (vt != GGML_TYPE_F32) {
            // the experts' gate/up matrices all share one input: quantize it once (bit-identical)
            int same = -1;
            for (int k = 0; k < m && same < 0; k++) if (xs[k] == xs[m]) same = k;
            if (same >= 0) { xv[m] = xv[same]; continue; }
            ggml_get_type_traits_cpu(vt)->from_float(xs[m], xq_all[m], n_in);
            xv[m] = xq_all[m];
        } else {
            xv[m] = xs[m];
        }
    }
    int total = n_mats * n_out;
#pragma omp parallel for schedule(runtime)
    for (int i = 0; i < total; i++) {
        int m = i / n_out, r = i % n_out;
        tt->vec_dot(n_in, &ys[m][r], 0, bases[m] + (size_t) r * rb, 0, xv[m], 0, 1);
    }
#else
    for (int m = 0; m < n_mats; m++) matvec_raw(type, bases[m], xs[m], ys[m], n_in, n_out);
    (void) rb;
#endif
}

// y[r] = W[row0 + r] . x for r in [0, n_out); W rows have n_in elements
static void matvec_rows(const gguf_tensor *W, int64_t row0, const float *x, float *y, int n_in, int n_out) {
    if (W->ne[0] != n_in || n_in > 8192) {
        fprintf(stderr, "matvec: %s has row length %lld, expected %d\n", W->name, (long long) W->ne[0], n_in);
        exit(1);
    }
    matvec_raw(W->type, W->data + row0 * hq_row_bytes(W->type, n_in), x, y, n_in, n_out);
}

static void matvec(const gguf_tensor *W, const float *x, float *y) {
    if (W->npu_kind >= 0 && hq_npu_matvec(W, x, y) == 0) return;
    matvec_rows(W, 0, x, y, (int) W->ne[0], (int) W->ne[1]);
}

// one expert slice of a [n_in, n_out, n_expert] tensor
static void matvec_expert(const gguf_tensor *W, int e, const float *x, float *y) {
    matvec_rows(W, (int64_t) e * W->ne[1], x, y, (int) W->ne[0], (int) W->ne[1]);
}

static const gguf_tensor *req(gguf_ctx *g, const char *fmt, int il) {
    char name[128];
    snprintf(name, sizeof(name), fmt, il);
    const gguf_tensor *t = gguf_find_tensor(g, name);
    if (!t) {
        fprintf(stderr, "missing tensor %s\n", name);
        exit(1);
    }
    return t;
}

static const gguf_tensor *opt(gguf_ctx *g, const char *fmt, int il) {
    char name[128];
    snprintf(name, sizeof(name), fmt, il);
    return gguf_find_tensor(g, name);
}

// ---------------------------------------------------------------- load

#define KEY(k) "qwen4exp." k

hq_model *hq_load(const char *path, int n_ctx) {
    hq_opts o = {n_ctx, 0, 0, 0, NULL, 0, NULL, 0, 0};
    return hq_load_ex(path, &o);
}

static int is_mtp_weight(const gguf_tensor *t, const hq_model *m) {
    return strstr(t->name, "nextn.") || (!strncmp(t->name, "blk.", 4) && atoi(t->name + 4) >= m->hp.n_layer);
}

static int is_dense_weight(const gguf_tensor *t, void *u) {
    const hq_model *m = u;
    if (strstr(t->name, "_exps.") || t == m->tok_embd || t == m->ple_table) return 0;
    if (is_mtp_weight(t, m)) return m->mtp;  // the MTP block's dense weights are only used (and kept in RAM) with --mtp
    return 1;
}

// dense weights that may go to the NPU: the MTP block stays on the CPU unless HQ_MTP_NPU=1 (untested there)
static int is_npu_weight(const gguf_tensor *t, void *u) {
    const hq_model *m = u;
    if (is_mtp_weight(t, m) && !getenv("HQ_MTP_NPU")) return 0;
    return is_dense_weight(t, u);
}

// copy every non-expert weight except the embedding tables into one RAM block
static void dense_to_ram(hq_model *m) {
    gguf_ctx *g = m->g;
    size_t total = 0;
    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        if (!is_dense_weight(t, m) || t->npu_kind >= 0) continue;
        total += (t->nbytes + 63) & ~(size_t) 63;
    }
    m->dense_ram = aligned_alloc(64, (total + 63) & ~(size_t) 63);
    if (!m->dense_ram) { fprintf(stderr, "dense_to_ram: out of memory (%.2f GB)\n", total / 1e9); exit(1); }
    size_t pos = 0;
    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        if (!is_dense_weight(t, m) || t->npu_kind >= 0) continue;
        memcpy(m->dense_ram + pos, t->data, t->nbytes);
        t->data = m->dense_ram + pos;
        pos += (t->nbytes + 63) & ~(size_t) 63;
    }
    m->dense_ram_bytes = total;
#ifdef HQ_GGML_KERNELS
    // optional: hyper-connection matrices (80 small Q8_0 matvecs per token, ~360 MB/token of reads)
    // re-quantized to Q4_0 to halve their bytes (HQ_HC_Q4=1; changes numerics slightly)
    if (getenv("HQ_HC_Q4") && atoi(getenv("HQ_HC_Q4"))) {
        size_t saved = 0;
        const struct ggml_type_traits_cpu *q4 = ggml_get_type_traits_cpu(GGML_TYPE_Q4_0);
        for (int i = 0; i < g->n_tensors; i++) {
            gguf_tensor *t = &g->tensors[i];
            if (t->type != HQ_Q8_0 || !strstr(t->name, "hc_") || t->n_dims != 2 || !is_dense_weight(t, m) || t->npu_kind >= 0) continue;
            int n_in = (int) t->ne[0], n_out = (int) t->ne[1];
            size_t rb8 = hq_row_bytes(HQ_Q8_0, n_in), rb4 = hq_row_bytes(HQ_Q4_0, n_in);
            uint8_t *dst = aligned_alloc(64, ((size_t) n_out * rb4 + 63) & ~(size_t) 63);
            float *row = malloc(sizeof(float) * n_in);
            for (int r = 0; r < n_out; r++) {
                hq_dequant_row(HQ_Q8_0, t->data + (size_t) r * rb8, row, n_in);
                q4->from_float(row, dst + (size_t) r * rb4, n_in);
            }
            free(row);
            saved += t->nbytes - (size_t) n_out * rb4;
            t->data = dst;  // the RAM copy stays allocated (small); the tensor now points at the Q4_0 rows
            t->type = HQ_Q4_0;
            t->nbytes = (size_t) n_out * rb4;
        }
        fprintf(stderr, "hyper-connection matrices re-quantized to Q4_0 (%.0f MB less to read per pass)\n", saved / 1e6);
    }
#endif
    // the mapped pages were only needed for the copy
    for (int f = 0; f < g->n_files; f++) madvise((void *) g->maps[f], g->map_sizes[f], MADV_DONTNEED);
    fprintf(stderr, "dense weights in RAM: %.2f GB\n", total / 1e9);
}

// Pin the most used routed experts (by a routing log) on the NPU, in layers whose three expert
// formats all have NPU kernels. Pinned experts never go through the CPU cache.
static void place_npu_experts(hq_model *m, const char *log_path, double gb) {
    const hq_hparams *hp = &m->hp;
    int E = hp->n_expert, n = hp->n_embd, F = hp->n_ff_exp;
    FILE *f = fopen(log_path, "r");
    if (!f) { fprintf(stderr, "npu experts: cannot read %s\n", log_path); return; }
    int *cnt = calloc((size_t) hp->n_layer * E, sizeof(int));
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        int pos, il, e[16];
        int k = sscanf(line, "%d %d %d %d %d %d %d %d %d %d", &pos, &il, &e[0], &e[1], &e[2], &e[3], &e[4], &e[5], &e[6], &e[7]);
        for (int i = 0; i + 2 < k; i++) if (il >= 0 && il < hp->n_layer && e[i] >= 0 && e[i] < E) cnt[il * E + e[i]]++;
    }
    fclose(f);
    size_t unit[HQ_MAX_LAYERS] = {0};
    int kg[HQ_MAX_LAYERS], ku[HQ_MAX_LAYERS], kd[HQ_MAX_LAYERS];
    for (int il = 0; il < hp->n_layer; il++) {
        const hq_layer *L = &m->L[il];
        kg[il] = hq_npu_tile_kind(L->gate_exps->type);
        ku[il] = hq_npu_tile_kind(L->up_exps->type);
        kd[il] = hq_npu_tile_kind(L->down_exps->type);
        if (kg[il] >= 0 && ku[il] >= 0 && kd[il] >= 0)
            unit[il] = hq_npu_tile_bytes(kg[il], n, F) + hq_npu_tile_bytes(ku[il], n, F) + hq_npu_tile_bytes(kd[il], F, n);
    }
    // greedy by use count
    size_t budget = (size_t) (gb * 1e9), total = 0;
    int n_pick = 0;
    int *pick = malloc(sizeof(int) * hp->n_layer * E);
    for (;;) {
        int best = -1;
        for (int i = 0; i < hp->n_layer * E; i++)
            if (cnt[i] > 0 && unit[i / E] && (best < 0 || cnt[i] > cnt[best])) best = i;
        if (best < 0 || total + unit[best / E] > budget) break;
        pick[n_pick++] = best;
        total += unit[best / E];
        cnt[best] = -1;
    }
    if (!n_pick) { free(cnt); free(pick); return; }
    unsigned slot = 0;
    uint8_t *buf = hq_npu_alloc_mapped(total, &slot);
    if (!buf) { fprintf(stderr, "npu experts: allocation of %.2f GB failed\n", total / 1e9); free(cnt); free(pick); return; }
    m->npu_ex = calloc((size_t) hp->n_layer * E, sizeof(hq_npu_expert_loc));
    size_t off = 0;
    for (int p = 0; p < n_pick; p++) {
        int il = pick[p] / E, e = pick[p] % E;
        const hq_layer *L = &m->L[il];
        hq_npu_expert_loc *loc = &m->npu_ex[pick[p]];
        const gguf_tensor *t[3] = {L->gate_exps, L->up_exps, L->down_exps};
        int ks[3] = {kg[il], ku[il], kd[il]}, ni[3] = {n, n, F}, no[3] = {F, F, n};
        unsigned offs[3];
        for (int s = 0; s < 3; s++) {
            const uint8_t *src = t[s]->data + (size_t) e * no[s] * hq_row_bytes(t[s]->type, ni[s]);
            hq_npu_repack(t[s]->type, src, ni[s], no[s], buf + off);
            offs[s] = (unsigned) off;
            off += hq_npu_tile_bytes(ks[s], ni[s], no[s]);
        }
        *loc = (hq_npu_expert_loc){1, slot, offs[0], offs[1], offs[2], (unsigned) ks[0], (unsigned) ks[1], (unsigned) ks[2]};
    }
    fprintf(stderr, "npu experts: %d routed experts pinned on the NPU (%.2f GB of tiles)\n", n_pick, total / 1e9);
    free(cnt);
    free(pick);
}

hq_model *hq_load_ex(const char *path, const hq_opts *o) {
    int n_ctx = o->n_ctx;
#ifdef HQ_GGML_KERNELS
    ggml_cpu_init();
#endif
    gguf_ctx *g = gguf_open(path);
    if (!g) return NULL;
    hq_model *m = calloc(1, sizeof(*m));
    m->g = g;
    hq_hparams *hp = &m->hp;

    int n_layer_all = (int) gguf_get_int(g, KEY("block_count"), 0);
    int n_mtp = (int) gguf_get_int(g, KEY("nextn_predict_layers"), 0);
    hp->n_layer = n_layer_all - n_mtp;
    hp->n_embd = (int) gguf_get_int(g, KEY("embedding_length"), 0);
    hp->hc = (int) gguf_get_int(g, KEY("hyper_connection.count"), 0);
    hp->hc_lr = (int) gguf_get_int(g, KEY("hyper_connection.low_rank"), 0);
    hp->n_head = (int) gguf_get_int(g, KEY("attention.head_count"), 0);
    hp->n_head_kv = (int) gguf_get_int(g, KEY("attention.head_count_kv"), 0);
    hp->head_dim = (int) gguf_get_int(g, KEY("attention.key_length"), 0);
    hp->n_rot = (int) gguf_get_int(g, KEY("rope.dimension_count"), hp->head_dim);
    hp->rope_base = (float) gguf_get_float(g, KEY("rope.freq_base"), 10000.0);
    hp->eps = (float) gguf_get_float(g, KEY("attention.layer_norm_rms_epsilon"), 1e-6);
    hp->n_expert = (int) gguf_get_int(g, KEY("expert_count"), 0);
    hp->n_expert_used = (int) gguf_get_int(g, KEY("expert_used_count"), 0);
    hp->n_ff_exp = (int) gguf_get_int(g, KEY("expert_feed_forward_length"), 0);
    hp->n_ff_shexp = (int) gguf_get_int(g, KEY("expert_shared_feed_forward_length"), 0);
    hp->ssm_conv = (int) gguf_get_int(g, KEY("ssm.conv_kernel"), 0);
    hp->ssm_state = (int) gguf_get_int(g, KEY("ssm.state_size"), 0);
    hp->ssm_groups = (int) gguf_get_int(g, KEY("ssm.group_count"), 0);
    hp->ssm_vheads = (int) gguf_get_int(g, KEY("ssm.time_step_rank"), 0);
    hp->ssm_inner = (int) gguf_get_int(g, KEY("ssm.inner_size"), 0);
    hp->idx_heads = (int) gguf_get_int(g, KEY("attention.indexer.head_count"), 0);
    hp->idx_dim = (int) gguf_get_int(g, KEY("attention.indexer.key_length"), 0);
    hp->idx_top_k = (int) gguf_get_int(g, KEY("attention.indexer.top_k"), 0);

    int recr[HQ_MAX_LAYERS] = {0};
    if (gguf_get_arr_bool(g, KEY("attention.recurrent_layers"), recr, HQ_MAX_LAYERS) < hp->n_layer) {
        int interval = (int) gguf_get_int(g, KEY("full_attention_interval"), 4);
        for (int i = 0; i < hp->n_layer; i++) recr[i] = (i + 1) % interval != 0;
    }
    memcpy(hp->is_recr, recr, sizeof(recr));
    int64_t ratios[HQ_MAX_LAYERS] = {0};
    gguf_get_arr_i64(g, KEY("attention.compress_ratios"), ratios, HQ_MAX_LAYERS);
    for (int i = 0; i < n_layer_all; i++) if (ratios[i]) hp->kpool = (int) ratios[i];

    // PLE n-gram embedding
    int64_t ple_layers[4];
    hp->ple_layer = -1;
    if (gguf_get_arr_i64(g, KEY("ple.layers"), ple_layers, 4) == 1) {
        hp->ple_layer = (int) ple_layers[0];
        hp->ple_ngram = (int) gguf_get_int(g, KEY("ple.ngram_size"), 0);
        hp->ple_per_gram = (int) gguf_get_int(g, KEY("ple.heads_per_ngram"), 0);
        hp->ple_conv_k = (int) gguf_get_int(g, KEY("ple.conv_kernel"), 0);
        hp->ple_eos = (int) gguf_get_int(g, KEY("ple.eos_token_id"), 0);
        hp->ple_dim = (int) gguf_get_int(g, KEY("embedding_length_per_layer_input"), 0);
        hp->ple_heads = (hp->ple_ngram - 1) * hp->ple_per_gram;
        int64_t mult[8];
        gguf_get_arr_i64(g, KEY("ple.layer_multipliers"), mult, 8);
        for (int i = 0; i < hp->ple_ngram; i++) hp->ple_mult[i] = (uint64_t) mult[i];
        gguf_get_arr_i64(g, KEY("ple.head_offsets"), hp->ple_off, HQ_MAX_PLE_HEADS);
        gguf_get_arr_i64(g, KEY("ple.head_vocab_sizes"), hp->ple_vocab, HQ_MAX_PLE_HEADS);
        m->ple_table = gguf_find_tensor(g, "per_layer_token_embd.weight");
        if (!m->ple_table) {
            fprintf(stderr, "n-gram table not found: place the table as the model's 00002-of-00002 file\n");
            exit(1);
        }
    }

    m->tok_embd = req(g, "token_embd.weight", 0);
    m->output = req(g, "output.weight", 0);
    m->hc_head_norm = req(g, "output_hc_norm.weight", 0);
    m->hc_head_down = req(g, "output_hc_down.weight", 0);
    m->hc_head_up = req(g, "output_hc_up.weight", 0);
    hp->n_vocab = (int) m->tok_embd->ne[1];

    // MTP draft block: one more block after the trunk (an attention layer), plus its input/head tensors
    m->mtp = o->mtp && n_mtp == 1 && hp->n_layer + 1 <= HQ_MAX_LAYERS;
    if (o->mtp && !m->mtp) fprintf(stderr, "mtp: this model has no single MTP block (nextn_predict_layers = %d), --mtp ignored\n", n_mtp);
    if (m->mtp) {
        int il = hp->n_layer;
        m->mtp_eh_proj = req(g, "blk.%d.nextn.eh_proj.weight", il);
        m->mtp_enorm = req(g, "blk.%d.nextn.enorm.weight", il);
        m->mtp_hnorm = req(g, "blk.%d.nextn.hnorm.weight", il);
        m->mtp_head_norm = req(g, "blk.%d.nextn.hc_head_norm.weight", il);
        m->mtp_head_down = req(g, "blk.%d.nextn.hc_head_down.weight", il);
        m->mtp_head_up = req(g, "blk.%d.nextn.hc_head_up.weight", il);
        hp->is_recr[il] = 0;
    }
    for (int il = 0; il < hp->n_layer + m->mtp; il++) {
        hq_layer *L = &m->L[il];
        L->hc_attn_norm = req(g, "blk.%d.hc_attn_norm.weight", il);
        L->hc_attn_up = req(g, "blk.%d.hc_attn_up.weight", il);
        L->hc_attn_down_inject = req(g, "blk.%d.hc_attn_down_inject.weight", il);
        L->hc_ffn_norm = req(g, "blk.%d.hc_ffn_norm.weight", il);
        L->hc_ffn_up = req(g, "blk.%d.hc_ffn_up.weight", il);
        L->hc_ffn_down_inject = req(g, "blk.%d.hc_ffn_down_inject.weight", il);
        if (hp->is_recr[il]) {
            L->qkvz = req(g, "blk.%d.attn_qkv_gate.weight", il);
            L->ssm_conv1d = req(g, "blk.%d.ssm_conv1d.weight", il);
            L->ssm_dt = req(g, "blk.%d.ssm_dt.bias", il);
            L->ssm_a = req(g, "blk.%d.ssm_a", il);
            L->ssm_beta_alpha = req(g, "blk.%d.ssm_beta_alpha.weight", il);
            L->ssm_norm = req(g, "blk.%d.ssm_norm.weight", il);
            L->ssm_out = req(g, "blk.%d.ssm_out.weight", il);
        } else {
            L->wq = req(g, "blk.%d.attn_q.weight", il);
            L->wk = req(g, "blk.%d.attn_k.weight", il);
            L->wv = req(g, "blk.%d.attn_v.weight", il);
            L->wo = req(g, "blk.%d.attn_output.weight", il);
            L->q_norm = req(g, "blk.%d.attn_q_norm.weight", il);
            L->k_norm = req(g, "blk.%d.attn_k_norm.weight", il);
            L->idx_q = opt(g, "blk.%d.indexer.q_proj.weight", il);
            L->idx_k = opt(g, "blk.%d.indexer.k_proj.weight", il);
            L->idx_q_norm = opt(g, "blk.%d.indexer.q_norm.weight", il);
            L->idx_k_norm = opt(g, "blk.%d.indexer.k_norm.weight", il);
            if (il >= hp->n_layer && ratios[il] <= 0) {
                // as llama.cpp: the MTP block's attention is sparse (QSA) only if its compress ratio is set
                L->idx_q = L->idx_k = L->idx_q_norm = L->idx_k_norm = NULL;
            }
        }
        if (il == hp->ple_layer) {
            L->ple_key = req(g, "blk.%d.ple_key.weight", il);
            L->ple_value = req(g, "blk.%d.ple_value.weight", il);
            L->ple_norm_key = req(g, "blk.%d.ple_norm_key.weight", il);
            L->ple_norm_query = req(g, "blk.%d.ple_norm_query.weight", il);
            L->ple_norm_conv = req(g, "blk.%d.ple_norm_conv.weight", il);
            L->ple_conv1d = req(g, "blk.%d.ple_conv1d.weight", il);
        }
        L->gate_inp = req(g, "blk.%d.ffn_gate_inp.weight", il);
        L->gate_exps = req(g, "blk.%d.ffn_gate_exps.weight", il);
        L->up_exps = req(g, "blk.%d.ffn_up_exps.weight", il);
        L->down_exps = req(g, "blk.%d.ffn_down_exps.weight", il);
        L->gate_inp_shexp = req(g, "blk.%d.ffn_gate_inp_shexp.weight", il);
        L->gate_shexp = req(g, "blk.%d.ffn_gate_shexp.weight", il);
        L->up_shexp = req(g, "blk.%d.ffn_up_shexp.weight", il);
        L->down_shexp = req(g, "blk.%d.ffn_down_shexp.weight", il);
    }

    // state buffers
    m->n_ctx = n_ctx;
    m->tokens = calloc(n_ctx, sizeof(int32_t));
    int n_attn = 0, n_recr = 0;
    for (int il = 0; il < hp->n_layer; il++) {
        if (hp->is_recr[il]) m->recr_slot[il] = n_recr++;
        else m->attn_slot[il] = n_attn++;
    }
    size_t kv_row = (size_t) hp->n_head_kv * hp->head_dim;
    int n_kv = n_attn;  // attention KV slots: the MTP block gets its own
    if (m->mtp) m->attn_slot[hp->n_layer] = n_kv++;
    if (hp->idx_dim > 0 && hp->idx_heads > 0) {  // QSA indexer keys: raw per cell, pooled per block of QSA_POOL
        m->idx_kraw = calloc((size_t) n_kv * n_ctx * hp->idx_dim, sizeof(float));
        m->idx_kpool = calloc((size_t) n_kv * (n_ctx / QSA_POOL + 1) * hp->idx_dim, sizeof(float));
    }
    m->kcache = calloc((size_t) n_kv * n_ctx * kv_row, sizeof(uint16_t));  // fp16
    m->vcache = calloc((size_t) n_kv * n_ctx * kv_row, sizeof(uint16_t));
    int conv_ch = 2 * hp->ssm_groups * hp->ssm_state + hp->ssm_vheads * hp->ssm_state;
    m->conv_state = calloc((size_t) n_recr * (hp->ssm_conv - 1) * conv_ch, sizeof(float));
    m->ssm_state = calloc((size_t) n_recr * hp->ssm_vheads * hp->ssm_state * hp->ssm_state, sizeof(float));
    if (hp->ple_layer >= 0)
        m->ple_hist = calloc((size_t) (hp->ple_conv_k - 1) * hp->ple_ngram * hp->hc * hp->n_embd, sizeof(float));
    m->logits = malloc(sizeof(float) * hp->n_vocab);
    if (m->mtp) {
        size_t hd = (size_t) hp->hc * hp->n_embd;
        m->h_last = calloc(hd, sizeof(float));
        m->mtp_logits = malloc(sizeof(float) * hp->n_vocab);
        m->pair_logits = malloc(sizeof(float) * 2 * hp->n_vocab);
        m->pair_h = malloc(sizeof(float) * 2 * hd);
        m->ssm_alt = calloc((size_t) n_recr * hp->ssm_vheads * hp->ssm_state * hp->ssm_state, sizeof(float));
        m->conv_snap = calloc((size_t) n_recr * (hp->ssm_conv - 1) * conv_ch, sizeof(float));
        if (m->ple_hist) m->ple_snap = calloc((size_t) (hp->ple_conv_k - 1) * hp->ple_ngram * hd, sizeof(float));
        if (!m->h_last || !m->mtp_logits || !m->pair_logits || !m->pair_h || !m->ssm_alt || !m->conv_snap) {
            fprintf(stderr, "out of memory for the MTP state\n");
            exit(1);
        }
    }
    if (!m->kcache || !m->vcache || !m->conv_state || !m->ssm_state) {
        fprintf(stderr, "out of memory for state\n");
        exit(1);
    }
    if (o->npu_libdir && hq_npu_init(o->npu_libdir) == 0) {
        hq_npu_place(g, m->mtp ? is_npu_weight : is_dense_weight, m, (size_t) ((o->npu_min_mb > 0 ? o->npu_min_mb : 4.0) * 1e6));
        for (int il = 0; il < hp->n_layer; il++) {
            const hq_layer *L = &m->L[il];
            if (L->gate_shexp->npu_kind >= 0 && L->up_shexp->npu_kind >= 0 && L->down_shexp->npu_kind >= 0)
                m->shexp_loc[il] = (hq_npu_expert_loc){1, hq_npu_dense_slot(), (unsigned) L->gate_shexp->npu_off,
                                                       (unsigned) L->up_shexp->npu_off, (unsigned) L->down_shexp->npu_off,
                                                       (unsigned) L->gate_shexp->npu_kind, (unsigned) L->up_shexp->npu_kind,
                                                       (unsigned) L->down_shexp->npu_kind};
        }
        if (o->npu_experts_log && o->npu_experts_gb > 0) place_npu_experts(m, o->npu_experts_log, o->npu_experts_gb);
    }
    if (o->dense_in_ram) dense_to_ram(m);
    if (o->expert_cache_gb > 0) {
        ec_layer_desc d[HQ_MAX_LAYERS];
        int n_ec = hp->n_layer + m->mtp;  // with --mtp the MTP block's routed experts go through the cache too
        for (int il = 0; il < n_ec; il++) d[il] = (ec_layer_desc){m->L[il].gate_exps, m->L[il].up_exps, m->L[il].down_exps};
        m->ec = ec_create(g, d, n_ec, hp->n_expert, (size_t) (o->expert_cache_gb * 1e9), o->n_io > 0 ? o->n_io : 8);
#ifdef HQ_GPU
        // routed experts on the GPU: the expert cache lives in GPU-visible memory (Vulkan), so the GPU
        // reads cached experts in place; HQ_NO_GPU=1 disables
        if (!getenv("HQ_NO_GPU") && hq_vk_init() == 0) {
            // one GPU allocation is limited (1 GB on this driver): split the cache into chunks
            size_t want = (size_t) (o->expert_cache_gb * 1e9), cmax = hq_vk_arena_max() & ~(size_t) 4095;
            uint8_t *bases[HQ_GPU_MAX_CHUNKS];
            size_t sizes[HQ_GPU_MAX_CHUNKS];
            int nc = 0;
            for (size_t got = 0; got < want && nc < HQ_GPU_MAX_CHUNKS; nc++) {
                size_t sz = want - got < cmax ? (want - got + 4095) & ~(size_t) 4095 : cmax;
                uint64_t dev = 0;
                bases[nc] = hq_vk_alloc_arena(sz, &dev);
                if (!bases[nc]) break;
                sizes[nc] = sz;
                m->gpu_host[nc] = bases[nc];
                m->gpu_dev[nc] = dev;
                m->gpu_size[nc] = sz;
                got += sz;
            }
            m->gpu_chunks = nc;
            int k = nc ? ec_use_arena(m->ec, bases, sizes, nc) : 0;
            m->gpu_on = k > 0;
            hq_vk_set_spin(getenv("HQ_GPU_BLOCK") ? 0 : 1);  // poll the fence: faster than sleeping on it
            fprintf(stderr, "gpu: expert cache in GPU memory %s (%d chunks, %.2f GB, %d slots per layer)\n", k > 0 ? "on" : "FAILED", nc,
                    want / 1e9, k);
        }
#endif
        if (!m->gpu_on && getenv("HQ_EC_ARENA")) {  // test the per-layer slot arena with plain memory
            size_t sz = (size_t) (o->expert_cache_gb * 1e9) & ~(size_t) 4095;
            uint8_t *arena = aligned_alloc(4096, sz);
            int k = arena ? ec_use_arena(m->ec, &arena, &sz, 1) : 0;
            fprintf(stderr, "expert cache: arena %.2f GB, %d slots per layer\n", sz / 1e9, k);
        }
    }
    fprintf(stderr, "hexqwen: %d layers (%d DeltaNet, %d attention), embd %d, hc %d, vocab %d, experts %d/%d, ple layer %d\n",
            hp->n_layer, n_recr, n_attn, hp->n_embd, hp->hc, hp->n_vocab, hp->n_expert_used, hp->n_expert, hp->ple_layer);
    if (m->mtp)
        fprintf(stderr, "mtp: draft block blk.%d loaded (%s attention, compress ratio %d; experts %s)\n", hp->n_layer,
                m->L[hp->n_layer].idx_k ? "QSA" : "dense", (int) ratios[hp->n_layer], hq_type_name(m->L[hp->n_layer].gate_exps->type));
    return m;
}

void hq_reset(hq_model *m) {
    const hq_hparams *hp = &m->hp;
    int n_attn = 0, n_recr = 0;
    for (int il = 0; il < hp->n_layer; il++) hp->is_recr[il] ? n_recr++ : n_attn++;
    int conv_ch = 2 * hp->ssm_groups * hp->ssm_state + hp->ssm_vheads * hp->ssm_state;
    memset(m->conv_state, 0, sizeof(float) * n_recr * (hp->ssm_conv - 1) * conv_ch);
    memset(m->ssm_state, 0, sizeof(float) * n_recr * hp->ssm_vheads * hp->ssm_state * hp->ssm_state);
    if (m->ple_hist) memset(m->ple_hist, 0, sizeof(float) * (hp->ple_conv_k - 1) * hp->ple_ngram * hp->hc * hp->n_embd);
    if (m->h_last) memset(m->h_last, 0, sizeof(float) * hp->hc * hp->n_embd);
    m->n_past = 0;
}

void hq_free(hq_model *m) {
    if (!m) return;
    ec_destroy(m->ec);
    gguf_close(m->g);
    free(m->dense_ram);
    free(m->tokens);
    free(m->idx_kraw);
    free(m->idx_kpool);
    free(m->kcache);
    free(m->vcache);
    free(m->conv_state);
    free(m->ssm_state);
    free(m->ple_hist);
    free(m->logits);
    free(m->h_last);
    free(m->mtp_logits);
    free(m->pair_logits);
    free(m->pair_h);
    free(m->ssm_alt);
    free(m->conv_snap);
    free(m->ple_snap);
    free(m);
}

// ---------------------------------------------------------------- blocks

// hyper-connection mix: res [hc][n_embd] -> mixed [n_embd], inject [hc] (if w_down_inject has hc extra rows)
static void hc_mix(const hq_model *m, const float *res, const gguf_tensor *w_norm, const gguf_tensor *w_down,
                   const gguf_tensor *w_up, float *mixed, float *inject, int il, const char *tag) {
    const hq_hparams *hp = &m->hp;
    int n = hp->n_embd, hc = hp->hc, lr = hp->hc_lr, hd = hc * n;
    float *xn = malloc(sizeof(float) * hd);
    float *lo = malloc(sizeof(float) * (lr + hc));
    float *gate = malloc(sizeof(float) * hd);
    const float *wn = f32(w_norm);
    double th0 = prof_now();
    for (int s = 0; s < hc; s++) rmsnorm(xn + s * n, res + s * n, wn + s * n, n, hp->eps);
    int n_out = (int) w_down->ne[1];
    double th1 = prof_now();
    matvec(w_down, xn, lo);
    double th2 = prof_now();
    for (int i = 0; i < n_out; i++) lo[i] *= 1.0f / hc;
    if (inject) {
        if (n_out != lr + hc) { fprintf(stderr, "hc_mix: %s has no inject rows\n", w_down->name); exit(1); }
        for (int s = 0; s < hc; s++) inject[s] = lo[lr + s];
    }
    for (int i = 0; i < lr; i++) lo[i] = siluf(lo[i]);
    double th3 = prof_now();
    matvec(w_up, lo, gate);
    double th4 = prof_now();
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++) {
        float acc = 0;
        for (int s = 0; s < hc; s++) acc += xn[s * n + i] * sigmoidf(gate[s * n + i]);
        mixed[i] = acc / hc;
    }
    double th5 = prof_now();
    hq_prof_hc[0] += th1 - th0; hq_prof_hc[1] += th2 - th1; hq_prof_hc[2] += th4 - th3; hq_prof_hc[3] += th5 - th4;
    char nm[64];
    snprintf(nm, sizeof(nm), "%s", strcmp(tag, "hc_head") ? "hc_mixed" : "hc_head_mixed");
    DUMP(nm, il, mixed, n);
    free(xn);
    free(lo);
    free(gate);
}

static void hc_combine(const hq_model *m, float *res, const float *block_out, const float *inject) {
    int n = m->hp.n_embd;
    for (int s = 0; s < m->hp.hc; s++) {
        float w = 2.0f * sigmoidf(inject[s]);
        for (int i = 0; i < n; i++) res[s * n + i] += w * block_out[i];
    }
}

// NEOX-style rotation of the first n_rot dims (IMRoPE with equal t/h/w positions for text)
static void rope(float *x, int n_rot, int pos, float base) {
    int half = n_rot / 2;
    for (int i = 0; i < half; i++) {
        float theta = pos * powf(base, -2.0f * i / n_rot);
        float c = cosf(theta), s = sinf(theta);
        float a = x[i], b = x[i + half];
        x[i] = a * c - b * s;
        x[i + half] = a * s + b * c;
    }
}

// DeltaNet token core: projections qkvz [conv_ch + val_dim] and ba [2*Hv] in, gated output o [val_dim] out.
// Updates the conv and recurrent state, so tokens must come in order.
// draft != 0 (MTP draft token): the updated recurrent state is written to m->ssm_alt instead of in place, so
// a rejected draft leaves m->ssm_state untouched (the conv state is snapshotted by the caller).
static void deltanet_core(hq_model *m, int il, const float *qkvz, const float *ba, float *o, int draft) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int S = hp->ssm_state, Hk = hp->ssm_groups, Hv = hp->ssm_vheads;
    int key_dim = S * Hk, conv_ch = 2 * key_dim + S * Hv;
    int K = hp->ssm_conv;
    int slot = m->recr_slot[il];
    double tdn1 = prof_now();
    const float *z = qkvz + conv_ch;
    DUMP("qkv_mixed", il, qkvz, conv_ch);

    float beta[128], g[128];
    const float *dt = f32(L->ssm_dt), *A = f32(L->ssm_a);
    for (int h = 0; h < Hv; h++) {
        beta[h] = sigmoidf(ba[h]);
        g[h] = softplusf(ba[Hv + h] + dt[h]) * A[h];
    }

    // causal depthwise conv: state holds the K-1 previous inputs, oldest first
    float *cs = m->conv_state + (size_t) slot * (K - 1) * conv_ch;
    const float *w = f32(L->ssm_conv1d);  // [K, conv_ch]
    float *conv = malloc(sizeof(float) * conv_ch);
#pragma omp parallel for schedule(static)
    for (int c = 0; c < conv_ch; c++) {
        float acc = w[c * K + (K - 1)] * qkvz[c];
        for (int k = 0; k < K - 1; k++) acc += w[c * K + k] * cs[k * conv_ch + c];
        conv[c] = siluf(acc);
    }
    memmove(cs, cs + conv_ch, sizeof(float) * (K - 2) * conv_ch);
    memcpy(cs + (K - 2) * conv_ch, qkvz, sizeof(float) * conv_ch);
    DUMP("conv_output_silu", il, conv, conv_ch);

    float *q = conv, *k = conv + key_dim, *v = conv + 2 * key_dim;
    for (int h = 0; h < Hk; h++) {
        float *qh = q + h * S, *kh = k + h * S;
        float sq = dotf(qh, qh, S), sk = dotf(kh, kh, S);
        float rq = 1.0f / sqrtf(sq + hp->eps), rk = 1.0f / sqrtf(sk + hp->eps);
        for (int i = 0; i < S; i++) { qh[i] *= rq; kh[i] *= rk; }
    }

    float *state = m->ssm_state + (size_t) slot * Hv * S * S;
    float *state_w = draft ? m->ssm_alt + (size_t) slot * Hv * S * S : state;  // where the updated rows go
    float scale = 1.0f / sqrtf((float) S);
    double tdn2 = prof_now();
    // gated delta rule, one state row (h, j) per iteration: M[j*S + i] = S[i][j]
    //   S *= exp(g); delta_j = (v_j - S[:,j].k) * beta; S[:,j] += k * delta_j; o_j = S[:,j].q * scale
    // fused to two passes over the row; rows are independent
#pragma omp parallel for schedule(static)
    for (int hj = 0; hj < Hv * S; hj++) {
        int h = hj / S, j = hj % S;
        float *row = state + (size_t) h * S * S + (size_t) j * S;
        float *dst = state_w + (size_t) h * S * S + (size_t) j * S;
        const float *kh = k + (h % Hk) * S, *qh = q + (h % Hk) * S;
        float decay = expf(g[h]);
#if defined(__aarch64__)
        // NEON with 4 accumulators (the scalar loops below are one long dependency chain each)
        if (S % 16 == 0 && !hq_emulate_ggml) {
            float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
            for (int i = 0; i < S; i += 16) {
                a0 = vfmaq_f32(a0, vld1q_f32(row + i), vld1q_f32(kh + i));
                a1 = vfmaq_f32(a1, vld1q_f32(row + i + 4), vld1q_f32(kh + i + 4));
                a2 = vfmaq_f32(a2, vld1q_f32(row + i + 8), vld1q_f32(kh + i + 8));
                a3 = vfmaq_f32(a3, vld1q_f32(row + i + 12), vld1q_f32(kh + i + 12));
            }
            float dk = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
            float delta = (v[h * S + j] - decay * dk) * beta[h];
            float32x4_t vd = vdupq_n_f32(decay), vdl = vdupq_n_f32(delta);
            a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
            for (int i = 0; i < S; i += 16) {
                float32x4_t r0 = vfmaq_f32(vmulq_f32(vd, vld1q_f32(row + i)), vld1q_f32(kh + i), vdl);
                float32x4_t r1 = vfmaq_f32(vmulq_f32(vd, vld1q_f32(row + i + 4)), vld1q_f32(kh + i + 4), vdl);
                float32x4_t r2 = vfmaq_f32(vmulq_f32(vd, vld1q_f32(row + i + 8)), vld1q_f32(kh + i + 8), vdl);
                float32x4_t r3 = vfmaq_f32(vmulq_f32(vd, vld1q_f32(row + i + 12)), vld1q_f32(kh + i + 12), vdl);
                vst1q_f32(dst + i, r0);
                vst1q_f32(dst + i + 4, r1);
                vst1q_f32(dst + i + 8, r2);
                vst1q_f32(dst + i + 12, r3);
                a0 = vfmaq_f32(a0, r0, vld1q_f32(qh + i));
                a1 = vfmaq_f32(a1, r1, vld1q_f32(qh + i + 4));
                a2 = vfmaq_f32(a2, r2, vld1q_f32(qh + i + 8));
                a3 = vfmaq_f32(a3, r3, vld1q_f32(qh + i + 12));
            }
            o[h * S + j] = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3))) * scale;
            continue;
        }
#endif
        float dk = 0;
        for (int i = 0; i < S; i++) dk += row[i] * kh[i];
        float delta = (v[h * S + j] - decay * dk) * beta[h];
        float dq = 0;
        for (int i = 0; i < S; i++) {
            float r = decay * row[i] + kh[i] * delta;
            dst[i] = r;
            dq += r * qh[i];
        }
        o[h * S + j] = dq * scale;
    }
    DUMP("attn_output", il, o, S * Hv);
    double tdn3 = prof_now();
    hq_prof_dn[1] += tdn2 - tdn1; hq_prof_dn[2] += tdn3 - tdn2;

    const float *nw = f32(L->ssm_norm);
#pragma omp parallel for schedule(static)
    for (int h = 0; h < Hv; h++) {
        float *oh = o + h * S;
        rmsnorm(oh, oh, nw, S, hp->eps);
        for (int j = 0; j < S; j++) oh[j] *= sigmoidf(z[h * S + j]);
    }
    free(conv);
}

static void deltanet(hq_model *m, int il, const float *x, float *out) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int S = hp->ssm_state, val_dim = S * hp->ssm_vheads, conv_ch = 2 * S * hp->ssm_groups + val_dim;
    float *qkvz = malloc(sizeof(float) * (conv_ch + val_dim)), *o = malloc(sizeof(float) * val_dim);
    float ba[256];
    double tdn0 = prof_now();
    static int overlap = -1;
    if (overlap < 0) overlap = !getenv("HQ_NO_NPU_OVERLAP");
    if (overlap && L->ssm_beta_alpha->npu_kind < 0 && hq_npu_matvec_submit(L->qkvz, x) == 0) {
        matvec(L->ssm_beta_alpha, x, ba);  // CPU, while the NPU computes qkvz
        if (hq_npu_async_wait(qkvz, (int) L->qkvz->ne[1]) != 0) matvec(L->qkvz, x, qkvz);
    } else {
        matvec(L->qkvz, x, qkvz);
        matvec(L->ssm_beta_alpha, x, ba);
    }
    hq_prof_dn[0] += prof_now() - tdn0;
    deltanet_core(m, il, qkvz, ba, o, 0);
    double tdn4 = prof_now();
    matvec(L->ssm_out, o, out);
    hq_prof_dn[3] += prof_now() - tdn4;
    DUMP("linear_attn_out", il, out, hp->n_embd);
    free(qkvz);
    free(o);
}

// ---- fp16 KV cache: keys/values are computed in fp32 and stored as fp16 (half the memory and traffic)
static uint16_t kv_f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000, ax = x & 0x7FFFFFFF;
    if (ax >= 0x7F800000) return (uint16_t) (sign | 0x7C00 | (ax > 0x7F800000 ? 0x200 : 0));  // inf / nan
    if (ax >= 0x477FF000) return (uint16_t) (sign | 0x7C00);  // overflow -> inf
    if (ax < 0x38800000) {  // fp16 subnormal or zero: value = round(|f| * 2^24) (a carry gives the smallest normal)
        float r = f < 0 ? -f : f;
        return (uint16_t) (sign | (uint32_t) (r * 16777216.0f + 0.5f));
    }
    uint32_t h = ((ax >> 23) - 112) << 10 | ((ax >> 13) & 0x3FF), rest = ax & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) h++;
    return (uint16_t) (sign | h);
}

static void kv_store(uint16_t *dst, const float *src, int n) {
#if defined(__aarch64__)
    int i = 0;
    for (; i + 4 <= n; i += 4) vst1_u16(dst + i, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(src + i))));
    for (; i < n; i++) dst[i] = kv_f32_to_f16(src[i]);
#else
    for (int i = 0; i < n; i++) dst[i] = kv_f32_to_f16(src[i]);
#endif
}

static float kv_dot(const float *q, const uint16_t *k, int n) {
#if defined(__aarch64__)
    if (n % 16 == 0) {
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (int i = 0; i < n; i += 16) {
            a0 = vfmaq_f32(a0, vld1q_f32(q + i), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k + i))));
            a1 = vfmaq_f32(a1, vld1q_f32(q + i + 4), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k + i + 4))));
            a2 = vfmaq_f32(a2, vld1q_f32(q + i + 8), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k + i + 8))));
            a3 = vfmaq_f32(a3, vld1q_f32(q + i + 12), vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(k + i + 12))));
        }
        return vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)));
    }
#endif
    float s = 0;
    for (int i = 0; i < n; i++) s += q[i] * hq_fp16_to_fp32(k[i]);
    return s;
}

static void kv_axpy(float *y, float a, const uint16_t *v, int n) {
#if defined(__aarch64__)
    if (n % 4 == 0) {
        float32x4_t va = vdupq_n_f32(a);
        for (int i = 0; i < n; i += 4)
            vst1q_f32(y + i, vfmaq_f32(vld1q_f32(y + i), va, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(v + i)))));
        return;
    }
#endif
    for (int i = 0; i < n; i++) y[i] += a * hq_fp16_to_fp32(v[i]);
}

// normalise + rotate the raw keys of one position (fp32, in place), then store keys and values as fp16
static void kv_put(hq_model *m, int il, int pos, float *k, const float *v) {
    const hq_hparams *hp = &m->hp;
    int Hkv = hp->n_head_kv, D = hp->head_dim;
    size_t kv_row = (size_t) Hkv * D, at = ((size_t) m->attn_slot[il] * m->n_ctx + pos) * kv_row;
    const float *kn = f32(m->L[il].k_norm);
    for (int h = 0; h < Hkv; h++) {
        rmsnorm(k + h * D, k + h * D, kn, D, hp->eps);
        rope(k + h * D, hp->n_rot, pos, hp->rope_base);
    }
    kv_store(m->kcache + at, k, (int) kv_row);
    kv_store(m->vcache + at, v, (int) kv_row);
}

// one query head over cache positions 0..n_kv-1 of kv head hk (sc: n_kv scratch floats)
// with cells != NULL: attend over the n_kv listed positions instead (QSA selection, ascending)
static void attend_head(const hq_model *m, int slot, const float *qh, int hk, int n_kv, float *ah, float *sc, const int *cells) {
    const hq_hparams *hp = &m->hp;
    int D = hp->head_dim;
    size_t kv_row = (size_t) hp->n_head_kv * D;
    float scale = 1.0f / sqrtf((float) D);
    float mx = -INFINITY;
    for (int t = 0; t < n_kv; t++) {
        const uint16_t *kt = m->kcache + ((size_t) slot * m->n_ctx + (cells ? cells[t] : t)) * kv_row + hk * D;
        sc[t] = kv_dot(qh, kt, D) * scale;
        if (sc[t] > mx) mx = sc[t];
    }
    float sum = 0;
    for (int t = 0; t < n_kv; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
    memset(ah, 0, sizeof(float) * D);
    for (int t = 0; t < n_kv; t++) {
        const uint16_t *vt = m->vcache + ((size_t) slot * m->n_ctx + (cells ? cells[t] : t)) * kv_row + hk * D;
        kv_axpy(ah, sc[t] / sum, vt, D);
    }
}

// ---- QSA (sparse attention above top_k cells, as in llama.cpp's qwen4exp): indexer keys of blocks of
// QSA_POOL cells are pooled (mean, RMS norm, rotation to the block's first cell); a token scores its
// visible complete blocks with its indexer query (sum over heads of relu(q.k) / sqrt(dim)) and attends to
// the best top_k / QSA_POOL blocks plus the incomplete tail. With fewer visible blocks it attends to all.

// store the raw indexer key of position pos and pool its block when complete
static void qsa_update(hq_model *m, int il, const float *x, int pos) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    static int on = -1;  // on by default; HQ_QSA=0 = dense attention at any length
    if (on < 0) on = !getenv("HQ_QSA") || atoi(getenv("HQ_QSA"));
    if (!on || !m->idx_kraw || !L->idx_k) return;
    int Di = hp->idx_dim, slot = m->attn_slot[il];
    float *kr = m->idx_kraw + ((size_t) slot * m->n_ctx + pos) * Di;
    matvec(L->idx_k, x, kr);
    if ((pos + 1) % QSA_POOL) return;
    int b = (pos + 1) / QSA_POOL - 1;
    float *pk = m->idx_kpool + ((size_t) slot * (m->n_ctx / QSA_POOL + 1) + b) * Di;
    for (int d = 0; d < Di; d++) {
        float s = 0;
        for (int k = 0; k < QSA_POOL; k++) s += m->idx_kraw[((size_t) slot * m->n_ctx + b * QSA_POOL + k) * Di + d];
        pk[d] = s / QSA_POOL;
    }
    rmsnorm(pk, pk, f32(L->idx_k_norm), Di, hp->eps);
    rope(pk, hp->n_rot, b * QSA_POOL, hp->rope_base);
}

// cells attended by position pos (ascending) into cells[]; returns their count, or 0 for "all of 0..pos"
static int qsa_select(hq_model *m, int il, const float *x, int pos, int *cells) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    if (!m->idx_kraw || !L->idx_q || hp->idx_top_k <= 0 || (getenv("HQ_QSA") && !atoi(getenv("HQ_QSA")))) return 0;
    int nv = (pos + 1) / QSA_POOL, n_top = hp->idx_top_k / QSA_POOL;
    if (nv <= n_top) return 0;
    int Di = hp->idx_dim, Hi = hp->idx_heads, slot = m->attn_slot[il];
    float *q = malloc(sizeof(float) * Hi * Di), *score = malloc(sizeof(float) * nv);
    matvec(L->idx_q, x, q);
    const float *qn = f32(L->idx_q_norm);
    for (int h = 0; h < Hi; h++) {
        rmsnorm(q + h * Di, q + h * Di, qn, Di, hp->eps);
        rope(q + h * Di, hp->n_rot, pos, hp->rope_base);
    }
    const float *pool = m->idx_kpool + (size_t) slot * (m->n_ctx / QSA_POOL + 1) * Di;
    float w = 1.0f / sqrtf((float) Di);
#pragma omp parallel for schedule(static)
    for (int b = 0; b < nv; b++) {
        float s = 0;
        for (int h = 0; h < Hi; h++) {
            float d = dotf(q + h * Di, pool + (size_t) b * Di, Di);
            s += d > 0 ? d : 0;
        }
        score[b] = s * w;
    }
    // the n_top best blocks: threshold by partial selection (nth element), ties by lower index
    unsigned char *pick = calloc(nv, 1);
    float *tmp = malloc(sizeof(float) * nv);
    memcpy(tmp, score, sizeof(float) * nv);
    int lo = 0, hi = nv - 1, kth = nv - n_top;  // the value at sorted index kth is the threshold
    while (lo < hi) {
        float piv = tmp[(lo + hi) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (tmp[i] < piv) i++;
            while (tmp[j] > piv) j--;
            if (i <= j) { float t = tmp[i]; tmp[i] = tmp[j]; tmp[j] = t; i++; j--; }
        }
        if (kth <= j) hi = j;
        else if (kth >= i) lo = i;
        else break;
    }
    float thr = tmp[kth];
    int above = 0;
    for (int b = 0; b < nv; b++) if (score[b] > thr) { pick[b] = 1; above++; }
    for (int b = 0; b < nv && above < n_top; b++) if (score[b] == thr && !pick[b]) { pick[b] = 1; above++; }
    int n = 0;
    for (int b = 0; b < nv; b++)
        if (pick[b]) for (int k = 0; k < QSA_POOL; k++) cells[n++] = b * QSA_POOL + k;
    for (int t = nv * QSA_POOL; t <= pos; t++) cells[n++] = t;  // the incomplete tail, incl. pos itself
    free(q); free(score); free(pick); free(tmp);
    hq_qsa_tokens++;
    return n;
}

// Prompt chunk: raw k, v [nt][kv_row] of positions base..base+nt-1. Prepares q, stores k and v in the
// cache, then runs all (token, head) pairs in parallel; same arithmetic per pair as attention_core.
static void attention_chunk(hq_model *m, int il, const float *qf, float *kk, const float *vv, const float *X, int base, int nt, float *att) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int H = hp->n_head, Hkv = hp->n_head_kv, D = hp->head_dim;
    int slot = m->attn_slot[il];
    size_t kv_row = (size_t) Hkv * D;
    float *q = malloc(sizeof(float) * H * D * nt), *gate = malloc(sizeof(float) * H * D * nt);
    const float *qn = f32(L->q_norm), *kn = f32(L->k_norm);
    for (int t = 0; t < nt; t++) {
        int pos = base + t;
        const float *qt = qf + (size_t) t * H * 2 * D;
        float *qq = q + (size_t) t * H * D, *gg = gate + (size_t) t * H * D;
        for (int h = 0; h < H; h++) {
            memcpy(qq + h * D, qt + h * 2 * D, sizeof(float) * D);
            memcpy(gg + h * D, qt + h * 2 * D + D, sizeof(float) * D);
            rmsnorm(qq + h * D, qq + h * D, qn, D, hp->eps);
            rope(qq + h * D, hp->n_rot, pos, hp->rope_base);
        }
        kv_put(m, il, pos, kk + (size_t) t * kv_row, vv + (size_t) t * kv_row);
        qsa_update(m, il, X + (size_t) t * hp->n_embd, pos);
    }
    (void) kn;
    // QSA cell lists per token (0 = dense); a token only sees blocks completed at or before it
    int *ncell = calloc(nt, sizeof(int)), **cl = calloc(nt, sizeof(int *));
    for (int t = 0; t < nt; t++) {
        int pos = base + t;
        if ((pos + 1) / QSA_POOL > hp->idx_top_k / QSA_POOL && hp->idx_top_k > 0) {
            cl[t] = malloc(sizeof(int) * (pos + 1));
            ncell[t] = qsa_select(m, il, X + (size_t) t * hp->n_embd, pos, cl[t]);
        }
    }
#pragma omp parallel
    {
        float *sc = malloc(sizeof(float) * (base + nt));
#pragma omp for schedule(dynamic, 2)
        for (int th = 0; th < nt * H; th++) {
            int t = th / H, h = th % H;
            int nk = ncell[t] ? ncell[t] : base + t + 1;
            attend_head(m, slot, q + (size_t) t * H * D + h * D, h / (H / Hkv), nk, att + (size_t) t * H * D + h * D, sc,
                        ncell[t] ? cl[t] : NULL);
        }
        free(sc);
    }
    for (int t = 0; t < nt; t++) free(cl[t]);
    free(cl);
    free(ncell);
    for (size_t i = 0; i < (size_t) H * D * nt; i++) att[i] *= sigmoidf(gate[i]);
    free(q);
    free(gate);
}

// Attention token core: qf [H * 2D] (q | gate per head) and the raw k, v of position pos in.
// Normalises and rotates q and k, stores k, v, attends over positions 0..pos, writes the gated result att [H * D].
static void attention_core(hq_model *m, int il, const float *qf, float *k, const float *v, const float *x, int pos, float *att) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int H = hp->n_head, Hkv = hp->n_head_kv, D = hp->head_dim;
    int slot = m->attn_slot[il];
    size_t kv_row = (size_t) Hkv * D;


    float *q = malloc(sizeof(float) * H * D), *gate = malloc(sizeof(float) * H * D);
    const float *qn = f32(L->q_norm);
    (void) kv_row;
    for (int h = 0; h < H; h++) {
        memcpy(q + h * D, qf + h * 2 * D, sizeof(float) * D);
        memcpy(gate + h * D, qf + h * 2 * D + D, sizeof(float) * D);
        rmsnorm(q + h * D, q + h * D, qn, D, hp->eps);
        rope(q + h * D, hp->n_rot, pos, hp->rope_base);
    }
    kv_put(m, il, pos, k, v);
    qsa_update(m, il, x, pos);
    int *cells = NULL, n_kv = pos + 1;
    if (hp->idx_top_k > 0 && (pos + 1) / QSA_POOL > hp->idx_top_k / QSA_POOL) {
        cells = malloc(sizeof(int) * (pos + 1));
        int nc = qsa_select(m, il, x, pos, cells);
        if (nc) n_kv = nc;
        else { free(cells); cells = NULL; }
    }
#pragma omp parallel for schedule(static)
    for (int h = 0; h < H; h++) {
        float *sc = malloc(sizeof(float) * (pos + 1));
        attend_head(m, slot, q + h * D, h / (H / Hkv), n_kv, att + h * D, sc, cells);
        free(sc);
    }
    free(cells);
    DUMP("attn_pregate", il, att, H * D);
    for (int i = 0; i < H * D; i++) att[i] *= sigmoidf(gate[i]);
    free(q);
    free(gate);
}

static void attention(hq_model *m, int il, const float *x, float *out) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int H = hp->n_head, D = hp->head_dim, pos = m->n_past;
    size_t kv_row = (size_t) hp->n_head_kv * D;
    int slot = m->attn_slot[il];
    float *qf = malloc(sizeof(float) * H * D * 2), *att = malloc(sizeof(float) * H * D);
    float *kf = malloc(sizeof(float) * kv_row), *vf = malloc(sizeof(float) * kv_row);
    // wq on the NPU while the CPU computes the (BF16) wk, wv projections
    static int overlap = -1;
    if (overlap < 0) overlap = !getenv("HQ_NO_NPU_OVERLAP");
    if (overlap && L->wk->npu_kind < 0 && L->wv->npu_kind < 0 && hq_npu_matvec_submit(L->wq, x) == 0) {
        matvec(L->wk, x, kf);
        matvec(L->wv, x, vf);
        if (hq_npu_async_wait(qf, (int) L->wq->ne[1]) != 0) matvec(L->wq, x, qf);
    } else {
        matvec(L->wq, x, qf);
        matvec(L->wk, x, kf);
        matvec(L->wv, x, vf);
    }
    attention_core(m, il, qf, kf, vf, x, pos, att);
    free(kf);
    free(vf);
    (void) slot;
    matvec(L->wo, att, out);
    DUMP("attn_output", il, out, hp->n_embd);
    free(qf);
    free(att);
}

double hq_prof_att[2];
double hq_prof_hc[4];  // hc_mix: norms, down matvec, up matvec, mix  // attention: projections, per-token core
int64_t hq_pred_hits, hq_pred_total;
int64_t hq_npu_routed, hq_npu_routed_total;
int64_t hq_gpu_routed, hq_gpu_routed_total;
int64_t hq_qsa_tokens;  // (token, attention layer) pairs that used QSA selection
float hq_gpu_frac = -1;
int hq_gpu_fixed;
double hq_gpu_wait_s;
int64_t hq_xpred[5];  // cross-layer predictor dry run: hits within top 8/12/16/24, total
int64_t hq_mtp_passes, hq_mtp_accepted, hq_mtp_pair_exp, hq_mtp_pair_layers;
double hq_mtp_draft_s, hq_mtp_fill_s;
static int pair_pass;  // inside hq_forward_pair (expert statistics)
static int pred_sel[HQ_MAX_LAYERS][16], pred_n[HQ_MAX_LAYERS];
static uint8_t *pred_router_q8[HQ_MAX_LAYERS];  // Q8_0 copy of each router, only used for the guess

static uint8_t *quantize_rows_q8_0(const float *w, int n_in, int n_out) {
    uint8_t *q = malloc((size_t) n_out * (n_in / 32) * 34);
    for (int r = 0; r < n_out; r++) {
        for (int b = 0; b < n_in / 32; b++) {
            const float *x = w + (size_t) r * n_in + b * 32;
            uint8_t *blk = q + ((size_t) r * (n_in / 32) + b) * 34;
            float amax = 0;
            for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[j]));
            float d = amax / 127.0f, id = d ? 1.0f / d : 0;
            _Float16 h = (_Float16) d;
            memcpy(blk, &h, 2);
            for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t) (int8_t) lrintf(x[j] * id);
        }
    }
    return q;
}

// Speculative expert prefetch: run this layer's router on the token-mixer input (the FFN input is
// not known yet) and start reading the likely experts while attention/DeltaNet computes.
static void prefetch_predicted(hq_model *m, int il, const float *x) {
    const hq_hparams *hp = &m->hp;
    static int P = -1;
    // off by default: the guess (~55% right) costs more in router time and extra reads than it saves
    if (P < 0) P = getenv("HQ_PREFETCH") ? atoi(getenv("HQ_PREFETCH")) : 0;
    if (P <= 0) return;
    if (P > 16) P = 16;
    int n = hp->n_embd, E = hp->n_expert;
    float lg[1024];
    if (!pred_router_q8[il]) pred_router_q8[il] = quantize_rows_q8_0(f32(m->L[il].gate_inp), n, E);
    matvec_raw(HQ_Q8_0, pred_router_q8[il], x, lg, n, E);
    unsigned char used[1024] = {0};
    for (int k = 0; k < P; k++) {
        int best = -1;
        for (int e = 0; e < E; e++) if (!used[e] && (best < 0 || lg[e] > lg[best])) best = e;
        used[best] = 1;
        pred_sel[il][k] = best;
    }
    pred_n[il] = P;
    ec_prefetch(m->ec, il, pred_sel[il], P);
}

#ifdef HQ_GPU
// device address of a host pointer inside one of the GPU arena chunks
static uint64_t gpu_addr(const hq_model *m, const uint8_t *p) {
    for (int i = 0; i < m->gpu_chunks; i++)
        if (p >= m->gpu_host[i] && p < m->gpu_host[i] + m->gpu_size[i]) return m->gpu_dev[i] + (uint64_t) (p - m->gpu_host[i]);
    fprintf(stderr, "gpu: pointer outside the arena\n");
    exit(1);
}
#endif

static void moe_ffn(hq_model *m, int il, const float *x, float *out) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int n = hp->n_embd, E = hp->n_expert, K = hp->n_expert_used, F = hp->n_ff_exp, Fs = hp->n_ff_shexp;

    float logits[1024];
    matvec_raw(HQ_F32, (const uint8_t *) f32(L->gate_inp), x, logits, n, E);  // [n, E] router, fp32
    float mx = -INFINITY, sum = 0;
    for (int e = 0; e < E; e++) if (logits[e] > mx) mx = logits[e];
    for (int e = 0; e < E; e++) { logits[e] = expf(logits[e] - mx); sum += logits[e]; }
    for (int e = 0; e < E; e++) logits[e] /= sum;

    int sel[64];
    float wsel[64], wsum = 0;
    unsigned char used[1024] = {0};
    for (int k = 0; k < K; k++) {
        int best = -1;
        for (int e = 0; e < E; e++) if (!used[e] && (best < 0 || logits[e] > logits[best])) best = e;
        used[best] = 1;
        sel[k] = best;
        wsel[k] = logits[best];
        wsum += wsel[k];
    }
    if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
    for (int k = 0; k < K; k++) wsel[k] /= wsum;
    if (m->on_route) m->on_route(m->route_user, il, sel, K);
    if (getenv("HQ_PRED_STATS")) {
        // dry run of a cross-layer predictor: did layer il-1's MoE input, scored with THIS layer's router,
        // rank the experts this layer actually chose among its top 8 / 12 / 16 / 24?
        static int xrank[HQ_MAX_LAYERS][256], have[HQ_MAX_LAYERS];
        if (have[il]) {
            for (int k = 0; k < K; k++) {
                int r = xrank[il][sel[k]];
                if (r < 8) hq_xpred[0]++;
                if (r < 12) hq_xpred[1]++;
                if (r < 16) hq_xpred[2]++;
                if (r < 24) hq_xpred[3]++;
            }
            hq_xpred[4] += K;
        }
        int dist = atoi(getenv("HQ_PRED_STATS"));  // 1 = next layer, 2 = the one after, ...
        if (dist < 1) dist = 1;
        if (il + dist < hp->n_layer) {  // score that layer's router on this layer's MoE input
            float lg[1024];
            int order[1024];
            matvec_raw(HQ_F32, (const uint8_t *) f32(m->L[il + dist].gate_inp), x, lg, n, E);
            for (int e = 0; e < E; e++) order[e] = e;
            for (int a = 0; a < 24; a++)
                for (int b = a + 1; b < E; b++)
                    if (lg[order[b]] > lg[order[a]]) { int t = order[a]; order[a] = order[b]; order[b] = t; }
            for (int e = 0; e < E; e++) xrank[il + dist][e] = 1000;
            for (int a = 0; a < 24; a++) xrank[il + dist][order[a]] = a;
            have[il + dist] = 1;
        }
    }
    if (pred_n[il]) {
        for (int k = 0; k < K; k++)
            for (int p = 0; p < pred_n[il]; p++) if (pred_sel[il][p] == sel[k]) { hq_pred_hits++; break; }
        hq_pred_total += K;
        pred_n[il] = 0;
    }

    float *gbuf = malloc(sizeof(float) * (F > Fs ? F : Fs)), *ubuf = malloc(sizeof(float) * (F > Fs ? F : Fs));
    float *y = malloc(sizeof(float) * n);
    memset(out, 0, sizeof(float) * n);
    double te0 = prof_now();
    // experts pinned on the NPU run there (with the shared expert), the rest on the CPU
    int on_npu[64] = {0}, n_npu = 0, sel_cpu[64], n_cpu = 0;
    for (int k = 0; k < K; k++) {
        on_npu[k] = m->npu_ex && il < hp->n_layer && m->npu_ex[il * E + sel[k]].on_npu;
        if (on_npu[k]) n_npu++;
        else sel_cpu[n_cpu++] = sel[k];
    }
    if (m->ec) ec_prefetch(m->ec, il, sel_cpu, n_cpu);
    // cross-layer prefetch: score the NEXT layer's router on this layer's MoE input and start loading
    // its likely experts now, a whole layer ahead (top 8 catch ~62% of next layer's choices, top 16 ~80%)
    static int XP = -1;
    if (XP < 0) XP = getenv("HQ_XPREFETCH") ? atoi(getenv("HQ_XPREFETCH")) : 12;  // default 12 (cooled A/B: best mean, fewest waits)
    if (m->ec && XP > 0 && il + 1 < hp->n_layer) {
        float lg[1024];
        int top[64], nt = XP < 64 ? XP : 64;
        matvec_raw(HQ_F32, (const uint8_t *) f32(m->L[il + 1].gate_inp), x, lg, n, E);
        unsigned char used2[1024] = {0};
        for (int k = 0; k < nt; k++) {
            int best = -1;
            for (int e = 0; e < E; e++) if (!used2[e] && (best < 0 || lg[e] > lg[best])) best = e;
            used2[best] = 1;
            top[k] = best;
        }
        ec_prefetch_spec(m->ec, il + 1, top, nt);
        // also the most likely experts two layers ahead (top 12 there catch ~63%), queued after the above
        static int XP2 = -1;
        if (XP2 < 0) XP2 = getenv("HQ_XPREFETCH2") ? atoi(getenv("HQ_XPREFETCH2")) : 6;  // A/B: 6 cuts flash wait ~17%
        if (XP2 > 0 && il + 2 < hp->n_layer) {
            int nt2 = XP2 < 64 ? XP2 : 64;
            matvec_raw(HQ_F32, (const uint8_t *) f32(m->L[il + 2].gate_inp), x, lg, n, E);
            memset(used2, 0, sizeof(used2));
            for (int k = 0; k < nt2; k++) {
                int best = -1;
                for (int e = 0; e < E; e++) if (!used2[e] && (best < 0 || lg[e] > lg[best])) best = e;
                used2[best] = 1;
                top[k] = best;
            }
            ec_prefetch_spec(m->ec, il + 2, top, nt2);
        }
    }

    // all K experts in two batched passes: (gate, up) rows, then down rows
    // Experts already in RAM are computed first; the shared expert runs next; experts still being
    // read from flash are waited for last, so their reads overlap with that compute.
    const uint8_t *pg[64], *pu[64], *pd[64];
    int ready[64], n_ready = 0, pending[64], n_pending = 0;
    for (int k = 0; k < K; k++) {
        if (on_npu[k]) continue;
        if (m->ec) {
            if (ec_try_acquire(m->ec, il, sel[k], &pg[k], &pu[k], &pd[k])) ready[n_ready++] = k;
            else pending[n_pending++] = k;
        } else {
            pg[k] = L->gate_exps->data + (size_t) sel[k] * F * hq_row_bytes(L->gate_exps->type, n);
            pu[k] = L->up_exps->data + (size_t) sel[k] * F * hq_row_bytes(L->up_exps->type, n);
            pd[k] = L->down_exps->data + (size_t) sel[k] * n * hq_row_bytes(L->down_exps->type, F);
            ready[n_ready++] = k;
        }
    }
    int on_gpu[64] = {0}, gpu_k[64], n_gpu = 0;
#ifdef HQ_GPU
    // GPU share: the last `frac` of the experts already in the cache run on the GPU (one async submit),
    // the CPU does the rest and any experts still loading; HQ_GPU_FRAC sets the share
    if (m->gpu_on && n_ready > 0 && il < hp->n_layer) {  // (the MTP block's Q4_K experts have no GPU kernel)
        // share of the cached experts sent to the GPU: fixed with HQ_GPU_FRAC, otherwise adapted after
        // every layer (see the wait below) so that CPU and GPU finish together; it follows throttling
        if (hq_gpu_frac < 0) {
            hq_gpu_fixed = getenv("HQ_GPU_FRAC") != NULL || !getenv("HQ_GPU_ADAPT");  // adaptive split: opt-in (no gain measured)
            hq_gpu_frac = getenv("HQ_GPU_FRAC") ? (float) atof(getenv("HQ_GPU_FRAC")) : 0.6f;
        }
        int want = (int) (n_ready * hq_gpu_frac + 0.5f);
        if (want > 0) {
            hq_vk_expert ve[64];
            for (int t = 0; t < want; t++) {
                int k = ready[n_ready - 1 - t];
                ve[t] = (hq_vk_expert){gpu_addr(m, pg[k]), gpu_addr(m, pu[k]), gpu_addr(m, pd[k]), L->gate_exps->type,
                                       L->up_exps->type, L->down_exps->type, wsel[k]};
                gpu_k[t] = k;
            }
            if (hq_vk_experts_submit(ve, want, x, n, F, n) == 0) {
                n_gpu = want;
                n_ready -= want;
                for (int t = 0; t < n_gpu; t++) on_gpu[gpu_k[t]] = 1;
            }
        }
    }
#endif
    float *gu = malloc(sizeof(float) * 2 * K * F), *ye = malloc(sizeof(float) * K * n);
    float *ysh = malloc(sizeof(float) * n);
    float sg = sigmoidf(dotf(f32(L->gate_inp_shexp), x, n));
    // shared expert (+ pinned routed experts) on the NPU, concurrently with the routed experts on the CPU
    int shexp_npu = 0, npu_all = 0;
    static int use_swiglu_op = -1;
    if (use_swiglu_op < 0) use_swiglu_op = getenv("HQ_SHEXP_SWIGLU") != NULL;
    if (m->shexp_loc[il].on_npu && !getenv("HQ_NO_NPU_SHEXP") && !(use_swiglu_op && n_npu == 0)) {
        const hq_npu_expert_loc *lst[65];
        float wl[65];
        int nl = 0;
        lst[nl] = &m->shexp_loc[il];
        wl[nl++] = sg;
        for (int k = 0; k < K; k++)
            if (on_npu[k]) { lst[nl] = &m->npu_ex[il * E + sel[k]]; wl[nl++] = wsel[k]; }
        if (hq_npu_experts_submit(lst, wl, nl, x, n, Fs, n) == 0) shexp_npu = npu_all = 1;
    }
    if (!shexp_npu && n_npu == 0)
        shexp_npu = !getenv("HQ_NO_NPU_SHEXP") && hq_npu_swiglu_submit(L->gate_shexp, L->up_shexp, L->down_shexp, x) == 0;
    if (n_npu && !npu_all) { fprintf(stderr, "npu experts: submit failed\n"); exit(1); }
    hq_npu_routed += n_npu;
    hq_npu_routed_total += K;
    for (int phase = 0; phase < 3; phase++) {
        if (phase == 1 && shexp_npu) continue;
        if (phase == 1) {  // shared expert while pending experts load
            double ts = prof_now();
            matvec(L->gate_shexp, x, gbuf);
            matvec(L->up_shexp, x, ubuf);
            for (int i = 0; i < Fs; i++) gbuf[i] = siluf(gbuf[i]) * ubuf[i];
            matvec(L->down_shexp, gbuf, ysh);
            te0 += prof_now() - ts;  // count it as router/shexp time, not expert time
            continue;
        }
        int *idx = phase == 0 ? ready : pending, cnt = phase == 0 ? n_ready : n_pending;
        if (!cnt) continue;
        if (phase == 2) for (int t = 0; t < cnt; t++) ec_acquire(m->ec, il, sel[idx[t]], &pg[idx[t]], &pu[idx[t]], &pd[idx[t]]);
        const uint8_t *b1[128];
        const float *x1[128];
        float *y1[128];
        for (int t = 0; t < cnt; t++) {
            int k = idx[t];
            b1[t] = pg[k]; b1[cnt + t] = pu[k];
            x1[t] = x1[cnt + t] = x;
            y1[t] = gu + (size_t) k * F; y1[cnt + t] = gu + (size_t) (K + k) * F;
        }
        if (L->gate_exps->type == L->up_exps->type) {
            matvec_batch(L->gate_exps->type, b1, x1, y1, 2 * cnt, n, F);
        } else {
            matvec_batch(L->gate_exps->type, b1, x1, y1, cnt, n, F);
            matvec_batch(L->up_exps->type, b1 + cnt, x1 + cnt, y1 + cnt, cnt, n, F);
        }
        // silu(gate) * up for all experts of this phase, across the threads (same result as serial)
#pragma omp parallel for schedule(static)
        for (int ti = 0; ti < cnt * F; ti++) {
            int k = idx[ti / F], i = ti % F;
            float *gg = gu + (size_t) k * F, *uu = gu + (size_t) (K + k) * F;
            gg[i] = siluf(gg[i]) * uu[i];
        }
        for (int t = 0; t < cnt; t++) {
            int k = idx[t];
            float *gg = gu + (size_t) k * F;
            b1[t] = pd[k];
            x1[t] = gg;
            y1[t] = ye + (size_t) k * n;
        }
        matvec_batch(L->down_exps->type, b1, x1, y1, cnt, F, n);
        if (m->ec) for (int t = 0; t < cnt; t++) ec_release(m->ec, il, sel[idx[t]]);
    }
    if (npu_all) {
        if (hq_npu_async_wait(ysh, n) != 0) { fprintf(stderr, "npu experts: failed\n"); exit(1); }
        sg = 1.0f;  // ysh already holds sg * shared expert + the weighted NPU experts
    } else if (shexp_npu && hq_npu_swiglu_wait(ysh, n) != 0) {  // fall back to the CPU
        matvec(L->gate_shexp, x, gbuf);
        matvec(L->up_shexp, x, ubuf);
        for (int i = 0; i < Fs; i++) gbuf[i] = siluf(gbuf[i]) * ubuf[i];
        matvec(L->down_shexp, gbuf, ysh);
    }
    for (int k = 0; k < K; k++)
        if (!on_npu[k] && !on_gpu[k])
            for (int i = 0; i < n; i++) out[i] += wsel[k] * ye[(size_t) k * n + i];
#ifdef HQ_GPU
    if (n_gpu) {  // the GPU's weighted sum of its experts
        float *yg = malloc(sizeof(float) * n);
        double tw0 = prof_now();
        if (hq_vk_experts_wait(yg) != 0) { fprintf(stderr, "gpu: experts failed\n"); exit(1); }
        double tw = prof_now() - tw0;
        hq_gpu_wait_s += tw;
        if (!hq_gpu_fixed) {
            // the CPU had to wait for the GPU: give the GPU less next time; it did not: give it more
            hq_gpu_frac += tw > 50e-6 ? -0.01f : 0.01f;
            if (hq_gpu_frac < 0.2f) hq_gpu_frac = 0.2f;
            if (hq_gpu_frac > 0.9f) hq_gpu_frac = 0.9f;
        }
        for (int i = 0; i < n; i++) out[i] += yg[i];
        free(yg);
        for (int t = 0; t < n_gpu; t++) ec_release(m->ec, il, sel[gpu_k[t]]);
        hq_gpu_routed += n_gpu;
    }
#endif
    hq_gpu_routed_total += K;
    free(gu);
    free(ye);
    { double d = prof_now() - te0; hq_prof[4] += d; hq_prof[3] -= d; }
    DUMP("ffn_moe_out", il, out, n);
    for (int i = 0; i < n; i++) out[i] += sg * ysh[i];
    DUMP("ffn_out", il, out, n);
    free(ysh);
    free(gbuf);
    free(ubuf);
    free(y);
}

// PLE n-gram embedding block (one layer), updates res in place
static void ple_block(hq_model *m, int il, float *res, int32_t token) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int n = hp->n_embd, hc = hp->hc, hd = hc * n, NH = hp->ple_heads, PD = hp->ple_dim;
    int ng = hp->ple_ngram, pos = m->n_past;

    // n-gram hash: ctx[0] = token, ctx[s] = token s back; an EOS or the sequence start cuts the window
    int64_t ctx[8];
    ctx[0] = token;
    int cut = 0;
    for (int s = 1; s < ng; s++) {
        int64_t t = (!cut && pos - s >= 0) ? m->tokens[pos - s] : -1;
        cut = cut || t < 0 || t == hp->ple_eos;
        ctx[s] = cut ? hp->ple_eos : t;
    }
    float *emb = malloc(sizeof(float) * NH * PD);
    int64_t rows[HQ_MAX_PLE_HEADS];
    for (int len = 2; len <= ng; len++) {
        uint64_t mixed = (uint64_t) ctx[0] * hp->ple_mult[0];
        for (int j = 1; j < len; j++) mixed ^= (uint64_t) ctx[j] * hp->ple_mult[j];
        for (int gi = 0; gi < hp->ple_per_gram; gi++) {
            int h = (len - 2) * hp->ple_per_gram + gi;
            rows[h] = (int64_t) (mixed % (uint64_t) hp->ple_vocab[h]) + hp->ple_off[h];
        }
    }
    // the table is far larger than RAM: read the 16 rows in parallel (serial page faults cost ~0.15 ms each)
    {
        static int fd = -2;
        if (fd == -2) fd = open(m->g->paths[m->ple_table->file], O_RDONLY);
        size_t rb = hq_row_bytes(m->ple_table->type, PD);
        uint8_t rowbuf[HQ_MAX_PLE_HEADS][512];
#pragma omp parallel for schedule(static, 1)
        for (int h = 0; h < NH; h++) {
            off_t off = (off_t) (m->ple_table->file_offset + (uint64_t) rows[h] * rb);
            if (fd < 0 || rb > sizeof(rowbuf[0]) || pread(fd, rowbuf[h], rb, off) != (ssize_t) rb)
                memcpy(rowbuf[h], m->ple_table->data + (size_t) rows[h] * rb, rb);
            hq_dequant_row(m->ple_table->type, rowbuf[h], emb + h * PD, PD);
        }
    }
    DUMP("ple_embd", -1, emb, NH * PD);

    float *key = malloc(sizeof(float) * hd), *value = malloc(sizeof(float) * n);
    matvec(L->ple_key, emb, key);
    matvec(L->ple_value, emb, value);
    const float *nk = f32(L->ple_norm_key), *nq = f32(L->ple_norm_query), *nc = f32(L->ple_norm_conv);
    float *gated = malloc(sizeof(float) * hd), *normed = malloc(sizeof(float) * hd), *tmp = malloc(sizeof(float) * n);
    for (int s = 0; s < hc; s++) {
        rmsnorm(key + s * n, key + s * n, nk + s * n, n, hp->eps);
        rmsnorm(tmp, res + s * n, nq + s * n, n, hp->eps);
        float sc = dotf(key + s * n, tmp, n) / sqrtf((float) n);
        float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        float gt = sigmoidf(sc > 0 ? mag : (sc < 0 ? -mag : 0.0f));
        for (int i = 0; i < n; i++) gated[s * n + i] = value[i] * gt;
        rmsnorm(normed + s * n, gated + s * n, nc + s * n, n, hp->eps);
    }
    DUMP("ple_gated_value", il, gated, hd);

    // dilated causal depthwise conv over the normalized values: out[c] = sum_k w[k,c] * x[c, t-(K-1-k)*ng]
    int Kc = hp->ple_conv_k, hist = (Kc - 1) * ng;
    const float *w = f32(L->ple_conv1d);  // [Kc, 1, hd]
    float *conv = malloc(sizeof(float) * hd);
    for (int c = 0; c < hd; c++) {
        float acc = w[c * Kc + (Kc - 1)] * normed[c];
        for (int k = 0; k < Kc - 1; k++) {
            int back = (Kc - 1 - k) * ng;  // steps back, 1..hist
            acc += w[c * Kc + k] * m->ple_hist[(size_t) (hist - back) * hd + c];
        }
        conv[c] = siluf(acc);
    }
    memmove(m->ple_hist, m->ple_hist + hd, sizeof(float) * (hist - 1) * hd);
    memcpy(m->ple_hist + (size_t) (hist - 1) * hd, normed, sizeof(float) * hd);
    DUMP("ple_conv_out", il, conv, hd);

    for (int i = 0; i < hd; i++) res[i] += gated[i] + conv[i];
    free(emb); free(key); free(value); free(gated); free(normed); free(tmp); free(conv);
}

// ---------------------------------------------------------------- forward

static void mtp_fill(hq_model *m, const int32_t *tokens, int nt, int pos0, const float *h_first, const float *h_rest);

void hq_forward(hq_model *m, int32_t token) {
    const hq_hparams *hp = &m->hp;
    int n = hp->n_embd, hc = hp->hc;
    if (m->n_past >= m->n_ctx) {
        fprintf(stderr, "context full (%d)\n", m->n_ctx);
        exit(1);
    }
    m->tokens[m->n_past] = token;

    float *x = malloc(sizeof(float) * n);
    hq_dequant_row(m->tok_embd->type, m->tok_embd->data + (size_t) token * hq_row_bytes(m->tok_embd->type, n), x, n);
    DUMP("model.input_embed", -1, x, n);

    float *res = malloc(sizeof(float) * hc * n);
    for (int s = 0; s < hc; s++) memcpy(res + s * n, x, sizeof(float) * n);

    float *mixed = malloc(sizeof(float) * n), *cur = malloc(sizeof(float) * n);
    float inject[16];
    for (int il = 0; il < hp->n_layer; il++) {
        const hq_layer *L = &m->L[il];
        PROF_START();
        if (il == hp->ple_layer) { ple_block(m, il, res, token); PROF_ADD(5); }

        hc_mix(m, res, L->hc_attn_norm, L->hc_attn_down_inject, L->hc_attn_up, mixed, inject, il, "hc_attn");
        PROF_ADD(0);
        if (m->ec) prefetch_predicted(m, il, mixed);
        if (hp->is_recr[il]) { deltanet(m, il, mixed, cur); PROF_ADD(1); }
        else { attention(m, il, mixed, cur); PROF_ADD(2); }
        hc_combine(m, res, cur, inject);

#ifdef HQ_GPU
        // wake the GPU now: the FFN mix, router and prefetch take ~0.3-0.5 ms before the expert submit,
        // about the lead the GPU needs to leave its idle state (HQ_GPU_NOKICK=1 disables)
        static int kick = -1;
        if (kick < 0) kick = !getenv("HQ_GPU_NOKICK");
        if (m->gpu_on && kick) hq_vk_kick();
#endif
        hc_mix(m, res, L->hc_ffn_norm, L->hc_ffn_down_inject, L->hc_ffn_up, mixed, inject, il, "hc_ffn");
        PROF_ADD(0);
        moe_ffn(m, il, mixed, cur);
        PROF_ADD(3);
        hc_combine(m, res, cur, inject);
        DUMP("l_last", il, res, hc * n);
    }

    PROF_START();
    hc_mix(m, res, m->hc_head_norm, m->hc_head_down, m->hc_head_up, mixed, NULL, -1, "hc_head");
    DUMP("result_norm", -1, mixed, n);
    matvec(m->output, mixed, m->logits);
    DUMP("result_output", -1, m->logits, hp->n_vocab);
    PROF_ADD(6);

    if (m->mtp) {  // the MTP block's KV cache follows every committed position
        mtp_fill(m, &token, 1, m->n_past, m->h_last, NULL);
        memcpy(m->h_last, res, sizeof(float) * hc * n);
    }
    m->n_past++;
    free(x); free(res); free(mixed); free(cur);
}

// ---------------------------------------------------------------- batched prompt processing
//
// Same math as hq_forward, but each weight matrix is applied to all nt tokens of the chunk at once,
// so a weight row is read once per chunk instead of once per token. The recurrent parts (DeltaNet
// state, conv state, attention over the cache, n-gram history) still run token by token.

// Y[t][r] = W row r . X[t] for t < nt (X rows n_in, Y rows n_out)
#if defined(__aarch64__)
#include <arm_neon.h>
static float dot_f32(const float *a, const float *b, int n) {
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    float s = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
    for (; i < n; i++) s += a[i] * b[i];
    return s;
}
#else
static float dot_f32(const float *a, const float *b, int n) { return dotf(a, b, n); }
#endif

// Several tokens: decode each weight row once to fp32 and dot it with every token (fp32 activations).
// Not bit-identical to the per-token path, which quantizes activations for ggml's integer kernels.
static void mm_rows_f32(int type, const uint8_t *base, const float *X, float *Y, int n_in, int n_out, int nt) {
    size_t rb = hq_row_bytes(type, n_in);
    // token blocks small enough that their activations stay in L2 while all rows go by
    int tb = (int) (256 * 1024 / ((size_t) n_in * sizeof(float)));
    if (tb < 4) tb = 4;
#pragma omp parallel
    {
        float *buf = aligned_alloc(64, ((size_t) n_in * sizeof(float) + 63) / 64 * 64);
        for (int t0 = 0; t0 < nt; t0 += tb) {
            int t1 = t0 + tb < nt ? t0 + tb : nt;
#pragma omp for schedule(runtime)
            for (int r = 0; r < n_out; r++) {
                hq_dequant_row(type, base + (size_t) r * rb, buf, n_in);
                for (int t = t0; t < t1; t++) Y[(size_t) t * n_out + r] = dot_f32(buf, X + (size_t) t * n_in, n_in);
            }
        }
        free(buf);
    }
}

static void mm_raw(int type, const uint8_t *base, const float *X, float *Y, int n_in, int n_out, int nt) {
    static int f32mode = -1, f32min = 4;
    if (f32mode < 0) {  // on by default; HQ_PROMPT_F32=0 turns it off, a value > 1 sets the minimum tokens
        const char *e = getenv("HQ_PROMPT_F32");
        f32mode = !e || atoi(e) != 0;
        if (e && atoi(e) > 1) f32min = atoi(e);
    }
    // only formats whose ggml kernels spend their time decoding weights (IQ codebooks, BF16)
    int decode_heavy = type == HQ_IQ1_S || type == HQ_IQ1_M || type == HQ_IQ2_XXS || type == HQ_IQ2_XS ||
                       type == HQ_IQ2_S || type == HQ_IQ3_XXS || type == HQ_IQ3_S || type == HQ_BF16;
    if (f32mode && nt >= f32min && decode_heavy) {
        mm_rows_f32(type, base, X, Y, n_in, n_out, nt);
        return;
    }
#ifdef HQ_GGML_KERNELS
    static int pertoken = -1;
    if (pertoken < 0) pertoken = getenv("HQ_MM_PERTOKEN") != NULL;
    if (!hq_emulate_ggml && !pertoken) {
        size_t rb = hq_row_bytes(type, n_in);
        const struct ggml_type_traits_cpu *tt = ggml_get_type_traits_cpu((enum ggml_type) type);
        enum ggml_type vt = tt->vec_dot_type;
        size_t qrow = vt == GGML_TYPE_F32 ? sizeof(float) * n_in : ggml_row_size(vt, n_in);
        uint8_t *xq = vt == GGML_TYPE_F32 ? (uint8_t *) X : malloc(qrow * nt);
        if (vt != GGML_TYPE_F32)
            for (int t = 0; t < nt; t++) ggml_get_type_traits_cpu(vt)->from_float(X + (size_t) t * n_in, xq + t * qrow, n_in);
#pragma omp parallel for schedule(runtime)
        for (int r = 0; r < n_out; r++)
            for (int t = 0; t < nt; t++)
                tt->vec_dot(n_in, &Y[(size_t) t * n_out + r], 0, base + (size_t) r * rb, 0, xq + t * qrow, 0, 1);
        if (xq != (uint8_t *) X) free(xq);
        return;
    }
#endif
    for (int t = 0; t < nt; t++) matvec_raw(type, base, X + (size_t) t * n_in, Y + (size_t) t * n_out, n_in, n_out);
}

static void mm(const gguf_tensor *W, const float *X, float *Y, int nt) {
    int n_in = (int) W->ne[0], n_out = (int) W->ne[1];
    if (W->npu_kind >= 0) {
        if (hq_npu_matvec_multi(W, X, Y, nt) == 0) return;
        for (int t = 0; t < nt; t++) matvec(W, X + (size_t) t * n_in, Y + (size_t) t * n_out);
        return;
    }
    mm_raw(W->type, W->data, X, Y, n_in, n_out, nt);
}

static void hc_mix_b(const hq_model *m, const float *res, const gguf_tensor *w_norm, const gguf_tensor *w_down,
                     const gguf_tensor *w_up, float *mixed, float *inject, int nt) {
    const hq_hparams *hp = &m->hp;
    int n = hp->n_embd, hc = hp->hc, lr = hp->hc_lr, hd = hc * n, n_down = (int) w_down->ne[1];
    float *xn = malloc(sizeof(float) * hd * nt), *lo = malloc(sizeof(float) * n_down * nt);
    float *lo2 = malloc(sizeof(float) * lr * nt), *gate = malloc(sizeof(float) * hd * nt);
    const float *wn = f32(w_norm);
    for (int t = 0; t < nt; t++)
        for (int s = 0; s < hc; s++) rmsnorm(xn + (size_t) t * hd + s * n, res + (size_t) t * hd + s * n, wn + s * n, n, hp->eps);
    mm(w_down, xn, lo, nt);
    for (int t = 0; t < nt; t++) {
        float *l = lo + (size_t) t * n_down;
        for (int i = 0; i < n_down; i++) l[i] *= 1.0f / hc;
        if (inject) for (int s = 0; s < hc; s++) inject[t * hc + s] = l[lr + s];
        for (int i = 0; i < lr; i++) lo2[(size_t) t * lr + i] = siluf(l[i]);
    }
    mm(w_up, lo2, gate, nt);
#pragma omp parallel for schedule(static)
    for (int ti = 0; ti < nt * n; ti++) {
        int t = ti / n, i = ti % n;
        float acc = 0;
        for (int s = 0; s < hc; s++) acc += xn[(size_t) t * hd + s * n + i] * sigmoidf(gate[(size_t) t * hd + s * n + i]);
        mixed[(size_t) t * n + i] = acc / hc;
    }
    free(xn); free(lo); free(lo2); free(gate);
}

// MoE for nt tokens: route every token, then run each distinct expert once over the tokens that chose it
static void moe_ffn_b(hq_model *m, int il, const float *X, float *OUT, int nt) {
    const hq_hparams *hp = &m->hp;
    const hq_layer *L = &m->L[il];
    int n = hp->n_embd, E = hp->n_expert, K = hp->n_expert_used, F = hp->n_ff_exp, Fs = hp->n_ff_shexp;
    float *logits = malloc(sizeof(float) * E * nt);
    mm_raw(HQ_F32, (const uint8_t *) f32(L->gate_inp), X, logits, n, E, nt);
    int *sel = malloc(sizeof(int) * K * nt);
    float *wsel = malloc(sizeof(float) * K * nt);
    for (int t = 0; t < nt; t++) {
        float *lg = logits + (size_t) t * E, mx = -INFINITY, sum = 0, wsum = 0;
        for (int e = 0; e < E; e++) if (lg[e] > mx) mx = lg[e];
        for (int e = 0; e < E; e++) { lg[e] = expf(lg[e] - mx); sum += lg[e]; }
        for (int e = 0; e < E; e++) lg[e] /= sum;
        unsigned char used[1024] = {0};
        for (int k = 0; k < K; k++) {
            int best = -1;
            for (int e = 0; e < E; e++) if (!used[e] && (best < 0 || lg[e] > lg[best])) best = e;
            used[best] = 1;
            sel[t * K + k] = best;
            wsel[t * K + k] = lg[best];
            wsum += lg[best];
        }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        for (int k = 0; k < K; k++) wsel[t * K + k] /= wsum;
        if (m->on_route) m->on_route(m->route_user, il, sel + t * K, K);
    }
    memset(OUT, 0, sizeof(float) * n * nt);
    // distinct experts and their tokens
    int *order = malloc(sizeof(int) * E), n_e = 0;
    int *cnt = calloc(E, sizeof(int));
    for (int i = 0; i < K * nt; i++) if (cnt[sel[i]]++ == 0) order[n_e++] = sel[i];
    if (pair_pass) { hq_mtp_pair_exp += n_e; hq_mtp_pair_layers++; }
    // with a slot arena (GPU build) a layer holds a fixed number of experts: request them in a rolling
    // window of half the slots, so units that are done can be evicted for the next ones
    int win = n_e;
    if (m->ec) {
        int slots = ec_arena_slots(m->ec);
        if (slots > 0 && win > slots / 2) win = slots / 2;
        ec_prefetch(m->ec, il, order, win);
    }
    float *Xe = malloc(sizeof(float) * n * nt), *G = malloc(sizeof(float) * F * nt), *U = malloc(sizeof(float) * F * nt);
    float *Ye = malloc(sizeof(float) * n * nt);
    int *tok = malloc(sizeof(int) * nt), *slot = malloc(sizeof(int) * nt);
    float *Yall = malloc(sizeof(float) * n * K * nt);  // per (token, k) outputs, summed in routing order at the end
    size_t rbg = hq_row_bytes(L->gate_exps->type, n), rbu = hq_row_bytes(L->up_exps->type, n), rbd = hq_row_bytes(L->down_exps->type, F);
    for (int oi = 0; oi < n_e; oi++) {
        int e = order[oi], ne = 0;
        if (m->ec && oi + win < n_e) ec_prefetch(m->ec, il, &order[oi + win], 1);
        for (int t = 0; t < nt; t++)
            for (int k = 0; k < K; k++)
                if (sel[t * K + k] == e) { tok[ne] = t; slot[ne] = k; memcpy(Xe + (size_t) ne * n, X + (size_t) t * n, sizeof(float) * n); ne++; }
        const uint8_t *pg, *pu, *pd;
        if (m->ec) ec_acquire(m->ec, il, e, &pg, &pu, &pd);
        else {
            pg = L->gate_exps->data + (size_t) e * F * rbg;
            pu = L->up_exps->data + (size_t) e * F * rbu;
            pd = L->down_exps->data + (size_t) e * n * rbd;
        }
        mm_raw(L->gate_exps->type, pg, Xe, G, n, F, ne);
        mm_raw(L->up_exps->type, pu, Xe, U, n, F, ne);
        for (int i = 0; i < F * ne; i++) G[i] = siluf(G[i]) * U[i];
        mm_raw(L->down_exps->type, pd, G, Ye, F, n, ne);
        if (m->ec) ec_release(m->ec, il, e);
        for (int j = 0; j < ne; j++) memcpy(Yall + ((size_t) tok[j] * K + slot[j]) * n, Ye + (size_t) j * n, sizeof(float) * n);
    }
    // same summation order as the per-token path, so both give bit-identical results
    for (int t = 0; t < nt; t++)
        for (int k = 0; k < K; k++)
            for (int i = 0; i < n; i++) OUT[(size_t) t * n + i] += wsel[t * K + k] * Yall[((size_t) t * K + k) * n + i];
    // shared expert
    float *Gs = malloc(sizeof(float) * Fs * nt), *Us = malloc(sizeof(float) * Fs * nt);
    mm(L->gate_shexp, X, Gs, nt);
    mm(L->up_shexp, X, Us, nt);
    for (int i = 0; i < Fs * nt; i++) Gs[i] = siluf(Gs[i]) * Us[i];
    mm(L->down_shexp, Gs, Ye, nt);
    for (int t = 0; t < nt; t++) {
        float sg = sigmoidf(dotf(f32(L->gate_inp_shexp), X + (size_t) t * n, n));
        for (int i = 0; i < n; i++) OUT[(size_t) t * n + i] += sg * Ye[(size_t) t * n + i];
    }
    free(logits); free(sel); free(wsel); free(order); free(cnt); free(Xe); free(G); free(U); free(Ye);
    free(tok); free(slot); free(Yall); free(Gs); free(Us);
}

// pair = 0: prompt chunk (logits of the last token in m->logits).
// pair = 1 (MTP draft + verify, nt = 2): the last token is a draft whose state changes can be undone
// (see hq_forward_pair); logits and trunk residuals of both tokens go to m->pair_logits / m->pair_h.
static void forward_chunk(hq_model *m, const int32_t *tokens, int nt, int pair) {
    const hq_hparams *hp = &m->hp;
    int n = hp->n_embd, hc = hp->hc, hd = hc * n, base = m->n_past;
    if (base + nt > m->n_ctx) {
        fprintf(stderr, "context full (%d)\n", m->n_ctx);
        exit(1);
    }
    for (int t = 0; t < nt; t++) m->tokens[base + t] = tokens[t];
    float *res = malloc(sizeof(float) * hd * nt), *mixed = malloc(sizeof(float) * n * nt), *cur = malloc(sizeof(float) * n * nt);
    float *inject = malloc(sizeof(float) * hc * nt);
    for (int t = 0; t < nt; t++) {
        float *x = res + (size_t) t * hd;
        hq_dequant_row(m->tok_embd->type, m->tok_embd->data + (size_t) tokens[t] * hq_row_bytes(m->tok_embd->type, n), x, n);
        for (int s = 1; s < hc; s++) memcpy(x + s * n, x, sizeof(float) * n);
    }
    int S = hp->ssm_state, val_dim = S * hp->ssm_vheads, conv_ch = 2 * S * hp->ssm_groups + val_dim;
    int H = hp->n_head, D = hp->head_dim;
    size_t kv_row = (size_t) hp->n_head_kv * D;
    for (int il = 0; il < hp->n_layer; il++) {
        const hq_layer *L = &m->L[il];
        PROF_START();
        if (il == hp->ple_layer) {
            for (int t = 0; t < nt; t++) {
                m->n_past = base + t;
                if (pair && t == nt - 1)  // n-gram conv history as it is before the draft token
                    memcpy(m->ple_snap, m->ple_hist, sizeof(float) * (hp->ple_conv_k - 1) * hp->ple_ngram * hd);
                ple_block(m, il, res + (size_t) t * hd, tokens[t]);
            }
            PROF_ADD(5);
        }
        hc_mix_b(m, res, L->hc_attn_norm, L->hc_attn_down_inject, L->hc_attn_up, mixed, inject, nt);
        PROF_ADD(0);
        if (hp->is_recr[il]) {
            float *qkvz = malloc(sizeof(float) * (conv_ch + val_dim) * nt), *ba = malloc(sizeof(float) * L->ssm_beta_alpha->ne[1] * nt);
            float *o = malloc(sizeof(float) * val_dim * nt);
            double tp = prof_now();
            mm(L->qkvz, mixed, qkvz, nt);
            mm(L->ssm_beta_alpha, mixed, ba, nt);
            hq_prof_dn[0] += prof_now() - tp;
            for (int t = 0; t < nt; t++) {
                int draft = pair && t == nt - 1;
                if (draft) {  // conv state as it is before the draft token
                    size_t cb = sizeof(float) * (hp->ssm_conv - 1) * conv_ch, at = (size_t) m->recr_slot[il] * (hp->ssm_conv - 1) * conv_ch;
                    memcpy(m->conv_snap + at, m->conv_state + at, cb);
                }
                deltanet_core(m, il, qkvz + (size_t) t * (conv_ch + val_dim), ba + (size_t) t * L->ssm_beta_alpha->ne[1], o + (size_t) t * val_dim, draft);
            }
            tp = prof_now();
            mm(L->ssm_out, o, cur, nt);
            hq_prof_dn[3] += prof_now() - tp;
            free(qkvz); free(ba); free(o);
            PROF_ADD(1);
        } else {
            int slot = m->attn_slot[il];
            float *qf = malloc(sizeof(float) * H * D * 2 * nt), *att = malloc(sizeof(float) * H * D * nt);
            float *kk = malloc(sizeof(float) * kv_row * nt), *vv = malloc(sizeof(float) * kv_row * nt);
            double tp = prof_now();
            mm(L->wq, mixed, qf, nt);
            mm(L->wk, mixed, kk, nt);
            mm(L->wv, mixed, vv, nt);
            double tc = prof_now();
            hq_prof_att[0] += tc - tp;
            (void) slot;
            attention_chunk(m, il, qf, kk, vv, mixed, base, nt, att);
            double tw = prof_now();
            hq_prof_att[1] += tw - tc;
            mm(L->wo, att, cur, nt);
            hq_prof_att[0] += prof_now() - tw;
            free(qf); free(att); free(kk); free(vv);
            PROF_ADD(2);
        }
        for (int t = 0; t < nt; t++) hc_combine(m, res + (size_t) t * hd, cur + (size_t) t * n, inject + t * hc);
        hc_mix_b(m, res, L->hc_ffn_norm, L->hc_ffn_down_inject, L->hc_ffn_up, mixed, inject, nt);
        PROF_ADD(0);
        static int moe_pt = -1;
        if (moe_pt < 0) moe_pt = getenv("HQ_MOE_PERTOKEN") != NULL;
        if (moe_pt) for (int t = 0; t < nt; t++) moe_ffn(m, il, mixed + (size_t) t * n, cur + (size_t) t * n);
        else moe_ffn_b(m, il, mixed, cur, nt);
        PROF_ADD(4);
        for (int t = 0; t < nt; t++) hc_combine(m, res + (size_t) t * hd, cur + (size_t) t * n, inject + t * hc);
    }
    PROF_START();
    if (pair) {
        // logits of both tokens: the output matrix is read once for the two columns
        hc_mix_b(m, res, m->hc_head_norm, m->hc_head_down, m->hc_head_up, mixed, NULL, nt);
        mm(m->output, mixed, m->pair_logits, nt);
        memcpy(m->pair_h, res, sizeof(float) * hd * nt);
        PROF_ADD(6);
        m->n_past = base + nt;
        free(res); free(mixed); free(cur); free(inject);
        return;
    }
    // logits of the last token only
    float *last = res + (size_t) (nt - 1) * hd;
    hc_mix(m, last, m->hc_head_norm, m->hc_head_down, m->hc_head_up, mixed, NULL, -1, "hc_head");
    matvec(m->output, mixed, m->logits);
    PROF_ADD(6);
    if (m->mtp) {  // the MTP block's KV cache follows every committed position
        mtp_fill(m, tokens, nt, base, m->h_last, res);
        memcpy(m->h_last, last, sizeof(float) * hd);
    }
    m->n_past = base + nt;
    free(res); free(mixed); free(cur); free(inject);
}

void hq_forward_batch(hq_model *m, const int32_t *tokens, int nt) {
    if (nt <= 1) { if (nt == 1) hq_forward(m, tokens[0]); return; }
    forward_chunk(m, tokens, nt, 0);
}

// ---------------------------------------------------------------- MTP draft head (two tokens per pass)
//
// As llama.cpp's qwen4exp MTP graph and its draft-mtp driver: the MTP block is one more attention block
// (blk.<n_layer>) with its own KV cache. At position p its input is, per hyper-connection stream s,
//   eh_proj [ enorm(embed(x_p)) ; hnorm(h_{p-1})[s] ]
// where h_{p-1} is the trunk's hc-wide residual after the last layer at the previous position (zeros at
// position 0); hnorm is one RMS norm over all hc*n_embd values. The block (attention over its own cache
// at positions 0..p, MoE FFN) is followed by its own head mixer and the shared output matrix; the logits
// predict x_{p+1}. Its KV cache needs an entry at EVERY committed position (prompt included), which only
// takes the input projection, the attention mixer and the k/v projections (mtp_fill).

// RES [nt][hc][n_embd] = eh_proj inputs of positions with tokens[t] and the residual of the position before
// (h_first for t = 0, h_rest + (t-1)*hd after that)
static void mtp_embed(hq_model *m, const int32_t *tokens, int nt, const float *h_first, const float *h_rest, float *RES) {
    const hq_hparams *hp = &m->hp;
    int n = hp->n_embd, hc = hp->hc, hd = hc * n;
    float *in = malloc(sizeof(float) * 2 * n * hc * nt), *e = malloc(sizeof(float) * n), *hn = malloc(sizeof(float) * hd);
    const float *we = f32(m->mtp_enorm), *wh = f32(m->mtp_hnorm);
    for (int t = 0; t < nt; t++) {
        hq_dequant_row(m->tok_embd->type, m->tok_embd->data + (size_t) tokens[t] * hq_row_bytes(m->tok_embd->type, n), e, n);
        rmsnorm(e, e, we, n, hp->eps);
        rmsnorm(hn, t == 0 ? h_first : h_rest + (size_t) (t - 1) * hd, wh, hd, hp->eps);
        for (int s = 0; s < hc; s++) {
            float *row = in + ((size_t) t * hc + s) * 2 * n;
            memcpy(row, e, sizeof(float) * n);
            memcpy(row + n, hn + s * n, sizeof(float) * n);
        }
    }
    mm(m->mtp_eh_proj, in, RES, nt * hc);
    free(in); free(e); free(hn);
}

// KV-only pass of the MTP block for nt committed positions pos0.. (tokens[t] with the previous position's residual)
static void mtp_fill(hq_model *m, const int32_t *tokens, int nt, int pos0, const float *h_first, const float *h_rest) {
    const hq_hparams *hp = &m->hp;
    int il = hp->n_layer, n = hp->n_embd, hd = hp->hc * n;
    const hq_layer *L = &m->L[il];
    size_t kv_row = (size_t) hp->n_head_kv * hp->head_dim;
    double t0 = prof_now();
    float *res = malloc(sizeof(float) * hd * nt), *mixed = malloc(sizeof(float) * n * nt);
    float *kk = malloc(sizeof(float) * kv_row * nt), *vv = malloc(sizeof(float) * kv_row * nt);
    mtp_embed(m, tokens, nt, h_first, h_rest, res);
    hc_mix_b(m, res, L->hc_attn_norm, L->hc_attn_down_inject, L->hc_attn_up, mixed, NULL, nt);
    mm(L->wk, mixed, kk, nt);
    mm(L->wv, mixed, vv, nt);
    for (int t = 0; t < nt; t++) {
        kv_put(m, il, pos0 + t, kk + (size_t) t * kv_row, vv + (size_t) t * kv_row);
        qsa_update(m, il, mixed + (size_t) t * n, pos0 + t);
    }
    free(res); free(mixed); free(kk); free(vv);
    hq_mtp_fill_s += prof_now() - t0;
}

int32_t hq_mtp_draft(hq_model *m, int32_t token) {
    const hq_hparams *hp = &m->hp;
    if (!m->mtp) return -1;
    int il = hp->n_layer, n = hp->n_embd, hd = hp->hc * n;
    const hq_layer *L = &m->L[il];
    if (m->n_past >= m->n_ctx) { fprintf(stderr, "context full (%d)\n", m->n_ctx); exit(1); }
    // the block reuses the trunk's layer code: keep its time, dumps and routing log out of the trunk's
    double t0 = prof_now(), prof[8], prof_dn[4], prof_hc[4];
    memcpy(prof, hq_prof, sizeof(prof)); memcpy(prof_dn, hq_prof_dn, sizeof(prof_dn)); memcpy(prof_hc, hq_prof_hc, sizeof(prof_hc));
    void (*dump)(const char *, int, const float *, int) = hq_dump;
    void (*on_route)(void *, int, const int *, int) = m->on_route;
    hq_dump = NULL;
    m->on_route = NULL;

    float *res = malloc(sizeof(float) * hd), *mixed = malloc(sizeof(float) * n), *cur = malloc(sizeof(float) * n);
    float inject[16];
    mtp_embed(m, &token, 1, m->h_last, NULL, res);
    hc_mix(m, res, L->hc_attn_norm, L->hc_attn_down_inject, L->hc_attn_up, mixed, inject, il, "hc_attn");
    attention(m, il, mixed, cur);  // position n_past; stores this position's k, v in the block's cache
    hc_combine(m, res, cur, inject);
    hc_mix(m, res, L->hc_ffn_norm, L->hc_ffn_down_inject, L->hc_ffn_up, mixed, inject, il, "hc_ffn");
    moe_ffn(m, il, mixed, cur);
    hc_combine(m, res, cur, inject);
    hc_mix(m, res, m->mtp_head_norm, m->mtp_head_down, m->mtp_head_up, mixed, NULL, -1, "hc_head");
    matvec(m->output, mixed, m->mtp_logits);
    free(res); free(mixed); free(cur);

    hq_dump = dump;
    m->on_route = on_route;
    memcpy(hq_prof, prof, sizeof(prof)); memcpy(hq_prof_dn, prof_dn, sizeof(prof_dn)); memcpy(hq_prof_hc, prof_hc, sizeof(prof_hc));
    hq_mtp_draft_s += prof_now() - t0;
    int best = 0;
    for (int v = 1; v < hp->n_vocab; v++) if (m->mtp_logits[v] > m->mtp_logits[best]) best = v;
    return best;
}

// Rollback design: of everything the draft token (second position) touches,
//  - attention KV cells, QSA indexer keys and tokens[] at its position are simply overwritten when that
//    position is processed again (nothing reads them before: readers stop at n_past);
//  - the DeltaNet recurrent state (2.1 MB x 30 layers) is never copied: the draft token reads the live
//    rows and writes its updated rows to the spare buffer ssm_alt; accept = swap the two pointers,
//    reject = nothing;
//  - the DeltaNet conv state (3 inputs per layer) and the n-gram conv history are snapshotted just before
//    the draft token and copied back on reject (a few MB);
//  - the MTP block's own cache is only ever written from committed (residual, token) pairs.
int hq_forward_pair(hq_model *m, int32_t token, int32_t draft) {
    const hq_hparams *hp = &m->hp;
    int V = hp->n_vocab, hd = hp->hc * hp->n_embd, base = m->n_past;
    if (!m->mtp) { hq_forward(m, token); return 0; }
    int32_t t2[2] = {token, draft};
    pair_pass = 1;
    forward_chunk(m, t2, 2, 1);
    pair_pass = 0;
    hq_mtp_passes++;
    int best = 0;
    for (int v = 1; v < V; v++) if (m->pair_logits[v] > m->pair_logits[best]) best = v;
    if (best == draft) {
        // keep both: the draft token's DeltaNet updates become the live state
        float *t = m->ssm_state; m->ssm_state = m->ssm_alt; m->ssm_alt = t;
        mtp_fill(m, &draft, 1, base + 1, m->pair_h, NULL);  // the MTP cache entry of the draft's position
        memcpy(m->logits, m->pair_logits + V, sizeof(float) * V);
        memcpy(m->h_last, m->pair_h + hd, sizeof(float) * hd);
        hq_mtp_accepted++;
        return 1;
    }
    // undo the draft token
    int n_recr = 0;
    for (int il = 0; il < hp->n_layer; il++) n_recr += hp->is_recr[il];
    int conv_ch = 2 * hp->ssm_groups * hp->ssm_state + hp->ssm_vheads * hp->ssm_state;
    memcpy(m->conv_state, m->conv_snap, sizeof(float) * n_recr * (hp->ssm_conv - 1) * conv_ch);
    if (m->ple_hist) memcpy(m->ple_hist, m->ple_snap, sizeof(float) * (hp->ple_conv_k - 1) * hp->ple_ngram * hd);
    m->n_past = base + 1;
    memcpy(m->logits, m->pair_logits, sizeof(float) * V);
    memcpy(m->h_last, m->pair_h, sizeof(float) * hd);
    return 0;
}
