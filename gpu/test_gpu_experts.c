// Correctness and speed test of the Vulkan expert kernels against the CPU reference dequantizer.
//   test_gpu_experts [model.gguf] [arena_MB]
//       per-format single products and full 8-expert calls vs the CPU reference; exit code 2 on a mismatch
//   test_gpu_experts model arena_MB stress [layer]
//       latency distribution of 8-expert calls: back to back, with 2 ms gaps, with 100 ms gaps
//   test_gpu_experts model arena_MB stress layer gap_us [calls]
//       one cadence only. HQ_BUSYGAP=1: busy-wait in the gap instead of sleeping (CPU stays at speed, as in
//       the engine); HQ_KICK=us (with HQ_BUSYGAP): call hq_vk_kick() that long before each call
//   test_gpu_experts model arena_MB stress -rows
//       4000 single products of `rows` rows back to back (dispatch overhead / stall hunting)
//   test_gpu_experts model chunk_MB arenas count
//       allocates `count` arenas of chunk_MB and checks a product on the last bytes of each
// Time it with the screen on: with the display off (device dozing) the Adreno driver stalls for ~250 ms
// every few hundred calls and takes ~10 ms to wake up after short idle periods.
// build: tools/build_gpu.sh
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gguf.h"
#include "hq_vk.h"
#include "quants.h"

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static float frand(void) {  // roughly normal, unit variance
    float s = 0;
    for (int i = 0; i < 4; i++) {
        rng_s ^= rng_s << 13;
        rng_s ^= rng_s >> 7;
        rng_s ^= rng_s << 17;
        s += (float) ((rng_s >> 40) * (1.0 / 16777216.0)) - 0.5f;
    }
    return s * 1.7320508f;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *) a, y = *(const double *) b;
    return x < y ? -1 : x > y;
}

// arena bump allocator that hands out slices from the top down (so tests run at high addresses)
static uint8_t *g_arena;
static uint64_t g_arena_addr;
static size_t g_arena_top;

static uint64_t put(const uint8_t *src, size_t n, size_t align, size_t skew) {
    size_t off = ((g_arena_top - n - skew) & ~(align - 1)) + skew;  // address == skew (mod align)
    if (off + n > g_arena_top) off -= align;
    g_arena_top = off;
    memcpy(g_arena + off, src, n);
    return g_arena_addr + off;
}

// y[rows] = W x with double accumulation
static void cpu_matvec(int type, const uint8_t *w, int rows, int cols, const double *x, double *y) {
    float *row = malloc(sizeof(float) * cols);
    size_t rb = hq_row_bytes(type, cols);
    for (int r = 0; r < rows; r++) {
        hq_dequant_row(type, w + r * rb, row, cols);
        double s = 0;
        for (int c = 0; c < cols; c++) s += (double) row[c] * x[c];
        y[r] = s;
    }
    free(row);
}

static double rel_err(const float *a, const double *ref, int n) {
    double num = 0, den = 0;
    for (int i = 0; i < n; i++) {
        num += (a[i] - ref[i]) * (a[i] - ref[i]);
        den += ref[i] * ref[i];
    }
    return sqrt(num / (den > 0 ? den : 1));
}

typedef struct { const char *tensor; int expert; } fmt_case;

static int gpu_mhz(void) {  // current GPU clock (devfreq), -1 if unreadable
    long v = -1;
    FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq", "r");
    if (f) {
        if (fscanf(f, "%ld", &v) != 1) v = -1;
        fclose(f);
    }
    return v < 0 ? -1 : (int) (v / 1000000);
}

static long read_reset_count(void) {
    long v = -1;
    FILE *f = fopen("/sys/class/kgsl/kgsl-3d0/reset_count", "r");
    if (f) {
        if (fscanf(f, "%ld", &v) != 1) v = -1;
        fclose(f);
    }
    return v;
}

// tail latency: `calls` full 8-expert calls of layer L with `gap_us` of sleep between them
static int stress(gguf_ctx *g, int L, int calls, int gap_us, int spin) {
    static const int ids[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    const gguf_tensor *tg = gguf_tensorf(g, "blk.%d.ffn_gate_exps.weight", L), *tu = gguf_tensorf(g, "blk.%d.ffn_up_exps.weight", L),
                      *td = gguf_tensorf(g, "blk.%d.ffn_down_exps.weight", L);
    if (!tg || !tu || !td) return 1;
    int n_in = (int) tg->ne[0], n_mid = (int) tg->ne[1], n_out = (int) td->ne[1];
    size_t bg = hq_row_bytes(tg->type, n_in) * n_mid, bu = hq_row_bytes(tu->type, n_in) * n_mid, bd = hq_row_bytes(td->type, n_mid) * n_out;
    hq_vk_expert ex[8];
    size_t save_top = g_arena_top;
    for (int e = 0; e < 8; e++)
        ex[e] = (hq_vk_expert){put(tg->data + bg * ids[e], bg, 4, 0), put(tu->data + bu * ids[e], bu, 4, 0), put(td->data + bd * ids[e], bd, 4, 0),
                               tg->type, tu->type, td->type, 0.125f};
    static float x[HQ_VK_MAX_IN], y[HQ_VK_MAX_IN];
    for (int i = 0; i < n_in; i++) x[i] = frand();
    double *ts = malloc(sizeof(double) * calls), *tsub = malloc(sizeof(double) * calls);
    int slow = 0;
    long rc0 = read_reset_count();
    hq_vk_set_spin(spin);
    for (int r = 0; r < calls; r++) {
        if (gap_us) {
            if (getenv("HQ_BUSYGAP")) {  // keep the CPU core hot, as in the engine
                double te = now() + gap_us * 1e-6;
                double tk = getenv("HQ_KICK") ? te - atoi(getenv("HQ_KICK")) * 1e-6 : 1e300;  // wake the GPU this long before the call
                while (now() < te) {
                    if (now() >= tk) {
                        hq_vk_kick();
                        tk = 1e300;
                    }
                }
            } else {
                struct timespec sl = {0, gap_us * 1000L};
                nanosleep(&sl, NULL);
            }
        }
        double ta = now();
        if (hq_vk_experts_submit(ex, 8, x, n_in, n_mid, n_out)) return 1;
        double tb = now();
        if (hq_vk_experts_wait(y)) return 1;
        ts[r] = now() - ta;
        tsub[r] = tb - ta;
        if (ts[r] > 5e-3 && slow++ < 8) printf("  slow call %d: submit %.0f us, total %.0f us\n", r, (tb - ta) * 1e6, ts[r] * 1e6);
    }
    hq_vk_set_spin(0);
    long rc1 = read_reset_count();
    qsort(ts, calls, sizeof(double), cmp_d);
    qsort(tsub, calls, sizeof(double), cmp_d);
    printf("stress layer %d, %d calls, gap %d us, %s: best %.0f, median %.0f, p90 %.0f, p99 %.0f, max %.0f us (submit alone: median %.0f us); "
           "%d calls > 5 ms; kgsl reset_count +%ld\n",
           L, calls, gap_us, spin ? "spin" : "blocking", ts[0] * 1e6, ts[calls / 2] * 1e6, ts[calls * 9 / 10] * 1e6, ts[calls * 99 / 100] * 1e6,
           ts[calls - 1] * 1e6, tsub[calls / 2] * 1e6, slow, rc1 - rc0);
    free(ts);
    free(tsub);
    g_arena_top = save_top;
    return 0;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : "/data/local/tmp/hexqwen/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    size_t arena_mb = argc > 2 ? (size_t) atoll(argv[2]) : 512;

    double t0 = now();
    if (hq_vk_init()) return 1;
    printf("hq_vk_init: %.0f ms, hq_vk_arena_max = %.0f MB\n", (now() - t0) * 1e3, hq_vk_arena_max() / 1048576.0);

    if (argc > 3 && !strcmp(argv[3], "arenas")) {  // test_gpu_experts model chunk_MB arenas count: several chunks, a product at the top of each
        int count = argc > 4 ? atoi(argv[4]) : 2;
        gguf_ctx *gg = gguf_open(model);
        if (!gg) return 1;
        const gguf_tensor *t = gguf_find_tensor(gg, "blk.3.ffn_down_exps.weight");
        if (!t) return 1;
        int cols = (int) t->ne[0], rows = (int) t->ne[1];
        size_t nb = hq_row_bytes(t->type, cols) * rows;
        static float x[HQ_VK_MAX_IN], y[HQ_VK_MAX_IN];
        static double xd2[HQ_VK_MAX_IN], yd2[HQ_VK_MAX_IN];
        for (int i = 0; i < cols; i++) xd2[i] = x[i] = frand();
        for (int c = 0; c < count; c++) {
            double ta = now();
            uint64_t da;
            uint8_t *hp = hq_vk_alloc_arena(arena_mb << 20, &da);
            if (!hp) {
                printf("arena %d of %zu MB: FAILED\n", c, arena_mb);
                break;
            }
            double tb = now();
            size_t off = ((arena_mb << 20) - nb) & ~(size_t) 3;  // the last bytes of the chunk
            memcpy(hp + off, t->data + nb * (size_t) (c + 1), nb);
            cpu_matvec(t->type, t->data + nb * (size_t) (c + 1), rows, cols, xd2, yd2);
            if (hq_vk_matvec(da + off, t->type, rows, cols, x, y)) return 1;
            printf("arena %d: %zu MB, host %p, device 0x%llx..0x%llx, alloc %.0f ms, matvec at the top: rel err %.2e\n", c, arena_mb, (void *) hp,
                   (unsigned long long) da, (unsigned long long) (da + (arena_mb << 20)), (tb - ta) * 1e3, rel_err(y, yd2, rows));
        }
        gguf_close(gg);
        hq_vk_shutdown();
        return 0;
    }

    t0 = now();
    size_t arena_bytes = arena_mb << 20;
    g_arena = hq_vk_alloc_arena(arena_bytes, &g_arena_addr);
    if (!g_arena) {
        fprintf(stderr, "arena of %zu MB failed\n", arena_mb);
        return 1;
    }
    g_arena_top = arena_bytes;
    printf("arena: %zu MB at host %p, device address 0x%llx (%.1f ms)\n", arena_mb, (void *) g_arena, (unsigned long long) g_arena_addr,
           (now() - t0) * 1e3);

    gguf_ctx *g = gguf_open(model);
    if (!g) return 1;

    if (argc > 3 && !strcmp(argv[3], "sweep")) {  // test_gpu_experts model arena_MB sweep: spin-polled medians over shapes / expert counts
        static const char *names[] = {"blk.28.ffn_gate_exps.weight", "blk.4.ffn_down_exps.weight", "blk.3.ffn_gate_exps.weight", "blk.3.ffn_down_exps.weight", "blk.1.ffn_gate_exps.weight"};
        static float x[HQ_VK_MAX_IN], y[HQ_VK_MAX_IN];
        for (int i = 0; i < HQ_VK_MAX_IN; i++) x[i] = frand();
        hq_vk_set_spin(1);
        int only = argc > 4 ? atoi(argv[4]) : -1;  // sweep L: only the 4- and 8-expert calls of layer L
        for (int c = 0; c < 5 && only < 0; c++) {
            const gguf_tensor *t = gguf_find_tensor(g, names[c]);
            int cols = (int) t->ne[0], rows = (int) t->ne[1];
            size_t rb = hq_row_bytes(t->type, cols);
            uint64_t a = put(t->data, rb * rows * 4, 16, 4);  // 4 experts' worth: rows can go to 4x
            printf("%s %s %dx%d  rows sweep:", hq_type_name(t->type), names[c], rows, cols);
            for (int rr = rows / 8; rr <= rows * 4; rr *= 2) {
                double ts[41];
                for (int r = 0; r < 41; r++) { double t1 = now(); hq_vk_matvec(a, t->type, rr, cols, x, y); ts[r] = now() - t1; }
                qsort(ts, 41, sizeof(double), cmp_d);
                printf(" %d:%.0f(%d)", rr, ts[20] * 1e6, gpu_mhz());
            }
            printf("\n");
        }
        for (int li = 0; li < 3; li++) {
            static const int Ls[3] = {3, 28, 1};
            int L = only >= 0 ? only : Ls[li];
            if (only >= 0 && li) break;
            const gguf_tensor *tg = gguf_tensorf(g, "blk.%d.ffn_gate_exps.weight", L), *tu = gguf_tensorf(g, "blk.%d.ffn_up_exps.weight", L),
                              *td = gguf_tensorf(g, "blk.%d.ffn_down_exps.weight", L);
            int n_in = (int) tg->ne[0], n_mid = (int) tg->ne[1], n_out = (int) td->ne[1];
            size_t bg = hq_row_bytes(tg->type, n_in) * n_mid, bu = hq_row_bytes(tu->type, n_in) * n_mid, bd = hq_row_bytes(td->type, n_mid) * n_out;
            hq_vk_expert ex[16];
            size_t save_top = g_arena_top;
            for (int e = 0; e < 16; e++)
                ex[e] = (hq_vk_expert){put(tg->data + bg * e, bg, 4, 0), put(tu->data + bu * e, bu, 4, 0), put(td->data + bd * e, bd, 4, 0), tg->type, tu->type, td->type, 0.1f};
            if (getenv("HQ_SAME")) for (int e = 1; e < 16; e++) ex[e] = ex[0];
            printf("layer %d experts sweep:", L);
            for (int n = only >= 0 ? 4 : 1; n <= (only >= 0 ? 8 : 16); n *= 2) {
                double ts[41];
                for (int r = 0; r < 41; r++) { double t1 = now(); hq_vk_experts_submit(ex, n, x, n_in, n_mid, n_out); hq_vk_experts_wait(y); ts[r] = now() - t1; }
                qsort(ts, 41, sizeof(double), cmp_d);
                printf(" %d:%.0f(%d)", n, ts[20] * 1e6, gpu_mhz());
            }
            printf("\n");
            g_arena_top = save_top;
        }
        return 0;
    }

    if (argc > 3 && !strcmp(argv[3], "stress")) {  // test_gpu_experts model arena_MB stress [layer]
        int L = argc > 4 ? atoi(argv[4]) : 3;
        if (L < 0) {  // tiny dispatches only: 1-row products back to back
            const gguf_tensor *t = gguf_find_tensor(g, "blk.3.ffn_gate_exps.weight");
            uint64_t a = put(t->data, hq_row_bytes(t->type, t->ne[0]) * 512, 16, 0);
            static float x1[HQ_VK_MAX_IN], y1[HQ_VK_MAX_IN];
            int rows = -L;
            long rc0 = read_reset_count();
            double tmax = 0, tstart = now();
            int slow = 0;
            for (int r = 0; r < 4000; r++) {
                double ta = now();
                hq_vk_matvec(a, t->type, rows, (int) t->ne[0], x1, y1);
                double d = now() - ta;
                if (d > tmax) tmax = d;
                if (d > 5e-3) { slow++; printf("  slow call %d: %.0f us\n", r, d * 1e6); }
            }
            printf("4000 x %d-row matvec: total %.0f ms, max %.0f us, %d slow, reset_count +%ld\n", rows, (now() - tstart) * 1e3, tmax * 1e6, slow,
                   read_reset_count() - rc0);
            return 0;
        }
        if (argc > 5) {  // ... stress layer gap_us [calls]: one cadence only
            int gap = atoi(argv[5]), calls = argc > 6 ? atoi(argv[6]) : 400;
            return stress(g, L, calls, gap, 1) || stress(g, L, calls, gap, 0);
        }
        int rc = stress(g, L, 500, 0, 0) || stress(g, L, 500, 0, 1) || stress(g, L, 300, 2000, 0) || stress(g, L, 300, 2000, 1) ||
                 stress(g, L, 50, 100000, 0);
        gguf_close(g);
        hq_vk_shutdown();
        return rc;
    }

    int n_bad = 0;
    float xf[HQ_VK_MAX_IN], yf[HQ_VK_MAX_IN];
    double xd[HQ_VK_MAX_IN];
    double *yd = malloc(sizeof(double) * HQ_VK_MAX_IN);

    // round-trip baseline: a one-row product
    {
        const gguf_tensor *t = gguf_find_tensor(g, "blk.3.ffn_gate_exps.weight");
        if (!t) { fprintf(stderr, "tensor missing\n"); return 1; }
        uint64_t a = put(t->data, hq_row_bytes(t->type, t->ne[0]), 16, 0);
        for (int i = 0; i < t->ne[0]; i++) xf[i] = frand();
        double ts[50];
        for (int spin = 0; spin < 2; spin++) {
            hq_vk_set_spin(spin);
            for (int r = 0; r < 55; r++) {
                double t1 = now();
                if (hq_vk_matvec(a, t->type, 1, (int) t->ne[0], xf, yf)) return 1;
                if (r >= 5) ts[r - 5] = now() - t1;
            }
            qsort(ts, 50, sizeof(double), cmp_d);
            printf("round-trip baseline (1-row dispatch, %s): best %.0f us, median %.0f us\n", spin ? "spin" : "blocking wait", ts[0] * 1e6,
                   ts[25] * 1e6);
        }
    }

    // single-matrix products, one real expert slice per format
    static const fmt_case cases[] = {
        {"blk.3.ffn_gate_exps.weight", 5},    // IQ2_XXS 512 x 2048
        {"blk.6.ffn_gate_exps.weight", 77},   // IQ2_XS
        {"blk.4.ffn_down_exps.weight", 200},  // IQ2_S 2048 x 512
        {"blk.28.ffn_gate_exps.weight", 31},  // IQ2_S 512 x 2048
        {"blk.26.ffn_down_exps.weight", 13},  // IQ3_XXS 2048 x 512
        {"blk.3.ffn_down_exps.weight", 255},  // IQ3_S 2048 x 512
        {"blk.20.ffn_gate_exps.weight", 100}, // IQ3_S 512 x 2048
        {"blk.1.ffn_gate_exps.weight", 0},    // IQ1_S
        {"blk.0.ffn_gate_exps.weight", 128},  // IQ1_M
    };
    printf("\n%-8s %-28s %4s %11s %9s %10s %9s %9s %9s\n", "format", "tensor", "exp", "rows x cols", "bytes", "rel err", "best us", "med us",
           "spin us");
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); c++) {
        const gguf_tensor *t = gguf_find_tensor(g, cases[c].tensor);
        if (!t) { fprintf(stderr, "tensor %s missing\n", cases[c].tensor); return 1; }
        int cols = (int) t->ne[0], rows = (int) t->ne[1];
        size_t nb = hq_row_bytes(t->type, cols) * rows;
        const uint8_t *src = t->data + nb * cases[c].expert;
        // address == 4 (mod 16): the minimum alignment the API promises to accept
        uint64_t a = put(src, nb, 16, 4);
        for (int i = 0; i < cols; i++) xd[i] = xf[i] = frand();
        cpu_matvec(t->type, src, rows, cols, xd, yd);
        double ts[30], tsp = 1e9;
        hq_vk_set_spin(0);
        for (int r = 0; r < 33; r++) {
            double t1 = now();
            if (hq_vk_matvec(a, t->type, rows, cols, xf, yf)) { fprintf(stderr, "hq_vk_matvec failed\n"); return 1; }
            if (r >= 3) ts[r - 3] = now() - t1;
        }
        double err = rel_err(yf, yd, rows);
        hq_vk_set_spin(1);
        for (int r = 0; r < 20; r++) {
            double t1 = now();
            hq_vk_matvec(a, t->type, rows, cols, xf, yf);
            double d = now() - t1;
            if (d < tsp) tsp = d;
        }
        hq_vk_set_spin(0);
        qsort(ts, 30, sizeof(double), cmp_d);
        char dims[32];
        snprintf(dims, sizeof(dims), "%dx%d", rows, cols);
        printf("%-8s %-28s %4d %11s %9zu %10.2e %9.0f %9.0f %9.0f%s\n", hq_type_name(t->type), cases[c].tensor, cases[c].expert, dims, nb, err,
               ts[0] * 1e6, ts[15] * 1e6, tsp * 1e6, err < 1e-5 ? "" : "  <-- MISMATCH");
        if (!(err < 1e-5)) n_bad++;
    }

    // full expert calls: 8 experts of one layer
    static const int layers[] = {3, 20, 1, 0, 26, 28, 6};
    static const int ids[8] = {3, 17, 42, 77, 101, 150, 200, 255};
    printf("\nfull call: y = sum_e w_e * down_e(silu(gate_e x) * (up_e x)), 8 experts {3,17,42,77,101,150,200,255}\n");
    printf("%-5s %-26s %8s %10s %9s %9s %9s %9s %12s %12s\n", "layer", "gate/up/down", "MB", "rel err", "best us", "med us", "spin best", "spin med",
           "20 calls us", "20 spin us");
    for (size_t li = 0; li < sizeof(layers) / sizeof(layers[0]); li++) {
        int L = layers[li];
        const gguf_tensor *tg = gguf_tensorf(g, "blk.%d.ffn_gate_exps.weight", L), *tu = gguf_tensorf(g, "blk.%d.ffn_up_exps.weight", L),
                          *td = gguf_tensorf(g, "blk.%d.ffn_down_exps.weight", L);
        if (!tg || !tu || !td) { fprintf(stderr, "layer %d tensors missing\n", L); return 1; }
        int n_in = (int) tg->ne[0], n_mid = (int) tg->ne[1], n_out = (int) td->ne[1];
        size_t bg = hq_row_bytes(tg->type, n_in) * n_mid, bu = hq_row_bytes(tu->type, n_in) * n_mid, bd = hq_row_bytes(td->type, n_mid) * n_out;
        hq_vk_expert ex[8];
        size_t save_top = g_arena_top;
        double wsum = 0;
        float wt[8];
        for (int e = 0; e < 8; e++) wsum += wt[e] = 0.2f + fabsf(frand());
        for (int e = 0; e < 8; e++) {
            ex[e].gate = put(tg->data + bg * ids[e], bg, 4, 0);
            ex[e].up = put(tu->data + bu * ids[e], bu, 4, 0);
            ex[e].down = put(td->data + bd * ids[e], bd, 4, 0);
            ex[e].type_gate = tg->type;
            ex[e].type_up = tu->type;
            ex[e].type_down = td->type;
            ex[e].weight = (float) (wt[e] / wsum);
        }
        for (int i = 0; i < n_in; i++) xd[i] = xf[i] = frand();
        // CPU reference in double
        double *gd = malloc(sizeof(double) * n_mid), *ud = malloc(sizeof(double) * n_mid), *od = malloc(sizeof(double) * n_out);
        for (int i = 0; i < n_out; i++) yd[i] = 0;
        for (int e = 0; e < 8; e++) {
            cpu_matvec(tg->type, tg->data + bg * ids[e], n_mid, n_in, xd, gd);
            cpu_matvec(tu->type, tu->data + bu * ids[e], n_mid, n_in, xd, ud);
            for (int i = 0; i < n_mid; i++) gd[i] = gd[i] / (1.0 + exp(-gd[i])) * ud[i];
            cpu_matvec(td->type, td->data + bd * ids[e], n_out, n_mid, gd, od);
            for (int i = 0; i < n_out; i++) yd[i] += (double) ex[e].weight * od[i];
        }
        free(gd); free(ud); free(od);

        double res[2][3], err = 0;
        for (int spin = 0; spin < 2; spin++) {
            hq_vk_set_spin(spin);
            double ts[40];
            for (int r = 0; r < 45; r++) {
                double t1 = now();
                if (hq_vk_experts_submit(ex, 8, xf, n_in, n_mid, n_out) || hq_vk_experts_wait(yf)) { fprintf(stderr, "expert call failed\n"); return 1; }
                if (r >= 5) ts[r - 5] = now() - t1;
            }
            if (!spin) err = rel_err(yf, yd, n_out);
            qsort(ts, 40, sizeof(double), cmp_d);
            double t1 = now();
            for (int r = 0; r < 20; r++) {
                double ta = now();
                hq_vk_experts_submit(ex, 8, xf, n_in, n_mid, n_out);
                double tb = now();
                hq_vk_experts_wait(yf);
                double tc = now();
                if (tc - ta > 5e-3) printf("  [stall: layer %d spin %d call %d: submit %.0f us, wait %.0f us]\n", L, spin, r, (tb - ta) * 1e6, (tc - tb) * 1e6);
            }
            res[spin][0] = ts[0];
            res[spin][1] = ts[20];
            res[spin][2] = now() - t1;
        }
        hq_vk_set_spin(0);
        char types[64];
        snprintf(types, sizeof(types), "%s/%s/%s", hq_type_name(tg->type), hq_type_name(tu->type), hq_type_name(td->type));
        printf("%-5d %-26s %8.2f %10.2e %9.0f %9.0f %9.0f %9.0f %12.0f %12.0f%s\n", L, types, 8 * (bg + bu + bd) / 1048576.0, err, res[0][0] * 1e6,
               res[0][1] * 1e6, res[1][0] * 1e6, res[1][1] * 1e6, res[0][2] * 1e6, res[1][2] * 1e6, err < 1e-5 ? "" : "  <-- MISMATCH");
        if (!(err < 1e-5)) n_bad++;
        g_arena_top = save_top;  // reuse the space for the next layer
    }

    // mixed types in one call (2 experts of layer 3 + 2 of layer 20 + 1 of layer 1), n = 5
    {
        static const int ml[5] = {3, 3, 20, 20, 1}, me[5] = {9, 10, 11, 12, 13};
        hq_vk_expert ex[5];
        int n_in = 0, n_mid = 0, n_out = 0;
        for (int i = 0; i < 2048; i++) xd[i] = xf[i] = frand();
        for (int i = 0; i < 2048; i++) yd[i] = 0;
        for (int e = 0; e < 5; e++) {
            const gguf_tensor *tg = gguf_tensorf(g, "blk.%d.ffn_gate_exps.weight", ml[e]), *tu = gguf_tensorf(g, "blk.%d.ffn_up_exps.weight", ml[e]),
                              *td = gguf_tensorf(g, "blk.%d.ffn_down_exps.weight", ml[e]);
            n_in = (int) tg->ne[0], n_mid = (int) tg->ne[1], n_out = (int) td->ne[1];
            size_t bg = hq_row_bytes(tg->type, n_in) * n_mid, bu = hq_row_bytes(tu->type, n_in) * n_mid, bd = hq_row_bytes(td->type, n_mid) * n_out;
            ex[e] = (hq_vk_expert){put(tg->data + bg * me[e], bg, 4, 0), put(tu->data + bu * me[e], bu, 4, 0), put(td->data + bd * me[e], bd, 4, 0),
                                   tg->type, tu->type, td->type, 0.1f * (e + 1)};
            double *gd = malloc(sizeof(double) * n_mid), *ud = malloc(sizeof(double) * n_mid), *od = malloc(sizeof(double) * n_out);
            cpu_matvec(tg->type, tg->data + bg * me[e], n_mid, n_in, xd, gd);
            cpu_matvec(tu->type, tu->data + bu * me[e], n_mid, n_in, xd, ud);
            for (int i = 0; i < n_mid; i++) gd[i] = gd[i] / (1.0 + exp(-gd[i])) * ud[i];
            cpu_matvec(td->type, td->data + bd * me[e], n_out, n_mid, gd, od);
            for (int i = 0; i < n_out; i++) yd[i] += (double) ex[e].weight * od[i];
            free(gd); free(ud); free(od);
        }
        if (hq_vk_experts_submit(ex, 5, xf, n_in, n_mid, n_out)) { fprintf(stderr, "mixed submit failed\n"); return 1; }
        int second = hq_vk_experts_submit(ex, 5, xf, n_in, n_mid, n_out);  // must be refused while in flight
        if (hq_vk_experts_wait(yf)) return 1;
        double merr = rel_err(yf, yd, n_out);
        printf("\nmixed-type call (5 experts from layers 3,3,20,20,1): rel err %.2e; second submit while in flight returned %d (expect -1)\n", merr,
               second);
        if (merr > 1e-5 || second != -1) n_bad++;
    }

    // gate and up of different formats (gate of layer 3 IQ2_XXS, up of layer 6 IQ2_XS, down of layer 3): the
    // pipeline for this pair is not built at init, the first submit compiles it
    {
        const gguf_tensor *tg = gguf_find_tensor(g, "blk.3.ffn_gate_exps.weight"), *tu = gguf_find_tensor(g, "blk.6.ffn_up_exps.weight"),
                          *td = gguf_find_tensor(g, "blk.3.ffn_down_exps.weight");
        int n_in = (int) tg->ne[0], n_mid = (int) tg->ne[1], n_out = (int) td->ne[1];
        size_t bg = hq_row_bytes(tg->type, n_in) * n_mid, bu = hq_row_bytes(tu->type, n_in) * n_mid, bd = hq_row_bytes(td->type, n_mid) * n_out;
        hq_vk_expert ex[2];
        for (int i = 0; i < n_in; i++) xd[i] = xf[i] = frand();
        for (int i = 0; i < n_out; i++) yd[i] = 0;
        double *gd = malloc(sizeof(double) * n_mid), *ud = malloc(sizeof(double) * n_mid), *od = malloc(sizeof(double) * n_out);
        for (int e = 0; e < 2; e++) {
            int id = 60 + e;
            ex[e] = (hq_vk_expert){put(tg->data + bg * id, bg, 4, 0), put(tu->data + bu * id, bu, 4, 0), put(td->data + bd * id, bd, 4, 0),
                                   tg->type, tu->type, td->type, 0.4f + 0.2f * e};
            cpu_matvec(tg->type, tg->data + bg * id, n_mid, n_in, xd, gd);
            cpu_matvec(tu->type, tu->data + bu * id, n_mid, n_in, xd, ud);
            for (int i = 0; i < n_mid; i++) gd[i] = gd[i] / (1.0 + exp(-gd[i])) * ud[i];
            cpu_matvec(td->type, td->data + bd * id, n_out, n_mid, gd, od);
            for (int i = 0; i < n_out; i++) yd[i] += (double) ex[e].weight * od[i];
        }
        free(gd); free(ud); free(od);
        double t1 = now();
        if (hq_vk_experts_submit(ex, 2, xf, n_in, n_mid, n_out) || hq_vk_experts_wait(yf)) { fprintf(stderr, "gate/up mixed call failed\n"); return 1; }
        double t2 = now();
        if (hq_vk_experts_submit(ex, 2, xf, n_in, n_mid, n_out) || hq_vk_experts_wait(yf)) return 1;
        double t3 = now(), gerr = rel_err(yf, yd, n_out);
        printf("gate IQ2_XXS + up IQ2_XS call (2 experts): rel err %.2e; first call %.1f ms (compiles the pipeline), second %.0f us\n", gerr,
               (t2 - t1) * 1e3, (t3 - t2) * 1e6);
        if (gerr > 1e-5) n_bad++;
    }

    // a second arena (another VkDeviceMemory): product on a slice in its last bytes
    {
        const gguf_tensor *t = gguf_find_tensor(g, "blk.26.ffn_down_exps.weight");
        int cols = (int) t->ne[0], rows = (int) t->ne[1];
        size_t nb = hq_row_bytes(t->type, cols) * rows, sz = 64u << 20;
        uint64_t da;
        uint8_t *hp = hq_vk_alloc_arena(sz, &da);
        if (!hp) { fprintf(stderr, "second arena failed\n"); return 1; }
        memcpy(hp + sz - nb, t->data + nb * 7, nb);
        for (int i = 0; i < cols; i++) xd[i] = xf[i] = frand();
        cpu_matvec(t->type, t->data + nb * 7, rows, cols, xd, yd);
        if (hq_vk_matvec(da + sz - nb, t->type, rows, cols, xf, yf)) return 1;
        double aerr = rel_err(yf, yd, rows);
        printf("second arena (64 MB at device 0x%llx), slice in its last %zu bytes: rel err %.2e\n", (unsigned long long) da, nb, aerr);
        if (aerr > 1e-5) n_bad++;
    }
    gguf_close(g);
    hq_vk_shutdown();
    if (n_bad) printf("FAILED: %d result(s) off by more than 1e-5\n", n_bad);
    return n_bad ? 2 : 0;
}
