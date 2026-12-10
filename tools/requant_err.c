// How much error would re-quantizing the IQ experts into simple scalar formats add?
// For a few expert matrices: dequantize (exact), re-quantize each 32-value block with a per-block scale
// and b-bit uniform levels (symmetric, scale chosen by a small search), and report the relative error of
// the weights and of matvec outputs for random activations.
// build (WSL): gcc -O2 -Isrc tools/requant_err.c src/gguf.c src/quants.c -lm -o /tmp/requant_err
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "gguf.h"
#include "quants.h"

static void requant_block(const float *w, float *out, int n, int bits) {
    int L = 1 << bits;  // levels: (k - (L-1)/2) * s, k = 0..L-1
    float amax = 0;
    for (int i = 0; i < n; i++) if (fabsf(w[i]) > amax) amax = fabsf(w[i]);
    if (amax == 0) { memset(out, 0, sizeof(float) * n); return; }
    float half = (L - 1) / 2.0f, best_err = 1e30f, best_s = 0;
    for (int t = 0; t < 24; t++) {
        float s = amax / half * (0.4f + 0.03f * t), err = 0;
        for (int i = 0; i < n; i++) {
            float k = roundf(w[i] / s + half);
            if (k < 0) k = 0;
            if (k > L - 1) k = L - 1;
            float d = (k - half) * s - w[i];
            err += d * d;
        }
        if (err < best_err) { best_err = err; best_s = s; }
    }
    for (int i = 0; i < n; i++) {
        float k = roundf(w[i] / best_s + half);
        if (k < 0) k = 0;
        if (k > L - 1) k = L - 1;
        out[i] = (k - half) * best_s;
    }
}

int main(int argc, char **argv) {
    gguf_ctx *g = gguf_open(argv[1]);
    if (!g) return 1;
    const char *names[] = {"blk.3.ffn_gate_exps.weight", "blk.3.ffn_down_exps.weight", "blk.6.ffn_gate_exps.weight",
                           "blk.28.ffn_gate_exps.weight", "blk.1.ffn_gate_exps.weight", "blk.20.ffn_up_exps.weight"};
    srand(5);
    for (int ti = 0; ti < 6; ti++) {
        const gguf_tensor *t = gguf_find_tensor(g, names[ti]);
        int n_in = (int) t->ne[0], n_out = (int) t->ne[1];
        size_t rb = hq_row_bytes(t->type, n_in);
        float *w = malloc(sizeof(float) * n_in), *q = malloc(sizeof(float) * n_in), *x = malloc(sizeof(float) * n_in);
        for (int i = 0; i < n_in; i++) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 2;
        printf("%-28s %-8s", names[ti], hq_type_name(t->type));
        for (int bits = 2; bits <= 4; bits++) {
            double ew = 0, nw = 0, ey = 0, ny = 0;
            for (int r = 0; r < n_out; r++) {  // expert 0
                hq_dequant_row(t->type, t->data + (size_t) r * rb, w, n_in);
                for (int b = 0; b < n_in; b += 32) requant_block(w + b, q + b, 32, bits);
                double y = 0, yq = 0;
                for (int i = 0; i < n_in; i++) {
                    ew += (double) (q[i] - w[i]) * (q[i] - w[i]);
                    nw += (double) w[i] * w[i];
                    y += (double) w[i] * x[i];
                    yq += (double) q[i] * x[i];
                }
                ey += (yq - y) * (yq - y);
                ny += y * y;
            }
            printf("  %d-bit: weights %.1f%% outputs %.1f%%", bits, 100 * sqrt(ew / nw), 100 * sqrt(ey / ny));
        }
        printf("\n");
        free(w); free(q); free(x);
    }
    return 0;
}
