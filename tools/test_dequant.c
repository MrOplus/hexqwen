// Compare hexqwen dequantization with ggml's to_float on every tensor of a GGUF.
// Links against libggml-base from the llama.cpp reference build.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ggml.h"
#include "gguf.h"   // hexqwen's (include path order puts src/ first)
#include "quants.h"

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: test_dequant model.gguf\n"); return 1; }
    gguf_ctx *g = gguf_open(argv[1]);
    if (!g) return 1;
    int bad = 0, checked = 0;
    int seen_type[64] = {0};
    for (int i = 0; i < g->n_tensors; i++) {
        const gguf_tensor *t = &g->tensors[i];
        int64_t n = t->ne[0];
        int64_t rows = t->ne[1] * t->ne[2] * t->ne[3];
        size_t rb = hq_row_bytes(t->type, n);
        const struct ggml_type_traits *tr = ggml_get_type_traits((enum ggml_type) t->type);
        if (!tr->to_float && t->type != HQ_F32) { fprintf(stderr, "no ggml to_float for %s\n", t->name); continue; }
        float *a = malloc(sizeof(float) * n), *b = malloc(sizeof(float) * n);
        int64_t pick[3] = {0, rows / 2, rows - 1};
        for (int r = 0; r < 3; r++) {
            const uint8_t *src = t->data + (size_t) pick[r] * rb;
            hq_dequant_row(t->type, src, a, n);
            if (t->type == HQ_F32) memcpy(b, src, n * 4);
            else tr->to_float(src, b, n);
            for (int64_t j = 0; j < n; j++) {
                if (memcmp(&a[j], &b[j], 4) != 0 && !(isnan(a[j]) && isnan(b[j]))) {
                    if (bad < 20) fprintf(stderr, "MISMATCH %s (%s) row %lld col %lld: %g vs %g\n", t->name,
                                          hq_type_name(t->type), (long long) pick[r], (long long) j, a[j], b[j]);
                    bad++;
                    break;
                }
            }
        }
        seen_type[t->type & 63]++;
        checked++;
        free(a);
        free(b);
    }
    printf("checked %d tensors, %d mismatching rows. types:", checked, bad);
    for (int i = 0; i < 64; i++) if (seen_type[i]) printf(" %s=%d", hq_type_name(i), seen_type[i]);
    printf("\n");
    return bad != 0;
}
