#include <unistd.h>
// NPU tile-kernel test on real tensors of every dense format: correctness vs a CPU reference
// (float dequant x the same int8 activations) and NPU bandwidth.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "gguf.h"
#include "hq_repack.h"
#include "hq_tiles.h"
#include "hqnpu.h"
#include "quants.h"
#include "remote.h"
#include "rpcmem.h"

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : "/data/local/tmp/hexqwen/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    struct remote_rpc_control_unsigned_module u = {3, 1};
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
    remote_handle64 h = 0;
    if (hqnpu_open("file:////data/local/tmp/hexqwen/npu/libhqnpu_skel.so?hqnpu_skel_handle_invoke&_modver=1.0&_dom=cdsp", &h)) {
        printf("open failed\n");
        return 1;
    }
    hqnpu_power_on(h);
    gguf_ctx *g = gguf_open(model);
    if (!g) return 1;

    const char *names[32] = {"blk.3.ffn_down_exps.weight", "blk.16.ffn_gate_exps.weight", "blk.3.ffn_gate_exps.weight",
                           "blk.6.ffn_gate_exps.weight", "blk.4.ffn_down_exps.weight",
                           "blk.0.attn_qkv_gate.weight",
                           "blk.0.ssm_out.weight", "blk.3.attn_q.weight", "blk.0.ffn_gate_shexp.weight", "output.weight"};
    int n_names = argc > 2 ? atoi(argv[2]) : 10;  // expert tensors: only expert 0 (the first ne[1] rows) is used
    static char list[4096];
    const char *custom[32];
    if (argc > 3) {  // comma-separated tensor names instead of the default list
        snprintf(list, sizeof(list), "%s", argv[3]);
        n_names = 0;
        for (char *p = strtok(list, ","); p && n_names < 32; p = strtok(NULL, ",")) custom[n_names++] = p;
        for (int i = 0; i < n_names; i++) names[i] = custom[i];
    }
    // every tensor with its default kind, plus its fp16-scale kind when HQ_NPU_F16SCALES gives one
    const char *tn[32];
    int tk[32], nt = 0;
    for (int i = 0; i < n_names; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, names[i]);
        tn[nt] = names[i];
        tk[nt++] = hq_tile_kind_for(t->type);
        int ka = hq_tile_kind_auto(t->type, t->data, (int) t->ne[0], (int) t->ne[1]);
        if (ka != tk[nt - 1]) { tn[nt] = names[i]; tk[nt++] = ka; }
        else if (t->type == HQ_Q4_K || t->type == HQ_Q5_K) printf("%s: fp16 scales not used (disabled or out of range)\n", names[i]);
    }
    size_t offs[32], total = 0;
    for (int i = 0; i < nt; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, tn[i]);
        int kind = tk[i];
        offs[i] = total;
        total += hq_tile_bytes(kind, (unsigned) t->ne[0], (unsigned) t->ne[1]);
    }
    uint8_t *buf = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total);
    if (!buf) { printf("rpcmem_alloc2(%zu) failed\n", total); return 1; }
    double tr = now_s();
    for (int i = 0; i < nt; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, tn[i]);
        hq_repack_as(tk[i], t->type, t->data, (int) t->ne[0], (int) t->ne[1], buf + offs[i]);
    }
    printf("repacked %.1f MB in %.2f s\n", total / 1e6, now_s() - tr);
    int fd = rpcmem_to_fd(buf);
    int err = fastrpc_mmap(3, fd, buf, 0, total, FASTRPC_MAP_FD);
    uint32_t slot = 0;
    err = err ? err : hqnpu_map_fd(h, (uint32_t) fd, total, &slot);
    if (err) { printf("map failed 0x%x\n", err); return 1; }
    if (getenv("HQ_TEST_SLEEP_MS")) usleep(1000 * atoi(getenv("HQ_TEST_SLEEP_MS")));

    static float x[16384], xr[16384], y[262144], yr[262144], row[16384];
    static uint8_t xq[16384 + 4096];
    srand(7);
    for (int i = 0; i < 16384; i++) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 4;

    for (int i = 0; i < nt; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, tn[i]);
        int n_in = (int) t->ne[0], n_out = (int) t->ne[1], n_out_p = (n_out + 31) / 32 * 32;
        int kind = tk[i];
        hq_quantize_x(x, n_in, xq);
        // the activation the NPU actually sees
        for (int b = 0; b < n_in / 32; b++)
            for (int j = 0; j < 32; j++) xr[b * 32 + j] = ((int8_t *) xq)[b * 32 + j] * ((float *) (xq + n_in))[b];
        unsigned long long us = 0, best = ~0ull;
        for (int k = 0; k < 5; k++) {
            err = hqnpu_matvec_tiles(h, slot, (uint32_t) offs[i], kind, n_in, n_out_p, xq, n_in + n_in / 32 * 8, y, n_out_p, &us);
            if (err) break;
            if (us < best) best = us;
        }
        if (err) { printf("%s: err 0x%x\n", tn[i], err); continue; }
        int check = n_out < 4096 ? n_out : 4096;
        size_t rb = hq_row_bytes(t->type, n_in);
        double maxd = 0, maxv = 0;
        for (int r = 0; r < check; r++) {
            hq_dequant_row(t->type, t->data + (size_t) r * rb, row, n_in);
            double acc = 0;
            for (int c = 0; c < n_in; c++) acc += (double) row[c] * xr[c];
            yr[r] = (float) acc;
            maxd = fmax(maxd, fabs(y[r] - yr[r]));
            maxv = fmax(maxv, fabs(yr[r]));
        }
        size_t bytes = hq_tile_bytes(kind, n_in, n_out);
        printf("%-28s %-6s k%d [%6d x %5d] rel err %.1e  y0 %.4f/%.4f  NPU %5llu us  %.1f GB/s (tiles %.1f MB, gguf %.1f MB)\n",
               tn[i], hq_type_name(t->type), kind, n_out, n_in, maxd / (maxv + 1e-9), y[0], yr[0], best,
               bytes / (double) best / 1e3, bytes / 1e6, t->nbytes / 1e6);
    }
    return 0;
}
