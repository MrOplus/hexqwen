// NPU q8t matvec test on real Q8_0 tensors from the model: correctness vs a CPU reference that uses
// the same int8 activations, per-call latency, and bandwidth on a large matrix.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "AEEStdErr.h"
#include "gguf.h"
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

// repack a Q8_0 [n_in, n_out] tensor into q8t tiles (n_out padded to 32 with zero rows)
static void repack_q8_0(const uint8_t *src, int n_in, int n_out, uint8_t *dst) {
    int n_kt = n_in / 32, n_ct = (n_out + 31) / 32;
    size_t row_bytes = (size_t) n_kt * 34;
    for (int ct = 0; ct < n_ct; ct++) {
        for (int kt = 0; kt < n_kt; kt++) {
            uint8_t *tile = dst + ((size_t) ct * n_kt + kt) * HQ_Q8T_TILE_BYTES;
            float *scales = (float *) (tile + 1024);
            for (int r = 0; r < 32; r++) {
                int row = ct * 32 + r;
                if (row >= n_out) {
                    for (int p = 0; p < 8; p++) memset(tile + p * 128 + r * 4, 0, 4);
                    scales[r] = 0;
                    continue;
                }
                const uint8_t *blk = src + (size_t) row * row_bytes + (size_t) kt * 34;
                uint16_t d;
                memcpy(&d, blk, 2);
                const int8_t *q = (const int8_t *) (blk + 2);
                for (int p = 0; p < 8; p++)
                    for (int j = 0; j < 4; j++) tile[p * 128 + r * 4 + j] = (uint8_t) q[4 * p + j];
                scales[r] = hq_fp16_to_fp32(d);
            }
        }
    }
}

// x -> int8 per 32-block with float scale (layout expected by matvec_q8t)
static void quantize_x(const float *x, int n, uint8_t *out) {
    int8_t *q = (int8_t *) out;
    float *s = (float *) (out + n);
    for (int b = 0; b < n / 32; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[b * 32 + j]));
        float d = amax / 127.0f, id = d ? 1.0f / d : 0;
        for (int j = 0; j < 32; j++) q[b * 32 + j] = (int8_t) lrintf(x[b * 32 + j] * id);
        s[b] = d;
    }
}

// CPU reference with the same quantized x
static void ref_matvec(const uint8_t *src, int n_in, int n_out, const uint8_t *xq, float *y) {
    const int8_t *x8 = (const int8_t *) xq;
    const float *xs = (const float *) (xq + n_in);
    int n_kt = n_in / 32;
    for (int r = 0; r < n_out; r++) {
        double acc = 0;
        for (int kt = 0; kt < n_kt; kt++) {
            const uint8_t *blk = src + ((size_t) r * n_kt + kt) * 34;
            uint16_t d;
            memcpy(&d, blk, 2);
            const int8_t *q = (const int8_t *) (blk + 2);
            int s = 0;
            for (int j = 0; j < 32; j++) s += q[j] * x8[kt * 32 + j];
            acc += (double) s * hq_fp16_to_fp32(d) * xs[kt];
        }
        y[r] = (float) acc;
    }
}

int main(int argc, char **argv) {
    const char *model = argc > 1 ? argv[1] : "/data/local/tmp/hexqwen/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
    const char *libdir = "/data/local/tmp/hexqwen/npu";
    struct remote_rpc_control_unsigned_module u = {3, 1};
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
    char uri[512];
    snprintf(uri, sizeof(uri), "file:///%s/libhqnpu_skel.so?hqnpu_skel_handle_invoke&_modver=1.0&_dom=cdsp", libdir);
    remote_handle64 h = 0;
    if (hqnpu_open(uri, &h)) { printf("open failed\n"); return 1; }
    hqnpu_power_on(h);

    gguf_ctx *g = gguf_open(model);
    if (!g) return 1;
    const char *names[] = {"blk.0.ffn_gate_shexp.weight", "blk.0.hc_attn_up.weight", "blk.0.hc_attn_down_inject.weight",
                           "blk.0.ffn_down_shexp.weight"};
    size_t total = 0;
    for (int i = 0; i < 4; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, names[i]);
        total += hq_q8t_bytes((unsigned) t->ne[0], (unsigned) t->ne[1]);
    }
    // plus a large synthetic matrix for bandwidth: 8192 x 16384 (~151 MB in q8t)
    const int BIG_IN = 8192, BIG_OUT = 16384;
    size_t big_off = total;
    total += hq_q8t_bytes(BIG_IN, BIG_OUT);
    uint8_t *buf = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total);
    if (!buf) { printf("rpcmem_alloc2(%zu) failed\n", total); return 1; }
    int fd = rpcmem_to_fd(buf);
    size_t off = 0, offs[4];
    for (int i = 0; i < 4; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, names[i]);
        offs[i] = off;
        repack_q8_0(t->data, (int) t->ne[0], (int) t->ne[1], buf + off);
        off += hq_q8t_bytes((unsigned) t->ne[0], (unsigned) t->ne[1]);
    }
    for (size_t i = big_off; i < total; i++) buf[i] = (uint8_t) (i * 2654435761u >> 24);
    // big matrix: make every scale a sane float
    for (size_t tl = 0; tl < (size_t) hq_q8t_bytes(BIG_IN, BIG_OUT) / HQ_Q8T_TILE_BYTES; tl++) {
        float *s = (float *) (buf + big_off + tl * HQ_Q8T_TILE_BYTES + 1024);
        for (int r = 0; r < 32; r++) s[r] = 0.001f;
    }

    uint32_t slot = 0;
    int err = fastrpc_mmap(3, fd, buf, 0, total, FASTRPC_MAP_FD);
    if (err) printf("fastrpc_mmap: 0x%x\n", err);
    err = hqnpu_map_fd(h, (uint32_t) fd, total, &slot);
    printf("map_fd: 0x%x slot %u (%.1f MB)\n", err, slot, total / 1e6);
    if (err) return 1;

    float x[16384], y[16384], yr[16384];
    uint8_t xq[16384 + 2048];
    srand(1);
    for (int i = 0; i < 16384; i++) x[i] = (rand() / (float) RAND_MAX - 0.5f) * 4;

    for (int i = 0; i < 4; i++) {
        const gguf_tensor *t = gguf_find_tensor(g, names[i]);
        int n_in = (int) t->ne[0], n_out = (int) t->ne[1], n_out_p = (n_out + 31) / 32 * 32;
        quantize_x(x, n_in, xq);
        unsigned long long us = 0;
        err = hqnpu_matvec_q8t(h, slot, (uint32_t) offs[i], n_in, n_out_p, xq, n_in + n_in / 32 * 4, y, n_out_p, &us);
        if (err) { printf("%s: matvec err 0x%x\n", names[i], err); continue; }
        ref_matvec(t->data, n_in, n_out, xq, yr);
        double maxd = 0, maxv = 0;
        for (int r = 0; r < n_out; r++) {
            maxd = fmax(maxd, fabs(y[r] - yr[r]));
            maxv = fmax(maxv, fabs(yr[r]));
        }
        double t0 = now_s();
        int reps = 200;
        for (int k = 0; k < reps; k++) hqnpu_matvec_q8t(h, slot, (uint32_t) offs[i], n_in, n_out_p, xq, n_in + n_in / 32 * 4, y, n_out_p, &us);
        double call_us = (now_s() - t0) / reps * 1e6;
        printf("%-34s [%5d x %5d]  max|diff| %.2e (max|y| %.2f)  y[0] npu %.5f ref %.5f  dsp %llu us, call %.0f us\n",
               names[i], n_out, n_in, maxd, maxv, y[0], yr[0], us, call_us);
    }

    quantize_x(x, BIG_IN, xq);
    unsigned long long us = 0, best = ~0ull;
    for (int k = 0; k < 10; k++) {
        hqnpu_matvec_q8t(h, slot, (uint32_t) big_off, BIG_IN, BIG_OUT, xq, BIG_IN + BIG_IN / 32 * 4, y, BIG_OUT, &us);
        if (us < best) best = us;
    }
    printf("big [%d x %d] q8t %.1f MB: best %llu us on DSP -> %.1f GB/s\n", BIG_OUT, BIG_IN,
           hq_q8t_bytes(BIG_IN, BIG_OUT) / 1e6, best, hq_q8t_bytes(BIG_IN, BIG_OUT) / (double) best / 1e3);
    return 0;
}
