// NPU offload (see npu.h). Uses the hqnpu FastRPC module in npu/.
#include "npu.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef HQ_NPU
#include <dspqueue.h>

#include "hq_proto.h"
#include "hq_repack.h"
#include "hq_tiles.h"
#include "hqnpu.h"
#include "remote.h"
#include "rpcmem.h"

static remote_handle64 g_h;
static int g_ok;
static uint32_t g_slot;
static double g_ms;
static long g_calls;

// dspqueue transport (falls back to plain FastRPC calls if it cannot start)
static dspqueue_t g_q;
static uint8_t *g_io;
static int g_io_fd;
static size_t g_io_size = 4u << 20;
static uint32_t g_seq;

static int queue_start(void) {
    g_io = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, g_io_size);
    if (!g_io) return -1;
    g_io_fd = rpcmem_to_fd(g_io);
    if (fastrpc_mmap(3, g_io_fd, g_io, 0, g_io_size, FASTRPC_MAP_FD)) return -1;
    if (dspqueue_create(3, 0, 4096, 4096, NULL, NULL, NULL, &g_q)) return -1;
    uint64_t id = 0;
    if (dspqueue_export(g_q, &id)) return -1;
    int err = hqnpu_start(g_h, id);
    if (err) {
        fprintf(stderr, "npu: queue start failed 0x%x, using FastRPC calls\n", err);
        dspqueue_close(g_q);
        g_q = NULL;
        return -1;
    }
    return 0;
}

// bytes of the I/O buffer the current packet uses (ops, inputs, outputs): only these are flushed and
// invalidated, on both sides (the DSP replies with the descriptor it received). HQ_IO_FULLFLUSH=1 = whole buffer.
static uint32_t g_extent;
static double g_dsp_us_sync, g_dsp_us_async;  // DSP-side busy time reported in the replies
static struct dspqueue_buffer io_desc(void) {
    static int full = -1;
    if (full < 0) full = getenv("HQ_IO_FULLFLUSH") != NULL;
    uint32_t size = (uint32_t) g_io_size;
    if (!full && g_extent) {
        size = (g_extent + 4095) & ~4095u;
        if (size > g_io_size) size = (uint32_t) g_io_size;
    }
    struct dspqueue_buffer b = {(uint32_t) g_io_fd, size, 0,
                                DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT, {g_io}};
    return b;
}

// Wait for the DSP's reply. dspqueue_read with a zero timeout makes the library log an error line for
// every empty poll (thousands per second into logcat); poll with dspqueue_read_noblock instead, and
// after ~2 ms fall back to a blocking read.
static int read_rsp(hq_rsp *rsp) {
    uint32_t len = 0, flags = 0, nb = 0;
    struct dspqueue_buffer rb;
    double t0 = 0;
    for (int i = 0;; i++) {
        int err = dspqueue_read_noblock(g_q, &flags, 1, &nb, &rb, sizeof(*rsp), &len, (uint8_t *) rsp);
        if (err != AEE_EWOULDBLOCK) return err;
        if ((i & 255) == 255) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            double t = ts.tv_sec + ts.tv_nsec * 1e-9;
            if (t0 == 0) t0 = t;
            else if (t - t0 > 0.002) break;
        }
    }
    int err;
    do {
        err = dspqueue_read(g_q, &flags, 1, &nb, &rb, sizeof(*rsp), &len, (uint8_t *) rsp, DSPQUEUE_TIMEOUT_NONE);
    } while (err == AEE_EEXPIRED);
    return err;
}

// run n ops already written to the I/O buffer; returns 0 on success
static int queue_run(uint32_t n_ops) {
    hq_msg msg = {++g_seq, n_ops};
    struct dspqueue_buffer b = io_desc();
    int err = dspqueue_write(g_q, 0, 1, &b, sizeof(msg), (const uint8_t *) &msg, DSPQUEUE_TIMEOUT_NONE);
    if (err) return err;
    hq_rsp rsp;
    err = read_rsp(&rsp);
    if (err) return err;
    g_dsp_us_sync += rsp.usecs;
    return rsp.status;
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

int hq_npu_init(const char *libdir) {
    struct remote_rpc_control_unsigned_module u = {3, 1};
    remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
    char uri[512];
    snprintf(uri, sizeof(uri), "file:///%s/libhqnpu_skel.so?hqnpu_skel_handle_invoke&_modver=1.0&_dom=cdsp", libdir);
    if (hqnpu_open(uri, &g_h)) {
        fprintf(stderr, "npu: open failed (%s)\n", uri);
        return -1;
    }
    hqnpu_power_on(g_h);
    g_ok = 1;
    if (!getenv("HQ_NPU_NO_QUEUE") && queue_start() == 0) fprintf(stderr, "npu: dspqueue transport active\n");
    return 0;
}

size_t hq_npu_place(gguf_ctx *g, int (*eligible)(const gguf_tensor *t, void *u), void *u, size_t min_bytes) {
    if (!g_ok) return 0;
    size_t total = 0;
    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        int kind = hq_tile_kind_for(t->type);
        if (kind < 0 || (t->nbytes < min_bytes && !strstr(t->name, "_shexp.")) || t->n_dims != 2 || !eligible(t, u)) continue;
        kind = hq_tile_kind_auto(t->type, t->data, (int) t->ne[0], (int) t->ne[1]);
        t->npu_kind = kind;  // decided once here, used by the second pass
        total += hq_tile_bytes(kind, (unsigned) t->ne[0], (unsigned) t->ne[1]);
    }
    if (!total) return 0;
    uint8_t *buf = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, total);
    if (!buf) {
        fprintf(stderr, "npu: rpcmem_alloc2(%zu) failed\n", total);
        for (int i = 0; i < g->n_tensors; i++) g->tensors[i].npu_kind = -1;
        return 0;
    }
    size_t off = 0;
    int n = 0;
    for (int i = 0; i < g->n_tensors; i++) {
        gguf_tensor *t = &g->tensors[i];
        int kind = hq_tile_kind_for(t->type);
        if (kind < 0 || (t->nbytes < min_bytes && !strstr(t->name, "_shexp.")) || t->n_dims != 2 || !eligible(t, u)) continue;
        kind = t->npu_kind;
        hq_repack_as(kind, t->type, t->data, (int) t->ne[0], (int) t->ne[1], buf + off);
        t->npu_off = (int64_t) off;
        off += hq_tile_bytes(kind, (unsigned) t->ne[0], (unsigned) t->ne[1]);
        n++;
    }
    int fd = rpcmem_to_fd(buf);
    int err = fastrpc_mmap(3, fd, buf, 0, total, FASTRPC_MAP_FD);
    if (!err) err = hqnpu_map_fd(g_h, (uint32_t) fd, total, &g_slot);
    if (err) {
        fprintf(stderr, "npu: mapping failed 0x%x, NPU disabled\n", err);
        for (int i = 0; i < g->n_tensors; i++) g->tensors[i].npu_kind = -1;
        g_ok = 0;
        return 0;
    }
    fprintf(stderr, "npu: %d tensors on the NPU, %.2f GB of tiles\n", n, total / 1e9);
    return total;
}

int hq_npu_matvec(const gguf_tensor *W, const float *x, float *y) {
    if (!g_ok || W->npu_kind < 0) return -1;
    int n_in = (int) W->ne[0], n_out = (int) W->ne[1], n_out_p = (n_out + 31) / 32 * 32;
    static uint8_t xq[16384 + 4096];
    static float yp[262144 + 32];
    double t0 = now_ms();
    if (g_q && (size_t) HQ_IO_OPS_BYTES + n_in + n_in / 32 * 8 + 256 + (size_t) n_out_p * 4 <= g_io_size) {
        hq_op *op = (hq_op *) g_io;
        uint32_t x_off = HQ_IO_OPS_BYTES, y_off = (x_off + n_in + n_in / 32 * 8 + 127) & ~127u;
        hq_quantize_x(x, n_in, g_io + x_off);
        *op = (hq_op){(uint32_t) W->npu_kind, g_slot, (uint32_t) W->npu_off, (uint32_t) n_in, (uint32_t) n_out_p, x_off, y_off, 0};
        g_extent = y_off + (uint32_t) n_out_p * 4;
        int err = queue_run(1);
        if (err) {
            fprintf(stderr, "npu: queue matvec %s failed 0x%x\n", W->name, err);
            return -1;
        }
        memcpy(y, g_io + y_off, sizeof(float) * n_out);
        g_ms += now_ms() - t0;
        g_calls++;
        return 0;
    }
    hq_quantize_x(x, n_in, xq);
    unsigned long long us = 0;
    float *dst = n_out_p == n_out ? y : yp;
    int err = hqnpu_matvec_tiles(g_h, g_slot, (uint32_t) W->npu_off, (uint32_t) W->npu_kind, n_in, n_out_p, xq,
                                 n_in + n_in / 32 * 8, dst, n_out_p, &us);
    if (err) {
        fprintf(stderr, "npu: matvec %s failed 0x%x\n", W->name, err);
        return -1;
    }
    if (dst != y) memcpy(y, yp, sizeof(float) * n_out);
    g_ms += now_ms() - t0;
    g_calls++;
    return 0;
}

// Y[t] = W X[t] for nt columns in as few queue packets as fit the I/O buffer
int hq_npu_matvec_multi(const gguf_tensor *W, const float *X, float *Y, int nt) {
    if (!g_ok || !g_q || W->npu_kind < 0) return -1;
    int n_in = (int) W->ne[0], n_out = (int) W->ne[1], n_out_p = (n_out + 31) / 32 * 32;
    size_t xstride = (size_t) n_in + n_in / 32 * 8;
    double t0 = now_ms();
    for (int c0 = 0; c0 < nt;) {
        int nc = nt - c0 < 64 ? nt - c0 : 64;
        while (nc > 1 && HQ_IO_OPS_BYTES + nc * xstride + 256 + (size_t) nc * n_out_p * 4 > g_io_size) nc--;
        uint32_t x_off = HQ_IO_OPS_BYTES, y_off = (uint32_t) ((x_off + nc * xstride + 127) & ~(size_t) 127);
        for (int c = 0; c < nc; c++) hq_quantize_x(X + (size_t) (c0 + c) * n_in, n_in, g_io + x_off + c * xstride);
        hq_op *op = (hq_op *) g_io;
        memset(op, 0, sizeof(*op));
        *op = (hq_op){(uint32_t) W->npu_kind, g_slot, (uint32_t) W->npu_off, (uint32_t) n_in, (uint32_t) n_out_p, x_off, y_off, (uint32_t) nc};
        g_extent = y_off + (uint32_t) (nc * n_out_p * 4);
        int err = queue_run(1);
        if (err) {
            fprintf(stderr, "npu: multi matvec %s failed 0x%x\n", W->name, err);
            return -1;
        }
        for (int c = 0; c < nc; c++) memcpy(Y + (size_t) (c0 + c) * n_out, g_io + y_off + (size_t) c * n_out_p * 4, sizeof(float) * n_out);
        c0 += nc;
        g_calls++;
    }
    g_ms += now_ms() - t0;
    return 0;
}

void hq_npu_dsp_stats(double *sync_ms, double *async_ms) {
    *sync_ms = g_dsp_us_sync / 1e3;
    *async_ms = g_dsp_us_async / 1e3;
}

void hq_npu_stats(double *ms, long *calls) {
    *ms = g_ms;
    *calls = g_calls;
}

static int g_pending;
static uint32_t g_pending_y_off;

// y = W x on the NPU without waiting: the CPU does other work, then hq_npu_async_wait(y, n_out).
// Only one asynchronous packet may be in flight (shared with the shared-expert ops).
int hq_npu_matvec_submit(const gguf_tensor *W, const float *x) {
    if (!g_ok || !g_q || g_pending || W->npu_kind < 0) return -1;
    int n_in = (int) W->ne[0], n_out_p = ((int) W->ne[1] + 31) / 32 * 32;
    if ((size_t) HQ_IO_OPS_BYTES + n_in + n_in / 32 * 8 + 256 + (size_t) n_out_p * 4 > g_io_size) return -1;
    hq_op *op = (hq_op *) g_io;
    uint32_t x_off = HQ_IO_OPS_BYTES, y_off = (x_off + n_in + n_in / 32 * 8 + 127) & ~127u;
    hq_quantize_x(x, n_in, g_io + x_off);
    *op = (hq_op){(uint32_t) W->npu_kind, g_slot, (uint32_t) W->npu_off, (uint32_t) n_in, (uint32_t) n_out_p, x_off, y_off, 0};
    g_extent = y_off + (uint32_t) n_out_p * 4;
    hq_msg msg = {++g_seq, 1};
    struct dspqueue_buffer b = io_desc();
    if (dspqueue_write(g_q, 0, 1, &b, sizeof(msg), (const uint8_t *) &msg, DSPQUEUE_TIMEOUT_NONE)) return -1;
    g_pending = 1;
    g_pending_y_off = y_off;
    return 0;
}

int hq_npu_swiglu_submit(const gguf_tensor *W1, const gguf_tensor *W2, const gguf_tensor *W3, const float *x) {
    if (!g_ok || !g_q || g_pending || W1->npu_kind < 0 || W2->npu_kind < 0 || W3->npu_kind < 0) return -1;
    int n_in = (int) W1->ne[0], n_mid = (int) W1->ne[1], n_out = (int) W3->ne[1];
    if (n_mid % 32 || n_out % 32 || W3->ne[0] != n_mid) return -1;
    hq_op *op = (hq_op *) g_io;
    uint32_t x_off = HQ_IO_OPS_BYTES, y_off = (x_off + n_in + n_in / 32 * 8 + 127) & ~127u;
    hq_quantize_x(x, n_in, g_io + x_off);
    memset(op, 0, sizeof(*op));
    op->kind = HQ_OP_SWIGLU;
    op->slot = g_slot;
    op->w_off = (uint32_t) W1->npu_off;
    op->w2_off = (uint32_t) W2->npu_off;
    op->w3_off = (uint32_t) W3->npu_off;
    op->k1 = (uint32_t) W1->npu_kind;
    op->k2 = (uint32_t) W2->npu_kind;
    op->k3 = (uint32_t) W3->npu_kind;
    op->n_in = (uint32_t) n_in;
    op->n_mid = (uint32_t) n_mid;
    op->n_out = (uint32_t) n_out;
    op->x_off = x_off;
    op->y_off = y_off;
    hq_msg msg = {++g_seq, 1};
    g_extent = y_off + (uint32_t) n_out * 4;
    struct dspqueue_buffer b = io_desc();
    if (dspqueue_write(g_q, 0, 1, &b, sizeof(msg), (const uint8_t *) &msg, DSPQUEUE_TIMEOUT_NONE)) return -1;
    g_pending = 1;
    g_pending_y_off = y_off;
    return 0;
}

int hq_npu_tile_kind(int type) { return hq_tile_kind_for(type); }
size_t hq_npu_tile_bytes(int kind, int n_in, int n_out) { return hq_tile_bytes(kind, (unsigned) n_in, (unsigned) n_out); }
int hq_npu_repack(int type, const void *src, int n_in, int n_out, void *dst) {
    return hq_repack(type, (const uint8_t *) src, n_in, n_out, (uint8_t *) dst);
}
unsigned hq_npu_dense_slot(void) { return g_slot; }

void *hq_npu_alloc_mapped(size_t bytes, unsigned *slot) {
    if (!g_ok) return NULL;
    uint8_t *buf = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, bytes);
    if (!buf) return NULL;
    int fd = rpcmem_to_fd(buf);
    uint32_t s = 0;
    if (fastrpc_mmap(3, fd, buf, 0, bytes, FASTRPC_MAP_FD) || hqnpu_map_fd(g_h, (uint32_t) fd, bytes, &s)) {
        rpcmem_free(buf);
        return NULL;
    }
    *slot = s;
    return buf;
}

int hq_npu_experts_submit(const hq_npu_expert_loc *const *ex, const float *w, int n, const float *x, int n_in, int n_mid, int n_out) {
    if (!g_ok || !g_q || g_pending || n <= 0 || n > 32) return -1;
    hq_op *op = (hq_op *) g_io;
    hq_expert *list = (hq_expert *) (g_io + 1024);  // after the op table entry
    for (int e = 0; e < n; e++)
        list[e] = (hq_expert){ex[e]->slot, ex[e]->gate_off, ex[e]->up_off, ex[e]->down_off, ex[e]->kg, ex[e]->ku, ex[e]->kd, w[e]};
    uint32_t x_off = HQ_IO_OPS_BYTES, y_off = (x_off + n_in + n_in / 32 * 8 + 127) & ~127u;
    hq_quantize_x(x, n_in, g_io + x_off);
    memset(op, 0, sizeof(*op));
    op->kind = HQ_OP_EXPERTS;
    op->w_off = 1024;
    op->w2_off = (uint32_t) n;
    op->n_in = (uint32_t) n_in;
    op->n_mid = (uint32_t) n_mid;
    op->n_out = (uint32_t) n_out;
    op->x_off = x_off;
    op->y_off = y_off;
    hq_msg msg = {++g_seq, 1};
    g_extent = y_off + (uint32_t) n_out * 4;
    struct dspqueue_buffer b = io_desc();
    if (dspqueue_write(g_q, 0, 1, &b, sizeof(msg), (const uint8_t *) &msg, DSPQUEUE_TIMEOUT_NONE)) return -1;
    g_pending = 1;
    g_pending_y_off = y_off;
    return 0;
}

int hq_npu_async_wait(float *y, int n_out) { return hq_npu_swiglu_wait(y, n_out); }

int hq_npu_swiglu_wait(float *y, int n_out) {
    if (!g_pending) return -1;
    hq_rsp rsp;
    int err = read_rsp(&rsp);
    g_pending = 0;
    if (!err) g_dsp_us_async += rsp.usecs;
    if (err || rsp.status) {
        fprintf(stderr, "npu: swiglu failed 0x%x/0x%x\n", err, rsp.status);
        return -1;
    }
    memcpy(y, g_io + g_pending_y_off, sizeof(float) * n_out);
    g_calls++;
    return 0;
}

#else

int hq_npu_init(const char *libdir) { (void) libdir; return -1; }
size_t hq_npu_place(gguf_ctx *g, int (*eligible)(const gguf_tensor *t, void *u), void *u, size_t min_bytes) {
    (void) g; (void) eligible; (void) u; (void) min_bytes;
    return 0;
}
int hq_npu_matvec(const gguf_tensor *W, const float *x, float *y) { (void) W; (void) x; (void) y; return -1; }
int hq_npu_matvec_submit(const gguf_tensor *W, const float *x) { (void) W; (void) x; return -1; }
void hq_npu_stats(double *ms, long *calls) { *ms = 0; *calls = 0; }
void hq_npu_dsp_stats(double *sync_ms, double *async_ms) { *sync_ms = 0; *async_ms = 0; }
int hq_npu_swiglu_submit(const gguf_tensor *W1, const gguf_tensor *W2, const gguf_tensor *W3, const float *x) {
    (void) W1; (void) W2; (void) W3; (void) x;
    return -1;
}
int hq_npu_swiglu_wait(float *y, int n_out) { (void) y; (void) n_out; return -1; }
int hq_npu_tile_kind(int type) { (void) type; return -1; }
size_t hq_npu_tile_bytes(int kind, int n_in, int n_out) { (void) kind; (void) n_in; (void) n_out; return 0; }
int hq_npu_repack(int type, const void *src, int n_in, int n_out, void *dst) { (void) type; (void) src; (void) n_in; (void) n_out; (void) dst; return -1; }
void *hq_npu_alloc_mapped(size_t bytes, unsigned *slot) { (void) bytes; (void) slot; return NULL; }
unsigned hq_npu_dense_slot(void) { return 0; }
int hq_npu_experts_submit(const hq_npu_expert_loc *const *ex, const float *w, int n, const float *x, int n_in, int n_mid, int n_out) {
    (void) ex; (void) w; (void) n; (void) x; (void) n_in; (void) n_mid; (void) n_out;
    return -1;
}
int hq_npu_async_wait(float *y, int n_out) { (void) y; (void) n_out; return -1; }
int hq_npu_matvec_multi(const gguf_tensor *W, const float *X, float *Y, int nt) { (void) W; (void) X; (void) Y; (void) nt; return -1; }

#endif
