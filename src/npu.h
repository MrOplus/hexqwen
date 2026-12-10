// Offload of large dense matvecs to the Hexagon NPU (Android, -DHQ_NPU). Without HQ_NPU these are no-ops.
#pragma once
#include <stddef.h>

#include "gguf.h"

// open the NPU session; libdir holds libhqnpu_skel.so. Returns 0 on success.
int hq_npu_init(const char *libdir);
// repack every eligible tensor (type with an NPU kernel, nbytes >= min_bytes) into one shared buffer
// and mark it (t->npu_kind/npu_off). Returns bytes placed on the NPU.
size_t hq_npu_place(gguf_ctx *g, int (*eligible)(const gguf_tensor *t, void *u), void *u, size_t min_bytes);
// y = W x on the NPU for a placed tensor; returns 0 on success
int hq_npu_matvec(const gguf_tensor *W, const float *x, float *y);
// asynchronous y = W x: submit, do CPU work, then hq_npu_async_wait(y, n_out); one in flight at a time
int hq_npu_matvec_submit(const gguf_tensor *W, const float *x);
// Y[t] = W X[t] for nt activation columns; weights are read once per packet
int hq_npu_matvec_multi(const gguf_tensor *W, const float *X, float *Y, int nt);
void hq_npu_stats(double *ms, long *calls);
// time the DSP itself reported busy: blocking calls, and asynchronous (shared expert) packets
void hq_npu_dsp_stats(double *sync_ms, double *async_ms);
// asynchronous y = W3 (silu(W1 x) * (W2 x)) on the NPU; submit returns 0 if the NPU took it, then wait
// collects the result. No other NPU call may run in between.
int hq_npu_swiglu_submit(const gguf_tensor *W1, const gguf_tensor *W2, const gguf_tensor *W3, const float *x);
int hq_npu_swiglu_wait(float *y, int n_out);

// ---- routed experts on the NPU
typedef struct {
    int on_npu;
    unsigned slot, gate_off, up_off, down_off, kg, ku, kd;
} hq_npu_expert_loc;
int hq_npu_tile_kind(int type);  // -1 if the NPU cannot run this weight type
size_t hq_npu_tile_bytes(int kind, int n_in, int n_out);
int hq_npu_repack(int type, const void *src, int n_in, int n_out, void *dst);
// allocate shared memory mapped into the NPU; returns host pointer and the NPU slot
void *hq_npu_alloc_mapped(size_t bytes, unsigned *slot);
unsigned hq_npu_dense_slot(void);
// asynchronous sum_e w_e * down_e(silu(gate_e x) * up_e x) for n experts (the shared expert can be one of them)
int hq_npu_experts_submit(const hq_npu_expert_loc *const *ex, const float *w, int n, const float *x, int n_in, int n_mid, int n_out);
int hq_npu_async_wait(float *y, int n_out);
