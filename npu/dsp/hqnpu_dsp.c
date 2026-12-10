// hexqwen NPU module (runs on the cDSP / HTP). Step 1: hardware info, power-up, DDR read bandwidth.
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <qurt.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "hqnpu.h"

#include "hq_dma.h"
#include "hq_tiles.h"

#define HQ_MAX_SLOTS 8

struct hq_handle {
    int powered;
    uint8_t *slot_va[HQ_MAX_SLOTS];
    uint64_t slot_size[HQ_MAX_SLOTS];
    int slot_fd[HQ_MAX_SLOTS];
    unsigned int vtcm_rctx;
    uint8_t *vtcm;
    unsigned int vtcm_size;
};

static int vtcm_get(struct hq_handle *hh) {
    if (hh->vtcm) return 0;
    unsigned int total = 0, avail = 0;
    compute_res_vtcm_page_t tl, al;
    HAP_compute_res_query_VTCM(0, &total, &tl, &avail, &al);
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, total, total, total);
    unsigned int rctx = HAP_compute_res_acquire(&attr, 1000000);
    if (!rctx) return -1;
    void *ptr = NULL;
    unsigned int sz = 0;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &ptr, &sz) != 0 || !ptr) {
        HAP_compute_res_release(rctx);
        return -1;
    }
    hh->vtcm_rctx = rctx;
    hh->vtcm = ptr;
    hh->vtcm_size = sz;
    return 0;
}

AEEResult hqnpu_open(const char *uri, remote_handle64 *h) {
    struct hq_handle *hh = calloc(1, sizeof(*hh));
    if (!hh) return AEE_ENOMEMORY;
    *h = (remote_handle64) hh;
    return AEE_SUCCESS;
}

AEEResult hqnpu_close(remote_handle64 h) {
    struct hq_handle *hh = (struct hq_handle *) h;
    if (hh && hh->vtcm_rctx) HAP_compute_res_release(hh->vtcm_rctx);
    free((void *) h);
    return AEE_SUCCESS;
}

AEEResult hqnpu_hwinfo(remote_handle64 h, uint32_t *n_threads, uint32_t *n_hvx, uint64_t *vtcm_size, uint32_t *arch) {
    qurt_sysenv_max_hthreads_t hw;
    qurt_sysenv_get_max_hw_threads(&hw);
    *n_threads = hw.max_hthreads;
    *n_hvx = (qurt_hvx_get_units() >> 8) & 0xFF;
    unsigned int vsize = 0, vavail = 0;
    compute_res_vtcm_page_t total_layout, avail_layout;
    *vtcm_size = 0;
    if (HAP_compute_res_query_VTCM(0, &vsize, &total_layout, &vavail, &avail_layout) == 0) *vtcm_size = vsize;
    *arch = __HEXAGON_ARCH__;
    return AEE_SUCCESS;
}

AEEResult hqnpu_power_on(remote_handle64 h) {
    struct hq_handle *hh = (struct hq_handle *) h;
    HAP_power_request_t r;
    int err;

    memset(&r, 0, sizeof(r));
    r.type = HAP_power_set_apptype;
    r.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    if ((err = HAP_power_set((void *) hh, &r)) != 0) return err;

    memset(&r, 0, sizeof(r));
    r.type = HAP_power_set_DCVS_v3;
    r.dcvs_v3.set_dcvs_enable = TRUE;
    r.dcvs_v3.dcvs_enable = FALSE;
    r.dcvs_v3.set_bus_params = TRUE;
    r.dcvs_v3.bus_params.min_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.bus_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_core_params = TRUE;
    r.dcvs_v3.core_params.min_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.core_params.max_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    r.dcvs_v3.set_sleep_disable = TRUE;
    r.dcvs_v3.sleep_disable = TRUE;
    if ((err = HAP_power_set((void *) hh, &r)) != 0) return err;

    memset(&r, 0, sizeof(r));
    r.type = HAP_power_set_HVX;
    r.hvx.power_up = TRUE;
    if ((err = HAP_power_set((void *) hh, &r)) != 0) return err;
    hh->powered = 1;
    return AEE_SUCCESS;
}

// ---------------------------------------------------------------- read bandwidth

typedef struct {
    const uint8_t *p;
    size_t n;
    uint32_t iters;
    uint32_t sum;
    qurt_thread_t tid;
    void *stack;
} rd_job;

static void rd_worker(void *arg) {
    rd_job *j = arg;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    for (uint32_t it = 0; it < j->iters; it++) {
        const HVX_Vector *v = (const HVX_Vector *) j->p;
        size_t nv = j->n / 128;
        for (size_t i = 0; i + 4 <= nv; i += 4) {
            acc0 = Q6_Vw_vadd_VwVw(acc0, v[i]);
            acc1 = Q6_Vw_vadd_VwVw(acc1, v[i + 1]);
            acc2 = Q6_Vw_vadd_VwVw(acc2, v[i + 2]);
            acc3 = Q6_Vw_vadd_VwVw(acc3, v[i + 3]);
        }
    }
    acc0 = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(acc0, acc1), Q6_Vw_vadd_VwVw(acc2, acc3));
    uint32_t tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *) tmp = acc0;
    uint32_t s = 0;
    for (int i = 0; i < 32; i++) s += tmp[i];
    j->sum = s;
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

AEEResult hqnpu_bench_read(remote_handle64 h, const uint8_t *buf, int buf_len, uint32_t n_threads, uint32_t iters,
                           uint64_t *usecs, uint32_t *checksum) {
    if (n_threads < 1 || n_threads > 8) return AEE_EBADPARM;
    rd_job jobs[8];
    size_t chunk = ((size_t) buf_len / n_threads) & ~(size_t) 511;
    const uint8_t *base = (const uint8_t *) (((uintptr_t) buf + 127) & ~(uintptr_t) 127);
    uint64_t t0 = HAP_perf_get_time_us();
    for (uint32_t i = 0; i < n_threads; i++) {
        jobs[i].p = base + i * chunk;
        jobs[i].n = chunk - 128;
        jobs[i].iters = iters;
        jobs[i].sum = 0;
        jobs[i].stack = malloc(16384);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, jobs[i].stack);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
        qurt_thread_attr_set_name(&attr, "hq_rd");
        if (qurt_thread_create(&jobs[i].tid, &attr, rd_worker, &jobs[i]) != QURT_EOK) return AEE_EFAILED;
    }
    uint32_t s = 0;
    for (uint32_t i = 0; i < n_threads; i++) {
        int status;
        qurt_thread_join(jobs[i].tid, &status);
        s += jobs[i].sum;
        free(jobs[i].stack);
    }
    *usecs = HAP_perf_get_time_us() - t0;
    *checksum = s;
    return AEE_SUCCESS;
}

// ---------------------------------------------------------------- DMA bandwidth

typedef struct {
    const uint8_t *p;
    size_t n;
    uint8_t *vtcm;
    uint32_t chunk, depth, iters;
    hq_dma_ring *ring;
    qurt_thread_t tid;
    void *stack;
} dma_job;

static void dma_worker(void *arg) {
    dma_job *j = arg;
    hq_dma_init(j->ring);
    uint32_t inflight = 0, k = 0;
    for (uint32_t it = 0; it < j->iters; it++) {
        for (size_t off = 0; off + j->chunk <= j->n; off += j->chunk) {
            if (inflight == j->depth) { hq_dma_pop(j->ring); inflight--; }
            hq_dma_push(j->ring, j->vtcm + (size_t) (k % j->depth) * j->chunk, j->p + off, j->chunk);
            inflight++;
            k++;
        }
    }
    while (inflight--) hq_dma_pop(j->ring);
    qurt_thread_exit(0);
}

AEEResult hqnpu_bench_dma(remote_handle64 h, const uint8_t *buf, int buf_len, uint32_t n_threads, uint32_t chunk,
                          uint32_t depth, uint32_t iters, uint64_t *usecs) {
    struct hq_handle *hh = (struct hq_handle *) h;
    if (n_threads < 1 || n_threads > 6 || depth < 1 || depth > HQ_DMA_CAP - 1) return AEE_EBADPARM;
    if (vtcm_get(hh)) return AEE_ENOMEMORY;
    if ((size_t) chunk * depth * n_threads > hh->vtcm_size) return AEE_EBADPARM;
    dma_job jobs[6];
    size_t region = ((size_t) buf_len / n_threads) & ~(size_t) 4095;
    uint64_t t0 = HAP_perf_get_time_us();
    for (uint32_t i = 0; i < n_threads; i++) {
        jobs[i].p = buf + i * region;
        jobs[i].n = region;
        jobs[i].vtcm = hh->vtcm + (size_t) i * chunk * depth;
        jobs[i].chunk = chunk;
        jobs[i].depth = depth;
        jobs[i].iters = iters;
        jobs[i].ring = memalign(128, sizeof(hq_dma_ring));
        jobs[i].stack = malloc(16384);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, jobs[i].stack);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
        qurt_thread_attr_set_name(&attr, "hq_dma");
        if (qurt_thread_create(&jobs[i].tid, &attr, dma_worker, &jobs[i]) != QURT_EOK) return AEE_EFAILED;
    }
    for (uint32_t i = 0; i < n_threads; i++) {
        int status;
        qurt_thread_join(jobs[i].tid, &status);
        free(jobs[i].ring);
        free(jobs[i].stack);
    }
    *usecs = HAP_perf_get_time_us() - t0;
    return AEE_SUCCESS;
}
// ---------------------------------------------------------------- buffers mapped from the host

AEEResult hqnpu_map_fd(remote_handle64 h, uint32_t fd, uint64_t size, uint32_t *slot) {
    struct hq_handle *hh = (struct hq_handle *) h;
    for (int i = 0; i < HQ_MAX_SLOTS; i++) {
        if (hh->slot_va[i] && hh->slot_fd[i] == (int) fd) { *slot = i; return AEE_SUCCESS; }
    }
    for (int i = 0; i < HQ_MAX_SLOTS; i++) {
        if (hh->slot_va[i]) continue;
        void *va = HAP_mmap2(NULL, (size_t) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
        if (va == (void *) -1 || va == NULL) return AEE_EFAILED;
        // touch every page with a CPU load so the whole mapping is in place before the DMA engine reads it
        // (without this, the start of large buffers read wrong data by DMA until something else touched it)
        volatile const uint8_t *pv = (volatile const uint8_t *) va;
        uint32_t sink = 0;
        for (size_t o = 0; o < (size_t) size; o += 4096) sink += pv[o];
        (void) sink;
        hh->slot_va[i] = va;
        hh->slot_size[i] = size;
        hh->slot_fd[i] = fd;
        *slot = i;
        return AEE_SUCCESS;
    }
    return AEE_ENOMEMORY;
}

// ---------------------------------------------------------------- q8t matvec

typedef struct {
    const uint8_t *w;      // first row group of this thread (DDR)
    uint32_t n_groups;     // row groups for this thread
    uint32_t n_kt;
    uint32_t group_bytes;
    uint8_t *vtcm;         // 2 x group_bytes
    const int8_t *x8;      // n_in int8 (L2-cached)
    const float *xs;       // n_kt scales
    float *y;              // 32 * n_groups outputs
    qurt_thread_t tid;
    void *stack;
} mv_job;

static void q8t_group(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, float *y32) {
    HVX_Vector accf = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        const HVX_Vector *w = (const HVX_Vector *) (g + (size_t) kt * HQ_Q8T_TILE_BYTES);
        const int32_t *xw = (const int32_t *) (x8 + kt * 32);
        HVX_Vector acc = Q6_V_vzero();
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[0], Q6_V_vsplat_R(xw[0]));
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[1], Q6_V_vsplat_R(xw[1]));
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[2], Q6_V_vsplat_R(xw[2]));
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[3], Q6_V_vsplat_R(xw[3]));
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[4], Q6_V_vsplat_R(xw[4]));
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[5], Q6_V_vsplat_R(xw[5]));
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[6], Q6_V_vsplat_R(xw[6]));
        acc = Q6_Vw_vrmpyacc_VwVbVb(acc, w[7], Q6_V_vsplat_R(xw[7]));
        union { float f; int32_t i; } s = {xs[kt]};
        HVX_Vector scale = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w[8], Q6_V_vsplat_R(s.i)));
        HVX_Vector prod = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc), scale);
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, prod);
    }
    *(HVX_Vector *) y32 = Q6_Vsf_equals_Vqf32(accf);
}

static void mv_worker(void *arg) {
    mv_job *j = arg;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    hq_dma_ring ring __attribute__((aligned(128)));
    hq_dma_init(&ring);
    float y32[32] __attribute__((aligned(128)));
    if (j->n_groups) hq_dma_push(&ring, j->vtcm, j->w, j->group_bytes);
    for (uint32_t g = 0; g < j->n_groups; g++) {
        uint8_t *cur = j->vtcm + (size_t) (g & 1) * j->group_bytes;
        if (g + 1 < j->n_groups)
            hq_dma_push(&ring, j->vtcm + (size_t) ((g + 1) & 1) * j->group_bytes, j->w + (size_t) (g + 1) * j->group_bytes, j->group_bytes);
        hq_dma_pop(&ring);
        q8t_group(cur, j->n_kt, j->x8, j->xs, y32);
        memcpy(j->y + (size_t) g * 32, y32, sizeof(y32));
    }
    qurt_hvx_unlock();
    qurt_thread_exit(0);
}

AEEResult hqnpu_matvec_q8t(remote_handle64 h, uint32_t slot, uint32_t offset, uint32_t n_in, uint32_t n_out,
                           const uint8_t *xq, int xq_len, float *y, int y_len, uint64_t *usecs) {
    struct hq_handle *hh = (struct hq_handle *) h;
    uint64_t t0 = HAP_perf_get_time_us();
    if (slot >= HQ_MAX_SLOTS || !hh->slot_va[slot] || n_in % 32 || n_out % 32) return AEE_EBADPARM;
    if (xq_len < (int) (n_in + n_in / 32 * 4) || y_len < (int) n_out) return AEE_EBADPARM;
    if (vtcm_get(hh)) return AEE_ENOMEMORY;
    uint32_t n_kt = n_in / 32, n_ct = n_out / 32, gb = hq_q8t_group_bytes(n_in);
    if ((uint64_t) offset + (uint64_t) n_ct * gb > hh->slot_size[slot]) return AEE_EBADPARM;

    static int8_t x8[16384] __attribute__((aligned(128)));
    static float xs[512] __attribute__((aligned(128)));
    memcpy(x8, xq, n_in);
    memcpy(xs, xq + n_in, n_kt * 4);

    uint32_t T = n_ct < 4 ? n_ct : 4;
    if ((size_t) T * 2 * gb > hh->vtcm_size) T = hh->vtcm_size / (2 * gb);
    if (T == 0) return AEE_ENOMEMORY;
    mv_job jobs[4];
    uint32_t per = (n_ct + T - 1) / T, g0 = 0;
    const uint8_t *wbase = hh->slot_va[slot] + offset;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t cnt = g0 + per <= n_ct ? per : n_ct - g0;
        jobs[t] = (mv_job){wbase + (size_t) g0 * gb, cnt, n_kt, gb, hh->vtcm + (size_t) t * 2 * gb, x8, xs, y + (size_t) g0 * 32, 0, 0};
        g0 += cnt;
        if (t == 0) continue;  // thread 0 work runs on this thread below
        jobs[t].stack = malloc(16384);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, jobs[t].stack);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
        qurt_thread_attr_set_name(&attr, "hq_mv");
        if (qurt_thread_create(&jobs[t].tid, &attr, mv_worker, &jobs[t]) != QURT_EOK) return AEE_EFAILED;
    }
    // run job 0 inline (same body as mv_worker without thread exit)
    {
        mv_job *j = &jobs[0];
        qurt_hvx_lock(QURT_HVX_MODE_128B);
        hq_dma_ring ring __attribute__((aligned(128)));
        hq_dma_init(&ring);
        float y32[32] __attribute__((aligned(128)));
        if (j->n_groups) hq_dma_push(&ring, j->vtcm, j->w, j->group_bytes);
        for (uint32_t g = 0; g < j->n_groups; g++) {
            uint8_t *cur = j->vtcm + (size_t) (g & 1) * j->group_bytes;
            if (g + 1 < j->n_groups)
                hq_dma_push(&ring, j->vtcm + (size_t) ((g + 1) & 1) * j->group_bytes, j->w + (size_t) (g + 1) * j->group_bytes, j->group_bytes);
            hq_dma_pop(&ring);
            q8t_group(cur, j->n_kt, j->x8, j->xs, y32);
            memcpy(j->y + (size_t) g * 32, y32, sizeof(y32));
        }
        qurt_hvx_unlock();
    }
    for (uint32_t t = 1; t < T; t++) {
        int status;
        qurt_thread_join(jobs[t].tid, &status);
        free(jobs[t].stack);
    }
    *usecs = HAP_perf_get_time_us() - t0;
    return AEE_SUCCESS;
}
// ---------------------------------------------------------------- generic tiled matvec (q8t, q4t, q5t, i4t)

static const uint8_t kvalues_iq4nl_lut[128] __attribute__((aligned(128))) = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0,
    0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0, 0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0,
};

typedef void (*group_fn)(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs, float *y32, uint8_t *aux);

static inline HVX_Vector splat_f(float f) {
    union { float f; int32_t i; } u = {f};
    return Q6_V_vsplat_R(u.i);
}

static void q8t_group_g(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs, float *y32, uint8_t *aux) {
    (void) bs; (void) aux;
    q8t_group(g, n_kt, x8, xs, y32);
}

// value = scale*q - min, q unsigned 4 or 5 bits; HB: tile has a bit-4 plane at vector 4
#define DEF_QKT_GROUP(NAME, HB, NVEC)                                                                        \
static void NAME(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs,       \
                 float *y32, uint8_t *aux) {                                                                 \
    (void) aux;                                                                                              \
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F), one = Q6_Vb_vsplat_R(1);                                   \
    HVX_Vector accf = Q6_V_vzero();                                                                          \
    for (uint32_t kt = 0; kt < n_kt; kt++) {                                                                 \
        const HVX_Vector *w = (const HVX_Vector *) (g + (size_t) kt * (NVEC) * 128);                        \
        const int32_t *xw = (const int32_t *) (x8 + kt * 32);                                                \
        HVX_Vector acc = Q6_V_vzero();                                                                       \
        for (int p = 0; p < 4; p++) {                                                                        \
            HVX_Vector lo = Q6_V_vand_VV(w[p], m0f);                                                         \
            HVX_Vector hi = Q6_Vub_vlsr_VubR(w[p], 4);                                                       \
            if (HB) {                                                                                        \
                HVX_Vector blo = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(w[4], 2 * p), one);                           \
                HVX_Vector bhi = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(w[4], 2 * p + 1), one);                       \
                lo = Q6_V_vor_VV(lo, Q6_Vh_vasl_VhR(blo, 4));                                                \
                hi = Q6_V_vor_VV(hi, Q6_Vh_vasl_VhR(bhi, 4));                                                \
            }                                                                                                \
            acc = Q6_Vw_vrmpyacc_VwVubVb(acc, lo, Q6_V_vsplat_R(xw[2 * p]));                                 \
            acc = Q6_Vw_vrmpyacc_VwVubVb(acc, hi, Q6_V_vsplat_R(xw[2 * p + 1]));                             \
        }                                                                                                    \
        HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w[(NVEC) - 2], splat_f(xs[kt])));           \
        HVX_Vector t = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc), sc);                                      \
        HVX_Vector mn = Q6_Vqf32_vmpy_VsfVsf(w[(NVEC) - 1], splat_f(bs[kt]));                                \
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, Q6_Vqf32_vsub_Vqf32Vqf32(t, mn));                              \
    }                                                                                                        \
    *(HVX_Vector *) y32 = Q6_Vsf_equals_Vqf32(accf);                                                         \
}
DEF_QKT_GROUP(q4t_group, 0, 6)
DEF_QKT_GROUP(q5t_group, 1, 7)

// q4h / q5h: same, scale and min as fp16 in the last vector (one vcvt gives both as fp32 vectors)
#define DEF_QKH_GROUP(NAME, HB, NVEC)                                                                        \
static void NAME(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs,       \
                 float *y32, uint8_t *aux) {                                                                 \
    (void) aux;                                                                                              \
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F), one = Q6_Vb_vsplat_R(1);                                   \
    const HVX_Vector one_hf = Q6_Vh_vsplat_R(0x3C00);                                                        \
    HVX_Vector accf = Q6_V_vzero();                                                                          \
    for (uint32_t kt = 0; kt < n_kt; kt++) {                                                                 \
        const HVX_Vector *w = (const HVX_Vector *) (g + (size_t) kt * (NVEC) * 128);                        \
        const int32_t *xw = (const int32_t *) (x8 + kt * 32);                                                \
        HVX_Vector acc = Q6_V_vzero();                                                                       \
        for (int p = 0; p < 4; p++) {                                                                        \
            HVX_Vector lo = Q6_V_vand_VV(w[p], m0f);                                                         \
            HVX_Vector hi = Q6_Vub_vlsr_VubR(w[p], 4);                                                       \
            if (HB) {                                                                                        \
                HVX_Vector blo = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(w[4], 2 * p), one);                           \
                HVX_Vector bhi = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(w[4], 2 * p + 1), one);                       \
                lo = Q6_V_vor_VV(lo, Q6_Vh_vasl_VhR(blo, 4));                                                \
                hi = Q6_V_vor_VV(hi, Q6_Vh_vasl_VhR(bhi, 4));                                                \
            }                                                                                                \
            acc = Q6_Vw_vrmpyacc_VwVubVb(acc, lo, Q6_V_vsplat_R(xw[2 * p]));                                 \
            acc = Q6_Vw_vrmpyacc_VwVubVb(acc, hi, Q6_V_vsplat_R(xw[2 * p + 1]));                             \
        }                                                                                                    \
        HVX_VectorPair smq = Q6_Wqf32_vmpy_VhfVhf(w[(NVEC) - 1], one_hf);                                    \
        HVX_Vector s_sf = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(smq)), m_sf = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(smq));   \
        HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s_sf, splat_f(xs[kt])));                    \
        HVX_Vector t = Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc), sc);                                      \
        HVX_Vector mn = Q6_Vqf32_vmpy_VsfVsf(m_sf, splat_f(bs[kt]));                                         \
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, Q6_Vqf32_vsub_Vqf32Vqf32(t, mn));                              \
    }                                                                                                        \
    *(HVX_Vector *) y32 = Q6_Vsf_equals_Vqf32(accf);                                                         \
}
DEF_QKH_GROUP(q4h_group, 0, 5)
DEF_QKH_GROUP(q5h_group, 1, 6)

static void i4t_group(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs, float *y32, uint8_t *aux) {
    (void) bs; (void) aux;
    const HVX_Vector m0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector lut = *(const HVX_Vector *) kvalues_iq4nl_lut;
    HVX_Vector accf = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        const HVX_Vector *w = (const HVX_Vector *) (g + (size_t) kt * 5 * 128);
        const int32_t *xw = (const int32_t *) (x8 + kt * 32);
        HVX_Vector acc = Q6_V_vzero();
        for (int p = 0; p < 4; p++) {
            HVX_Vector lo = Q6_Vb_vlut32_VbVbI(Q6_V_vand_VV(w[p], m0f), lut, 0);
            HVX_Vector hi = Q6_Vb_vlut32_VbVbI(Q6_Vub_vlsr_VubR(w[p], 4), lut, 0);
            acc = Q6_Vw_vrmpyacc_VwVbVb(acc, lo, Q6_V_vsplat_R(xw[2 * p]));
            acc = Q6_Vw_vrmpyacc_VwVbVb(acc, hi, Q6_V_vsplat_R(xw[2 * p + 1]));
        }
        HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w[4], splat_f(xs[kt])));
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc), sc));
    }
    *(HVX_Vector *) y32 = Q6_Vsf_equals_Vqf32(accf);
}

#include "iq3s_grid.h"

// IQ3_S: aux = 8 gather destination vectors (VTCM); g_grid_vtcm = 2 KB iq3s_grid copy (VTCM)
static uint32_t g_grid_vtcm;
static void i3t_group(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs, float *y32, uint8_t *aux) {
    (void) bs;
    HVX_Vector *dst = (HVX_Vector *) aux;
    const uint32_t grid = g_grid_vtcm;
    const HVX_Vector one_w = Q6_V_vsplat_R(1), zero = Q6_V_vzero();
    HVX_Vector accf = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        const HVX_Vector *w = (const HVX_Vector *) (g + (size_t) kt * 5 * 128);
        const int32_t *xw = (const int32_t *) (x8 + kt * 32);
        HVX_VectorPair a0 = Q6_Wuh_vunpack_Vub(w[0]), a1 = Q6_Wuh_vunpack_Vub(w[1]);
        HVX_VectorPair p0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(a0)), p1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(a0));
        HVX_VectorPair p2 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(a1)), p3 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(a1));
        HVX_Vector idx[8] = {Q6_V_lo_W(p0), Q6_V_hi_W(p0), Q6_V_lo_W(p1), Q6_V_hi_W(p1),
                             Q6_V_lo_W(p2), Q6_V_hi_W(p2), Q6_V_lo_W(p3), Q6_V_hi_W(p3)};
        HVX_Vector hb = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(w[2]))));
        for (int gi = 0; gi < 8; gi++) {
            HVX_Vector h9 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(hb, gi), one_w), 8);
            HVX_Vector off = Q6_Vw_vasl_VwR(Q6_V_vor_VV(idx[gi], h9), 2);
            Q6_vgather_ARMVw(&dst[gi], grid, 2047, off);
        }
        HVX_Vector acc = Q6_V_vzero();
        for (int gi = 0; gi < 8; gi++) {
            HVX_Vector v = dst[gi];
            HVX_Vector sm = Q6_V_vand_VV(w[3], Q6_Vb_vsplat_R(1 << gi));
            HVX_VectorPred neg = Q6_Q_vcmp_gt_VubVub(sm, zero);
            v = Q6_V_vmux_QVV(neg, Q6_Vb_vsub_VbVb(zero, v), v);
            acc = Q6_Vw_vrmpyacc_VwVbVb(acc, v, Q6_V_vsplat_R(xw[gi]));
        }
        HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w[4], splat_f(xs[kt])));
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc), sc));
    }
    *(HVX_Vector *) y32 = Q6_Vsf_equals_Vqf32(accf);
}

#include "iq2xxs_grid.h"

// IQ2_XXS: same pattern as IQ3_S; each 8-value grid row is two 4-byte halves (gather offsets idx*8 + 4h)
static uint32_t g_grid2_vtcm;
static void i2t_group(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs, float *y32, uint8_t *aux) {
    (void) bs;
    HVX_Vector *dst = (HVX_Vector *) aux;
    const uint32_t grid = g_grid2_vtcm;
    const HVX_Vector four = Q6_V_vsplat_R(4), zero = Q6_V_vzero();
    HVX_Vector accf = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        const HVX_Vector *w = (const HVX_Vector *) (g + (size_t) kt * 3 * 128);
        const int32_t *xw = (const int32_t *) (x8 + kt * 32);
        HVX_VectorPair a0 = Q6_Wuh_vunpack_Vub(w[0]);
        HVX_VectorPair p0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(a0)), p1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(a0));
        HVX_Vector idx[4] = {Q6_V_lo_W(p0), Q6_V_hi_W(p0), Q6_V_lo_W(p1), Q6_V_hi_W(p1)};
        for (int l = 0; l < 4; l++) {
            HVX_Vector off = Q6_Vw_vasl_VwR(idx[l], 3);
            Q6_vgather_ARMVw(&dst[2 * l], grid, 2047, off);
            Q6_vgather_ARMVw(&dst[2 * l + 1], grid, 2047, Q6_Vw_vadd_VwVw(off, four));
        }
        HVX_Vector acc = Q6_V_vzero();
        for (int gi = 0; gi < 8; gi++) {
            HVX_Vector v = dst[gi];
            HVX_Vector sm = Q6_V_vand_VV(w[1], Q6_Vb_vsplat_R(1 << gi));
            HVX_VectorPred neg = Q6_Q_vcmp_gt_VubVub(sm, zero);
            v = Q6_V_vmux_QVV(neg, Q6_Vb_vsub_VbVb(zero, v), v);
            acc = Q6_Vw_vrmpyacc_VwVbVb(acc, v, Q6_V_vsplat_R(xw[gi]));
        }
        HVX_Vector sc = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w[2], splat_f(xs[kt])));
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc), sc));
    }
    *(HVX_Vector *) y32 = Q6_Vsf_equals_Vqf32(accf);
}

#include "iq2x_grids.h"

// IQ2_XS / IQ2_S: 9- or 10-bit indices into 8-byte grid rows, two scales per 32 values
static uint32_t g_grid_xs_vtcm, g_grid_s_vtcm;
static inline void i2x_common(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, float *y32, uint8_t *aux,
                              uint32_t grid, uint32_t grid_len_m1) {
    HVX_Vector *dst = (HVX_Vector *) aux;
    const HVX_Vector four = Q6_V_vsplat_R(4), three = Q6_V_vsplat_R(3), zero = Q6_V_vzero();
    HVX_Vector accf = Q6_V_vzero();
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        const HVX_Vector *w = (const HVX_Vector *) (g + (size_t) kt * 5 * 128);
        const int32_t *xw = (const int32_t *) (x8 + kt * 32);
        HVX_VectorPair a0 = Q6_Wuh_vunpack_Vub(w[0]);
        HVX_VectorPair p0 = Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(a0)), p1 = Q6_Wuw_vunpack_Vuh(Q6_V_hi_W(a0));
        HVX_Vector idx[4] = {Q6_V_lo_W(p0), Q6_V_hi_W(p0), Q6_V_lo_W(p1), Q6_V_hi_W(p1)};
        HVX_Vector hb = Q6_V_lo_W(Q6_Wuw_vunpack_Vuh(Q6_V_lo_W(Q6_Wuh_vunpack_Vub(w[1]))));
        for (int l = 0; l < 4; l++) {
            HVX_Vector hi = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(hb, 2 * l), three), 8);
            HVX_Vector off = Q6_Vw_vasl_VwR(Q6_V_vor_VV(idx[l], hi), 3);
            Q6_vgather_ARMVw(&dst[2 * l], grid, grid_len_m1, off);
            Q6_vgather_ARMVw(&dst[2 * l + 1], grid, grid_len_m1, Q6_Vw_vadd_VwVw(off, four));
        }
        HVX_Vector acc_a = Q6_V_vzero(), acc_b = Q6_V_vzero();
        for (int gi = 0; gi < 8; gi++) {
            HVX_Vector v = dst[gi];
            HVX_Vector sm = Q6_V_vand_VV(w[2], Q6_Vb_vsplat_R(1 << gi));
            HVX_VectorPred neg = Q6_Q_vcmp_gt_VubVub(sm, zero);
            v = Q6_V_vmux_QVV(neg, Q6_Vb_vsub_VbVb(zero, v), v);
            if (gi < 4) acc_a = Q6_Vw_vrmpyacc_VwVbVb(acc_a, v, Q6_V_vsplat_R(xw[gi]));
            else acc_b = Q6_Vw_vrmpyacc_VwVbVb(acc_b, v, Q6_V_vsplat_R(xw[gi]));
        }
        HVX_Vector xsv = splat_f(xs[kt]);
        HVX_Vector sa = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w[3], xsv));
        HVX_Vector sb = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(w[4], xsv));
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc_a), sa));
        accf = Q6_Vqf32_vadd_Vqf32Vqf32(accf, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(acc_b), sb));
    }
    *(HVX_Vector *) y32 = Q6_Vsf_equals_Vqf32(accf);
}
static void i2x_group(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs, float *y32, uint8_t *aux) {
    (void) bs;
    i2x_common(g, n_kt, x8, xs, y32, aux, g_grid_xs_vtcm, 4095);
}
static void i2s_group(const uint8_t *g, uint32_t n_kt, const int8_t *x8, const float *xs, const float *bs, float *y32, uint8_t *aux) {
    (void) bs;
    i2x_common(g, n_kt, x8, xs, y32, aux, g_grid_s_vtcm, 8191);
}

typedef struct {
    group_fn fn;
    const uint8_t *w;
    uint32_t n_groups, n_kt, group_bytes;
    uint8_t *vtcm;
    const int8_t *x8;
    const float *xs, *bs;
    float *y;
    qurt_thread_t tid;
    void *stack;
    uint8_t *aux;  // per-thread VTCM scratch (gather destinations); the codebook sits right after it
    uint32_t n_cols, n_out, x_stride;  // several activation columns share each weight group in VTCM
} tj_job;

static void tj_run(tj_job *j) {
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    hq_dma_ring ring __attribute__((aligned(128)));
    hq_dma_init(&ring);
    float y32[32] __attribute__((aligned(128)));
    if (j->n_groups) hq_dma_push(&ring, j->vtcm, j->w, j->group_bytes);
    for (uint32_t g = 0; g < j->n_groups; g++) {
        uint8_t *cur = j->vtcm + (size_t) (g & 1) * j->group_bytes;
        if (g + 1 < j->n_groups)
            hq_dma_push(&ring, j->vtcm + (size_t) ((g + 1) & 1) * j->group_bytes, j->w + (size_t) (g + 1) * j->group_bytes, j->group_bytes);
        hq_dma_pop(&ring);
        for (uint32_t col = 0; col < j->n_cols; col++) {
            j->fn(cur, j->n_kt, j->x8 + (size_t) col * j->x_stride, j->xs + (size_t) col * j->n_kt, j->bs + (size_t) col * j->n_kt, y32, j->aux);
            memcpy(j->y + (size_t) col * j->n_out + (size_t) g * 32, y32, sizeof(y32));
        }
    }
    qurt_hvx_unlock();
}

static void tj_worker(void *arg) {
    tj_run((tj_job *) arg);
    qurt_thread_exit(0);
}

// persistent worker pool (workers 1..3; the caller runs job 0)
#define POOL_N 4
static qurt_sem_t pool_work[POOL_N], pool_done;
static tj_job *volatile pool_jobs;
static qurt_thread_t pool_tid[POOL_N];
static void *pool_stack[POOL_N];
static volatile int pool_ready, pool_stop;

static void pool_worker(void *arg) {
    int i = (int) (intptr_t) arg;
    for (;;) {
        qurt_sem_down(&pool_work[i]);
        if (pool_stop) break;
        tj_run(&pool_jobs[i]);
        qurt_sem_up(&pool_done);
    }
    qurt_thread_exit(0);
}

static int pool_start(void) {
    if (pool_ready) return 0;
    qurt_sem_init_val(&pool_done, 0);
    for (int i = 1; i < POOL_N; i++) {
        qurt_sem_init_val(&pool_work[i], 0);
        pool_stack[i] = malloc(16384);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, pool_stack[i]);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
        qurt_thread_attr_set_name(&attr, "hq_pool");
        if (qurt_thread_create(&pool_tid[i], &attr, pool_worker, (void *) (intptr_t) i) != QURT_EOK) return -1;
    }
    pool_ready = 1;
    return 0;
}

// n_cols activation columns; column c of xq starts at c * (n_in + n_in/32*8) bytes, y column c at c * n_out floats
static int tiles_core_n(struct hq_handle *hh, uint32_t slot, uint32_t offset, uint32_t kind, uint32_t n_in, uint32_t n_out,
                        const uint8_t *xq, float *y, uint32_t n_cols);
static int tiles_core(struct hq_handle *hh, uint32_t slot, uint32_t offset, uint32_t kind, uint32_t n_in, uint32_t n_out,
                      const uint8_t *xq, float *y) {
    return tiles_core_n(hh, slot, offset, kind, n_in, n_out, xq, y, 1);
}
static int tiles_core_n(struct hq_handle *hh, uint32_t slot, uint32_t offset, uint32_t kind, uint32_t n_in, uint32_t n_out,
                        const uint8_t *xq, float *y, uint32_t n_cols) {
    static const group_fn fns[10] = {q8t_group_g, q4t_group, q5t_group, i4t_group, i3t_group, i2t_group, i2x_group, i2s_group,
                                     q4h_group, q5h_group};
    if (kind > 9 || slot >= HQ_MAX_SLOTS || !hh->slot_va[slot] || n_in % 32 || n_out % 32 || n_in > 16384) return AEE_EBADPARM;
    uint32_t n_kt = n_in / 32, n_ct = n_out / 32, gb = hq_tile_group_bytes(kind, n_in);
    if ((uint64_t) offset + (uint64_t) n_ct * gb > hh->slot_size[slot]) return AEE_EBADPARM;
    if (vtcm_get(hh)) return AEE_ENOMEMORY;

    static int8_t x8[64 * 8192] __attribute__((aligned(128)));
    static float xs[64 * 256] __attribute__((aligned(128))), bs[64 * 256] __attribute__((aligned(128)));
    if (n_cols < 1 || n_cols > 64 || (size_t) n_cols * n_in > sizeof(x8) || (size_t) n_cols * n_kt > 64 * 256) return AEE_EBADPARM;
    size_t xstride = n_in + (size_t) n_kt * 8;
    for (uint32_t col = 0; col < n_cols; col++) {
        const uint8_t *src = xq + col * xstride;
        memcpy(x8 + (size_t) col * n_in, src, n_in);
        memcpy(xs + (size_t) col * n_kt, src + n_in, n_kt * 4);
        memcpy(bs + (size_t) col * n_kt, src + n_in + n_kt * 4, n_kt * 4);
    }

    // VTCM layout: [thread buffers 2*gb each] ... [4 x 1 KB gather scratch][2 KB iq3s][2 KB iq2xxs][4 KB iq2xs][8 KB iq2s]
    const size_t AUX = 4 * 1024 + 2048 + 2048 + 4096 + 8192;
    uint8_t *aux_base = hh->vtcm + hh->vtcm_size - AUX;
    if (kind == HQ_TILE_I3T) {
        static uint8_t *grid_at = NULL;
        if (grid_at != aux_base + 4096) { memcpy(aux_base + 4096, iq3s_grid_bytes, 2048); grid_at = aux_base + 4096; }
        g_grid_vtcm = (uint32_t) (uintptr_t) grid_at;
    }
    if (kind == HQ_TILE_I2T) {
        static uint8_t *grid2_at = NULL;
        if (grid2_at != aux_base + 6144) { memcpy(aux_base + 6144, iq2xxs_grid_bytes, 2048); grid2_at = aux_base + 6144; }
        g_grid2_vtcm = (uint32_t) (uintptr_t) grid2_at;
    }
    if (kind == HQ_TILE_I2X) {
        static uint8_t *gx_at = NULL;
        if (gx_at != aux_base + 8192) { memcpy(aux_base + 8192, iq2xs_grid_bytes, 4096); gx_at = aux_base + 8192; }
        g_grid_xs_vtcm = (uint32_t) (uintptr_t) gx_at;
    }
    if (kind == HQ_TILE_I2S) {
        static uint8_t *gs_at = NULL;
        if (gs_at != aux_base + 12288) { memcpy(aux_base + 12288, iq2s_grid_bytes, 8192); gs_at = aux_base + 12288; }
        g_grid_s_vtcm = (uint32_t) (uintptr_t) gs_at;
    }
    uint32_t T = n_ct < 4 ? n_ct : 4;
    if ((size_t) T * 2 * gb > hh->vtcm_size - AUX) T = (hh->vtcm_size - AUX) / (2 * gb);
    if (T == 0) return AEE_ENOMEMORY;
    tj_job jobs[4];
    uint32_t per = (n_ct + T - 1) / T, g0 = 0;
    const uint8_t *wbase = hh->slot_va[slot] + offset;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t cnt = g0 >= n_ct ? 0 : (g0 + per <= n_ct ? per : n_ct - g0);
        jobs[t] = (tj_job){fns[kind], wbase + (size_t) g0 * gb, cnt, n_kt, gb, hh->vtcm + (size_t) t * 2 * gb, x8, xs, bs,
                           y + (size_t) g0 * 32, 0, 0, aux_base + (size_t) t * 1024, n_cols, n_out, n_in};
        g0 += cnt;
    }
    if (pool_ready || pool_start() == 0) {
        pool_jobs = jobs;
        for (uint32_t t = 1; t < T; t++) qurt_sem_up(&pool_work[t]);
        tj_run(&jobs[0]);
        for (uint32_t t = 1; t < T; t++) qurt_sem_down(&pool_done);
        return AEE_SUCCESS;
    }
    for (uint32_t t = 1; t < T; t++) {
        jobs[t].stack = malloc(16384);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, jobs[t].stack);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()) - 1);
        qurt_thread_attr_set_name(&attr, "hq_tj");
        if (qurt_thread_create(&jobs[t].tid, &attr, tj_worker, &jobs[t]) != QURT_EOK) return AEE_EFAILED;
    }
    tj_run(&jobs[0]);
    for (uint32_t t = 1; t < T; t++) {
        int status;
        qurt_thread_join(jobs[t].tid, &status);
        free(jobs[t].stack);
    }
    return AEE_SUCCESS;
}

AEEResult hqnpu_matvec_tiles(remote_handle64 h, uint32_t slot, uint32_t offset, uint32_t kind, uint32_t n_in, uint32_t n_out,
                             const uint8_t *xq, int xq_len, float *y, int y_len, uint64_t *usecs) {
    uint64_t t0 = HAP_perf_get_time_us();
    if (xq_len < (int) (n_in + n_in / 32 * 8) || y_len < (int) n_out) return AEE_EBADPARM;
    int err = tiles_core((struct hq_handle *) h, slot, offset, kind, n_in, n_out, xq, y);
    *usecs = HAP_perf_get_time_us() - t0;
    return err;
}
// ---------------------------------------------------------------- dspqueue service

#include <dspqueue.h>
#include "hq_proto.h"

static dspqueue_t g_queue;
static qurt_thread_t g_svc_tid;
static void *g_svc_stack;
static volatile int g_svc_stop;
static struct hq_handle *g_svc_hh;

// y = W3 (silu(W1 x) * (W2 x)); the hidden vector is small (shared expert: 512), scalar code is fine
static int op_swiglu(const hq_op *op, uint8_t *io) {
    static float g[4096] __attribute__((aligned(128))), u[4096] __attribute__((aligned(128)));
    static uint8_t hq[4096 + 512] __attribute__((aligned(128)));
    uint32_t n_mid = op->n_mid;
    if (n_mid > 4096 || n_mid % 32) return AEE_EBADPARM;
    int err = tiles_core(g_svc_hh, op->slot, op->w_off, op->k1, op->n_in, n_mid, io + op->x_off, g);
    if (!err) err = tiles_core(g_svc_hh, op->slot, op->w2_off, op->k2, op->n_in, n_mid, io + op->x_off, u);
    if (err) return err;
    int8_t *q8 = (int8_t *) hq;
    float *xs = (float *) (hq + n_mid), *bs = xs + n_mid / 32;
    for (uint32_t b = 0; b < n_mid / 32; b++) {
        float h[32], amax = 0;
        for (int j = 0; j < 32; j++) {
            float gv = g[b * 32 + j];
            h[j] = gv / (1.0f + expf(-gv)) * u[b * 32 + j];
            float a = h[j] < 0 ? -h[j] : h[j];
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f, id = d ? 1.0f / d : 0;
        int sum = 0;
        for (int j = 0; j < 32; j++) {
            float v = h[j] * id;
            int qv = (int) (v < 0 ? v - 0.5f : v + 0.5f);
            q8[b * 32 + j] = (int8_t) qv;
            sum += qv;
        }
        xs[b] = d;
        bs[b] = d * sum;
    }
    return tiles_core(g_svc_hh, op->slot, op->w3_off, op->k3, n_mid, op->n_out, hq, (float *) (io + op->y_off));
}

// y = sum_e weight_e * down_e(silu(gate_e x) * up_e x)
static int op_experts(const hq_op *op, uint8_t *io) {
    static float g[4096] __attribute__((aligned(128))), u[4096] __attribute__((aligned(128)));
    static float ye[8192] __attribute__((aligned(128)));
    static uint8_t hq[4096 + 512] __attribute__((aligned(128)));
    const hq_expert *ex = (const hq_expert *) (io + op->w_off);
    uint32_t n_ex = op->w2_off, n_mid = op->n_mid, n_out = op->n_out;
    if (n_mid > 4096 || n_mid % 32 || n_out > 8192) return AEE_EBADPARM;
    float *y = (float *) (io + op->y_off);
    memset(y, 0, sizeof(float) * n_out);
    for (uint32_t e = 0; e < n_ex; e++) {
        int err = tiles_core(g_svc_hh, ex[e].slot, ex[e].gate_off, ex[e].kg, op->n_in, n_mid, io + op->x_off, g);
        if (!err) err = tiles_core(g_svc_hh, ex[e].slot, ex[e].up_off, ex[e].ku, op->n_in, n_mid, io + op->x_off, u);
        if (err) return err;
        int8_t *q8 = (int8_t *) hq;
        float *xs = (float *) (hq + n_mid), *bs = xs + n_mid / 32;
        for (uint32_t b = 0; b < n_mid / 32; b++) {
            float h[32], amax = 0;
            for (int j = 0; j < 32; j++) {
                float gv = g[b * 32 + j];
                h[j] = gv / (1.0f + expf(-gv)) * u[b * 32 + j];
                float a = h[j] < 0 ? -h[j] : h[j];
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f, id = d ? 1.0f / d : 0;
            int sum = 0;
            for (int j = 0; j < 32; j++) {
                float v = h[j] * id;
                int qv = (int) (v < 0 ? v - 0.5f : v + 0.5f);
                q8[b * 32 + j] = (int8_t) qv;
                sum += qv;
            }
            xs[b] = d;
            bs[b] = d * sum;
        }
        err = tiles_core(g_svc_hh, ex[e].slot, ex[e].down_off, ex[e].kd, n_mid, n_out, hq, ye);
        if (err) return err;
        float wgt = ex[e].weight;
        for (uint32_t i = 0; i < n_out; i++) y[i] += wgt * ye[i];
    }
    return 0;
}

static void svc_handle_packet(void) {
    for (;;) {
        hq_msg msg;
        uint32_t msg_len = sizeof(msg), flags = 0, n_bufs = 1;
        struct dspqueue_buffer dbuf;
        int err = dspqueue_read_noblock(g_queue, &flags, 1, &n_bufs, &dbuf, sizeof(msg), &msg_len, (uint8_t *) &msg);
        if (err == AEE_EWOULDBLOCK) return;
        if (err) { FARF(ERROR, "hqnpu: read failed 0x%x", err); return; }
        uint64_t t0 = HAP_perf_get_time_us();
        hq_rsp rsp = {msg.seq, 0, 0, 0};
        uint8_t *io = (uint8_t *) dbuf.ptr;
        const hq_op *ops = (const hq_op *) io;
        for (uint32_t i = 0; i < msg.n_ops && i < HQ_MAX_OPS && !rsp.status; i++) {
            const hq_op *op = &ops[i];
            if (op->kind == HQ_OP_SWIGLU) rsp.status = op_swiglu(op, io);
            else if (op->kind == HQ_OP_EXPERTS) rsp.status = op_experts(op, io);
            else rsp.status = tiles_core_n(g_svc_hh, op->slot, op->w_off, op->kind, op->n_in, op->n_out, io + op->x_off,
                                           (float *) (io + op->y_off), op->n_mid ? op->n_mid : 1);
        }
        rsp.usecs = (uint32_t) (HAP_perf_get_time_us() - t0);
        dbuf.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        dspqueue_write(g_queue, 0, 1, &dbuf, sizeof(rsp), (const uint8_t *) &rsp, DSPQUEUE_TIMEOUT_NONE);
    }
}

static void svc_main(void *arg) {
    (void) arg;
    while (!g_svc_stop) {
        uint32_t flags = 0, nb = 0, ml = 0;
        int err = dspqueue_peek(g_queue, &flags, &nb, &ml, 20000);
        if (err == 0) svc_handle_packet();
        else if (err != AEE_EWOULDBLOCK && err != AEE_EEXPIRED) break;
    }
    qurt_thread_exit(0);
}

AEEResult hqnpu_start(remote_handle64 h, uint64_t queue_id) {
    if (g_queue) return AEE_EITEMBUSY;
    g_svc_hh = (struct hq_handle *) h;
    if (vtcm_get(g_svc_hh)) return AEE_ENOMEMORY;
    int err = dspqueue_import(queue_id, NULL, NULL, NULL, &g_queue);
    if (err) return err;
    g_svc_stop = 0;
    g_svc_stack = malloc(65536);
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);
    qurt_thread_attr_set_stack_addr(&attr, g_svc_stack);
    qurt_thread_attr_set_stack_size(&attr, 65536);
    qurt_thread_attr_set_priority(&attr, qurt_thread_get_priority(qurt_thread_get_id()) - 10);
    qurt_thread_attr_set_name(&attr, "hq_svc");
    if (qurt_thread_create(&g_svc_tid, &attr, svc_main, NULL) != QURT_EOK) return AEE_EFAILED;
    return AEE_SUCCESS;
}

AEEResult hqnpu_stop(remote_handle64 h) {
    (void) h;
    if (!g_queue) return AEE_SUCCESS;
    g_svc_stop = 1;
    int status;
    qurt_thread_join(g_svc_tid, &status);
    free(g_svc_stack);
    dspqueue_close(g_queue);
    g_queue = NULL;
    return AEE_SUCCESS;
}