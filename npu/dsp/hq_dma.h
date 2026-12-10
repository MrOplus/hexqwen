// Minimal Hexagon user-DMA ring (v75+ descriptor layout). One ring per hardware thread:
// dmlink/dmstart act on the DMA context of the calling thread.
#pragma once
#include <stdint.h>
#include <string.h>

typedef struct hq_dma_desc {
    void *next;
    uint32_t dst_stride : 24;
    uint32_t desc_size : 2;  // 0 = 1D, 1 = 2D
    uint32_t dst_comp : 1;
    uint32_t src_comp : 1;
    uint32_t dst_bypass : 1;
    uint32_t src_bypass : 1;
    uint32_t order : 1;
    uint32_t done : 1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type : 8;  // 9 = 2D 24-bit
    uint32_t reserved0 : 24;
    uint32_t row_size : 24;
    uint32_t nrows_lo : 8;
    uint32_t nrows_hi : 8;
    uint32_t src_stride : 24;
    uint32_t offset : 24;
    uint32_t reserved1 : 8;
} __attribute__((aligned(64))) hq_dma_desc;

#define HQ_DMA_CAP 64  // power of two

typedef struct {
    hq_dma_desc desc[HQ_DMA_CAP];
    hq_dma_desc *tail;
    uint32_t push, pop;
} hq_dma_ring;

static inline void hq_dmlink(void *cur, void *next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
}

static inline unsigned hq_dmpoll(void) {
    unsigned r;
    asm volatile(" %0 = dmpoll" : "=r"(r) : : "memory");
    return r;
}

static inline void hq_dma_init(hq_dma_ring *r) {
    memset(r, 0, sizeof(*r));
    r->tail = &r->desc[HQ_DMA_CAP - 1];
}

// contiguous copy of `size` bytes (< 16 MB); returns 0 if the ring is full
static inline int hq_dma_push(hq_dma_ring *r, void *dst, const void *src, uint32_t size) {
    if (((r->push + 1) & (HQ_DMA_CAP - 1)) == r->pop) return 0;
    hq_dma_desc *d = &r->desc[r->push];
    memset(d, 0, sizeof(*d));
    d->desc_size = 1;
    d->src_bypass = 1;
    d->dst_bypass = 1;
    d->desc_type = 9;
    d->src = (uint32_t) (uintptr_t) src;
    d->dst = (uint32_t) (uintptr_t) dst;
    d->src_stride = size;
    d->dst_stride = size;
    d->row_size = size;
    d->nrows_lo = 1;
    hq_dmlink(r->tail, d);
    r->tail = d;
    r->push = (r->push + 1) & (HQ_DMA_CAP - 1);
    return 1;
}

// wait for the oldest transfer
static inline void hq_dma_pop(hq_dma_ring *r) {
    if (r->push == r->pop) return;
    volatile hq_dma_desc *d = &r->desc[r->pop];
    while (!d->done) hq_dmpoll();
    r->pop = (r->pop + 1) & (HQ_DMA_CAP - 1);
}
