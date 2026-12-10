// dspqueue protocol between host and NPU. Each packet carries one shared I/O buffer:
//   [0, HQ_IO_OPS_BYTES)  op table (hq_op[n_ops])
//   [HQ_IO_OPS_BYTES, ..) activations and outputs, addressed by byte offsets in the ops
// The message itself is a small hq_msg; the reply is an hq_rsp.
#pragma once
#include <stdint.h>

#define HQ_IO_OPS_BYTES 4096
#define HQ_MAX_OPS (HQ_IO_OPS_BYTES / 64)

// op kinds above the tile kinds
#define HQ_OP_SWIGLU 100  // y = W3 (silu(W1 x) * (W2 x)); W1/W2 n_in -> n_mid, W3 n_mid -> n_out
#define HQ_OP_EXPERTS 101 // y = sum_e weight_e * W3_e (silu(W1_e x) * (W2_e x)); experts listed at io + w_off (hq_expert[n_mid... see below])

// one expert of an HQ_OP_EXPERTS op (op->w_off = byte offset of the hq_expert array in the io buffer,
// op->w2_off = number of experts, op->n_mid = hidden width)
typedef struct {
    uint32_t slot;
    uint32_t gate_off, up_off, down_off;
    uint32_t kg, ku, kd;
    float weight;
} hq_expert;

typedef struct {
    uint32_t kind;   // HQ_TILE_* (plain matvec) or HQ_OP_*
    uint32_t slot;   // mapped weight buffer
    uint32_t w_off;  // tile offset in the slot (W1 for composite ops)
    uint32_t n_in, n_out;
    uint32_t x_off;  // int8 | fp32 scales | fp32 block sums
    uint32_t y_off;  // n_out floats
    uint32_t n_mid;  // composite ops: hidden width; plain matvec: number of activation columns (0 = 1)
    uint32_t w2_off, w3_off;          // composite ops: W2, W3 tile offsets
    uint32_t k1, k2, k3;              // composite ops: tile kinds of W1, W2, W3
    uint32_t pad[3];
} hq_op;

typedef struct {
    uint32_t seq, n_ops;
} hq_msg;

typedef struct {
    uint32_t seq, status, usecs, pad;
} hq_rsp;
