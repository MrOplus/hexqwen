// Tiled weight layout shared by the host (repacking) and the NPU (kernels).
//
// "q8t": a matrix of n_out rows x n_in columns, int8 quants with one scale per 32-column block.
// Rows are grouped by 32 (row tile ct), columns by 32 (k tile kt). Tiles of one row group are
// contiguous, so a whole 32-row group streams with one DMA. Each tile is 9 HVX vectors:
//   vectors 0..7: quants in vrmpy order, byte [p*128 + r*4 + j] = q[row r][col 4p + j]
//   vector  8   : 32 fp32 scales, one per row
// A vrmpy of vector p with x[4p..4p+3] splatted gives 32 per-row partial dot products.
#pragma once

#define HQ_TILE_ROWS 32
#define HQ_TILE_COLS 32
#define HQ_Q8T_TILE_BYTES (9 * 128)

static inline unsigned hq_q8t_group_bytes(unsigned n_in) { return (n_in / HQ_TILE_COLS) * HQ_Q8T_TILE_BYTES; }
static inline unsigned hq_q8t_bytes(unsigned n_in, unsigned n_out) {
    return ((n_out + HQ_TILE_ROWS - 1) / HQ_TILE_ROWS) * hq_q8t_group_bytes(n_in);
}

// 4-bit families. Vectors 0..3 hold packed nibbles in vrmpy order:
//   byte [p*128 + r*4 + j] = q[r][8p + j] | q[r][8p + 4 + j] << 4      (p = 0..3, j = 0..3)
// so the low nibbles of vector p are column group 2p and the high nibbles group 2p+1.
//   q4t (Q4_K):   v0..3 nibbles, v4 fp32 scale, v5 fp32 min        value = scale*q - min
//   q5t (Q5_K):   v0..3 nibbles, v4 bit-4 plane, v5 scale, v6 min  plane byte [r*4+j] bit g = bit 4 of q[r][4g+j]
//   i4t (IQ4_XS): v0..3 nibbles (indices into kvalues_iq4nl), v4 fp32 scale
//   i3t (IQ3_S):  v0 low index bytes, groups 0-3, byte [g*32 + r]; v1 the same for groups 4-7;
//                 v2 bit 8 of the indices, byte [r] bit g; v3 signs, byte [r*4+j] bit g (value 4g+j);
//                 v4 fp32 scale per row. Values = scale * sign * iq3s_grid[index] bytes.
//   i2t (IQ2_XXS): v0 grid index bytes of the 8-value groups, byte [l*32 + r] (l = 0..3);
//                 v1 signs, byte [r*4+j] bit g (value 4g+j); v2 fp32 scale per row.
//                 4-value group g = 2l + h uses bytes 4h..4h+3 of iq2xxs_grid[index_l].
//   i2x (IQ2_XS) / i2s (IQ2_S): v0 low index bytes, byte [l*32 + r]; v1 index bits 8-9, byte [r] bits 2l..2l+1;
//                 v2 signs, byte [r*4+j] bit g; v3 fp32 scale of values 0-15, v4 fp32 scale of values 16-31.
//   q4h / q5h: as q4t / q5t, but scale and min share the last vector as fp16, laid out so that
//                 Q6_Wsf_vcvt_Vhf gives the 32 scales in the low and the 32 mins in the high result (HQ_F16_PAIR_*).
enum { HQ_TILE_Q8T = 0, HQ_TILE_Q4T = 1, HQ_TILE_Q5T = 2, HQ_TILE_I4T = 3, HQ_TILE_I3T = 4, HQ_TILE_I2T = 5,
       HQ_TILE_I2X = 6, HQ_TILE_I2S = 7, HQ_TILE_Q4H = 8, HQ_TILE_Q5H = 9 };
// half index of row r's scale / min in the fp16 vector (set by the vcvt lane order, see the probe in PROGRESS.md)
#ifndef HQ_F16_SEQUENTIAL
#define HQ_F16_SCALE_AT(r) (2 * (r))
#define HQ_F16_MIN_AT(r) (2 * (r) + 1)
#else
#define HQ_F16_SCALE_AT(r) (r)
#define HQ_F16_MIN_AT(r) (32 + (r))
#endif

static inline unsigned hq_tile_vectors(int kind) {
    switch (kind) {
        case HQ_TILE_Q8T: return 9;
        case HQ_TILE_Q4T: return 6;
        case HQ_TILE_Q5T: return 7;
        case HQ_TILE_I4T: return 5;
        case HQ_TILE_I3T: return 5;
        case HQ_TILE_I2T: return 3;
        case HQ_TILE_I2X: case HQ_TILE_I2S: return 5;
        case HQ_TILE_Q4H: return 5;
        case HQ_TILE_Q5H: return 6;
        default: return 0;
    }
}
static inline unsigned hq_tile_group_bytes(int kind, unsigned n_in) { return (n_in / 32) * hq_tile_vectors(kind) * 128; }
static inline unsigned hq_tile_bytes(int kind, unsigned n_in, unsigned n_out) {
    return ((n_out + 31) / 32) * hq_tile_group_bytes(kind, n_in);
}