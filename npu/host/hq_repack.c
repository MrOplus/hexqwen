// Host-side repacking of GGML weight rows into the NPU tile formats (see npu/hq_tiles.h),
// and activation quantization for the NPU kernels.
#include "hq_repack.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "hq_tiles.h"
#include "iq_tables.h"
#include "quants.h"

static inline uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }

static void scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// one 32-column block of one row: integer codes q[32], value = scale * q - min (or kvalue[q] * scale for IQ4_XS)
static void decode_block(int type, const uint8_t *row, int kt, uint8_t *q, float *scale, float *min) {
    int sb = kt / 8, s = kt % 8;
    *min = 0;
    if (type == HQ_Q8_0) {
        const uint8_t *b = row + (size_t) kt * 34;
        *scale = hq_fp16_to_fp32(rd16(b));
        memcpy(q, b + 2, 32);
    } else if (type == HQ_Q4_K || type == HQ_Q5_K) {
        int bs = type == HQ_Q4_K ? 144 : 176;
        const uint8_t *b = row + (size_t) sb * bs;
        float d = hq_fp16_to_fp32(rd16(b)), dmin = hq_fp16_to_fp32(rd16(b + 2));
        uint8_t sc, m;
        scale_min_k4(s, b + 4, &sc, &m);
        *scale = d * sc;
        *min = dmin * m;
        const uint8_t *qs = b + (type == HQ_Q4_K ? 16 : 48), *qh = b + 16;
        int pair = s / 2, hi = s & 1;
        for (int l = 0; l < 32; l++) {
            uint8_t v = hi ? qs[pair * 32 + l] >> 4 : qs[pair * 32 + l] & 0xF;
            if (type == HQ_Q5_K) v |= ((qh[l] >> s) & 1) << 4;
            q[l] = v;
        }
    } else if (type == HQ_IQ4_XS) {
        const uint8_t *b = row + (size_t) sb * 136;
        float d = hq_fp16_to_fp32(rd16(b));
        uint16_t sh = rd16(b + 2);
        const uint8_t *sl = b + 4, *qs = b + 8;
        int ls = ((sl[s / 2] >> 4 * (s % 2)) & 0xf) | (((sh >> 2 * s) & 3) << 4);
        *scale = d * (ls - 32);
        for (int j = 0; j < 16; j++) {
            q[j] = qs[s * 16 + j] & 0xF;
            q[j + 16] = qs[s * 16 + j] >> 4;
        }
    }
}

int hq_tile_kind_for(int type) {
    switch (type) {
        case HQ_Q8_0: return HQ_TILE_Q8T;
        case HQ_Q4_K: return HQ_TILE_Q4T;
        case HQ_Q5_K: return HQ_TILE_Q5T;
        case HQ_IQ4_XS: return HQ_TILE_I4T;
        case HQ_IQ3_S: return HQ_TILE_I3T;
        case HQ_IQ2_XXS: return HQ_TILE_I2T;
        case HQ_IQ2_XS: return HQ_TILE_I2X;
        case HQ_IQ2_S: return HQ_TILE_I2S;
        default: return -1;
    }
}

// IQ3_S block (110 B): d, qs[64], qh[8], signs[32], scales[4]. One 32-value block: 8 9-bit grid
// indices (groups of 4 values), 32 sign bits, one scale.
static void decode_iq3s(const uint8_t *row, int kt, uint16_t idx[8], uint8_t sgn[8], float *scale) {
    const uint8_t *b = row + (size_t) (kt / 8) * 110;
    int ib = kt % 8;
    float d = hq_fp16_to_fp32(rd16(b));
    const uint8_t *qs = b + 2 + ib * 8, *qh = b + 66, *signs = b + 74 + ib * 4, *scales = b + 106;
    *scale = d * (1 + 2 * ((scales[ib / 2] >> 4 * (ib % 2)) & 0xf));
    for (int l = 0; l < 4; l++) {
        idx[2 * l] = qs[2 * l] | ((qh[ib] << (8 - 2 * l)) & 256);
        idx[2 * l + 1] = qs[2 * l + 1] | ((qh[ib] << (7 - 2 * l)) & 256);
        sgn[2 * l] = signs[l] & 0xF;          // values 0..3 of group 2l
        sgn[2 * l + 1] = (signs[l] >> 4) & 0xF;  // values 0..3 of group 2l+1
    }
}

static void repack_iq3s(const uint8_t *src, int n_in, int n_out, uint8_t *dst) {
    int n_kt = n_in / 32, n_ct = (n_out + 31) / 32;
    size_t row_bytes = hq_row_bytes(HQ_IQ3_S, n_in);
    for (int ct = 0; ct < n_ct; ct++) {
        for (int kt = 0; kt < n_kt; kt++) {
            uint8_t *tile = dst + ((size_t) ct * n_kt + kt) * 5 * 128;
            memset(tile, 0, 5 * 128);
            float *sc = (float *) (tile + 4 * 128);
            for (int r = 0; r < 32; r++) {
                int row = ct * 32 + r;
                if (row >= n_out) continue;
                uint16_t idx[8];
                uint8_t sgn[8];
                decode_iq3s(src + (size_t) row * row_bytes, kt, idx, sgn, &sc[r]);
                for (int g = 0; g < 8; g++) {
                    tile[(g / 4) * 128 + (g % 4) * 32 + r] = (uint8_t) (idx[g] & 0xFF);
                    tile[2 * 128 + r] |= (uint8_t) (((idx[g] >> 8) & 1) << g);
                    for (int j = 0; j < 4; j++) tile[3 * 128 + r * 4 + j] |= (uint8_t) (((sgn[g] >> j) & 1) << g);
                }
            }
        }
    }
}

// IQ2_XXS block (66 B): d, qs[32] (u16). One 32-value block: two u32: 4 grid index bytes (8-value groups),
// then 4 x 7-bit sign codes (expanded with ksigns_iq2xs) and a 4-bit scale.
static void repack_iq2xxs(const uint8_t *src, int n_in, int n_out, uint8_t *dst) {
    int n_kt = n_in / 32, n_ct = (n_out + 31) / 32;
    size_t row_bytes = hq_row_bytes(HQ_IQ2_XXS, n_in);
    for (int ct = 0; ct < n_ct; ct++) {
        for (int kt = 0; kt < n_kt; kt++) {
            uint8_t *tile = dst + ((size_t) ct * n_kt + kt) * 3 * 128;
            memset(tile, 0, 3 * 128);
            float *sc = (float *) (tile + 2 * 128);
            for (int r = 0; r < 32; r++) {
                int row = ct * 32 + r;
                if (row >= n_out) continue;
                const uint8_t *b = src + (size_t) row * row_bytes + (size_t) (kt / 8) * 66;
                int ib = kt % 8;
                uint32_t a0, a1;
                memcpy(&a0, b + 2 + 8 * ib, 4);
                memcpy(&a1, b + 2 + 8 * ib + 4, 4);
                sc[r] = hq_fp16_to_fp32(rd16(b)) * (0.5f + (a1 >> 28)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    tile[l * 32 + r] = (uint8_t) ((a0 >> (8 * l)) & 0xFF);
                    uint8_t s8 = ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                    for (int h = 0; h < 2; h++)
                        for (int j = 0; j < 4; j++) tile[128 + r * 4 + j] |= (uint8_t) (((s8 >> (4 * h + j)) & 1) << (2 * l + h));
                }
            }
        }
    }
}

// IQ2_XS (74 B: d, qs[32] u16 = 9-bit index | 7-bit sign code, scales[8]) and
// IQ2_S (82 B: d, qs[64] = 32 index low bytes + 32 sign bytes, qh[8], scales[8]); two 4-bit scales per 32 values
static void repack_iq2x(int type, const uint8_t *src, int n_in, int n_out, uint8_t *dst) {
    int n_kt = n_in / 32, n_ct = (n_out + 31) / 32;
    size_t row_bytes = hq_row_bytes(type, n_in);
    int bs = type == HQ_IQ2_XS ? 74 : 82;
    for (int ct = 0; ct < n_ct; ct++) {
        for (int kt = 0; kt < n_kt; kt++) {
            uint8_t *tile = dst + ((size_t) ct * n_kt + kt) * 5 * 128;
            memset(tile, 0, 5 * 128);
            float *sa = (float *) (tile + 3 * 128), *sb = (float *) (tile + 4 * 128);
            for (int r = 0; r < 32; r++) {
                int row = ct * 32 + r;
                if (row >= n_out) continue;
                const uint8_t *b = src + (size_t) row * row_bytes + (size_t) (kt / 8) * bs;
                int ib = kt % 8;
                float d = hq_fp16_to_fp32(rd16(b));
                const uint8_t *scales = b + (type == HQ_IQ2_XS ? 66 : 74);
                sa[r] = d * (0.5f + (scales[ib] & 0xf)) * 0.25f;
                sb[r] = d * (0.5f + (scales[ib] >> 4)) * 0.25f;
                for (int l = 0; l < 4; l++) {
                    int idx;
                    uint8_t s8;
                    if (type == HQ_IQ2_XS) {
                        uint16_t q = rd16(b + 2 + 2 * (4 * ib + l));
                        idx = q & 511;
                        s8 = ksigns_iq2xs[q >> 9];
                    } else {
                        const uint8_t *qs = b + 2, *qh = b + 66;
                        idx = qs[4 * ib + l] | ((qh[ib] << (8 - 2 * l)) & 0x300);
                        s8 = qs[32 + 4 * ib + l];
                    }
                    tile[l * 32 + r] = (uint8_t) (idx & 0xFF);
                    tile[128 + r] |= (uint8_t) (((idx >> 8) & 3) << (2 * l));
                    for (int h = 0; h < 2; h++)
                        for (int j = 0; j < 4; j++) tile[256 + r * 4 + j] |= (uint8_t) (((s8 >> (4 * h + j)) & 1) << (2 * l + h));
                }
            }
        }
    }
}

// fp32 -> fp16, round to nearest even; callers keep values at 0 or in the normal fp16 range
static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint16_t sign = (uint16_t) ((x >> 16) & 0x8000);
    uint32_t ax = x & 0x7FFFFFFF;
    if (ax < 0x38800000) return sign;  // below the smallest normal fp16 (not produced by hq_tile_kind_auto)
    uint32_t mant = ax & 0x7FFFFF, exp = (ax >> 23) - 127 + 15;
    uint32_t h = (exp << 10) | (mant >> 13), rest = mant & 0x1FFF;
    if (rest > 0x1000 || (rest == 0x1000 && (h & 1))) h++;
    return (uint16_t) (sign | h);
}

// fp16-scale kind for Q4_K / Q5_K (default; HQ_NPU_F16SCALES=0 turns it off) when every scale and min of the tensor
// is 0 or a normal fp16 (otherwise the fp32 kind)
int hq_tile_kind_auto(int type, const uint8_t *src, int n_in, int n_out) {
    int kind = hq_tile_kind_for(type);
    if ((type != HQ_Q4_K && type != HQ_Q5_K) || (getenv("HQ_NPU_F16SCALES") && !atoi(getenv("HQ_NPU_F16SCALES"))) || n_in % 256) return kind;
    size_t row_bytes = hq_row_bytes(type, n_in);
    uint8_t q[32];
    for (int r = 0; r < n_out; r++)
        for (int kt = 0; kt < n_in / 32; kt++) {
            float s, m;
            decode_block(type, src + (size_t) r * row_bytes, kt, q, &s, &m);
            float as = fabsf(s), am = fabsf(m);
            if ((as != 0 && (as < 6.104e-5f || as > 65504)) || (am != 0 && (am < 6.104e-5f || am > 65504))) return kind;
        }
    return type == HQ_Q4_K ? HQ_TILE_Q4H : HQ_TILE_Q5H;
}

int hq_repack(int type, const uint8_t *src, int n_in, int n_out, uint8_t *dst) {
    return hq_repack_as(hq_tile_kind_for(type), type, src, n_in, n_out, dst);
}

int hq_repack_as(int kind, int type, const uint8_t *src, int n_in, int n_out, uint8_t *dst) {
    if (kind < 0 || n_in % 32) return -1;
    if (kind == HQ_TILE_I3T) {
        repack_iq3s(src, n_in, n_out, dst);
        return kind;
    }
    if (kind == HQ_TILE_I2T) {
        repack_iq2xxs(src, n_in, n_out, dst);
        return kind;
    }
    if (kind == HQ_TILE_I2X || kind == HQ_TILE_I2S) {
        repack_iq2x(type, src, n_in, n_out, dst);
        return kind;
    }
    int n_kt = n_in / 32, n_ct = (n_out + 31) / 32, nv = (int) hq_tile_vectors(kind);
    size_t row_bytes = hq_row_bytes(type, n_in);
    uint8_t q[32];
    for (int ct = 0; ct < n_ct; ct++) {
        for (int kt = 0; kt < n_kt; kt++) {
            uint8_t *tile = dst + ((size_t) ct * n_kt + kt) * nv * 128;
            memset(tile, 0, (size_t) nv * 128);
            float *sc = (float *) (tile + (nv - (kind == HQ_TILE_Q4T || kind == HQ_TILE_Q5T ? 2 : 1)) * 128);
            float *mn = (float *) (tile + (nv - 1) * 128);
            int f16 = kind == HQ_TILE_Q4H || kind == HQ_TILE_Q5H;
            uint16_t *h16 = (uint16_t *) (tile + (nv - 1) * 128);
            for (int r = 0; r < 32; r++) {
                int row = ct * 32 + r;
                if (row >= n_out) continue;
                float s, m;
                decode_block(type, src + (size_t) row * row_bytes, kt, q, &s, &m);
                if (kind == HQ_TILE_Q8T) {
                    for (int p = 0; p < 8; p++)
                        for (int j = 0; j < 4; j++) tile[p * 128 + r * 4 + j] = q[4 * p + j];
                } else {
                    for (int p = 0; p < 4; p++)
                        for (int j = 0; j < 4; j++)
                            tile[p * 128 + r * 4 + j] = (q[8 * p + j] & 0xF) | (q[8 * p + 4 + j] & 0xF) << 4;
                    if (kind == HQ_TILE_Q5T || kind == HQ_TILE_Q5H)
                        for (int gi = 0; gi < 8; gi++)
                            for (int j = 0; j < 4; j++) tile[4 * 128 + r * 4 + j] |= ((q[4 * gi + j] >> 4) & 1) << gi;
                }
                if (f16) {
                    h16[HQ_F16_SCALE_AT(r)] = f32_to_f16(s);
                    h16[HQ_F16_MIN_AT(r)] = f32_to_f16(m);
                    continue;
                }
                sc[r] = s;
                if (kind == HQ_TILE_Q4T || kind == HQ_TILE_Q5T) mn[r] = m;
            }
        }
    }
    return kind;
}

void hq_quantize_x(const float *x, int n, uint8_t *out) {
    int nb = n / 32;
    int8_t *q = (int8_t *) out;
    float *xs = (float *) (out + n), *bs = xs + nb;
    for (int b = 0; b < nb; b++) {
        float amax = 0;
        for (int j = 0; j < 32; j++) amax = fmaxf(amax, fabsf(x[b * 32 + j]));
        float d = amax / 127.0f, id = d ? 1.0f / d : 0;
        int sum = 0;
        for (int j = 0; j < 32; j++) {
            int v = (int) lrintf(x[b * 32 + j] * id);
            q[b * 32 + j] = (int8_t) v;
            sum += v;
        }
        xs[b] = d;
        bs[b] = d * sum;
    }
}
