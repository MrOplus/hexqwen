// Row dequantization for the GGML formats used by the Qwen4 GSQ-RCO builds.
// Block layouts and decode rules follow ggml (MIT, The ggml authors).
#include "quants.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "iq_tables.h"

#define QK_K 256

float hq_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {  // subnormal: renormalise
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

float hq_bf16_to_fp32(uint16_t h) {
    uint32_t bits = (uint32_t) h << 16;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static inline uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static inline uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

int hq_block_elems(int t) {
    switch (t) {
        case HQ_F32: case HQ_F16: case HQ_BF16: return 1;
        case HQ_Q4_0: case HQ_Q8_0: case HQ_IQ4_NL: return 32;
        case HQ_Q4_K: case HQ_Q5_K: case HQ_Q6_K: case HQ_IQ2_XXS: case HQ_IQ2_XS:
        case HQ_IQ2_S: case HQ_IQ3_XXS: case HQ_IQ3_S: case HQ_IQ1_S: case HQ_IQ1_M:
        case HQ_IQ4_XS: case HQ_Q2_K: case HQ_Q3_K: return QK_K;
        default: return 0;
    }
}

int hq_block_bytes(int t) {
    switch (t) {
        case HQ_F32: return 4;
        case HQ_F16: case HQ_BF16: return 2;
        case HQ_Q4_0: return 18;
        case HQ_Q8_0: return 34;
        case HQ_IQ4_NL: return 18;
        case HQ_Q2_K: return 84;
        case HQ_Q3_K: return 110;
        case HQ_Q4_K: return 144;
        case HQ_Q5_K: return 176;
        case HQ_Q6_K: return 210;
        case HQ_IQ2_XXS: return 66;
        case HQ_IQ2_XS: return 74;
        case HQ_IQ2_S: return 82;
        case HQ_IQ3_XXS: return 98;
        case HQ_IQ3_S: return 110;
        case HQ_IQ1_S: return 50;
        case HQ_IQ1_M: return 56;
        case HQ_IQ4_XS: return 136;
        default: return 0;
    }
}

const char *hq_type_name(int t) {
    switch (t) {
        case HQ_F32: return "F32"; case HQ_F16: return "F16"; case HQ_BF16: return "BF16";
        case HQ_Q4_0: return "Q4_0"; case HQ_Q8_0: return "Q8_0"; case HQ_IQ4_NL: return "IQ4_NL";
        case HQ_Q2_K: return "Q2_K"; case HQ_Q3_K: return "Q3_K"; case HQ_Q4_K: return "Q4_K";
        case HQ_Q5_K: return "Q5_K"; case HQ_Q6_K: return "Q6_K"; case HQ_IQ2_XXS: return "IQ2_XXS";
        case HQ_IQ2_XS: return "IQ2_XS"; case HQ_IQ2_S: return "IQ2_S"; case HQ_IQ3_XXS: return "IQ3_XXS";
        case HQ_IQ3_S: return "IQ3_S"; case HQ_IQ1_S: return "IQ1_S"; case HQ_IQ1_M: return "IQ1_M";
        case HQ_IQ4_XS: return "IQ4_XS";
        default: return "?";
    }
}

size_t hq_row_bytes(int t, int64_t n) {
    int be = hq_block_elems(t);
    return be ? (size_t) (n / be) * hq_block_bytes(t) : 0;
}

static void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

static void dq_q4_0(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 18, y += 32) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2;
        for (int j = 0; j < 16; j++) {
            y[j] = ((qs[j] & 0xF) - 8) * d;
            y[j + 16] = ((qs[j] >> 4) - 8) * d;
        }
    }
}

static void dq_q8_0(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 34, y += 32) {
        float d = hq_fp16_to_fp32(rd16(x));
        const int8_t *qs = (const int8_t *) (x + 2);
        for (int j = 0; j < 32; j++) y[j] = qs[j] * d;
    }
}

static void dq_iq4_nl(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 18, y += 32) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2;
        for (int j = 0; j < 16; j++) {
            y[j] = d * kvalues_iq4nl[qs[j] & 0xf];
            y[j + 16] = d * kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

// block_q4_K: d, dmin (f16), scales[12], qs[128]
static void dq_q4_K(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 144) {
        float d = hq_fp16_to_fp32(rd16(x)), min = hq_fp16_to_fp32(rd16(x + 2));
        const uint8_t *sc = x + 4, *q = x + 16;
        int is = 0;
        uint8_t s, m;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, sc, &s, &m);
            float d1 = d * s, m1 = min * m;
            get_scale_min_k4(is + 1, sc, &s, &m);
            float d2 = d * s, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
    }
}

// block_q5_K: d, dmin, scales[12], qh[32], qs[128]
static void dq_q5_K(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 176) {
        float d = hq_fp16_to_fp32(rd16(x)), min = hq_fp16_to_fp32(rd16(x + 2));
        const uint8_t *sc = x + 4, *qh = x + 16, *ql = x + 48;
        int is = 0;
        uint8_t s, m, u1 = 1, u2 = 2;
        for (int j = 0; j < QK_K; j += 64) {
            get_scale_min_k4(is + 0, sc, &s, &m);
            float d1 = d * s, m1 = min * m;
            get_scale_min_k4(is + 1, sc, &s, &m);
            float d2 = d * s, m2 = min * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// block_q6_K: ql[128], qh[64], scales[16] (int8), d
static void dq_q6_K(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 210) {
        const uint8_t *ql = x, *qh = x + 128;
        const int8_t *sc = (const int8_t *) (x + 192);
        float d = hq_fp16_to_fp32(rd16(x + 208));
        for (int n = 0; n < QK_K; n += 128) {
            for (int l = 0; l < 32; ++l) {
                int is = l / 16;
                int8_t q1 = (int8_t) ((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t) ((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

// block_iq2_xxs: d, qs[32] (u16)
static void dq_iq2_xxs(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 66) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t a0 = rd32(qs + 8 * ib32), a1 = rd32(qs + 8 * ib32 + 4);
            const uint8_t *aux8 = (const uint8_t *) &a0;
            float db = d * (0.5f + (a1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid = (const uint8_t *) (iq2xxs_grid + aux8[l]);
                uint8_t signs = ksigns_iq2xs[(a1 >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

// block_iq2_xs: d, qs[32] (u16), scales[8]
static void dq_iq2_xs(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 74) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2, *scales = x + 66;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float db[2] = {d * (0.5f + (scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (scales[ib32] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                uint16_t q = rd16(qs + 2 * (4 * ib32 + l));
                const uint8_t *grid = (const uint8_t *) (iq2xs_grid + (q & 511));
                uint8_t signs = ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

// block_iq2_s: d, qs[64] (grid lo 32 + signs 32), qh[8], scales[8]
static void dq_iq2_s(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 82) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2, *qh = x + 66, *scales = x + 74;
        const uint8_t *signs = qs + QK_K / 8;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float db[2] = {d * (0.5f + (scales[ib32] & 0xf)) * 0.25f, d * (0.5f + (scales[ib32] >> 4)) * 0.25f};
            for (int l = 0; l < 4; ++l) {
                float dl = db[l / 2];
                const uint8_t *grid = (const uint8_t *) (iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
                for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

// block_iq3_xxs: d, qs[96] (grid 64 + scales/signs 32)
static void dq_iq3_xxs(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 98) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2;
        const uint8_t *ss = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t aux32 = rd32(ss + 4 * ib32);
            float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                const uint8_t *g1 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t *g2 = (const uint8_t *) (iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * g1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                    y[j + 4] = db * g2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

// block_iq3_s: d, qs[64], qh[8], signs[32], scales[4]
static void dq_iq3_s(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 110) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2, *qh = x + 66, *signs = x + 74, *scales = x + 106;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
            float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
            for (int half = 0; half < 2; ++half) {
                float db = half ? db2 : db1;
                for (int l = 0; l < 4; ++l) {
                    const uint8_t *g1 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 0] | ((qh[half] << (8 - 2 * l)) & 256)));
                    const uint8_t *g2 = (const uint8_t *) (iq3s_grid + (qs[2 * l + 1] | ((qh[half] << (7 - 2 * l)) & 256)));
                    for (int j = 0; j < 4; ++j) {
                        y[j + 0] = db * g1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                        y[j + 4] = db * g2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
                    }
                    y += 8;
                }
                qs += 8;
                signs += 4;
            }
            qh += 2;
        }
    }
}

// block_iq1_s: d, qs[32], qh[8] (u16)
static void dq_iq1_s(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 50) {
        float d = hq_fp16_to_fp32(rd16(x));
        const uint8_t *qs = x + 2, *qhb = x + 34;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            uint16_t qh = rd16(qhb + 2 * ib);
            float dl = d * (2 * ((qh >> 12) & 7) + 1);
            float delta = qh & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int8_t *grid = (const int8_t *) (iq1s_grid + (qs[l] | (((qh >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
                y += 8;
            }
            qs += 4;
        }
    }
}

// block_iq1_m: qs[32], qh[16], scales[8] (fp16 super-scale spread over the top nibbles)
static void dq_iq1_m(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 56) {
        const uint8_t *qs = x, *qh = x + 32, *scb = x + 48;
        uint16_t sc[4] = {rd16(scb), rd16(scb + 2), rd16(scb + 4), rd16(scb + 6)};
        uint16_t s16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        float d = hq_fp16_to_fp32(s16);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            uint16_t idx[4] = {
                (uint16_t) (qs[0] | ((qh[0] << 8) & 0x700)), (uint16_t) (qs[1] | ((qh[0] << 4) & 0x700)),
                (uint16_t) (qs[2] | ((qh[1] << 8) & 0x700)), (uint16_t) (qs[3] | ((qh[1] << 4) & 0x700))};
            float delta[4] = {qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA,
                              qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA, qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA};
            for (int l = 0; l < 4; ++l) {
                const int8_t *grid = (const int8_t *) (iq1s_grid + idx[l]);
                float dl = l < 2 ? dl1 : dl2;
                for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta[l]);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

// block_iq4_xs: d, scales_h (u16), scales_l[4], qs[128]
static void dq_iq4_xs(const uint8_t *x, float *y, int64_t nb) {
    for (int64_t i = 0; i < nb; i++, x += 136) {
        float d = hq_fp16_to_fp32(rd16(x));
        uint16_t scales_h = rd16(x + 2);
        const uint8_t *scales_l = x + 4, *qs = x + 8;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int ls = ((scales_l[ib / 2] >> 4 * (ib % 2)) & 0xf) | (((scales_h >> 2 * ib) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                y[j + 0] = dl * kvalues_iq4nl[qs[j] & 0xf];
                y[j + 16] = dl * kvalues_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
    }
}

void hq_dequant_row(int t, const void *src, float *y, int64_t n) {
    const uint8_t *x = src;
    int64_t nb = n / (hq_block_elems(t) ? hq_block_elems(t) : 1);
    switch (t) {
        case HQ_F32: memcpy(y, x, n * 4); break;
        case HQ_F16: for (int64_t i = 0; i < n; i++) y[i] = hq_fp16_to_fp32(rd16(x + 2 * i)); break;
        case HQ_BF16: for (int64_t i = 0; i < n; i++) y[i] = hq_bf16_to_fp32(rd16(x + 2 * i)); break;
        case HQ_Q4_0: dq_q4_0(x, y, nb); break;
        case HQ_Q8_0: dq_q8_0(x, y, nb); break;
        case HQ_IQ4_NL: dq_iq4_nl(x, y, nb); break;
        case HQ_Q4_K: dq_q4_K(x, y, nb); break;
        case HQ_Q5_K: dq_q5_K(x, y, nb); break;
        case HQ_Q6_K: dq_q6_K(x, y, nb); break;
        case HQ_IQ2_XXS: dq_iq2_xxs(x, y, nb); break;
        case HQ_IQ2_XS: dq_iq2_xs(x, y, nb); break;
        case HQ_IQ2_S: dq_iq2_s(x, y, nb); break;
        case HQ_IQ3_XXS: dq_iq3_xxs(x, y, nb); break;
        case HQ_IQ3_S: dq_iq3_s(x, y, nb); break;
        case HQ_IQ1_S: dq_iq1_s(x, y, nb); break;
        case HQ_IQ1_M: dq_iq1_m(x, y, nb); break;
        case HQ_IQ4_XS: dq_iq4_xs(x, y, nb); break;
        default:
            fprintf(stderr, "hq_dequant_row: unsupported type %d (%s)\n", t, hq_type_name(t));
            abort();
    }
}
