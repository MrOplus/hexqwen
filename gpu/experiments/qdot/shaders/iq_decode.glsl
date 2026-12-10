// Row dot-product kernels on native GGUF IQ blocks, read through buffer device addresses.
// Included by the .comp files. The including file defines
//   XA(i)  the i-th vec4 of the activation vector the rows are multiplied with
// It provides row_dot(type, row address, blocks per row, xi) = (one native row) . (activations).
// The per-format kernels are generated from macros and keep all state in scalar locals: variants
// that decoded several rows per invocation (sharing the activation loads), with or without local
// arrays, ran 1.5x to 4x slower on Adreno 750.
//
// Block layouts follow ggml (see src/quants.c). Every block has an even size and all multi-byte
// fields sit at even offsets, so a row that starts at a 4-byte aligned address is read with
// 2-byte aligned 32-bit loads (buffer_reference_align = 2). Define HQ_SAFE_LOADS to build every
// 32-bit word from two aligned 16-bit loads instead (slower, for drivers that mishandle the former).
// No load touches a byte outside the block it decodes.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_16bit_storage : require

layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer W16 { uint16_t h[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer W32 { uint w[]; };

#ifdef HQ_SAFE_LOADS
#define WREF W16
#define LW(p, i) (uint(p.h[2 * (i)]) | (uint(p.h[2 * (i) + 1]) << 16))
#else
#define WREF W32
#define LW(p, i) (p.w[i])
#endif

// ggml type ids
const int T_IQ2_XXS = 16, T_IQ2_XS = 17, T_IQ3_XXS = 18, T_IQ1_S = 19, T_IQ3_S = 21, T_IQ2_S = 22, T_IQ1_M = 29;

// codebook buffer (filled by hq_vk.c from src/iq_tables.h), seen as uvec2[] and as uint[]
const uint CB_2XXS = 0u;     // uvec2 index: 256 entries of 8 magnitude bytes
const uint CB_2XS = 256u;    // 512 entries
const uint CB_2S = 768u;     // 1024 entries
const uint CB_3XXS = 3584u;  // uint index: 256 entries of 4 magnitude bytes
const uint CB_3S = 3840u;    // 512 entries
const uint CB_1S = 4352u;    // 2048 entries: 8 values of 2 bits, two's complement -1/0/1

layout(std430, set = 0, binding = 0) readonly buffer Codebooks2 { uvec2 cb2[]; };
layout(std430, set = 0, binding = 5) readonly buffer Codebooks1 { uint cb1[]; };
#ifdef UBO_CB
layout(std140, set = 0, binding = 8) uniform CBU { uvec4 cbu[1024]; };
#define CB2(i) (cbu[(i) - CB_2S].xy)
#elif defined(ABL_CB)
#define CB2(i) uvec2((i) * 0x9E3779B9u, (i) * 0x7F4A7C15u)
#else
#define CB2(i) cb2[i]
#endif
#ifdef ABL_W
#define LWQ(p, i) (uint(i) * 0x9E3779B9u)
#else
#define LWQ(p, i) LW(p, i)
#endif

struct Expert {
    uint64_t gate, up, down;
    float weight;
    uint pad;
};
layout(std430, set = 0, binding = 4) readonly buffer Params { Expert ex[]; };

layout(push_constant) uniform PC {
    uint n_in, n_mid, n_out;
    uint e0, ne;   // expert range of this dispatch
    uint accum;    // down: add to y instead of overwriting
} pc;

int block_bytes(int t) {
    switch (t) {
        case T_IQ2_XXS: return 66;
        case T_IQ2_XS: return 74;
        case T_IQ2_S: return 82;
        case T_IQ3_XXS: return 98;
        case T_IQ3_S: return 110;
        case T_IQ1_S: return 50;
        case T_IQ1_M: return 56;
    }
    return 0;
}

float half_to_float(uint h) { return unpackHalf2x16(h).x; }

// 7 stored sign bits -> 8 (the eighth makes the number of minus signs even), = ksigns_iq2xs[i]
uint sgn7(uint i) {
    i &= 127u;
    return i | ((uint(bitCount(i)) & 1u) << 7);
}

// 8 magnitudes (bytes of g; result scaled by 1/255), 8 sign bits, 8 activations
float dot8(uvec2 g, uint s, vec4 xa, vec4 xb) {
    uvec4 sv = uvec4(s);
    vec4 x0 = uintBitsToFloat(floatBitsToUint(xa) ^ ((sv << uvec4(31, 30, 29, 28)) & 0x80000000u));
    vec4 x1 = uintBitsToFloat(floatBitsToUint(xb) ^ ((sv << uvec4(27, 26, 25, 24)) & 0x80000000u));
    return dot(unpackUnorm4x8(g.x), x0) + dot(unpackUnorm4x8(g.y), x1);
}

// IQ1 group: 8 ternary values packed 2 bits each
float dot8t(uint g, vec4 xa, vec4 xb) {
    ivec4 gv = ivec4(int(g));
    return dot(vec4((gv << ivec4(30, 28, 26, 24)) >> 30), xa) + dot(vec4((gv << ivec4(22, 20, 18, 16)) >> 30), xb);
}

// ---- per-format pieces: SETUP_x(B, S) declares the per-block state of row S (block address B),
// PRE_x computes what depends only on the activations of 32 columns, IB_x(S) adds 32 columns to acc##S.
// Inside the loops: ib = index of the 32-column group in the block, x0..x7 = its activations.

// block_iq2_xxs (66): d f16 | 8 x { u32 grid indices (4 bytes), u32 signs 4x7 + scale 4 }
#define SETUP_2XXS(B, S) \
    float d##S = half_to_float(uint(W16(B).h[0])) * (0.25 * 255.0); \
    WREF p##S = WREF((B) + 2ul);
#define PRE_NONE
#define IB_2XXS(S) { \
    uint a0 = LW(p##S, 2 * ib), a1 = LW(p##S, 2 * ib + 1); \
    float s = dot8(cb2[CB_2XXS + (a0 & 255u)], sgn7(a1), x0, x1) + dot8(cb2[CB_2XXS + ((a0 >> 8) & 255u)], sgn7(a1 >> 7), x2, x3) + \
              dot8(cb2[CB_2XXS + ((a0 >> 16) & 255u)], sgn7(a1 >> 14), x4, x5) + dot8(cb2[CB_2XXS + (a0 >> 24)], sgn7(a1 >> 21), x6, x7); \
    acc##S += d##S * (0.5 + float(a1 >> 28)) * s; }

// block_iq2_xs (74): d | qs u16[32] (9 bits grid, 7 bits signs) | scales[8] (two nibbles per 32)
#define SETUP_2XS(B, S) \
    float d##S = half_to_float(uint(W16(B).h[0])) * (0.25 * 255.0); \
    WREF p##S = WREF((B) + 2ul); \
    uint sc0##S = LW(p##S, 16), sc1##S = LW(p##S, 17);
#define IB_2XS(S) { \
    uint q01 = LW(p##S, 2 * ib), q23 = LW(p##S, 2 * ib + 1); \
    uint sc = ((ib < 4 ? sc0##S : sc1##S) >> (8 * (ib & 3))) & 255u; \
    float s0 = dot8(cb2[CB_2XS + (q01 & 511u)], sgn7(q01 >> 9), x0, x1) + dot8(cb2[CB_2XS + ((q01 >> 16) & 511u)], sgn7(q01 >> 25), x2, x3); \
    float s1 = dot8(cb2[CB_2XS + (q23 & 511u)], sgn7(q23 >> 9), x4, x5) + dot8(cb2[CB_2XS + ((q23 >> 16) & 511u)], sgn7(q23 >> 25), x6, x7); \
    acc##S += d##S * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4)) * s1); }

// block_iq2_s (82): d | qs[32] | signs[32] | qh[8] | scales[8]
#define SETUP_2S(B, S) \
    float d##S = half_to_float(uint(W16(B).h[0])) * (0.25 * 255.0); \
    WREF p##S = WREF((B) + 2ul); \
    uint qh0##S = LW(p##S, 16), qh1##S = LW(p##S, 17), sc0##S = LW(p##S, 18), sc1##S = LW(p##S, 19);
#define IB_2S(S) { \
    uint qs = LWQ(p##S, ib), sg = LWQ(p##S, 8 + ib); \
    uint sh = uint(8 * (ib & 3)); \
    uint qh = ((ib < 4 ? qh0##S : qh1##S) >> sh) & 255u; \
    uint sc = ((ib < 4 ? sc0##S : sc1##S) >> sh) & 255u; \
    float s0 = dot8(CB2(CB_2S + ((qs & 255u) | ((qh << 8) & 0x300u))), sg & 255u, x0, x1) + \
               dot8(CB2(CB_2S + (((qs >> 8) & 255u) | ((qh << 6) & 0x300u))), (sg >> 8) & 255u, x2, x3); \
    float s1 = dot8(CB2(CB_2S + (((qs >> 16) & 255u) | ((qh << 4) & 0x300u))), (sg >> 16) & 255u, x4, x5) + \
               dot8(CB2(CB_2S + ((qs >> 24) | ((qh << 2) & 0x300u))), sg >> 24, x6, x7); \
    acc##S += d##S * ((0.5 + float(sc & 15u)) * s0 + (0.5 + float(sc >> 4)) * s1); }

// block_iq3_xxs (98): d | qs[64] | 8 x u32 (signs 4x7 + scale 4)
#define G3XXS(q) cb1[CB_3XXS + ((q) & 255u)]
#define SETUP_3XXS(B, S) \
    float d##S = half_to_float(uint(W16(B).h[0])) * (0.5 * 255.0); \
    WREF p##S = WREF((B) + 2ul);
#define IB_3XXS(S) { \
    uint qa = LW(p##S, 2 * ib), qb = LW(p##S, 2 * ib + 1), aux = LW(p##S, 16 + ib); \
    float s = dot8(uvec2(G3XXS(qa), G3XXS(qa >> 8)), sgn7(aux), x0, x1) + dot8(uvec2(G3XXS(qa >> 16), G3XXS(qa >> 24)), sgn7(aux >> 7), x2, x3) + \
              dot8(uvec2(G3XXS(qb), G3XXS(qb >> 8)), sgn7(aux >> 14), x4, x5) + dot8(uvec2(G3XXS(qb >> 16), G3XXS(qb >> 24)), sgn7(aux >> 21), x6, x7); \
    acc##S += d##S * (0.5 + float(aux >> 28)) * s; }

// block_iq3_s (110): d | qs[64] | qh[8] | signs[32] | scales[4]
#define G3S(q, hi) cb1[CB_3S + (((q) & 255u) | ((hi) & 256u))]
#define SETUP_3S(B, S) \
    float d##S = half_to_float(uint(W16(B).h[0])) * 255.0; \
    WREF p##S = WREF((B) + 2ul); \
    uint qh0##S = LW(p##S, 16), qh1##S = LW(p##S, 17), scl##S = LW(p##S, 26);
#define IB_3S(S) { \
    uint qa = LW(p##S, 2 * ib), qb = LW(p##S, 2 * ib + 1), sg = LW(p##S, 18 + ib); \
    uint qh = ((ib < 4 ? qh0##S : qh1##S) >> (8 * (ib & 3))) & 255u; \
    float s = dot8(uvec2(G3S(qa, qh << 8), G3S(qa >> 8, qh << 7)), sg & 255u, x0, x1) + \
              dot8(uvec2(G3S(qa >> 16, qh << 6), G3S(qa >> 24, qh << 5)), (sg >> 8) & 255u, x2, x3) + \
              dot8(uvec2(G3S(qb, qh << 4), G3S(qb >> 8, qh << 3)), (sg >> 16) & 255u, x4, x5) + \
              dot8(uvec2(G3S(qb >> 16, qh << 2), G3S(qb >> 24, qh << 1)), sg >> 24, x6, x7); \
    acc##S += d##S * float(1u + 2u * ((scl##S >> (4 * ib)) & 15u)) * s; }

// block_iq1_s (50): d | qs[32] | qh u16[8] (3x4 high index bits, 3 scale bits, delta sign)
// weight = dl * (g + delta), g in {-1,0,1}, delta = +-1/8: sum = dl * (sum g x + delta * sum x)
#define G1S(q, hi) cb1[CB_1S + (((q) & 255u) | (((hi) & 7u) << 8))]
#define SETUP_1S(B, S) \
    float d##S = half_to_float(uint(W16(B).h[0])); \
    WREF p##S = WREF((B) + 2ul);
#define PRE_1S float xs = dot((x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7), vec4(0.125));
#define IB_1S(S) { \
    uint qs = LW(p##S, ib); \
    uint qh = (LW(p##S, 8 + (ib >> 1)) >> (16 * (ib & 1))) & 0xffffu; \
    float s = ((qh & 0x8000u) != 0u ? -xs : xs) + dot8t(G1S(qs, qh), x0, x1) + dot8t(G1S(qs >> 8, qh >> 3), x2, x3) + \
              dot8t(G1S(qs >> 16, qh >> 6), x4, x5) + dot8t(G1S(qs >> 24, qh >> 9), x6, x7); \
    acc##S += d##S * float(2u * ((qh >> 12) & 7u) + 1u) * s; }

// block_iq1_m (56): qs[32] | qh[16] | scales u16[4] (the f16 block scale is spread over the top nibbles)
#define SETUP_1M(B, S) \
    WREF p##S = WREF(B); \
    uint s01##S = LW(p##S, 12), s23##S = LW(p##S, 13); \
    float d##S = half_to_float(((s01##S >> 12) & 0xfu) | ((s01##S >> 24) & 0xf0u) | ((s23##S >> 4) & 0xf00u) | ((s23##S >> 16) & 0xf000u));
#define PRE_1M float xs0 = dot(x0 + x1, vec4(0.125)), xs1 = dot(x2 + x3, vec4(0.125)), xs2 = dot(x4 + x5, vec4(0.125)), xs3 = dot(x6 + x7, vec4(0.125));
#define IB_1M(S) { \
    uint qs = LW(p##S, ib); \
    uint qh = (LW(p##S, 8 + (ib >> 1)) >> (16 * (ib & 1))) & 0xffffu; \
    uint sc = ((ib < 4 ? s01##S : s23##S) >> (16 * ((ib >> 1) & 1) + 6 * (ib & 1))) & 63u; \
    float t0 = dot8t(G1S(qs, qh), x0, x1) + ((qh & 0x8u) != 0u ? -xs0 : xs0); \
    float t1 = dot8t(G1S(qs >> 8, qh >> 4), x2, x3) + ((qh & 0x80u) != 0u ? -xs1 : xs1); \
    float t2 = dot8t(G1S(qs >> 16, qh >> 8), x4, x5) + ((qh & 0x800u) != 0u ? -xs2 : xs2); \
    float t3 = dot8t(G1S(qs >> 24, qh >> 12), x6, x7) + ((qh & 0x8000u) != 0u ? -xs3 : xs3); \
    acc##S += d##S * (float(2u * (sc & 7u) + 1u) * (t0 + t1) + float(2u * ((sc >> 3) & 7u) + 1u) * (t2 + t3)); }

#ifdef ABL_X
#define LOAD_X8 vec4 x0 = vec4(1.0), x1 = vec4(0.5), x2 = vec4(-1.0), x3 = vec4(2.0), x4 = vec4(1.5), x5 = vec4(-0.5), x6 = vec4(0.25), x7 = vec4(3.0);
#else
#define LOAD_X8 vec4 x0 = XA(xi), x1 = XA(xi + 1), x2 = XA(xi + 2), x3 = XA(xi + 3), x4 = XA(xi + 4), x5 = XA(xi + 5), x6 = XA(xi + 6), x7 = XA(xi + 7);
#endif

// ---- kernel generator: NAME(row address, blocks per row, first vec4 of the activations)
#define DEF_KERNEL(NAME, BS, SETUP, PRE, IB) \
float NAME(uint64_t rowA, int nb, int xi) { \
    float accA = 0.0; \
    for (int k = 0; k < nb; k++) { \
        SETUP(rowA + uint64_t(k * BS), A) \
        for (int ib = 0; ib < 8; ib++, xi += 8) { \
            LOAD_X8 \
            PRE \
            IB(A) \
        } \
    } \
    return accA; \
}

DEF_KERNEL(k_iq2_xxs, 66, SETUP_2XXS, PRE_NONE, IB_2XXS)
DEF_KERNEL(k_iq2_xs, 74, SETUP_2XS, PRE_NONE, IB_2XS)
DEF_KERNEL(k_iq2_s, 82, SETUP_2S, PRE_NONE, IB_2S)
DEF_KERNEL(k_iq3_xxs, 98, SETUP_3XXS, PRE_NONE, IB_3XXS)
DEF_KERNEL(k_iq3_s, 110, SETUP_3S, PRE_NONE, IB_3S)
DEF_KERNEL(k_iq1_s, 50, SETUP_1S, PRE_1S, IB_1S)
DEF_KERNEL(k_iq1_m, 56, SETUP_1M, PRE_1M, IB_1M)

// (row at `row`) . (activations from vec4 index xi); nb blocks of 256 columns per row.
// t is a specialization constant at every call site, so the switch folds away.
float row_dot(int t, uint64_t row, int nb, int xi) {
    switch (t) {
        case T_IQ2_XXS: return k_iq2_xxs(row, nb, xi);
        case T_IQ2_XS: return k_iq2_xs(row, nb, xi);
        case T_IQ2_S: return k_iq2_s(row, nb, xi);
        case T_IQ3_XXS: return k_iq3_xxs(row, nb, xi);
        case T_IQ3_S: return k_iq3_s(row, nb, xi);
        case T_IQ1_S: return k_iq1_s(row, nb, xi);
        case T_IQ1_M: return k_iq1_m(row, nb, xi);
    }
    return 0.0;
}
