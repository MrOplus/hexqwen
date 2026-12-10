// Row dot-product kernels on native GGUF IQ blocks against QUANTIZED activations, using packed
// 4x8-bit integer dot products (VK_KHR_shader_integer_dot_product). Included after iq_decode.glsl.
// The including file defines XQ(i): the i-th uvec4 of the quantized activation records.
//
// Activation record, one per 32 columns, 6 uvec4 (written by quantize_x in hq_vk.c or by gateup.comp):
//   [0],[1]  hi: byte k of word j = signed high byte of q[4j+k]     (XBITS == 8: the whole q)
//   [2],[3]  lo: unsigned low byte of q[4j+k]                       (XBITS == 16 only)
//   [4]      4 floats: sum of the exact activations 8j..8j+7, times 1/8   (IQ1 formats)
//   [5]      floats: scale (activation ~ scale * q), sum of all 32 exact activations times 1/8
// XBITS == 16: q in [-32767, 32767], q = 256 * hi + lo.  XBITS == 8: q in [-127, 127].
//
// glslc of the NDK cannot emit the dot product instructions, so the kernels use placeholder
// operators that tools/build_gpu.sh rewrites in the SPIR-V (gpu/spv_dot_patch.py):
//   int % int -> OpSDot (packed 4x8, both signed), int / int -> OpSUDot (first signed, second unsigned).
// No other signed % or / may appear in these shaders.
#define SDOT(a, b) (int(a) % int(b))
#define SUDOT(a, b) (int(a) / int(b))

#ifndef XBITS
#define XBITS 16
#endif
#define XREC 6  // uvec4 per record

// 4 magnitudes (bytes of g, each 1..127) and 4 sign bits (s < 16) -> 4 signed bytes
uint sm4(uint g, uint s) {
#ifdef ABL_SIGN
    return g;
#endif
    uint t = (s * 0x204081u) & 0x01010101u;
    return (g ^ (t * 255u)) + t;
}

// activation words of the current record
#define XH0 xh0.x
#define XH1 xh0.y
#define XH2 xh0.z
#define XH3 xh0.w
#define XH4 xh1.x
#define XH5 xh1.y
#define XH6 xh1.z
#define XH7 xh1.w
#define XL0 xl0.x
#define XL1 xl0.y
#define XL2 xl0.z
#define XL3 xl0.w
#define XL4 xl1.x
#define XL5 xl1.y
#define XL6 xl1.z
#define XL7 xl1.w
#ifdef ABL_X
#undef XQ
#define XQ(i) uvec4(0x01020304u, 0x04030201u, 0xfffe0102u, 0x3f800000u)
#endif
#ifdef ABL_SC
#define XSC 1.0
#else
#define XSC uintBitsToFloat(XQ(xb + 5).x)
#endif
#ifdef ABL_CB
#define CBQ(i) uvec2((i) * 0x00010203u, (i) * 0x00030201u)
#else
#define CBQ(i) cb2[i]
#endif
#ifdef ABL_W
#define LWQ(p, i) (uint(i) * 0x9E3779B9u + uint(xb))
#else
#define LWQ(p, i) LW(p, i)
#endif
#if XBITS == 16
#define LOAD_XQ uvec4 xh0 = XQ(xb), xh1 = XQ(xb + 1), xl0 = XQ(xb + 2), xl1 = XQ(xb + 3);
// ACC##h, ACC##l += (4 signed weight bytes M) . (activation word I)
#define QW(ACC, M, I) { uint m_ = M; ACC##h += SDOT(XH##I, m_); ACC##l += SUDOT(m_, XL##I); }
#define QDECL(ACC) int ACC##h = 0, ACC##l = 0;
#define QVAL(ACC) float((ACC##h << 8) + ACC##l)
#else
#define LOAD_XQ uvec4 xh0 = XQ(xb), xh1 = XQ(xb + 1);
#define QW(ACC, M, I) { ACC##h += SDOT(XH##I, M); }
#define QDECL(ACC) int ACC##h = 0;
#define QVAL(ACC) float(ACC##h)
#endif
// 8 weights: magnitudes G (uvec2), sign byte S, activation words I and J = I + 1
#define QG(ACC, G, S, I, J) { uvec2 g_ = G; uint s_ = S; QW(ACC, sm4(g_.x, s_ & 15u), I) QW(ACC, sm4(g_.y, s_ >> 4), J) }

// block_iq2_s (82): d | qs[32] | signs[32] | qh[8] | scales[8]
#define QSETUP_2S(B) \
    float d = half_to_float(uint(W16(B).h[0])) * 0.25; \
    WREF p = WREF((B) + 2ul); \
    uint qh0 = LW(p, 16), qh1 = LW(p, 17), sc0 = LW(p, 18), sc1 = LW(p, 19);
#define QIB_2S { \
    uint qs = LWQ(p, ib), sg = LWQ(p, 8 + ib); \
    uint sh = uint(8 * (ib & 3)); \
    uint qh = ((ib < 4 ? qh0 : qh1) >> sh) & 255u; \
    uint sc = ((ib < 4 ? sc0 : sc1) >> sh) & 255u; \
    QDECL(a) QDECL(b) \
    QG(a, CBQ(CB_2S + ((qs & 255u) | ((qh << 8) & 0x300u))), sg & 255u, 0, 1) \
    QG(a, CBQ(CB_2S + (((qs >> 8) & 255u) | ((qh << 6) & 0x300u))), (sg >> 8) & 255u, 2, 3) \
    QG(b, CBQ(CB_2S + (((qs >> 16) & 255u) | ((qh << 4) & 0x300u))), (sg >> 16) & 255u, 4, 5) \
    QG(b, CBQ(CB_2S + ((qs >> 24) | ((qh << 2) & 0x300u))), sg >> 24, 6, 7) \
    acc += d * xsc * ((0.5 + float(sc & 15u)) * QVAL(a) + (0.5 + float(sc >> 4)) * QVAL(b)); }

// ---- kernel generator: NAME(row address, blocks per row, first record (uvec4 index))
#define DEF_QKERNEL(NAME, BS, SETUP, IB) \
float NAME(uint64_t row, int nb, int xb) { \
    float acc = 0.0; \
    for (int k = 0; k < nb; k++) { \
        SETUP(row + uint64_t(k * BS)) \
        for (int ib = 0; ib < 8; ib++, xb += XREC) { \
            LOAD_XQ \
            float xsc = XSC; \
            IB \
        } \
    } \
    return acc; \
}

DEF_QKERNEL(kq_iq2_s, 82, QSETUP_2S, QIB_2S)

float qrow_dot(int t, uint64_t row, int nb, int xb) {
    switch (t) {
        case T_IQ2_S: return kq_iq2_s(row, nb, xb);
    }
    return 0.0;
}
