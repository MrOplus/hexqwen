#pragma once
#include <stdint.h>

// tile kind (HQ_TILE_*) for a GGML type, or -1 if the NPU has no kernel for it
int hq_tile_kind_for(int type);
// repack [n_in, n_out] rows of `type` into tiles at dst (size hq_tile_bytes); returns kind or -1
int hq_repack(int type, const uint8_t *src, int n_in, int n_out, uint8_t *dst);
// same with an explicit tile kind (e.g. from hq_tile_kind_auto)
int hq_repack_as(int kind, int type, const uint8_t *src, int n_in, int n_out, uint8_t *dst);
// tile kind for a whole tensor: fp16-scale kinds when enabled (HQ_NPU_F16SCALES) and the scales fit
int hq_tile_kind_auto(int type, const uint8_t *src, int n_in, int n_out);
// activations for the NPU: n int8 | n/32 fp32 scales | n/32 fp32 block sums (scale * sum of int8)
void hq_quantize_x(const float *x, int n, uint8_t *out);
