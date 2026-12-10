// GGML weight formats: sizes and row dequantization to fp32.
#pragma once
#include <stddef.h>
#include <stdint.h>

enum hq_type {
    HQ_F32 = 0, HQ_F16 = 1, HQ_Q4_0 = 2, HQ_Q8_0 = 8,
    HQ_Q2_K = 10, HQ_Q3_K = 11, HQ_Q4_K = 12, HQ_Q5_K = 13, HQ_Q6_K = 14,
    HQ_IQ2_XXS = 16, HQ_IQ2_XS = 17, HQ_IQ3_XXS = 18, HQ_IQ1_S = 19, HQ_IQ4_NL = 20,
    HQ_IQ3_S = 21, HQ_IQ2_S = 22, HQ_IQ4_XS = 23, HQ_IQ1_M = 29, HQ_BF16 = 30,
};

// elements per block, bytes per block; 0 if the type is unsupported
int hq_block_elems(int type);
int hq_block_bytes(int type);
const char *hq_type_name(int type);
size_t hq_row_bytes(int type, int64_t n);

// dequantize n elements (n a multiple of the block size) starting at a block boundary
void hq_dequant_row(int type, const void *src, float *dst, int64_t n);

float hq_fp16_to_fp32(uint16_t h);
float hq_bf16_to_fp32(uint16_t h);
