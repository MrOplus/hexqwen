#!/usr/bin/env bash
H=$(find "$HEXAGON_SDK_ROOT/tools" -name hvx_hexagon_protos.h | head -1)
grep -n 'define Q6_W.*vcvt.*hf\|define Q6_Wqf32_vmpy_VhfVhf\|define Q6_Wsf_vcvt\|define Q6_Vsf_vcvt\|define Q6_W_vshuff_VVR\|define Q6_W_vdeal_VVR' "$H" | head -20
