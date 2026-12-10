#!/usr/bin/env bash
# Builds the Vulkan expert kernels (SPIR-V -> C headers) and the GPU test for the phone.
#   tools/build_gpu.sh [push]
# env: LSX (workgroup size, default 64), SAFE_LOADS=1 (16-bit loads only), GLSL_DEFS (extra -D flags)
set -e
cd "$(dirname "$0")/.."
N=/d/AndroidSDK/ndk/29.0.14206865
GLSLC="$N/shader-tools/windows-x86_64/glslc.exe"
CC="$N/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android35-clang.cmd"
OUT=build/android/gpu
LSX=${LSX:-64}
DEFS="-DLSX=$LSX $GLSL_DEFS"
if [ "${SAFE_LOADS:-0}" = "1" ]; then DEFS="$DEFS -DHQ_SAFE_LOADS"; fi
mkdir -p $OUT
XBITS=${XBITS:-16}
DEFS="$DEFS -DXBITS=$XBITS"
ST="$N/shader-tools/windows-x86_64"
for s in gateup down matvec; do
    "$GLSLC" -O --target-env=vulkan1.2 -fshader-stage=compute $DEFS -Igpu/shaders gpu/shaders/$s.comp -o $OUT/hq_$s.spv
    python tools/probe/spv_to_h.py $OUT/hq_$s.spv hq_${s}_spv $OUT/hq_${s}_spv.h
    # quantized-activation variant: placeholder ops -> packed integer dot products
    "$GLSLC" -O --target-env=vulkan1.2 -fshader-stage=compute $DEFS -DHQ_Q -Igpu/shaders gpu/shaders/$s.comp -o $OUT/hq_${s}q.raw.spv
    "$ST/spirv-dis.exe" $OUT/hq_${s}q.raw.spv -o $OUT/hq_${s}q.raw.spvasm
    python gpu/spv_dot_patch.py $OUT/hq_${s}q.raw.spvasm $OUT/hq_${s}q.spvasm
    "$ST/spirv-as.exe" --target-env vulkan1.2 $OUT/hq_${s}q.spvasm -o $OUT/hq_${s}q.spv
    "$ST/spirv-val.exe" --target-env vulkan1.2 $OUT/hq_${s}q.spv
    python tools/probe/spv_to_h.py $OUT/hq_${s}q.spv hq_${s}q_spv $OUT/hq_${s}q_spv.h
done
CFLAGS="-O2 -std=gnu11 -Wall -Wno-unused-function -Wno-unused-const-variable -DHQ_VK_LSX=$LSX -DHQ_VK_XBITS=$XBITS -Isrc -Igpu -I$OUT"
"$CC" $CFLAGS gpu/test_gpu_experts.c gpu/hq_vk.c src/gguf.c src/quants.c -o $OUT/test_gpu_experts -lvulkan -lm
echo "built $OUT/test_gpu_experts"
if [ "$1" = "push" ]; then
    export MSYS_NO_PATHCONV=1
    ADB="/d/AndroidSDK/platform-tools/adb.exe ${ADB_SERIAL:+-s $ADB_SERIAL}"
    $ADB shell mkdir -p /data/local/tmp/hexqwen/gpu </dev/null
    $ADB push 'build\android\gpu\test_gpu_experts' /data/local/tmp/hexqwen/gpu/test_gpu_experts
    $ADB shell chmod 755 /data/local/tmp/hexqwen/gpu/test_gpu_experts </dev/null
fi
