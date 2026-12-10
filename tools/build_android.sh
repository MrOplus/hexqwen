#!/usr/bin/env bash
# Cross-compile hexqwen for the phone (Git Bash on Windows) and push it.
#   tools/build_android.sh [push]
set -e
cd "$(dirname "$0")/.."
CC=/d/AndroidSDK/ndk/29.0.14206865/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android35-clang.cmd
mkdir -p build/android
GG=/e/Workspace/temp/refs/llama.cpp/ggml
GB=/e/Workspace/temp/refs/build-android-ggml/src
CFLAGS="-O3 -march=armv8.6-a+dotprod+i8mm+fp16 -mtune=cortex-x4 -fopenmp -std=gnu11 -Wall -Wno-unused-parameter -Isrc"
KERN=""
SDKB=build/sdk
if [ "${NPU:-1}" = "1" ]; then CFLAGS="$CFLAGS -DHQ_NPU -Inpu -Inpu/host -Ibuild/npu/gen -I$SDKB/incs -I$SDKB/incs/stddef"; fi
if [ "${GGML_KERNELS:-1}" = "1" ]; then CFLAGS="$CFLAGS -DHQ_GGML_KERNELS -I$GG/include"; KERN="$GB/libggml-cpu.a $GB/libggml-base.a"; fi
LIBS=""
if [ "${GPU:-1}" = "1" ]; then
    # Vulkan expert kernels: SPIR-V headers come from tools/build_gpu.sh
    [ -f build/android/gpu/hq_gateup_spv.h ] || bash tools/build_gpu.sh
    CFLAGS="$CFLAGS -DHQ_GPU -DHQ_VK_LSX=64 -Igpu -Ibuild/android/gpu"
    LIBS="-lvulkan"
fi
mkdir -p build/android/obj
rm -f build/android/obj/*.o
for s in src/main src/model src/gguf src/quants src/expert_cache src/npu src/tokenizer; do $CC $CFLAGS -c $s.c -o build/android/obj/$(basename $s).o; done
if [ "${NPU:-1}" = "1" ]; then
    $CC $CFLAGS -c npu/host/hq_repack.c -o build/android/obj/hq_repack.o
    $CC $CFLAGS -c build/npu/gen/hqnpu_stub.c -o build/android/obj/hqnpu_stub.o
    KERN="$KERN -L$SDKB/lib -lcdsprpc"
fi
if [ "${GPU:-1}" = "1" ]; then $CC $CFLAGS -Wno-unused-function -c gpu/hq_vk.c -o build/android/obj/hq_vk.o; fi
${CC%clang.cmd}clang++.cmd -fopenmp -static-openmp -static-libstdc++ build/android/obj/*.o $KERN -o build/android/hexqwen -lm $LIBS
echo "built build/android/hexqwen"
if [ "$1" = "push" ]; then
    export MSYS_NO_PATHCONV=1
    ADB=/d/AndroidSDK/platform-tools/adb.exe
    # set ADB_SERIAL when more than one device is connected
    $ADB ${ADB_SERIAL:+-s "$ADB_SERIAL"} push 'build\android\hexqwen' /data/local/tmp/hexqwen/hexqwen
    $ADB ${ADB_SERIAL:+-s "$ADB_SERIAL"} shell chmod 755 /data/local/tmp/hexqwen/hexqwen
fi
