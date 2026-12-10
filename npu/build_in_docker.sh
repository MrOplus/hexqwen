#!/usr/bin/env bash
# Runs INSIDE ghcr.io/snapdragon-toolchain/arm64-android:v0.8 with hexqwen mounted at /hq.
# Builds the NPU skel (libhqnpu_skel.so, Hexagon v75) and the Android host test (hqnpu_test).
set -e
SDK=$HEXAGON_SDK_ROOT
TOOLS=$SDK/tools/HEXAGON_Tools/$(ls $SDK/tools/HEXAGON_Tools | head -1)/Tools
NDK=${ANDROID_NDK_ROOT:-/opt/android-ndk-r29}
ARCH=${DSP_ARCH:-v75}
OUT=${OUT:-/hq/build/npu}
GEN=$OUT/gen
mkdir -p "$GEN"

# 1. IDL -> header, host stub, DSP skel
$SDK/ipc/fastrpc/qaic/bin/qaic -mdll -I $SDK/incs -I $SDK/incs/stddef -o "$GEN" /hq/npu/hqnpu.idl

# 2. DSP skel library
QURT=$SDK/rtos/qurt/compute${ARCH}
DSPFLAGS="-m${ARCH} -mhvx -mhvx-length=128B -O2 -fpic -G0 -Wall -fno-zero-initialized-in-bss -fdata-sections"
DSPINC="-I/hq/npu -I$GEN -I$SDK/incs -I$SDK/incs/stddef -I$QURT/include -I$QURT/include/qurt -I$QURT/include/posix"
$TOOLS/bin/hexagon-clang $DSPFLAGS $DSPINC -c /hq/npu/dsp/hqnpu_dsp.c -o $OUT/hqnpu_dsp.o
$TOOLS/bin/hexagon-clang $DSPFLAGS $DSPINC -c "$GEN/hqnpu_skel.c" -o $OUT/hqnpu_skel.o
$TOOLS/bin/hexagon-clang -m${ARCH} -G0 -fpic -shared -Wl,-Bsymbolic \
    -Wl,-L$TOOLS/target/hexagon/lib/${ARCH}/G0/pic -Wl,-L$TOOLS/target/hexagon/lib/ \
    -Wl,-soname=libhqnpu_skel.so -o $OUT/libhqnpu_skel.so \
    -Wl,--start-group $OUT/hqnpu_dsp.o $OUT/hqnpu_skel.o -Wl,--end-group -lc

# 3. Android host test
CC=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin/aarch64-linux-android35-clang
$CC -O2 -I"$GEN" -I$SDK/incs -I$SDK/incs/stddef /hq/npu/host/hqnpu_test.c "$GEN/hqnpu_stub.c" \
    -L$SDK/ipc/fastrpc/remote/ship/android_aarch64 -lcdsprpc -o $OUT/hqnpu_test
$CC -O2 -I"$GEN" -I/hq/npu -I/hq/src -I$SDK/incs -I$SDK/incs/stddef /hq/npu/host/test_matvec.c /hq/src/gguf.c /hq/src/quants.c "$GEN/hqnpu_stub.c" \
    -L$SDK/ipc/fastrpc/remote/ship/android_aarch64 -lcdsprpc -lm -o $OUT/test_matvec
$CC -O2 -I"$GEN" -I/hq/npu -I/hq/npu/host -I/hq/src -I$SDK/incs -I$SDK/incs/stddef /hq/npu/host/test_tiles.c /hq/npu/host/hq_repack.c /hq/src/gguf.c /hq/src/quants.c "$GEN/hqnpu_stub.c" \
    -L$SDK/ipc/fastrpc/remote/ship/android_aarch64 -lcdsprpc -lm -o $OUT/test_tiles
ls -l $OUT
