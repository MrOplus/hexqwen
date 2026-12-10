#!/usr/bin/env bash
# Runs INSIDE ghcr.io/snapdragon-toolchain/arm64-android:v0.8 with llama.cpp mounted at /src (read-only use)
# and an output dir at /out. Builds llama.cpp with the Hexagon (HTP) backend for Android.
set -e
rm -rf /tmp/ll && cp -r /src /tmp/ll && cd /tmp/ll
rm -rf build* pkg-android
cp docs/backend/snapdragon/CMakeUserPresets.json .
cmake --preset arm64-android-snapdragon-release -B build-snapdragon -DGGML_OPENCL=OFF -DLLAMA_CURL=OFF > /out/configure.log 2>&1
cmake --build build-snapdragon -j"$(nproc)" > /out/build.log 2>&1 || { tail -40 /out/build.log; exit 1; }
cmake --install build-snapdragon --prefix /out/pkg-android > /out/install.log 2>&1
echo "HEXAGON_SDK_ROOT=$HEXAGON_SDK_ROOT"
ls /out/pkg-android/lib
