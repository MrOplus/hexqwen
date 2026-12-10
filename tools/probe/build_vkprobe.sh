#!/usr/bin/env bash
# Builds the Vulkan GPU probe for the phone (NDK glslc + clang).
set -e
cd "$(dirname "$0")/../.."
N=/d/AndroidSDK/ndk/29.0.14206865
mkdir -p build/android
"$N/shader-tools/windows-x86_64/glslc.exe" -O --target-env=vulkan1.1 tools/probe/vkprobe.comp -o build/android/vkprobe.spv
python tools/probe/spv_to_h.py build/android/vkprobe.spv vkprobe_spv build/android/vkprobe_spv.h
"$N/toolchains/llvm/prebuilt/windows-x86_64/bin/aarch64-linux-android35-clang.cmd" -O2 -Wall -Ibuild/android \
    tools/probe/vkprobe.c -o build/android/vkprobe -lvulkan
echo "built build/android/vkprobe"
