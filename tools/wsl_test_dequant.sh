#!/usr/bin/env bash
# Build and run the dequantization check against ggml on the main model file (no n-gram split needed).
set -e
SRC=/mnt/e/Workspace/temp/hexqwen
LL=$HOME/src/llama.cpp
OUT=$HOME/src/hexqwen-build
mkdir -p "$OUT" "$HOME/models"
gcc -O2 -std=gnu11 -I"$SRC/src" -I"$LL/ggml/include" "$SRC/tools/test_dequant.c" "$SRC/src/gguf.c" "$SRC/src/quants.c" \
    -o "$OUT/test_dequant" -L"$LL/build/bin" -lggml-base -Wl,-rpath,"$LL/build/bin" -lm
# a name without the -00001-of- pattern so only this file is opened
ln -sf "$SRC/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf" "$HOME/models/iq2s_main_only.gguf"
"$OUT/test_dequant" "$HOME/models/iq2s_main_only.gguf"
