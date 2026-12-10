#!/usr/bin/env bash
# Build the hexqwen CPU reference for the host (WSL, x86-64).
set -e
SRC=/mnt/e/Workspace/temp/hexqwen
OUT=$HOME/src/hexqwen-build
mkdir -p "$OUT"
gcc -O2 -march=native -fopenmp -Wall -Wextra -Wno-unused-parameter -std=gnu11 \
    -I"$SRC/src" "$SRC/src/main.c" "$SRC/src/model.c" "$SRC/src/gguf.c" "$SRC/src/quants.c" "$SRC/src/expert_cache.c" "$SRC/src/npu.c" "$SRC/src/tokenizer.c" \
    -o "$OUT/hexqwen" -lm -lpthread
echo "built $OUT/hexqwen"
