#!/usr/bin/env bash
# Reference build (no ggml kernels): batched prompt processing must give the same tokens as token-by-token.
SRC=/mnt/e/Workspace/temp/hexqwen
MODEL=$SRC/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
IDS=760,6511,314,9338,369,11751,13,561,6511,314,9564,369
for b in 1 12; do
    echo "batch $b: $(OMP_NUM_THREADS=16 "$HOME/src/hexqwen-build/hexqwen" -m "$MODEL" -i "$IDS" -n 6 -c 512 --batch $b 2>/dev/null | tail -1)"
done
