#!/usr/bin/env bash
# Run llama-eval-callback and hexqwen on the same prompt and compare intermediates.
#   wsl_validate.sh "prompt text" [tag]
set -e
SRC=/mnt/e/Workspace/temp/hexqwen
LL=$HOME/src/llama.cpp/build/bin
OUT=$HOME/src/hexqwen-val
MODEL=$SRC/models/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf
PROMPT=${1:-"The capital of France is"}
TAG=${2:-run}
mkdir -p "$OUT"

IDS=$("$LL/llama-tokenize" -m "$MODEL" -p "$PROMPT" --ids --log-disable 2>/dev/null | tail -1 | tr -d '[] ')
echo "ids: $IDS"

[ -s "$OUT/$TAG.llama.txt" ] && grep -q "sum =" "$OUT/$TAG.llama.txt" || "$LL/llama-eval-callback" -m "$MODEL" -p "$PROMPT" -t 16 -c 512 -fa off > "$OUT/$TAG.llama.txt" 2>&1 || {
    echo "llama-eval-callback failed"; tail -20 "$OUT/$TAG.llama.txt"; exit 1; }

HQ_EMULATE_GGML=${EMU:-1} OMP_NUM_THREADS=16 "$HOME/src/hexqwen-build/hexqwen" -m "$MODEL" -i "$IDS" -n 1 -c 512 --dump > "$OUT/$TAG.ours.txt" 2> "$OUT/$TAG.ours.err" || {
    echo "hexqwen failed"; tail -20 "$OUT/$TAG.ours.err"; exit 1; }

python3 "$SRC/tools/compare_dumps.py" "$OUT/$TAG.llama.txt" "$OUT/$TAG.ours.txt" > "$OUT/$TAG.cmp.txt"
tail -3 "$OUT/$TAG.cmp.txt"
grep -m 15 "DIFF" "$OUT/$TAG.cmp.txt" || true
