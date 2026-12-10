#!/usr/bin/env bash
# Build the llama.cpp CPU reference tools inside WSL (native ext4 copy for speed).
set -e
export PATH="$HOME/.venv-build/bin:/usr/bin:/bin"
mkdir -p "$HOME/src"
rsync -a --delete --exclude '/build*/' /mnt/e/Workspace/temp/refs/llama.cpp/ "$HOME/src/llama.cpp/"
cd "$HOME/src/llama.cpp"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF -DLLAMA_BUILD_SERVER=OFF > "$HOME/src/llama-build.log" 2>&1
if cmake --build build --target llama-eval-callback llama-tokenize llama-bench >> "$HOME/src/llama-build.log" 2>&1; then
    echo BUILD_OK
else
    echo BUILD_FAILED
    tail -40 "$HOME/src/llama-build.log"
    exit 1
fi
ls build/bin
