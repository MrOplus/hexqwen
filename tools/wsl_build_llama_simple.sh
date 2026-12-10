#!/usr/bin/env bash
# Builds llama.cpp's llama-simple example (greedy generation) in the WSL reference checkout.
set -e
source ~/.venv-build/bin/activate
cd ~/src/llama.cpp
cmake --build build --target llama-simple -j16 2>&1 | tail -3
ls -la build/bin/llama-simple
