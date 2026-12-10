# hexqwen

A from-scratch inference engine that runs **Qwen4-35B-A3B** (35B-parameter MoE, 3B active) on a
**Samsung Galaxy S24 Ultra** (Snapdragon 8 Gen 3, 12 GB RAM) and **S26 Ultra** (Snapdragon 8 Elite Gen 5), using the CPU, the **Hexagon NPU** and the **Adreno GPU** together,
without root.

- Model: `Qwen4-35B-A3B-GSQ-RCO-IQ2_S` GGUF (13.4 GB weights + 21.8 GB n-gram embedding table).
- Weights that do not fit in RAM stream from flash: routed experts through an LRU cache with
  O_DIRECT reads, the n-gram table per token.
- The NPU runs the large dense matrices (own FastRPC skel, HVX int8 tile kernels, dspqueue transport)
  and the shared expert; the Adreno GPU runs part of the routed experts (Vulkan, native IQ formats);
  all three units work concurrently in each MoE layer.

## Current numbers (on the phone, charger connected, cooled start)

| | Galaxy S24 Ultra (8 Gen 3) | Galaxy S26 Ultra (8 Elite Gen 5) |
|---|---|---|
| Generation, 128 tokens | **~9 tok/s** (runs 8.4-9.4); 7.2 with CPU + NPU only | **~9.6 tok/s** (runs 8.7-10.3) |
| Generation, 256 tokens (sustained, CPU throttles) | **~7.4 tok/s** (7.7 / 7.0) | **~8.8 tok/s** (9.9 / 7.8) |
| Flash wait per 128 tokens | ~3.7 s | ~1.9 s |

The S26 Ultra runs the same binary and NPU library as the S24 Ultra, with no changes.

Other numbers (S24 Ultra):

| | |
|---|---|
| Short answers | ~10 tok/s |
| Prompt processing | ~10.9 tok/s (1,050 tokens); ~10 tok/s on 2,596 tokens (QSA sparse attention above 2,048) |
| Two tokens per pass (`--mtp`, opt-in) | works, but slower on this phone: 6.0-7.6 tok/s |
| Context | 4K default, fp16 KV cache (20 KB/token: 32K = 650 MB) |
| RAM | ~0.6 GB dense (CPU) + 1.34 GB NPU tiles + 3 GB expert cache in GPU memory |
| Correctness | matches llama.cpp (layer 0 ~1e-6); NPU and GPU kernels match the CPU reference to ~1e-7 |

How the work is split: the NPU runs the large dense matrices and the shared expert, the GPU (Vulkan)
runs ~56% of each layer's routed experts straight from the expert cache, and the CPU runs the rest of
the experts, the recurrent parts and the flash streaming (with cross-layer expert prefetch).

Details, profiles and the full experiment log: [docs/STATUS.md](docs/STATUS.md),
[docs/PROGRESS.md](docs/PROGRESS.md), [docs/PLAN.md](docs/PLAN.md). Raw benchmark output, demo
answers and routing logs: [metrics/](metrics/).

## Layout

| Path | What |
|---|---|
| `src/` | engine: GGUF loader, dequant (all formats in the file), forward pass (Gated DeltaNet, attention, hyper-connections, MoE, n-gram embedding), expert cache, tokenizer, CLI |
| `npu/` | Hexagon NPU module: IDL, DSP code (HVX tile kernels, DMA, worker pool, dspqueue service), host-side repacking and tests |
| `tools/` | build scripts (Android NDK, WSL reference build, NPU build in Docker), phone A/B scripts, validation against llama.cpp, model/cache analysis, device probes |
| `phone/` | README that is copied next to the binary on the phone |
| `metrics/` | benchmark outputs, demo outputs, routing logs, test prompts |

## Build

- **Android binary:** `bash tools/build_android.sh [push]` (NDK r29; links ggml's ARM CPU kernels, MIT,
  built from a llama.cpp checkout at `../refs`).
- **NPU module:** `npu/build_in_docker.sh` inside `ghcr.io/snapdragon-toolchain/arm64-android`
  (Hexagon SDK; the SDK itself is not part of this repository).
- **PC reference build (WSL):** `tools/wsl_build_hexqwen.sh`.

## Run (adb shell)

```
cd /data/local/tmp/hexqwen
./hexqwen -I                          # multi-turn chat
./hexqwen --chat -p "your question"   # one answer
```

## Third-party code

- `src/iq_tables.h` and `npu/dsp/*_grid*.h`: codebook tables generated from ggml (MIT, the ggml authors).
- ggml CPU kernels are linked, not vendored. llama.cpp was used as the numerical reference.
