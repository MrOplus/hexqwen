# hexqwen status (2026-12-10)

## Headline
Qwen4-35B-A3B (GSQ-RCO IQ2_S, 13.4 GB + 21.8 GB n-gram table) runs end to end on the Galaxy S24 Ultra
with our own engine using **all three compute units**: CPU, Hexagon NPU and Adreno GPU (no root).

- **Generation:** cooled start, 128 tokens: **~9 tok/s** (CPU+NPU+GPU; runs 8.4-9.4) vs 7.2 (CPU+NPU)
  and 5.6 at the start of the day; short answers ~10 tok/s; **sustained 256 tokens: ~7.4 tok/s**
  (was 5.9). The phone throttles under sustained load (CPU cap falls from 3.3 to ~1.6-2.0 GHz after
  ~12 s, driven by skin/battery temperature; the GPU clock is capped too).
- **Two tokens per pass** (`--mtp`, the model's MTP draft layer with verification): implemented and
  token-identical to normal decoding on the PC reference build, but slower on the phone (6.0-7.6 vs
  8.4 tok/s) because two consecutive tokens share only ~25% of their experts. Opt-in.
- **Galaxy S26 Ultra** (Snapdragon 8 Elite Gen 5): same binary and NPU library, no changes: ~9.6 tok/s
  (128 tokens, runs 8.7-10.3), ~8.8 sustained (9.9 / 7.8); flash waits about half of the S24's.
- **Prompt reading:** ~10.9 tok/s (1,050-token prompt in 96 s).
- **Context:** default 4,096 (`-c N`); fp16 KV cache, 20 KB per token (32K = 650 MB, 64K = 1.3 GB);
  above 2,048 tokens the model's QSA sparse attention is used (top 512 blocks of 4 cells, as in
  llama.cpp; HQ_QSA=0 for dense). A 2,596-token prompt reads at ~10 tok/s.
- **Correctness:** matches llama.cpp (layer 0 to ~1e-6); all 911 weight tensors decode bit-exactly;
  GPU and NPU kernels match the CPU reference to ~1e-7; a fact hidden in a 2,618-token prompt is recalled.
- **Usable on the phone:** `./hexqwen -I` gives a multi-turn chat.
- **Memory:** ~0.6 GB dense weights (CPU) + 1.34 GB NPU tiles (fp16 scales) + 3.0 GB expert cache in GPU-visible
  memory. The other ~10 GB of experts and the 21.8 GB n-gram table stream from flash.

## How the work is split (per token, ~115 ms)
- **NPU** (~27 ms): all large dense matrices (attention/DeltaNet projections, output head) and the
  shared expert, via our own Hexagon module (HVX int8 tiles, DMA, dspqueue).
- **GPU** (Vulkan): ~56% of each layer's routed experts, reading the native IQ weights straight from the
  expert cache; woken ~0.4 ms before each submit.
- **CPU**: the other routed experts, expert loads from flash (with cross-layer prefetch), DeltaNet
  recurrence (NEON), attention, hyper-connection mixing, n-gram embedding, sampling.
- Remaining big costs: experts ~60 ms (incl. ~25 ms flash wait), DeltaNet ~18, hyper-connection mixing
  ~16, output head ~7.

## What was built
| Piece | File | State |
|---|---|---|
| GGUF loader (mmap, split files) | src/gguf.c | done |
| Dequant for all 13 formats in the file | src/quants.c | bit-exact vs ggml on all 911 tensors |
| Forward pass: DeltaNet, attention (dense; QSA pruning above 2048 not implemented), hyper-connections, MoE + shared expert, PLE n-gram embedding | src/model.c | matches llama.cpp |
| Tokenizer + chat template | src/tokenizer.c, src/main.c | matches llama-tokenize |
| Expert cache: LRU, parallel O_DIRECT reads, ready-first compute | src/expert_cache.c | done |
| CPU kernels | ggml ARM int8 kernels (MIT), linked statically; own decode-once fp32 path for prompt chunks | done |
| NPU module (own FastRPC skel, Hexagon v75): DMA streaming, HVX tile kernels for Q8_0 / Q4_K / Q5_K / IQ4_XS (dense) and IQ3_S / IQ2_XXS / IQ2_XS / IQ2_S (experts), dspqueue transport, worker pool, multi-column (batched) matvec | npu/ | correct (rel err ~1e-7), 50-64 GB/s |
| NPU offload in the engine | src/npu.c | 199 dense tensors + shared experts on the NPU |
| Batched prompt processing (chunks of up to 512 tokens) | src/model.c (hq_forward_batch) | done |

## Measured on this phone
- CPU DRAM read 48 GB/s; NPU DMA DDR->VTCM 58 GB/s; NPU plain HVX loads 30 GB/s.
- NPU matvec: output head 248320x2048 Q5_K in ~7 ms (60+ GB/s); 12288x2048 IQ4_XS in 0.28 ms.
- Flash: 4.4 GB/s random 1 MB reads at QD>=4, ~100 us per 4 KB read.
- NPU: Hexagon v75, 6 HW threads, 4 HVX, 1 HMX, 8 MB VTCM; unsigned code runs (no root needed).

## Where the time goes
Generation (ms/token, 96-token run, cool phone, total ~138): experts 75 (of which ~28 flash wait on
cache misses; the shared expert runs on the NPU meanwhile) | DeltaNet 25 | hyper-connection mixing 14 |
attention 9 | output head 8 (NPU) | n-gram 4 | router 2.
Long prompts (ms/token, 1,050 tokens): experts ~61 | DeltaNet ~19 | hyper-connections ~18 |
attention ~11 | n-gram ~6.

What helped most: ggml int8 CPU kernels (9x), pinning to the 6 big cores, batching the 8 experts per
layer, NPU for the big dense matrices + dspqueue transport, multi-threaded router, shared expert on the
NPU concurrently with the CPU experts; for prompts: 512-token chunks and decoding each expert row once.
What did not: speculative expert prefetch (net loss, off), the little cores, pinning a fixed set of
experts on the NPU (only ~9% of routed experts hit it on a new prompt).

## Fixed during the night
- Batched prompts summed expert outputs in a different order than token-by-token; in this model any
  rounding change shows up as different text. Fixed (CPU results were then bit-identical). Since the
  decode-once prompt kernel became the default, prompts use fp32 activations and are no longer
  bit-identical, but they are closer to token-by-token than before (KL 0.0019 vs 0.0056).
  `HQ_PROMPT_F32=0` restores the bit-identical path.
- NPU: in large mapped buffers, the first ~1.4 MB could read wrong data until touched; the DSP now
  touches every page after mapping.

## Options worth knowing
- `HQ_NPU_F16SCALES=1`: fp16 scales in Q4_K/Q5_K NPU tiles: 140 MB less RAM, 8% less NPU time,
  slightly different numerics. Off by default.
- `--npu-experts <route log> <GB>`: pin experts on the NPU (prototype, slower; see PROGRESS.md).

## Next steps
1. Experts on the NPU, dynamically: NPU kernels that read the native expert bytes the CPU cache holds,
   so each layer's experts can be split between CPU and NPU (kernels are ~CPU speed per matrix).
2. Fewer, larger NPU packets per layer (fuse a layer stage), and run NPU and CPU work concurrently.
3. Expert cache misses (~28 ms/token of flash latency): bigger cache if RAM allows, smarter eviction.
4. QSA token selection for contexts above 2048 tokens (dense attention works but grows with length).

## How to run (adb shell)
```
cd /data/local/tmp/hexqwen
./hexqwen -I                                   # multi-turn chat, /exit to quit
./hexqwen --chat -p "your question"            # one answer
./hexqwen -p "Once upon a time" -n 100         # continue raw text
```
Model, expert cache (3 GB), dense weights in RAM and the NPU are set up automatically on the phone.
Options: `-n` max tokens (default 256), `--temp 1.0` to sample, `-c` context, `--no-npu`,
`--stream-experts GB`, `--batch N` prompt chunk size. A short README is on the phone at
/data/local/tmp/hexqwen/README.txt. Full log: docs/PROGRESS.md. Plan: docs/PLAN.md.
