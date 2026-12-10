# hexqwen: from-scratch Qwen4-35B-A3B engine for the Galaxy S24 Ultra NPU

Goal: run Qwen4-35B-A3B (GSQ-RCO IQ2_S + n-gram table) on a Galaxy S24 Ultra
(Snapdragon 8 Gen 3, 12 GB RAM), with our own engine, dense compute on the
Hexagon NPU. Inspired by an unverified Dec 2026 X post (Fold 8, Hexagon v81,
"6 GB, ~22 tok/s"); that post published no code, so nothing here is a port.

Status: planning. No phone on adb yet. Nothing has run on device.

## What the model actually is (from the GGUF header, not guesses)

Source: `docs/model/iq2_s_header.txt`, `docs/model/README_ista.md`.
Arch name `qwen4exp`. Reference implementation: llama.cpp `src/models/qwen4exp.cpp`
(PR #33626), local clone at commit 3a4d304.

- 40 layers + 1 MTP layer (blk.40, skip at first). Hidden 2048, vocab 248,320.
- 30 Gated DeltaNet (linear attention) layers, 10 "Qwen Sparse Attention" layers
  (every 4th: 3, 7, ..., 39). Sparse attention = compressed KV (ratio 4) + a
  lightning indexer (4 heads, dim 128) that picks top 2048 positions.
- Hyper-connections: 4 residual streams (8192 = 4 x 2048) mixed around each
  attention and FFN block (`hc_*` tensors, `ggml_dsv4_hc_pre_gated/post`).
- MoE: 256 experts, 8 used, + 1 shared expert, expert FFN width 512.
- N-gram embedding ("Engram", PLE) on layer 1 only: 16 hashed heads over
  3-grams, table 160,003,584 x 128 (20.5B params), separate file.
- Multi-axis RoPE sections [11, 11, 10, 0], theta 1e7. Context up to 1M.

### Forward pass per token (read from qwen4exp.cpp)

- Residual is 4 streams `res[4][2048]`, initialised as 4 copies of the token embedding.
- Layer 1 only, before mixing: PLE. Gather 16 n-gram rows (128 each, hashed from the
  last 3 tokens, EOS resets the window) -> key/value matmuls -> per-stream gate
  `sigmoid(sign(s)*sqrt|s|)` -> grouped RMSNorm -> dilated causal depthwise conv
  (kernel 4, dilation 3) + SiLU -> added to the residual.
- Each layer, twice (before mixer, before FFN): HC mix = grouped RMSNorm over each
  stream -> down+inject matmul (8192 -> 256+4) / 4 -> SiLU -> up (256 -> 8192) ->
  `mixed = mean_s(xn_s * sigmoid(gate_s))`. Combine: `res_s += 2*sigmoid(inject_s) * block_out`.
- DeltaNet layer: qkvz matmul (2048 -> 12288), beta/alpha (2048 -> 64), conv1d k=4
  + SiLU on 8192 channels, L2-norm q/k, gated delta rule on 32 value heads x
  128x128 state, RMSNorm * sigmoid(z), out matmul (4096 -> 2048).
- QSA layer: q|gate (2048 -> 8192), k, v (2048 -> 512, 2 KV heads x 256),
  q/k RMSNorm, IMRoPE, GQA attention, `* sigmoid(gate)`, out (4096 -> 2048).
  The indexer only prunes once the context passes 2048 tokens (top_k 2048 =
  512 pools of 4). Below that, QSA is exact dense attention, so M1 can start
  with plain attention and add the indexer second.
- FFN: softmax router over 256, top 8 (renormalised), SwiGLU experts (512 wide),
  + shared expert gated by `sigmoid(w . x)`.
- Head: HC mix with no inject -> output matmul (2048 -> 248,320).

## Memory budget (IQ2_S, from `tools/mem_budget.py`)

| Part | Size | Touched per token |
|---|---|---|
| Dense (attn, DeltaNet, shared experts, HC, norms) | 1.44 GB | all |
| Output head | 0.35 GB | all |
| Token embedding (BF16) | 1.02 GB | 1 row (4 KB) |
| Routed experts | 10.08 GB | 8/256 per layer = 0.315 GB |
| MTP layer | 0.49 GB | 0 (skipped) |
| N-gram table (Q8_0 file) | 21.76 GB on flash | a few rows |

Consequences:
- Dense path, not experts, dominates per-token bytes: 1.79 GB vs 0.315 GB.
  -> NPU work goes to the dense path. Experts are mostly a cache + I/O problem.
- Dense formats are only IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0, BF16, F32 (README).
  Experts use IQ1_S..IQ3_S. If experts stay on the ARM cores, the NPU never
  needs the IQ1-IQ3 codebook formats.
- Decode ceiling, all weights in RAM: ~2.1 GB/token. At an assumed 50-60 GB/s
  effective LPDDR5X bandwidth -> roughly 24-28 tok/s upper bound, before any
  expert misses. Measure the real bandwidth on device (Milestone 0).
- RAM plan for "~6 GB": 1.8 GB dense resident + ~3.6 GB hot-expert cache
  (~36% of experts) + state/runtime. Cache % is NOT hit rate; measure routing
  skew first (Milestone 1).
- The post's "11.5 GB Engram" = 20.48B x 4.5 bits exactly, so they requantized
  the table to a 4.5-bit format (Q4_0/Q4_K). We can do the same, or use Q8_0.
- Phone storage needed: 13.4 GB model + 21.8 GB n-gram Q8_0 = ~35 GB
  (or ~25 GB with a 4-bit n-gram table).

## NPU facts that shape the design (llama.cpp docs/backend/snapdragon)

- Retail Android phones run custom NPU code today: llama.cpp ships
  `libggml-htp-v73/v75/v79/v81.so` and loads them into the CDSP over FastRPC.
  -> The "will the phone refuse our DSP code" risk is low, but Milestone 2 still
  proves it on this exact phone.
- One NPU session has a ~3.5 GB 32-bit address window. Dense 1.8 GB fits in one
  session without remapping.
- DSP kernels must stream DDR -> DMA -> VTCM -> HVX/HMX -> VTCM -> DMA -> DDR.
  Weights get repacked into 32-row tiles at load time.
- Toolchain: Docker image `ghcr.io/snapdragon-toolchain/arm64-android:v0.8`
  bundles NDK r28b + Hexagon SDK 6.7. Docker Desktop is installed and running
  here, so no manual Qualcomm SDK install should be needed.
- llama.cpp already has Hexagon ops for gated-delta-net, ssm-conv,
  lightning-indexer, dsv4-hc and flash-attn. These are our reference and the
  baseline to beat, not code to copy wholesale.

## Host environment (checked 2026-12-10)

- Windows, i7-11700K (AVX-512), 64 GB RAM. WSL Ubuntu (gcc, no cmake yet,
  31 GB RAM visible), Docker 29.9. MSVC 14.44 at `G:\flutter\vs\product`.
- Android NDK 26-29 + CMake 3.22-4.1 under `D:\AndroidSDK`. adb present.

## Milestones (each ends in a go/no-go)

### M0 results (2026-12-10, S24 Ultra SM-S928B, Android 17, `tools/probe/devbench.c`)

| Measure | Result |
|---|---|
| SoC / NPU | SM8650 (8 Gen 3), Hexagon v75 (`libSnpeHtpV75Stub.so`), `libcdsprpc.so` present |
| CPUs | 1x 3.39 GHz prime (cpu7), 3x 3.15 (cpu2-4), 2x 2.96 (cpu5-6), 2x 2.27 (cpu0-1) |
| RAM | 11.35 GB total, 6.2-6.6 GB MemAvailable after stopping third-party apps |
| DRAM read, CPU | 36.8 GB/s 1 thread (prime), 43.9 GB/s 2 thr, **48.0 GB/s 4 thr (cpu4-7)**, 45 GB/s 6-8 thr |
| Flash seq 8 MB | 3.68 GB/s (O_DIRECT, 1 thread) |
| Flash rand 1 MB | 2.03 GB/s QD1, 3.82 QD2, **4.4 GB/s QD4+** |
| Flash rand 4 KB | 98 us p50, 227 us p99 at QD1; 106 kIOPS at QD16 |
| Storage | 241 GB free, f2fs, O_DIRECT works as the shell user |

(DRAM numbers taken at 6% battery; re-run when charged.)

What this means:
- Dense path from RAM: 1.79 GB / 48 GB/s = ~37 ms/token on CPU.
- All experts from flash, zero cache hits: 0.315 GB / 4.4 GB/s = ~72 ms/token, if reads
  are issued >=4 deep and overlap compute. Even a cache-less engine could reach ~14 tok/s.
- With ~36% hits the flash part drops to ~46 ms, close to the dense time -> ~20 tok/s
  is reachable if the two overlap. The Fold post's 22 tok/s is consistent with this.
- N-gram rows (16 per token, 4 KB reads at QD16): ~0.15 ms. Not a bottleneck.

### M0. Device facts (needs: phone on adb)
- `tools/probe` (NDK, arm64): SoC + Hexagon version (`/sys`, `getprop`),
  MemAvailable, free storage, CPU cluster layout, CDSP presence
  (`/dev/fastrpc-cdsp`, `libcdsprpc.so`).
- Measure: DDR read bandwidth (multithreaded memcpy/sum), flash throughput for
  sequential and 1 MB random reads with O_DIRECT (the expert-miss pattern), and
  4 KB random read latency (the n-gram pattern).
- Go if: >= 6 GB available to one process, >= 35 GB free, Hexagon v75 present.

### M1. Portable-C CPU reference engine on the PC (needs: nothing new)
- C11, no dependencies. GGUF loader (mmap), dequant for every type in the file,
  BPE tokenizer, forward pass for qwen4exp: DeltaNet + conv state, sparse
  attention with indexer + compressed KV, hyper-connections, MoE + shared
  expert, n-gram embedding, sampling.
- Validate layer by layer against llama.cpp on the same GGUF (eval-callback
  tensor dumps), tolerance per op. Greedy token stream must match for 200+
  tokens.
- Also log expert routing on real prompts -> hit-rate curve vs cache size.
  This decides whether ~3.6 GB of cache is enough.
- Go if: matches llama.cpp, and the hit-rate curve supports a useful decode
  speed with the RAM we have.

### M2. Same engine on the phone, CPU only (needs: M0, M1)
- Cross-compile with the NDK. Experts: hot cache in RAM + O_DIRECT reads for
  misses with prefetch of next-layer candidates. N-gram rows via pread.
- Gives the honest CPU-only baseline tok/s on the S24 Ultra.

### M3. NPU hello-world (needs: Docker toolchain image, phone)
- Minimal FastRPC skel library on CDSP in an unsigned PD: echo, VTCM alloc,
  one DMA transfer, one HVX op, timing. Confirm Hexagon version and VTCM size.
- No-go fallback: dense path on the Adreno GPU (OpenCL) or stay on CPU.

### M4. NPU dense path, one kernel at a time (needs: M3)
- Order by bytes: (1) matvec for Q5_K / IQ4_XS / Q4_K / Q8_0 (DeltaNet in/out
  projections, shared experts, HC, output head); (2) DeltaNet recurrence;
  (3) sparse attention + indexer; (4) fuse per-layer to cut FastRPC round trips.
- Each kernel diffed against the CPU reference output before the next one.
- Prefill (batch > 4) uses HMX; decode (batch 1) is bandwidth-bound HVX matvec.

### M5. Tuning
- Overlap: NPU runs dense layer L while ARM cores run experts of layer L-1 and
  the I/O thread prefetches. MTP speculative decoding (blk.40) as a bonus.

## Next milestones (M6+)

- M6 fused NPU stages: one dspqueue packet per layer stage (HC mix + mixer + combine + HC mix +
  shared expert), with the small ops (RMSNorm, gates, SiLU, conv, DeltaNet recurrence) in HVX.
  Today ~80 tiny ops per layer run on the CPU between ~2 NPU matvecs.
- M7 experts on the NPU too, concurrently with the CPU: every IQ2/IQ3 expert format decodes to
  small signed integers per 32-block (IQ2_*: +-{8,25,43}; IQ3_S: +-{1,3,..,15}), so an exact
  4-bit LUT tile format (like i4t with a per-tensor LUT) works. Cost: experts grow ~1.3-1.6x in
  RAM and flash reads; benefit: split the 8 experts between CPU and NPU each layer.
- M8 tile size: fp16 scales instead of fp32 (q4t/q5t/i4t), ~0.2-0.3 GB less RAM and bandwidth.
- M9 long context: QSA indexer selection above 2048 tokens; KV cache in fp16.

## Open risks
- qwen4exp has many novel ops; M1 correctness is the long pole.
- FastRPC per-call overhead at batch 1 can eat decode time -> fuse aggressively.
- Thermal throttling on sustained decode.
- Expert routing may be less skewed than Zipf -> lower hit rate -> flash-bound.
