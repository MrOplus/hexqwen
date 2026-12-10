hexqwen on this phone
=====================

Qwen4-35B-A3B (IQ2_S + n-gram table) with the hexqwen engine: CPU for the routed experts,
Hexagon NPU for the large dense matrices and the shared expert.

From a PC:  adb shell
Then:       cd /data/local/tmp/hexqwen

Chat (multi-turn, type /exit to quit):
    ./hexqwen -I

One question:
    ./hexqwen --chat -p "Explain how a heat pump works."

Continue raw text:
    ./hexqwen -p "Once upon a time" -n 100

Useful options:
    -n N            max tokens to generate (default 256)
    --temp 1.0      sample (top-k 20, top-p 0.95) instead of greedy
    -c N            context length (default 4096)
    --no-npu        CPU only
    --stream-experts GB   expert cache size in RAM (default 3.0)

Speed: about 5-7 tokens/s generating, about 8-9 tokens/s reading a long prompt. The phone gets
warm on long answers and slows down a little. Load takes ~5 s; the first answer is slower while
the expert cache fills.

Files: hexqwen (engine), npu/libhqnpu_skel.so (NPU code), models/ (weights, 35 GB).
