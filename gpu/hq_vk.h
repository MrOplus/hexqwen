// Vulkan compute runtime: MoE expert matrix-vector products on native GGUF IQ-quantized weights.
// Supported weight types (ggml ids, enum hq_type in src/quants.h): IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S, IQ1_S, IQ1_M. Not thread safe: call everything from one thread (or serialize externally).
#pragma once
#include <stddef.h>
#include <stdint.h>

enum {
    HQ_VK_MAX_EXPERTS = 16,   // experts per submit
    HQ_VK_MAX_IN = 8192,      // n_in, n_out
    HQ_VK_MAX_MID = 2048,     // n_mid
    HQ_VK_MAX_ARENAS = 32,
};

// Creates instance/device (bufferDeviceAddress, 8/16-bit storage, int8, int64, fp16 when present),
// the work buffers, and the pipelines for all 7 types (gate and up of the same type, down, single
// matvec). Returns 0 on success, -1 on failure (reason on stderr). Calling it again is a no-op.
int hq_vk_init(void);
void hq_vk_shutdown(void);

// Largest size one hq_vk_alloc_arena call can return on this device
// (min of maxMemoryAllocationSize, maxBufferSize and the memory heap size).
size_t hq_vk_arena_max(void);

// One persistently mapped allocation the GPU reads through device addresses. Memory type
// DEVICE_LOCAL|HOST_VISIBLE|HOST_COHERENT|HOST_CACHED (falls back to any host-visible type), buffer
// usage STORAGE|SHADER_DEVICE_ADDRESS. Returns the host pointer (page aligned) and, in *device_addr,
// the device address of its first byte: the byte at host pointer p + k has device address
// *device_addr + k. No flush is needed after writing (coherent memory), but the bytes of an expert
// must not be rewritten while a submit that uses it is in flight.
// Each call is ONE VkDeviceMemory + VkBuffer of exactly `bytes` (contiguous in host and device
// address space). Returns NULL if bytes > hq_vk_arena_max() or the driver refuses; for more memory
// call it several times (up to HQ_VK_MAX_ARENAS chunks) and place each weight slice wholly inside
// one chunk. Arenas live until hq_vk_shutdown.
void *hq_vk_alloc_arena(size_t bytes, uint64_t *device_addr);

// Device addresses of one expert's three native weight slices, rows contiguous exactly as in the
// GGUF: gate/up are n_mid rows of n_in/256 blocks, down is n_out rows of n_mid/256 blocks.
// Every address must be a multiple of 4 and the whole slice must lie inside one arena.
typedef struct {
    uint64_t gate, up, down;
    int type_gate, type_up, type_down;
    float weight;
} hq_vk_expert;

// Asynchronous: y = sum_e weight_e * down_e( silu(gate_e x) * (up_e x) ) for n experts
// (1..HQ_VK_MAX_EXPERTS). x[n_in] is copied before returning. One command buffer and one queue
// submit; experts are processed in runs of equal types (one gate+up dispatch per run of equal
// (type_gate, type_up), one down dispatch per run of equal type_down; a layer of one model is a
// single run each). Pipelines exist after hq_vk_init for gate and up of the SAME type; the first
// submit that uses a (type_gate != type_up) pair compiles that pipeline inside the call (tens of ms,
// once per pair). n_in and n_mid must be multiples of 256, within the HQ_VK_MAX_* limits.
// Only one call may be in flight: returns -1 if the previous submit has not been waited for, or on
// bad arguments. Returns 0 on success.
int hq_vk_experts_submit(const hq_vk_expert *ex, int n, const float *x, int n_in, int n_mid, int n_out);

// Blocks until the submitted call has finished and copies y[n_out]. Returns 0, or -1 if nothing
// was submitted or the device failed.
int hq_vk_experts_wait(float *y);

// 1: hq_vk_experts_wait polls the fence in a busy loop instead of sleeping in the driver
// (lower latency, burns one core). Default 0.
void hq_vk_set_spin(int spin);

// Optional, non-blocking: submits an empty dispatch so that a GPU that powered down while idle
// (Adreno inter-frame power collapse sets in after well under 2 ms of idle and costs the next call
// about 0.3 ms) is awake again when the next hq_vk_experts_submit arrives. Call it 0.3 to 0.7 ms
// before the submit: measured with 3 ms between calls, leads of 300/500/700 us gave a 0.59-0.61 ms
// median call against 0.88 ms without; 150 us was too late to help fully and 1000 us too early
// (the GPU had powered down again). No-op while a call is in flight or a previous kick is queued.
void hq_vk_kick(void);

// Synchronous single matrix product for tests: y[rows] = W x, W = rows x cols native rows at addr
// (cols a multiple of 256, cols <= HQ_VK_MAX_IN, rows <= HQ_VK_MAX_IN). Returns 0 or -1.
int hq_vk_matvec(uint64_t addr, int type, int rows, int cols, const float *x, float *y);
