// Routed-expert cache: (layer, expert) units read from flash with parallel O_DIRECT preads,
// kept in RAM under a byte budget with LRU eviction.
#pragma once
#include <stddef.h>
#include <stdint.h>

#include "gguf.h"

typedef struct ec_ctx ec_ctx;

typedef struct {
    // one unit = gate rows, up rows and down rows of one expert in one layer
    const gguf_tensor *gate, *up, *down;
} ec_layer_desc;

// budget_bytes: RAM for cached experts; n_io: parallel reader threads (>= 4 for full flash speed)
ec_ctx *ec_create(const gguf_ctx *g, const ec_layer_desc *layers, int n_layers, int n_expert,
                  size_t budget_bytes, int n_io);
void ec_destroy(ec_ctx *ec);

// start loading these experts (non-blocking); already cached ones are just touched
// Put all expert buffers in caller-provided blocks (e.g. GPU-visible memory chunks), split per layer
// into equal numbers of fixed-size slots; each layer's slots lie wholly inside one chunk. Call before
// the first load. Returns slots per layer (0 = not used).
int ec_use_arena(ec_ctx *ec, uint8_t *const *bases, const size_t *sizes, int n_chunks);
void ec_prefetch(ec_ctx *ec, int layer, const int *experts, int n);
// slots per layer in arena mode (0 = no arena: the cache can exceed its budget briefly instead)
int ec_arena_slots(ec_ctx *ec);
// speculative loads: queued behind demand loads, not counted as hits or misses
void ec_prefetch_spec(ec_ctx *ec, int layer, const int *experts, int n);
// wait until the unit is resident and pin it; returns pointers to its gate/up/down slices
void ec_acquire(ec_ctx *ec, int layer, int expert, const uint8_t **gate, const uint8_t **up, const uint8_t **down);
void ec_release(ec_ctx *ec, int layer, int expert);
// like ec_acquire, but returns 0 without waiting if the unit is not resident yet
int ec_try_acquire(ec_ctx *ec, int layer, int expert, const uint8_t **gate, const uint8_t **up, const uint8_t **down);

typedef struct {
    uint64_t hits, misses, bytes_read, evictions;
    double wait_s;
    // miss timeline sums (seconds) over n_timed misses: queued->first read starts, first start->all read,
    // all read->waiting thread resumes; and the time spent in aligned_alloc/free for cache buffers
    double t_queue, t_read, t_wake, t_alloc;
    uint64_t n_timed, n_waited;
    uint64_t spec_loads, spec_used;  // speculative loads issued; demanded experts that one had started
    size_t used_bytes, budget_bytes;
} ec_stats;
void ec_get_stats(ec_ctx *ec, ec_stats *st);
