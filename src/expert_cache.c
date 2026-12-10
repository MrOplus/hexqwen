// Routed-expert cache with an I/O thread pool (see expert_cache.h).
#define _GNU_SOURCE
#include "expert_cache.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define ALIGN 4096
enum { U_EMPTY, U_LOADING, U_READY };

typedef struct unit {
    int state, pins, slices_left, spec;
    uint8_t *buf;
    size_t alloc;
    const uint8_t *ptr[3];
    double t_req, t_first, t_done;  // miss timeline
    struct unit *prev, *next;  // LRU list (READY or LOADING units), head = most recent
} unit;

typedef struct {
    unit *u;
    int fd;
    off_t off;     // aligned file offset
    size_t len;    // aligned length
    uint8_t *dst;  // aligned destination
} job;

struct ec_ctx {
    const gguf_ctx *g;
    int n_layers, n_expert;
    ec_layer_desc *L;
    size_t unit_bytes[256];  // per layer, sum of the three slices (unaligned)
    unit *units;
    int fds[8];
    int direct;

    pthread_mutex_t mu;
    pthread_cond_t job_cv, done_cv;
    job *q;
    int q_cap, q_head, q_tail;
    pthread_t *th;
    int n_io, stop;

    int spec_inflight, spec_cap;  // speculative read jobs being read now, and their limit
    unit lru;  // sentinel
    size_t used, budget;
    // evicted buffers kept for reuse (already faulted in), by exact size; counted in `pooled`
    struct { uint8_t *buf; size_t size; } *pool;
    int n_pool, pool_cap;
    size_t pooled;
    // arena mode (ec_use_arena): one caller-provided block split per layer into fixed-size slots,
    // since all experts of a layer have the same size; eviction is LRU within the layer
    uint8_t *arena;
    size_t arena_size;
    uint8_t **slot_base;  // per layer
    size_t *slot_bytes;
    int *n_slots, *n_slots_used;
    ec_stats st;
};

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void lru_unlink(unit *u) {
    if (u->prev) { u->prev->next = u->next; u->next->prev = u->prev; }
    u->prev = u->next = NULL;
}

static void lru_push_front(ec_ctx *ec, unit *u) {
    u->next = ec->lru.next;
    u->prev = &ec->lru;
    ec->lru.next->prev = u;
    ec->lru.next = u;
}

static void *io_main(void *arg) {
    ec_ctx *ec = arg;
#ifdef __ANDROID__
    // I/O threads sleep in pread most of the time: keep them on the little cores (cpu0-1) so they
    // are not starved by the compute threads spinning on the big cores
    if (!getenv("HQ_IO_ANYCPU")) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(0, &set);
        CPU_SET(1, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
#endif
    pthread_mutex_lock(&ec->mu);
    for (;;) {
        // speculative reads may occupy at most spec_cap threads, so a demand miss (queued in front)
        // always finds a free thread instead of waiting behind in-flight prefetches
        while (!ec->stop && (ec->q_head == ec->q_tail || (ec->q[ec->q_head].u->spec && ec->spec_inflight >= ec->spec_cap)))
            pthread_cond_wait(&ec->job_cv, &ec->mu);
        if (ec->stop) break;
        job j = ec->q[ec->q_head];
        ec->q_head = (ec->q_head + 1) % ec->q_cap;
        int was_spec = j.u->spec;
        if (was_spec) ec->spec_inflight++;
        if (j.u->t_first == 0) j.u->t_first = now_s();
        pthread_mutex_unlock(&ec->mu);

        size_t done = 0;
        while (done < j.len) {
            ssize_t r = pread(j.fd, j.dst + done, j.len - done, j.off + (off_t) done);
            if (r <= 0) {
                if (r < 0 && errno == EINTR) continue;
                if (r == 0) break;  // EOF inside the padded tail
                perror("expert pread");
                exit(1);
            }
            done += (size_t) r;
        }

        pthread_mutex_lock(&ec->mu);
        ec->st.bytes_read += j.len;
        if (was_spec) {
            ec->spec_inflight--;
            pthread_cond_broadcast(&ec->job_cv);  // a speculative slot is free again
        }
        if (--j.u->slices_left == 0) {
            j.u->state = U_READY;
            j.u->t_done = now_s();
            if (!j.u->spec) {  // timeline of demand loads only (what the compute waits on)
                ec->st.t_queue += j.u->t_first - j.u->t_req;
                ec->st.t_read += j.u->t_done - j.u->t_first;
                ec->st.n_timed++;
            }
            pthread_cond_broadcast(&ec->done_cv);
        }
    }
    pthread_mutex_unlock(&ec->mu);
    return NULL;
}

static void push_job(ec_ctx *ec, job j) {
    int next = (ec->q_tail + 1) % ec->q_cap;
    if (next == ec->q_head) {
        fprintf(stderr, "expert cache: I/O queue full\n");
        exit(1);
    }
    ec->q[ec->q_tail] = j;
    ec->q_tail = next;
}

// demand reads go in front of queued speculative ones
static void push_job_front(ec_ctx *ec, job j) {
    int prev = (ec->q_head - 1 + ec->q_cap) % ec->q_cap;
    if (prev == ec->q_tail) {
        fprintf(stderr, "expert cache: I/O queue full\n");
        exit(1);
    }
    ec->q_head = prev;
    ec->q[prev] = j;
}

// a unit still waiting in the queue (speculative load) is needed now: move its jobs to the front
static void promote(ec_ctx *ec, unit *u) {
    job moved[256];
    int n = 0, w = ec->q_head;
    for (int r = ec->q_head; r != ec->q_tail; r = (r + 1) % ec->q_cap) {
        if (ec->q[r].u == u && n < 256) moved[n++] = ec->q[r];
        else { ec->q[w] = ec->q[r]; w = (w + 1) % ec->q_cap; }
    }
    ec->q_tail = w;
    for (int i = n - 1; i >= 0; i--) push_job_front(ec, moved[i]);
}

ec_ctx *ec_create(const gguf_ctx *g, const ec_layer_desc *layers, int n_layers, int n_expert, size_t budget, int n_io) {
    ec_ctx *ec = calloc(1, sizeof(*ec));
    ec->g = g;
    ec->n_layers = n_layers;
    ec->n_expert = n_expert;
    ec->L = malloc(sizeof(ec_layer_desc) * n_layers);
    memcpy(ec->L, layers, sizeof(ec_layer_desc) * n_layers);
    ec->units = calloc((size_t) n_layers * n_expert, sizeof(unit));
    ec->budget = budget;
    ec->lru.next = ec->lru.prev = &ec->lru;
    for (int il = 0; il < n_layers; il++) {
        const gguf_tensor *t[3] = {layers[il].gate, layers[il].up, layers[il].down};
        for (int s = 0; s < 3; s++) ec->unit_bytes[il] += t[s] ? t[s]->nbytes / n_expert : 0;
    }
    ec->direct = 1;
    for (int f = 0; f < g->n_files; f++) {
        ec->fds[f] = open(g->paths[f], O_RDONLY | O_DIRECT);
        if (ec->fds[f] < 0) {
            ec->direct = 0;
            ec->fds[f] = open(g->paths[f], O_RDONLY);
        }
    }
    pthread_mutex_init(&ec->mu, NULL);
    pthread_cond_init(&ec->job_cv, NULL);
    pthread_cond_init(&ec->done_cv, NULL);
    ec->q_cap = 4096;
    ec->q = malloc(sizeof(job) * ec->q_cap);
    ec->n_io = n_io;
    ec->spec_cap = getenv("HQ_SPEC_IO") ? atoi(getenv("HQ_SPEC_IO")) : n_io;  // limit off by default (A/B: capping hurt)
    if (ec->spec_cap < 1) ec->spec_cap = 1;
    ec->th = malloc(sizeof(pthread_t) * n_io);
    for (int i = 0; i < n_io; i++) pthread_create(&ec->th[i], NULL, io_main, ec);
    ec->st.budget_bytes = budget;
    fprintf(stderr, "expert cache: budget %.2f GB, %d I/O threads, O_DIRECT=%s\n", budget / 1e9, n_io,
            ec->direct ? "yes" : "no");
    return ec;
}

void ec_destroy(ec_ctx *ec) {
    if (!ec) return;
    pthread_mutex_lock(&ec->mu);
    ec->stop = 1;
    pthread_cond_broadcast(&ec->job_cv);
    pthread_mutex_unlock(&ec->mu);
    for (int i = 0; i < ec->n_io; i++) pthread_join(ec->th[i], NULL);
    if (!ec->arena)
        for (int i = 0; i < ec->n_layers * ec->n_expert; i++) free(ec->units[i].buf);
    free(ec->slot_base);
    free(ec->slot_bytes);
    free(ec->n_slots);
    free(ec->n_slots_used);
    for (int i = 0; i < ec->n_pool; i++) free(ec->pool[i].buf);
    free(ec->pool);
    for (int f = 0; f < ec->g->n_files; f++) close(ec->fds[f]);
    free(ec->units);
    free(ec->L);
    free(ec->q);
    free(ec->th);
    free(ec);
}

static uint8_t *pool_take(ec_ctx *ec, size_t size) {
    for (int i = ec->n_pool - 1; i >= 0; i--)
        if (ec->pool[i].size == size) {
            uint8_t *b = ec->pool[i].buf;
            ec->pool[i] = ec->pool[--ec->n_pool];
            ec->pooled -= size;
            return b;
        }
    return NULL;
}

static void pool_put(ec_ctx *ec, uint8_t *buf, size_t size) {
    if (ec->n_pool == ec->pool_cap) {
        ec->pool_cap = ec->pool_cap ? 2 * ec->pool_cap : 64;
        ec->pool = realloc(ec->pool, sizeof(*ec->pool) * ec->pool_cap);
    }
    ec->pool[ec->n_pool].buf = buf;
    ec->pool[ec->n_pool].size = size;
    ec->n_pool++;
    ec->pooled += size;
}

// a buffer of `need` bytes for a new unit, within the budget; caller holds the lock.
// Reuses evicted buffers of the same size (no malloc/free, pages already mapped); HQ_EC_NOPOOL=1 disables.
// bytes start_load allocates for a unit of layer il (three slices, each padded to ALIGN at both ends);
// the worst case over experts, since a slice's skew depends on its file offset
static size_t ec_unit_alloc_bytes(ec_ctx *ec, int il) {
    const gguf_tensor *t[3] = {ec->L[il].gate, ec->L[il].up, ec->L[il].down};
    size_t total = 0;
    for (int s = 0; s < 3; s++) {
        if (!t[s]) continue;
        size_t slice = t[s]->nbytes / ec->n_expert;
        total += (ALIGN - 1 + slice + ALIGN - 1) & ~(size_t) (ALIGN - 1);
    }
    return total;
}

static uint8_t *alloc_arena_slot(ec_ctx *ec, int il, size_t need) {
    if (need > ec->slot_bytes[il]) {
        fprintf(stderr, "expert cache: unit of %zu bytes does not fit layer %d slots of %zu\n", need, il, ec->slot_bytes[il]);
        exit(1);
    }
    if (ec->n_slots_used[il] < ec->n_slots[il])
        return ec->slot_base[il] + (size_t) ec->n_slots_used[il]++ * ec->slot_bytes[il];
    // evict the least recently used ready, unpinned unit of this layer and take its slot
    for (unit *u = ec->lru.prev; u != &ec->lru; u = u->prev) {
        int ul = (int) ((u - ec->units) / ec->n_expert);
        if (ul != il || u->state != U_READY || u->pins) continue;
        uint8_t *b = u->buf;
        lru_unlink(u);
        ec->used -= u->alloc;
        u->buf = NULL;
        u->alloc = 0;
        u->state = U_EMPTY;
        ec->st.evictions++;
        return b;
    }
    fprintf(stderr, "expert cache: no free slot in layer %d (all %d pinned or loading)\n", il, ec->n_slots[il]);
    exit(1);
}

// place k slots per layer into the chunks (first fit, layer by layer); returns 1 if everything fits
static int arena_layout(ec_ctx *ec, uint8_t *const *bases, const size_t *sizes, int n_chunks, int k, int commit) {
    size_t used[64] = {0};
    for (int il = 0; il < ec->n_layers; il++) {
        size_t sb = (ec_unit_alloc_bytes(ec, il) + ALIGN - 1) & ~(size_t) (ALIGN - 1), need = sb * (size_t) k;
        if (!sb) continue;
        int ci = 0;
        while (ci < n_chunks && used[ci] + need > sizes[ci]) ci++;
        if (ci == n_chunks) return 0;
        if (commit) {
            ec->slot_bytes[il] = sb;
            ec->slot_base[il] = bases[ci] + used[ci];
            ec->n_slots[il] = k;
        }
        used[ci] += need;
    }
    return 1;
}

int ec_use_arena(ec_ctx *ec, uint8_t *const *bases, const size_t *sizes, int n_chunks) {
    size_t per_set = 0, total = 0;  // bytes for one slot in every layer
    for (int il = 0; il < ec->n_layers; il++) per_set += (ec_unit_alloc_bytes(ec, il) + ALIGN - 1) & ~(size_t) (ALIGN - 1);
    for (int i = 0; i < n_chunks; i++) total += sizes[i];
    if (!per_set || n_chunks < 1 || n_chunks > 64) return 0;
    int k = (int) (total / per_set);
    if (k > ec->n_expert) k = ec->n_expert;
    while (k >= 16 && !arena_layout(ec, bases, sizes, n_chunks, k, 0)) k--;
    if (k < 16) return 0;  // too small to be useful
    ec->arena = bases[0];
    ec->slot_base = calloc(ec->n_layers, sizeof(uint8_t *));
    ec->slot_bytes = calloc(ec->n_layers, sizeof(size_t));
    ec->n_slots = calloc(ec->n_layers, sizeof(int));
    ec->n_slots_used = calloc(ec->n_layers, sizeof(int));
    arena_layout(ec, bases, sizes, n_chunks, k, 1);
    size_t off = 0;
    for (int il = 0; il < ec->n_layers; il++) off += (size_t) ec->n_slots[il] * ec->slot_bytes[il];
    ec->arena_size = off;
    ec->budget = off;
    ec->st.budget_bytes = off;
    return k;
}

static uint8_t *alloc_unit_buf(ec_ctx *ec, size_t need) {
    static int nopool = -1;
    if (nopool < 0) nopool = getenv("HQ_EC_NOPOOL") != NULL;
    uint8_t *b = nopool ? NULL : pool_take(ec, need);
    if (b) return b;
    unit *u = ec->lru.prev;
    while (ec->used + ec->pooled + need > ec->budget) {
        if (ec->n_pool > 0) {  // release a pooled buffer of another size
            ec->n_pool--;
            ec->pooled -= ec->pool[ec->n_pool].size;
            free(ec->pool[ec->n_pool].buf);
            continue;
        }
        while (u != &ec->lru && !(u->state == U_READY && u->pins == 0)) u = u->prev;
        if (u == &ec->lru) break;  // everything pinned or loading: go over budget for now
        unit *prev = u->prev;
        lru_unlink(u);
        ec->used -= u->alloc;
        uint8_t *ub = u->buf;
        size_t us = u->alloc;
        u->buf = NULL;
        u->alloc = 0;
        u->state = U_EMPTY;
        ec->st.evictions++;
        u = prev;
        if (us == need && !nopool) return ub;
        if (nopool) free(ub);
        else pool_put(ec, ub, us);
    }
    return aligned_alloc(ALIGN, need);
}

// caller holds the lock
static void start_load(ec_ctx *ec, int il, int e, int spec) {
    unit *u = &ec->units[(size_t) il * ec->n_expert + e];
    if (u->state != U_EMPTY) {
        if (!spec) {
            lru_unlink(u);
            lru_push_front(ec, u);
            if (u->state == U_LOADING && u->spec) {
                promote(ec, u);
                u->spec = 0;
                pthread_cond_broadcast(&ec->job_cv);  // its jobs are demand now: not limited by spec_cap
            }
            u->spec = 0;
        }
        return;
    }
    u->spec = spec;
    if (spec) ec->st.spec_loads++;
    const gguf_tensor *t[3] = {ec->L[il].gate, ec->L[il].up, ec->L[il].down};
    off_t a_off[3];
    size_t a_len[3], total = 0, skew[3];
    for (int s = 0; s < 3; s++) {
        size_t slice = t[s]->nbytes / ec->n_expert;
        off_t off = (off_t) (t[s]->file_offset + (uint64_t) e * slice);
        a_off[s] = off & ~(off_t) (ALIGN - 1);
        skew[s] = (size_t) (off - a_off[s]);
        a_len[s] = (skew[s] + slice + ALIGN - 1) & ~(size_t) (ALIGN - 1);
        total += a_len[s];
    }
    double ta = now_s();
    u->buf = ec->arena ? alloc_arena_slot(ec, il, total) : alloc_unit_buf(ec, total);
    ec->st.t_alloc += now_s() - ta;
    if (!u->buf) {
        fprintf(stderr, "expert cache: out of memory\n");
        exit(1);
    }
    u->alloc = total;
    ec->used += total;
    u->state = U_LOADING;
    u->t_req = now_s();
    u->t_first = 0;
    // split into chunks so one miss is served by several I/O threads (UFS needs queue depth)
    const size_t CHUNK = 128 * 1024;
    int n_jobs = 0;
    for (int s = 0; s < 3; s++) n_jobs += (int) ((a_len[s] + CHUNK - 1) / CHUNK);
    u->slices_left = n_jobs;
    size_t pos = 0;
    for (int s = 0; s < 3; s++) {
        u->ptr[s] = u->buf + pos + skew[s];
        for (size_t o = 0; o < a_len[s]; o += CHUNK) {
            size_t len = a_len[s] - o < CHUNK ? a_len[s] - o : CHUNK;
            job jb = {u, ec->fds[t[s]->file], a_off[s] + (off_t) o, len, u->buf + pos + o};
            if (spec) push_job(ec, jb);
            else push_job_front(ec, jb);
        }
        pos += a_len[s];
    }
    lru_push_front(ec, u);
    pthread_cond_broadcast(&ec->job_cv);
}

void ec_prefetch(ec_ctx *ec, int layer, const int *experts, int n) {
    pthread_mutex_lock(&ec->mu);
    for (int i = 0; i < n; i++) {
        unit *u = &ec->units[(size_t) layer * ec->n_expert + experts[i]];
        if (u->state == U_EMPTY) ec->st.misses++; else ec->st.hits++;
        if (u->state != U_EMPTY && u->spec) ec->st.spec_used++;
        start_load(ec, layer, experts[i], 0);
    }
    pthread_mutex_unlock(&ec->mu);
}

void ec_acquire(ec_ctx *ec, int layer, int e, const uint8_t **gate, const uint8_t **up, const uint8_t **down) {
    pthread_mutex_lock(&ec->mu);
    unit *u = &ec->units[(size_t) layer * ec->n_expert + e];
    if (u->state != U_READY) {
        if (u->state == U_EMPTY) ec->st.misses++;
        start_load(ec, layer, e, 0);
        double t0 = now_s();
        while (u->state != U_READY) pthread_cond_wait(&ec->done_cv, &ec->mu);
        double t1 = now_s();
        ec->st.wait_s += t1 - t0;
        ec->st.t_wake += t1 - u->t_done;
        ec->st.n_waited++;
    }
    u->pins++;
    *gate = u->ptr[0];
    *up = u->ptr[1];
    *down = u->ptr[2];
    pthread_mutex_unlock(&ec->mu);
}

int ec_try_acquire(ec_ctx *ec, int layer, int e, const uint8_t **gate, const uint8_t **up, const uint8_t **down) {
    pthread_mutex_lock(&ec->mu);
    unit *u = &ec->units[(size_t) layer * ec->n_expert + e];
    int ok = u->state == U_READY;
    if (ok) {
        u->pins++;
        *gate = u->ptr[0];
        *up = u->ptr[1];
        *down = u->ptr[2];
    }
    pthread_mutex_unlock(&ec->mu);
    return ok;
}

void ec_prefetch_spec(ec_ctx *ec, int layer, const int *experts, int n) {
    pthread_mutex_lock(&ec->mu);
    for (int i = 0; i < n; i++) start_load(ec, layer, experts[i], 1);
    pthread_mutex_unlock(&ec->mu);
}

void ec_release(ec_ctx *ec, int layer, int e) {
    pthread_mutex_lock(&ec->mu);
    ec->units[(size_t) layer * ec->n_expert + e].pins--;
    pthread_mutex_unlock(&ec->mu);
}

int ec_arena_slots(ec_ctx *ec) {
    if (!ec->arena) return 0;
    int k = 0;
    for (int il = 0; il < ec->n_layers; il++)
        if (ec->n_slots[il] && (!k || ec->n_slots[il] < k)) k = ec->n_slots[il];
    return k;
}

void ec_get_stats(ec_ctx *ec, ec_stats *st) {
    pthread_mutex_lock(&ec->mu);
    *st = ec->st;
    st->used_bytes = ec->used;
    pthread_mutex_unlock(&ec->mu);
}
