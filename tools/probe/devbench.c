// devbench: measure DRAM read bandwidth and flash read performance on the device.
//
//   devbench mem [MB]                 multithreaded DRAM read bandwidth
//   devbench io <file> [GB]           flash: sequential, 1 MB random (expert miss), 4 KB random (n-gram row)
//
// Build (NDK): aarch64-linux-android35-clang -O2 -o devbench devbench.c
#define _GNU_SOURCE
#include <arm_neon.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void pin_cpu(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    sched_setaffinity(0, sizeof(set), &set);
}

static uint64_t rng_state = 0x9E3779B97F4A7C15ull;
static uint64_t rng(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

// ---------------- memory bandwidth ----------------

typedef struct {
    const uint8_t *p;
    size_t n;
    int cpu;
    uint64_t sink;
} mem_job;

static void *mem_worker(void *arg) {
    mem_job *j = arg;
    if (j->cpu >= 0) pin_cpu(j->cpu);
    uint64x2_t a0 = vdupq_n_u64(0), a1 = a0, a2 = a0, a3 = a0;
    const uint64_t *q = (const uint64_t *) j->p;
    size_t n = j->n / 8;
    for (size_t i = 0; i + 8 <= n; i += 8) {
        a0 = vaddq_u64(a0, vld1q_u64(q + i));
        a1 = vaddq_u64(a1, vld1q_u64(q + i + 2));
        a2 = vaddq_u64(a2, vld1q_u64(q + i + 4));
        a3 = vaddq_u64(a3, vld1q_u64(q + i + 6));
    }
    a0 = vaddq_u64(vaddq_u64(a0, a1), vaddq_u64(a2, a3));
    j->sink = vgetq_lane_u64(a0, 0) + vgetq_lane_u64(a0, 1);
    return NULL;
}

static double mem_run(const uint8_t *buf, size_t size, int nthr, const int *cpus) {
    pthread_t th[16];
    mem_job jobs[16];
    size_t chunk = size / nthr / 64 * 64;
    double t0 = now_s();
    for (int i = 0; i < nthr; i++) {
        jobs[i] = (mem_job){buf + i * chunk, chunk, cpus ? cpus[i] : -1, 0};
        pthread_create(&th[i], NULL, mem_worker, &jobs[i]);
    }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
    double dt = now_s() - t0;
    return (double) chunk * nthr / dt / 1e9;
}

static int cmd_mem(int argc, char **argv) {
    size_t mb = argc > 2 ? strtoul(argv[2], NULL, 10) : 1024;
    size_t size = mb << 20;
    uint8_t *buf = aligned_alloc(4096, size);
    if (!buf) { perror("alloc"); return 1; }
    for (size_t i = 0; i < size; i += 64) buf[i] = (uint8_t) i;  // fault in every page
    memset(buf, 1, size);

    // SM8650: cpu7 = prime, cpu2-6 = big, cpu0-1 = little (cpufreq cluster layout)
    struct { const char *name; int n; int cpus[8]; } cfgs[] = {
        {"1 thr (prime cpu7)", 1, {7}},
        {"1 thr (big cpu2)", 1, {2}},
        {"2 thr (cpu6-7)", 2, {6, 7}},
        {"4 thr (cpu4-7)", 4, {4, 5, 6, 7}},
        {"6 thr (cpu2-7)", 6, {2, 3, 4, 5, 6, 7}},
        {"8 thr (all)", 8, {0, 1, 2, 3, 4, 5, 6, 7}},
    };
    printf("mem: buffer %zu MB, best of 5 passes\n", mb);
    for (size_t c = 0; c < sizeof(cfgs) / sizeof(cfgs[0]); c++) {
        double best = 0;
        for (int r = 0; r < 5; r++) {
            double g = mem_run(buf, size, cfgs[c].n, cfgs[c].cpus);
            if (g > best) best = g;
        }
        printf("  %-20s %6.1f GB/s\n", cfgs[c].name, best);
    }
    free(buf);
    return 0;
}

// ---------------- flash ----------------

static int open_direct(const char *path, int *direct) {
    int fd = open(path, O_RDONLY | O_DIRECT);
    *direct = fd >= 0;
    if (fd < 0) fd = open(path, O_RDONLY);
    return fd;
}

static void drop_cache(int fd, off_t size) {
    posix_fadvise(fd, 0, size, POSIX_FADV_DONTNEED);
}

typedef struct {
    int fd;
    off_t file_size;
    size_t bs;
    int nreq;
    uint64_t seed;
    double *lat;  // optional per-request latency (seconds)
} io_job;

static void *io_worker(void *arg) {
    io_job *j = arg;
    void *buf = aligned_alloc(4096, j->bs);
    uint64_t s = j->seed;
    off_t nblk = (j->file_size - j->bs) / 4096;
    for (int i = 0; i < j->nreq; i++) {
        off_t off = (off_t) (rng(&s) % nblk) * 4096;
        double t0 = j->lat ? now_s() : 0;
        if (pread(j->fd, buf, j->bs, off) != (ssize_t) j->bs) { perror("pread"); break; }
        if (j->lat) j->lat[i] = now_s() - t0;
    }
    free(buf);
    return NULL;
}

static double io_random(int fd, off_t fsize, size_t bs, int nthr, int total_req, double *lat) {
    pthread_t th[64];
    io_job jobs[64];
    int per = total_req / nthr;
    double t0 = now_s();
    for (int i = 0; i < nthr; i++) {
        jobs[i] = (io_job){fd, fsize, bs, per, rng(&rng_state) | 1, (lat && i == 0) ? lat : NULL};
        pthread_create(&th[i], NULL, io_worker, &jobs[i]);
    }
    for (int i = 0; i < nthr; i++) pthread_join(th[i], NULL);
    return now_s() - t0;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *) a, y = *(const double *) b;
    return (x > y) - (x < y);
}

static int cmd_io(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: devbench io <file> [GB]\n"); return 1; }
    const char *path = argv[2];
    off_t gb = argc > 3 ? strtol(argv[3], NULL, 10) : 4;
    off_t fsize = gb << 30;

    struct stat st;
    if (stat(path, &st) != 0 || st.st_size < fsize) {
        printf("creating %lld GB test file %s ...\n", (long long) gb, path);
        int wfd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (wfd < 0) { perror("open for write"); return 1; }
        size_t cs = 8 << 20;
        uint64_t *b = aligned_alloc(4096, cs);
        uint64_t s = 12345;
        double t0 = now_s();
        for (off_t w = 0; w < fsize; w += cs) {
            for (size_t i = 0; i < cs / 8; i++) b[i] = rng(&s);  // incompressible
            if (write(wfd, b, cs) != (ssize_t) cs) { perror("write"); return 1; }
        }
        fsync(wfd);
        close(wfd);
        printf("  write: %.2f GB/s\n", fsize / (now_s() - t0) / 1e9);
        free(b);
    }

    int direct;
    int fd = open_direct(path, &direct);
    if (fd < 0) { perror("open"); return 1; }
    printf("io: %s, %lld GB, O_DIRECT=%s\n", path, (long long) gb, direct ? "yes" : "no (fadvise DONTNEED)");

    // sequential 8 MB
    {
        size_t bs = 8 << 20;
        void *buf = aligned_alloc(4096, bs);
        off_t span = fsize < (2ll << 30) ? fsize : (2ll << 30);
        drop_cache(fd, fsize);
        double t0 = now_s();
        for (off_t o = 0; o + (off_t) bs <= span; o += bs) {
            if (pread(fd, buf, bs, o) != (ssize_t) bs) { perror("pread seq"); break; }
        }
        printf("  seq 8MB, 1 thr      %6.2f GB/s\n", span / (now_s() - t0) / 1e9);
        free(buf);
    }

    // random 1 MB (expert-miss pattern), varying parallelism
    int thr_list[] = {1, 2, 4, 8, 16};
    for (size_t k = 0; k < sizeof(thr_list) / sizeof(int); k++) {
        int n = thr_list[k];
        int total = 512;
        drop_cache(fd, fsize);
        double dt = io_random(fd, fsize, 1 << 20, n, total, NULL);
        printf("  rand 1MB, %2d thr    %6.2f GB/s  (%.2f ms per MB effective)\n",
               n, (double) total * (1 << 20) / dt / 1e9, dt * 1e3 / total);
    }

    // random 4 KB (n-gram row pattern): latency at QD1, IOPS at 16 threads
    {
        int total = 2000;
        double *lat = malloc(sizeof(double) * total);
        drop_cache(fd, fsize);
        double dt = io_random(fd, fsize, 4096, 1, total, lat);
        qsort(lat, total, sizeof(double), cmp_d);
        printf("  rand 4KB, 1 thr     avg %.0f us  p50 %.0f us  p99 %.0f us\n",
               dt / total * 1e6, lat[total / 2] * 1e6, lat[total * 99 / 100] * 1e6);
        drop_cache(fd, fsize);
        total = 16000;
        dt = io_random(fd, fsize, 4096, 16, total, NULL);
        printf("  rand 4KB, 16 thr    %.0f kIOPS\n", total / dt / 1e3);
        free(lat);
    }
    close(fd);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && !strcmp(argv[1], "mem")) return cmd_mem(argc, argv);
    if (argc >= 2 && !strcmp(argv[1], "io")) return cmd_io(argc, argv);
    fprintf(stderr, "usage: devbench mem [MB] | devbench io <file> [GB]\n");
    return 1;
}
