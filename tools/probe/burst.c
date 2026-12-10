// Burst read latency vs idle gap: 8 threads each read one 128 KB O_DIRECT chunk at a random offset
// (one ~1 MB "expert miss"), then sleep `gap` ms; reports median / p90 burst latency per gap.
// usage: burst <file> [bursts]
#define _GNU_SOURCE
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int NT = 8;
static size_t CH = 128 * 1024;

static int fd;
static off_t fsize;
static pthread_barrier_t go, done;
static off_t offs[64];
static volatile int stop;

static double now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void *worker(void *arg) {
    int id = (int) (intptr_t) arg;
    void *buf;
    posix_memalign(&buf, 4096, CH);
    for (;;) {
        pthread_barrier_wait(&go);
        if (stop) break;
        if (pread(fd, buf, CH, offs[id]) != CH) perror("pread");
        pthread_barrier_wait(&done);
    }
    free(buf);
    return NULL;
}

static int cmp(const void *a, const void *b) {
    double x = *(const double *) a, y = *(const double *) b;
    return x < y ? -1 : x > y;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: burst <file> [bursts]\n"); return 1; }
    int nb = argc > 2 ? atoi(argv[2]) : 60;
    if (argc > 3) NT = atoi(argv[3]);
    if (argc > 4) CH = (size_t) atoi(argv[4]) * 1024;
    double only_gap = argc > 5 ? atof(argv[5]) : -1;
    fd = open(argv[1], O_RDONLY | O_DIRECT);
    if (fd < 0) { perror("open"); return 1; }
    struct stat st;
    fstat(fd, &st);
    fsize = st.st_size;
    pthread_barrier_init(&go, NULL, NT + 1);
    pthread_barrier_init(&done, NULL, NT + 1);
    pthread_t th[64];
    for (int i = 0; i < NT; i++) pthread_create(&th[i], NULL, worker, (void *) (intptr_t) i);
    srand(1);
    const double gaps[] = {0, 0.5, 1, 2, 3, 5, 10, 20};
    double *lat = malloc(sizeof(double) * nb);
    for (int gi = 0; gi < (int) (sizeof(gaps) / sizeof(gaps[0])); gi++) {
        if (only_gap >= 0 && gaps[gi] != only_gap) continue;
        for (int b = 0; b < nb; b++) {
            if (gaps[gi] > 0) usleep((useconds_t) (gaps[gi] * 1000));
            off_t base = ((off_t) rand() * 4096 * 37) % (fsize - (off_t) NT * CH);
            base &= ~(off_t) 4095;
            for (int i = 0; i < NT; i++) offs[i] = base + (off_t) i * CH;  // contiguous ~1 MB, like one expert slice
            double t0 = now();
            pthread_barrier_wait(&go);
            pthread_barrier_wait(&done);
            lat[b] = (now() - t0) * 1e3;
        }
        qsort(lat, nb, sizeof(double), cmp);
        printf("%2d x %4zu KB, gap %5.1f ms: burst median %.3f ms  p90 %.3f ms  (%.2f GB/s at median)\n", NT, CH / 1024,
               gaps[gi], lat[nb / 2], lat[nb * 9 / 10], (double) NT * CH / (lat[nb / 2] * 1e6));
    }
    stop = 1;
    pthread_barrier_wait(&go);
    for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);
    return 0;
}
