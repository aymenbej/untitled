// Débit de lecture RAM multi-thread (ordre de grandeur, façon STREAM "sum").
// Compilation (Termux) : clang -O3 -march=native -pthread membw.c -o membw
// Usage : ./membw [Mo par thread=256] [threads=4] [répétitions=10]
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct {
    uint64_t *buf;
    size_t n;
    int reps;
    uint64_t sum;
} job_t;

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void *lire(void *arg) {
    job_t *j = arg;
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int r = 0; r < j->reps; r++) {
        for (size_t i = 0; i + 4 <= j->n; i += 4) {
            s0 += j->buf[i];
            s1 += j->buf[i + 1];
            s2 += j->buf[i + 2];
            s3 += j->buf[i + 3];
        }
    }
    j->sum = s0 + s1 + s2 + s3;
    return NULL;
}

int main(int argc, char **argv) {
    size_t mo = argc > 1 ? strtoul(argv[1], NULL, 10) : 256;
    int nth = argc > 2 ? atoi(argv[2]) : 4;
    int reps = argc > 3 ? atoi(argv[3]) : 10;
    size_t n = mo * 1024 * 1024 / sizeof(uint64_t);

    pthread_t th[64];
    job_t jobs[64];
    if (nth < 1 || nth > 64) return 1;
    for (int t = 0; t < nth; t++) {
        jobs[t].buf = malloc(n * sizeof(uint64_t));
        if (!jobs[t].buf) { fprintf(stderr, "malloc échoué\n"); return 1; }
        memset(jobs[t].buf, t + 1, n * sizeof(uint64_t));  // force l'allocation
        jobs[t].n = n;
        jobs[t].reps = reps;
    }
    double t0 = now();
    for (int t = 0; t < nth; t++) pthread_create(&th[t], NULL, lire, &jobs[t]);
    uint64_t total = 0;
    for (int t = 0; t < nth; t++) { pthread_join(th[t], NULL); total += jobs[t].sum; }
    double dt = now() - t0;
    double octets = (double)n * sizeof(uint64_t) * reps * nth;
    printf("threads=%d  lu=%.1f Go  durée=%.2f s  débit=%.1f Go/s  (checksum %llu)\n",
           nth, octets / 1e9, dt, octets / 1e9 / dt, (unsigned long long)(total & 0xff));
    return 0;
}
