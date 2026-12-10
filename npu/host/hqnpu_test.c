// Host-side test for the hexqwen NPU module: open an unsigned-PD session, print hardware
// info, measure NPU read bandwidth from a shared (rpcmem) buffer.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "AEEStdErr.h"
#include "hqnpu.h"
#include "remote.h"
#include "rpcmem.h"

#ifndef CDSP_DOMAIN_ID
#define CDSP_DOMAIN_ID 3
#endif

int main(int argc, char **argv) {
    const char *libdir = argc > 1 ? argv[1] : "/data/local/tmp/hexqwen/npu";
    size_t mb = argc > 2 ? (size_t) atoi(argv[2]) : 256;

    struct remote_rpc_control_unsigned_module u = {CDSP_DOMAIN_ID, 1};
    int err = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
    printf("unsigned PD: %s (0x%x)\n", err ? "FAILED" : "enabled", err);

    char uri[512];
    snprintf(uri, sizeof(uri), "file:///%s/libhqnpu_skel.so?hqnpu_skel_handle_invoke&_modver=1.0&_dom=cdsp", libdir);
    remote_handle64 h = 0;
    err = hqnpu_open(uri, &h);
    if (err) {
        printf("hqnpu_open failed: 0x%x (uri %s)\n", err, uri);
        return 1;
    }
    uint32_t nt = 0, nh = 0, arch = 0;
    unsigned long long vtcm = 0;
    err = hqnpu_hwinfo(h, &nt, &nh, &vtcm, &arch);
    printf("hwinfo: err 0x%x arch v%u hw threads %u hvx %u vtcm %llu KB\n", err, arch, nt, nh, (unsigned long long) vtcm / 1024);
    err = hqnpu_power_on(h);
    printf("power_on: 0x%x\n", err);

    size_t size = mb << 20;
    uint8_t *buf = rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size);
    if (!buf) {
        printf("rpcmem_alloc2 failed\n");
        return 1;
    }
    for (size_t i = 0; i < size; i++) buf[i] = (uint8_t) i;

    uint32_t iters = 4;
    for (uint32_t t = 1; t <= 4; t++) {
        uint64_t best = ~0ull;
        uint32_t cs = 0;
        for (int r = 0; r < 3; r++) {
            unsigned long long us = 0;
            err = hqnpu_bench_read(h, buf, (int) size, t, iters, &us, &cs);
            if (err) { printf("bench_read err 0x%x\n", err); break; }
            if (us < best) best = us;
        }
        printf("NPU read, %u HVX thread(s): %.1f GB/s (checksum %u)\n", t, (double) size * iters / best / 1e3, cs);
    }
    uint32_t chunks[3] = {16384, 65536, 262144};
    for (int ci = 0; ci < 3; ci++) {
        for (uint32_t t = 1; t <= 4; t++) {
            uint32_t depth = 4;
            unsigned long long best = ~0ull, us = 0;
            for (int r = 0; r < 3; r++) {
                err = hqnpu_bench_dma(h, buf, (int) size, t, chunks[ci], depth, iters, &us);
                if (err) { printf("bench_dma err 0x%x\n", err); break; }
                if (us < best) best = us;
            }
            if (!err) printf("NPU DMA DDR->VTCM, chunk %3u KB, depth %u, %u thread(s): %.1f GB/s\n", chunks[ci] / 1024, depth, t,
                             (double) (size / t / 4096 * 4096 / chunks[ci] * chunks[ci]) * t * iters / best / 1e3);
        }
    }
    rpcmem_free(buf);
    hqnpu_close(h);
    return 0;
}
