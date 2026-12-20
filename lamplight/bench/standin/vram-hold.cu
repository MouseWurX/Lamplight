// Lamplight stand-in bench: holds card memory so only FREE_MIB stays free, like the owner's 16 GB card.
// Usage: vram-hold <free_mib> [device]. Prints what it holds, then sleeps until killed. CUDA and Vulkan both see
// the same physical memory, so one hold covers both backends.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>
int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: vram-hold <free_mib> [device]\n"); return 2; }
    const size_t want_free = (size_t) atoll(argv[1]) << 20;
    if (argc > 2) cudaSetDevice(atoi(argv[2]));
    std::vector<void *> held; size_t free_b = 0, total_b = 0, held_b = 0;
    cudaMemGetInfo(&free_b, &total_b);
    // big chunks first, then smaller ones, until free memory is at the target
    for (size_t chunk = (size_t) 1 << 30; chunk >= ((size_t) 16 << 20); chunk >>= 1) {
        for (;;) {
            cudaMemGetInfo(&free_b, &total_b);
            if (free_b < want_free + chunk) break;
            void * p = nullptr;
            if (cudaMalloc(&p, chunk) != cudaSuccess) { cudaGetLastError(); break; }
            cudaMemset(p, 0, chunk); // touch it so the driver really backs it
            held.push_back(p); held_b += chunk;
        }
    }
    cudaDeviceSynchronize(); cudaMemGetInfo(&free_b, &total_b);
    printf("total %zu MiB, held %zu MiB, free now %zu MiB (target %zu)\n", total_b >> 20, held_b >> 20, free_b >> 20, want_free >> 20);
    fflush(stdout);
    for (;;) pause();
}
