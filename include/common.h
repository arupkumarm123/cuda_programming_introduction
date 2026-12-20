// Shared helpers for every example in this course.
#ifndef CUDA_INTRO_COMMON_H
#define CUDA_INTRO_COMMON_H

#include <cstdio>
#include <cstdlib>

#ifdef CUDA_CPU_SHIM
#include "../tools/cuda_cpu_shim.h" // logic check on machines without a GPU; see tools/README.md
#else
#include <cuda_runtime.h>
#endif

// Wrap every CUDA runtime call. CUDA functions report failure through their
// return value, so an unchecked call fails silently and the program carries on
// with garbage.
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", __FILE__,    \
                    __LINE__, cudaGetErrorString(err_), #call);                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// A kernel launch returns nothing. Call this right after a launch to catch
// launch failures such as an invalid block size.
#define CUDA_CHECK_LAUNCH() CUDA_CHECK(cudaGetLastError())

// Number of blocks needed to cover n items with `block` threads per block.
// Integer division rounds down, so add (block - 1) first to round up.
static inline unsigned int blocks_for(unsigned int n, unsigned int block) {
    return (n + block - 1) / block;
}

// Reads an optional positive integer from the command line, e.g. ./vector_add 1000000
static inline int size_arg(int argc, char **argv, int fallback) {
    if (argc < 2) return fallback;
    int n = atoi(argv[1]);
    return n > 0 ? n : fallback;
}

#endif // CUDA_INTRO_COMMON_H
