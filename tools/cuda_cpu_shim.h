// A CPU stand-in for the small part of CUDA this course uses.
//
// PURPOSE: check the LOGIC of the examples on a machine with no NVIDIA GPU.
// It is not CUDA. It says nothing about performance, and it cannot catch
// GPU-only problems such as invalid device pointers or out-of-memory errors.
//
// How it works: each block's threads run as real CPU threads, one block at a
// time. `__syncthreads()` is a std::barrier. `__shared__` becomes `static`,
// which is shared by the threads of the block that is currently running.
//
// The launch syntax `kernel<<<grid, block>>>(args);` is not valid C++, so
// tools/cpu_check.sh rewrites it to `cpu_launch(grid, block, [&]{ kernel(args); });`.
#ifndef CUDA_CPU_SHIM_H
#define CUDA_CPU_SHIM_H

#include <barrier>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#define __global__
#define __device__
#define __host__
#define __shared__ static

struct dim3 {
    unsigned int x, y, z;
    dim3(unsigned int x_ = 1, unsigned int y_ = 1, unsigned int z_ = 1) : x(x_), y(y_), z(z_) {}
};

inline thread_local dim3 threadIdx(0, 0, 0);
inline thread_local dim3 blockIdx(0, 0, 0);
inline dim3 blockDim(1, 1, 1);
inline dim3 gridDim(1, 1, 1);
inline std::barrier<> *shim_barrier = nullptr;

inline void __syncthreads() { shim_barrier->arrive_and_wait(); }

template <typename F> void cpu_launch(dim3 grid, dim3 block, F kernel_call) {
    gridDim = grid;
    blockDim = block;
    const unsigned int per_block = block.x * block.y * block.z;
    for (unsigned int bz = 0; bz < grid.z; ++bz)
        for (unsigned int by = 0; by < grid.y; ++by)
            for (unsigned int bx = 0; bx < grid.x; ++bx) {
                std::barrier<> barrier(per_block);
                shim_barrier = &barrier;
                std::vector<std::thread> threads;
                threads.reserve(per_block);
                for (unsigned int tz = 0; tz < block.z; ++tz)
                    for (unsigned int ty = 0; ty < block.y; ++ty)
                        for (unsigned int tx = 0; tx < block.x; ++tx)
                            threads.emplace_back([&, tx, ty, tz] {
                                threadIdx = dim3(tx, ty, tz);
                                blockIdx = dim3(bx, by, bz);
                                kernel_call();
                                barrier.arrive_and_drop(); // a finished thread no longer takes part in barriers
                            });
                for (auto &t : threads) t.join();
            }
    shim_barrier = nullptr;
}

// --- runtime API subset ---
enum cudaError_t { cudaSuccess = 0, cudaErrorMemoryAllocation = 2 };
enum cudaMemcpyKind { cudaMemcpyHostToHost, cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost, cudaMemcpyDeviceToDevice };

inline const char *cudaGetErrorString(cudaError_t e) { return e == cudaSuccess ? "no error" : "out of memory (CPU shim)"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaDeviceSynchronize() { return cudaSuccess; }

inline cudaError_t cudaMalloc(void **ptr, size_t bytes) {
    *ptr = malloc(bytes);
    return *ptr ? cudaSuccess : cudaErrorMemoryAllocation;
}
inline cudaError_t cudaMallocManaged(void **ptr, size_t bytes) { return cudaMalloc(ptr, bytes); }
inline cudaError_t cudaFree(void *ptr) {
    free(ptr);
    return cudaSuccess;
}
inline cudaError_t cudaMemcpy(void *dst, const void *src, size_t bytes, cudaMemcpyKind) {
    memcpy(dst, src, bytes);
    return cudaSuccess;
}
inline cudaError_t cudaMemset(void *ptr, int value, size_t bytes) {
    memset(ptr, value, bytes);
    return cudaSuccess;
}

// --- events, implemented with a wall clock ---
typedef std::chrono::steady_clock::time_point *cudaEvent_t;
inline cudaError_t cudaEventCreate(cudaEvent_t *e) {
    *e = new std::chrono::steady_clock::time_point();
    return cudaSuccess;
}
inline cudaError_t cudaEventRecord(cudaEvent_t e) {
    *e = std::chrono::steady_clock::now();
    return cudaSuccess;
}
inline cudaError_t cudaEventSynchronize(cudaEvent_t) { return cudaSuccess; }
inline cudaError_t cudaEventElapsedTime(float *ms, cudaEvent_t start, cudaEvent_t stop) {
    *ms = std::chrono::duration<float, std::milli>(*stop - *start).count();
    return cudaSuccess;
}
inline cudaError_t cudaEventDestroy(cudaEvent_t e) {
    delete e;
    return cudaSuccess;
}

// --- device query: fixed placeholder values, clearly labelled ---
struct cudaDeviceProp {
    char name[256];
    size_t totalGlobalMem;
    size_t sharedMemPerBlock;
    int major, minor;
    int multiProcessorCount;
    int warpSize;
    int maxThreadsPerBlock;
    int maxThreadsDim[3];
    int maxGridSize[3];
};
inline cudaError_t cudaGetDeviceCount(int *count) {
    *count = 1;
    return cudaSuccess;
}
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *p, int) {
    memset(p, 0, sizeof(*p));
    snprintf(p->name, sizeof(p->name), "CPU shim (not a GPU; values are placeholders)");
    p->warpSize = 32;
    p->maxThreadsPerBlock = 1024;
    p->maxThreadsDim[0] = 1024, p->maxThreadsDim[1] = 1024, p->maxThreadsDim[2] = 64;
    return cudaSuccess;
}

// --- atomics ---
inline int atomicAdd(int *address, int value) { return __atomic_fetch_add(address, value, __ATOMIC_SEQ_CST); }
inline unsigned int atomicAdd(unsigned int *address, unsigned int value) { return __atomic_fetch_add(address, value, __ATOMIC_SEQ_CST); }

#endif // CUDA_CPU_SHIM_H
