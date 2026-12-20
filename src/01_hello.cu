// Lecture 02: query the GPU and run a first kernel.
// Build: make 01_hello     Run: ./build/01_hello
#include "common.h"

// __global__ marks a kernel: a function that runs on the GPU and is launched from the CPU.
// A kernel must return void. Every GPU thread runs the same function body.
__global__ void hello() {
    // Each thread finds out who it is from built-in variables.
    printf("hello from block %u, thread %u\n", blockIdx.x, threadIdx.x);
}

int main() {
    int count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count == 0) {
        fprintf(stderr, "no CUDA device found\n");
        return EXIT_FAILURE;
    }

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device 0: %s\n", prop.name);
    printf("  compute capability     %d.%d\n", prop.major, prop.minor);
    printf("  memory                 %.1f GiB\n", prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("  multiprocessors (SMs)  %d\n", prop.multiProcessorCount);
    printf("  warp size              %d\n", prop.warpSize);
    printf("  max threads per block  %d\n", prop.maxThreadsPerBlock);
    printf("  max block dimensions   %d x %d x %d\n", prop.maxThreadsDim[0], prop.maxThreadsDim[1], prop.maxThreadsDim[2]);

    // Launch 2 blocks of 4 threads: 8 copies of hello() run on the GPU.
    dim3 grid(2);
    dim3 block(4);
    hello<<<grid, block>>>();
    CUDA_CHECK_LAUNCH();

    // A launch returns immediately. Wait for the GPU before the program exits,
    // otherwise the output may never appear.
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("done (the order of the lines above is not guaranteed)\n");
    return 0;
}
