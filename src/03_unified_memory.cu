// Lecture 03: the same vector addition with unified (managed) memory.
// Build: make 03_unified_memory     Run: ./build/03_unified_memory [n]
#include "common.h"
#include <cmath>

__global__ void vector_add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main(int argc, char **argv) {
    const int n = size_arg(argc, argv, 1 << 20);
    const size_t bytes = n * sizeof(float);

    // One allocation, one pointer, usable from both the CPU and the GPU.
    // The CUDA runtime moves the data between them when it is touched.
    float *a = nullptr, *b = nullptr, *c = nullptr;
    CUDA_CHECK(cudaMallocManaged((void **)&a, bytes));
    CUDA_CHECK(cudaMallocManaged((void **)&b, bytes));
    CUDA_CHECK(cudaMallocManaged((void **)&c, bytes));

    // Initialise on the CPU. No cudaMemcpy anywhere in this program.
    for (int i = 0; i < n; ++i) {
        a[i] = (float)i;
        b[i] = 2.0f * (float)i;
    }

    dim3 block(256);
    dim3 grid(blocks_for(n, block.x));
    vector_add<<<grid, block>>>(a, b, c, n);
    CUDA_CHECK_LAUNCH();

    // REQUIRED here. With explicit copies, cudaMemcpy waited for the kernel.
    // With managed memory nothing waits for you, and reading c[] early would
    // read data the kernel has not written yet.
    CUDA_CHECK(cudaDeviceSynchronize());

    int errors = 0;
    for (int i = 0; i < n; ++i) {
        if (fabsf(c[i] - 3.0f * (float)i) > 1e-5f) ++errors;
    }
    printf("n = %d, c[1] = %.1f, c[n-1] = %.1f, errors = %d\n", n, c[1], c[n - 1], errors);

    // Managed memory is freed with cudaFree, like any device allocation.
    CUDA_CHECK(cudaFree(a));
    CUDA_CHECK(cudaFree(b));
    CUDA_CHECK(cudaFree(c));
    return errors == 0 ? 0 : EXIT_FAILURE;
}
