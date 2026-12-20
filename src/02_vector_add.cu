// Lectures 02 and 03: the standard first CUDA program, c[i] = a[i] + b[i].
// Build: make 02_vector_add     Run: ./build/02_vector_add [n]
#include "common.h"
#include <cmath>

// One thread handles one element.
__global__ void vector_add(const float *a, const float *b, float *c, int n) {
    // Global index of this thread across the whole grid.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    // The grid is rounded up to whole blocks, so the last block may have
    // threads past the end of the array. They must do nothing.
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}

int main(int argc, char **argv) {
    const int n = size_arg(argc, argv, 1 << 20);
    const size_t bytes = n * sizeof(float);

    // 1. Host (CPU) memory.
    float *h_a = (float *)malloc(bytes);
    float *h_b = (float *)malloc(bytes);
    float *h_c = (float *)malloc(bytes);
    for (int i = 0; i < n; ++i) {
        h_a[i] = (float)i;
        h_b[i] = 2.0f * (float)i;
    }

    // 2. Device (GPU) memory. These pointers are only meaningful on the GPU.
    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_a, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_b, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_c, bytes));

    // 3. Copy the inputs host -> device.
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    // 4. Launch enough blocks to cover n elements.
    dim3 block(256);
    dim3 grid(blocks_for(n, block.x));
    vector_add<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_LAUNCH();

    // 5. Copy the result device -> host. cudaMemcpy waits for the kernel to finish first.
    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    // 6. Verify against the CPU.
    int errors = 0;
    for (int i = 0; i < n; ++i) {
        if (fabsf(h_c[i] - (h_a[i] + h_b[i])) > 1e-5f) ++errors;
    }
    printf("n = %d, blocks = %u, threads per block = %u\n", n, grid.x, block.x);
    printf("c[0] = %.1f, c[n-1] = %.1f, errors = %d\n", h_c[0], h_c[n - 1], errors);

    // 7. Free both kinds of memory with the matching function.
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c);
    return errors == 0 ? 0 : EXIT_FAILURE;
}
