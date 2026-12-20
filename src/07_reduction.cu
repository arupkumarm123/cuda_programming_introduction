// Lecture 07: summing an array three ways. A race, an atomic, and a tree reduction.
// Build: make 07_reduction     Run: ./build/07_reduction [n]
#include "common.h"

#define BLOCK_SIZE 256 // must be a power of two for the tree reduction

// WRONG. Every thread reads *total, adds, and writes back, with nothing to stop
// two threads reading the same old value. Updates are lost. This is a data race.
__global__ void sum_racy(const int *in, int *total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        *total += in[i];
    }
}

// CORRECT, simple. atomicAdd makes the read-add-write one indivisible step.
// Every thread contends for the same memory location, so it does not scale well.
__global__ void sum_atomic(const int *in, int *total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(total, in[i]);
    }
}

// CORRECT, and the standard pattern. Each block adds up its own elements in
// shared memory by halving: 256 values -> 128 -> 64 -> ... -> 1.
// The result is one partial sum per block.
__global__ void sum_blocks(const int *in, int *block_sums, int n) {
    __shared__ int partial[BLOCK_SIZE];

    unsigned int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    partial[t] = (i < n) ? in[i] : 0; // out-of-range threads contribute zero
    __syncthreads();

    // In each round, thread t adds the element `stride` to its right.
    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            partial[t] += partial[t + stride];
        }
        __syncthreads(); // every thread reaches this, whether or not it added
    }

    if (t == 0) {
        block_sums[blockIdx.x] = partial[0];
    }
}

int main(int argc, char **argv) {
    const int n = size_arg(argc, argv, 1 << 22);

    int *h_in = (int *)malloc(n * sizeof(int));
    long long expected = 0;
    for (int i = 0; i < n; ++i) {
        h_in[i] = i % 10;
        expected += h_in[i];
    }

    dim3 block(BLOCK_SIZE);
    dim3 grid(blocks_for(n, block.x));

    int *d_in = nullptr, *d_total = nullptr, *d_block_sums = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_in, n * sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_total, sizeof(int)));
    CUDA_CHECK(cudaMalloc((void **)&d_block_sums, grid.x * sizeof(int)));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, n * sizeof(int), cudaMemcpyHostToDevice));

    // 1. Racy version. The answer is usually too small and changes between runs.
    int racy = 0;
    CUDA_CHECK(cudaMemset(d_total, 0, sizeof(int)));
    sum_racy<<<grid, block>>>(d_in, d_total, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(&racy, d_total, sizeof(int), cudaMemcpyDeviceToHost));

    // 2. Atomic version.
    int atomic = 0;
    CUDA_CHECK(cudaMemset(d_total, 0, sizeof(int)));
    sum_atomic<<<grid, block>>>(d_in, d_total, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(&atomic, d_total, sizeof(int), cudaMemcpyDeviceToHost));

    // 3. Per-block tree reduction, then add the few partial sums on the CPU.
    int *h_block_sums = (int *)malloc(grid.x * sizeof(int));
    sum_blocks<<<grid, block>>>(d_in, d_block_sums, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(h_block_sums, d_block_sums, grid.x * sizeof(int), cudaMemcpyDeviceToHost));
    long long tree = 0;
    for (unsigned int b = 0; b < grid.x; ++b) tree += h_block_sums[b];

    printf("n = %d, blocks = %u\n", n, grid.x);
    printf("expected         %lld\n", expected);
    printf("racy             %d   %s\n", racy, racy == expected ? "(correct this time, by luck)" : "(WRONG: lost updates)");
    printf("atomicAdd        %d\n", atomic);
    printf("tree reduction   %lld\n", tree);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_total));
    CUDA_CHECK(cudaFree(d_block_sums));
    free(h_in);
    free(h_block_sums);
    // The racy result is not part of the pass/fail check: it is expected to be wrong.
    return (atomic == expected && tree == expected) ? 0 : EXIT_FAILURE;
}
