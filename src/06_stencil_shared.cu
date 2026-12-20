// Lecture 06: a 1D stencil using shared memory and __syncthreads().
// out[i] = in[i-3] + ... + in[i] + ... + in[i+3], with zeros outside the array.
// Build: make 06_stencil_shared     Run: ./build/06_stencil_shared [n]
#include "common.h"

#define RADIUS 3
#define BLOCK_SIZE 256 // the kernel's shared array is sized for exactly this block size

__global__ void stencil_1d(const int *in, int *out, int n) {
    // One copy of this array exists PER BLOCK. All threads of the block see it.
    // It holds the block's own elements plus a halo of RADIUS on each side.
    __shared__ int temp[BLOCK_SIZE + 2 * RADIUS];

    int g = blockIdx.x * blockDim.x + threadIdx.x; // index into the global arrays
    int l = threadIdx.x + RADIUS;                  // index into temp

    // Phase 1: every thread loads its own element from slow global memory.
    temp[l] = (g < n) ? in[g] : 0;

    // The first RADIUS threads also load the two halos.
    if (threadIdx.x < RADIUS) {
        int left = g - RADIUS;
        int right = g + BLOCK_SIZE;
        temp[l - RADIUS] = (left >= 0) ? in[left] : 0;
        temp[l + BLOCK_SIZE] = (right < n) ? in[right] : 0;
    }

    // Barrier: no thread continues until EVERY thread in the block has arrived,
    // so temp[] is completely filled before anyone reads a neighbour's element.
    // Remove this line and threads read values that are not written yet.
    __syncthreads();

    if (g >= n) return; // safe to leave now: the barrier is behind us

    // Phase 2: compute from fast shared memory. Each input was read from global memory once.
    int sum = 0;
    for (int offset = -RADIUS; offset <= RADIUS; ++offset) {
        sum += temp[l + offset];
    }
    out[g] = sum;
}

int main(int argc, char **argv) {
    const int n = size_arg(argc, argv, 1 << 20);
    const size_t bytes = n * sizeof(int);

    int *h_in = (int *)malloc(bytes);
    int *h_out = (int *)malloc(bytes);
    for (int i = 0; i < n; ++i) h_in[i] = i % 10;

    int *d_in = nullptr, *d_out = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_in, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SIZE);
    dim3 grid(blocks_for(n, block.x));
    stencil_1d<<<grid, block>>>(d_in, d_out, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaMemcpy(h_out, d_out, bytes, cudaMemcpyDeviceToHost));

    // CPU reference.
    int errors = 0;
    for (int i = 0; i < n; ++i) {
        int expected = 0;
        for (int offset = -RADIUS; offset <= RADIUS; ++offset) {
            int j = i + offset;
            if (j >= 0 && j < n) expected += h_in[j];
        }
        if (h_out[i] != expected) ++errors;
    }
    printf("n = %d, radius = %d, blocks = %u\n", n, RADIUS, grid.x);
    printf("out[0] = %d, out[3] = %d, out[n-1] = %d, errors = %d\n", h_out[0], h_out[3], h_out[n - 1], errors);

    CUDA_CHECK(cudaFree(d_in));
    CUDA_CHECK(cudaFree(d_out));
    free(h_in);
    free(h_out);
    return errors == 0 ? 0 : EXIT_FAILURE;
}
