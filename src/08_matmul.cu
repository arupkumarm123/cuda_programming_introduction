// Lecture 08: matrix multiplication C = A * B with one thread per output element.
// Build: make 08_matmul     Run: ./build/08_matmul [n]
#include "common.h"
#include <chrono>
#include <cmath>

// Matrices are n x n, stored row by row: element (row, col) is at row * n + col.
__global__ void matmul(const float *a, const float *b, float *c, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;

    // Each thread computes one dot product: row `row` of A with column `col` of B.
    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[row * n + k] * b[k * n + col];
    }
    c[row * n + col] = sum;
}

static void matmul_cpu(const float *a, const float *b, float *c, int n) {
    for (int row = 0; row < n; ++row) {
        for (int col = 0; col < n; ++col) {
            float sum = 0.0f;
            for (int k = 0; k < n; ++k) {
                sum += a[row * n + k] * b[k * n + col];
            }
            c[row * n + col] = sum;
        }
    }
}

int main(int argc, char **argv) {
    const int n = size_arg(argc, argv, 512);
    const size_t bytes = (size_t)n * n * sizeof(float);

    float *h_a = (float *)malloc(bytes);
    float *h_b = (float *)malloc(bytes);
    float *h_c = (float *)malloc(bytes);
    float *h_ref = (float *)malloc(bytes);
    for (int i = 0; i < n * n; ++i) {
        h_a[i] = (float)(i % 7) * 0.5f;
        h_b[i] = (float)(i % 5) - 2.0f;
    }

    auto t0 = std::chrono::steady_clock::now();
    matmul_cpu(h_a, h_b, h_ref, n);
    double cpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    float *d_a = nullptr, *d_b = nullptr, *d_c = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_a, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_b, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_c, bytes));
    CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b, bytes, cudaMemcpyHostToDevice));

    dim3 block(16, 16);
    dim3 grid(blocks_for(n, block.x), blocks_for(n, block.y));

    // Warm-up launch, then a timed launch (see lecture 05).
    matmul<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    matmul<<<grid, block>>>(d_a, d_b, d_c, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float gpu_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_ms, start, stop));

    CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));

    // Floating-point results may differ in the last bits between CPU and GPU,
    // so compare with a relative tolerance, never with ==.
    int errors = 0;
    float worst = 0.0f;
    for (int i = 0; i < n * n; ++i) {
        float diff = fabsf(h_c[i] - h_ref[i]);
        float scale = fabsf(h_ref[i]) > 1.0f ? fabsf(h_ref[i]) : 1.0f;
        if (diff / scale > worst) worst = diff / scale;
        if (diff / scale > 1e-4f) ++errors;
    }

    printf("n = %d, grid %u x %u blocks of %u x %u threads\n", n, grid.x, grid.y, block.x, block.y);
    printf("CPU, one thread  %9.3f ms\n", cpu_ms);
    printf("GPU kernel       %9.3f ms\n", gpu_ms);
    printf("largest relative difference = %.2e, errors = %d\n", worst, errors);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_c));
    free(h_a);
    free(h_b);
    free(h_c);
    free(h_ref);
    return errors == 0 ? 0 : EXIT_FAILURE;
}
