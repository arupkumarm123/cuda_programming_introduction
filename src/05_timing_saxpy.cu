// Lecture 05: measure a kernel correctly. SAXPY: y[i] = a * x[i] + y[i].
// Build: make 05_timing_saxpy     Run: ./build/05_timing_saxpy [n]
#include "common.h"
#include <chrono>
#include <cmath>

__global__ void saxpy(float a, const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a * x[i] + y[i];
    }
}

static double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

int main(int argc, char **argv) {
    const int n = size_arg(argc, argv, 1 << 24);
    const size_t bytes = n * sizeof(float);
    const float a = 2.0f;

    float *h_x = (float *)malloc(bytes);
    float *h_y = (float *)malloc(bytes);
    float *h_ref = (float *)malloc(bytes);
    for (int i = 0; i < n; ++i) {
        h_x[i] = 1.0f;
        h_y[i] = (float)(i % 100);
    }

    // --- CPU baseline, single thread ---
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) {
        h_ref[i] = a * h_x[i] + h_y[i];
    }
    double cpu_ms = ms_since(t0);

    float *d_x = nullptr, *d_y = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_x, bytes));
    CUDA_CHECK(cudaMalloc((void **)&d_y, bytes));

    dim3 block(256);
    dim3 grid(blocks_for(n, block.x));

    // --- Warm-up. The first launch pays one-off start-up costs. Never time it. ---
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));
    saxpy<<<grid, block>>>(a, d_x, d_y, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaDeviceSynchronize());

    // --- End-to-end time: copy in, compute, copy out ---
    auto t1 = std::chrono::steady_clock::now();
    CUDA_CHECK(cudaMemcpy(d_x, h_x, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, h_y, bytes, cudaMemcpyHostToDevice));

    // --- Kernel-only time with CUDA events, which are timestamps taken on the GPU ---
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    saxpy<<<grid, block>>>(a, d_x, d_y, n);
    CUDA_CHECK_LAUNCH();
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop)); // wait until the stop event has really happened
    float kernel_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, start, stop)); // milliseconds

    CUDA_CHECK(cudaMemcpy(h_y, d_y, bytes, cudaMemcpyDeviceToHost));
    double total_ms = ms_since(t1);

    int errors = 0;
    for (int i = 0; i < n; ++i) {
        if (fabsf(h_y[i] - h_ref[i]) > 1e-4f) ++errors;
    }

    printf("n = %d (%.1f MiB per array)\n", n, bytes / (1024.0 * 1024.0));
    printf("CPU, one thread          %9.3f ms\n", cpu_ms);
    printf("GPU kernel only          %9.3f ms\n", kernel_ms);
    printf("GPU including transfers  %9.3f ms\n", total_ms);
    printf("transfers take %.0f%% of the GPU end-to-end time\n", 100.0 * (total_ms - kernel_ms) / total_ms);
    printf("errors = %d\n", errors);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_y));
    free(h_x);
    free(h_y);
    free(h_ref);
    return errors == 0 ? 0 : EXIT_FAILURE;
}
