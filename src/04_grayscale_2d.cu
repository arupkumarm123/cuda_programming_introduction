// Lecture 04: a 2D grid of threads converts an RGB image to grayscale.
// Build: make 04_grayscale_2d     Run: ./build/04_grayscale_2d [width]
#include "common.h"

// The image is stored row by row: pixel (x, y) starts at index (y * width + x) * 3.
__global__ void rgb_to_gray(const unsigned char *rgb, unsigned char *gray, int width, int height) {
    // 2D position of this thread in the whole grid.
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return; // threads outside the image do nothing

    int pixel = y * width + x;
    unsigned char r = rgb[3 * pixel + 0];
    unsigned char g = rgb[3 * pixel + 1];
    unsigned char b = rgb[3 * pixel + 2];
    // Integer form of 0.299 R + 0.587 G + 0.114 B. The weights sum to 256.
    gray[pixel] = (unsigned char)((77 * r + 150 * g + 29 * b) >> 8);
}

static unsigned char gray_cpu(unsigned char r, unsigned char g, unsigned char b) {
    return (unsigned char)((77 * r + 150 * g + 29 * b) >> 8);
}

int main(int argc, char **argv) {
    const int width = size_arg(argc, argv, 1920);
    const int height = width * 9 / 16; // not a multiple of the block size on purpose
    const size_t pixels = (size_t)width * height;

    // A synthetic test image: smooth colour gradients.
    unsigned char *h_rgb = (unsigned char *)malloc(pixels * 3);
    unsigned char *h_gray = (unsigned char *)malloc(pixels);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            size_t p = (size_t)y * width + x;
            h_rgb[3 * p + 0] = (unsigned char)(x % 256);
            h_rgb[3 * p + 1] = (unsigned char)(y % 256);
            h_rgb[3 * p + 2] = (unsigned char)((x + y) % 256);
        }
    }

    unsigned char *d_rgb = nullptr, *d_gray = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&d_rgb, pixels * 3));
    CUDA_CHECK(cudaMalloc((void **)&d_gray, pixels));
    CUDA_CHECK(cudaMemcpy(d_rgb, h_rgb, pixels * 3, cudaMemcpyHostToDevice));

    // 16 x 16 = 256 threads per block. The grid is rounded up in each direction.
    dim3 block(16, 16);
    dim3 grid(blocks_for(width, block.x), blocks_for(height, block.y));
    rgb_to_gray<<<grid, block>>>(d_rgb, d_gray, width, height);
    CUDA_CHECK_LAUNCH();

    CUDA_CHECK(cudaMemcpy(h_gray, d_gray, pixels, cudaMemcpyDeviceToHost));

    size_t errors = 0;
    for (size_t p = 0; p < pixels; ++p) {
        if (h_gray[p] != gray_cpu(h_rgb[3 * p], h_rgb[3 * p + 1], h_rgb[3 * p + 2])) ++errors;
    }
    printf("image %d x %d, grid %u x %u blocks of %u x %u threads\n", width, height, grid.x, grid.y, block.x, block.y);
    printf("threads launched = %zu, pixels = %zu, errors = %zu\n", (size_t)grid.x * grid.y * block.x * block.y, pixels, errors);

    CUDA_CHECK(cudaFree(d_rgb));
    CUDA_CHECK(cudaFree(d_gray));
    free(h_rgb);
    free(h_gray);
    return errors == 0 ? 0 : EXIT_FAILURE;
}
