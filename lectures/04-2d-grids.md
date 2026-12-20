# Lecture 04: Two-dimensional grids

**Goal:** map a 2D problem, such as an image or a matrix, onto a 2D arrangement of threads.

**Example:** [`src/04_grayscale_2d.cu`](../src/04_grayscale_2d.cu)

## 2D launches

`dim3` takes up to three sizes. Unspecified ones default to 1.

```cpp
dim3 block(16, 16);                                               // 256 threads per block
dim3 grid(blocks_for(width, block.x), blocks_for(height, block.y));
rgb_to_gray<<<grid, block>>>(d_rgb, d_gray, width, height);
```

The total number of threads in a block is the product of its dimensions and must not exceed 1,024. So 16 × 16 and 32 × 32 are valid; 64 × 64 is not.

## 2D indices

Each thread computes its position in each direction separately:

```cpp
int x = blockIdx.x * blockDim.x + threadIdx.x;   // column
int y = blockIdx.y * blockDim.y + threadIdx.y;   // row
if (x >= width || y >= height) return;
```

The bounds check now has two conditions, because the grid is rounded up in both directions.

For the example's default 1920 × 1080 image with 16 × 16 blocks: 1920 / 16 = 120 blocks across exactly, and 1080 / 16 = 67.5, rounded up to 68 blocks down. The bottom half-row of blocks hangs past the image, and its threads return early.

## Flattening 2D to 1D

Device memory is a flat array. A 2D position must be turned into one index. This course stores data **row by row** (row-major order):

```cpp
int pixel = y * width + x;
```

Getting this wrong (`x * height + y`, or mixing up width and height) is a classic bug. It often produces an image that looks sheared or transposed, not an obviously broken one.

With three colour channels stored together, pixel `p` occupies indices `3p`, `3p + 1` and `3p + 2`.

## Which index goes with which axis

A convention avoids confusion:

| Thread dimension | Meaning | Varies along |
| --- | --- | --- |
| `.x` | Column | A row (fastest-changing index in memory) |
| `.y` | Row | A column |

Letting `.x` follow the direction that is contiguous in memory means neighbouring threads touch neighbouring memory, which is the access pattern GPUs handle best (lecture 05).

## The kernel

```cpp
__global__ void rgb_to_gray(const unsigned char *rgb, unsigned char *gray, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int pixel = y * width + x;
    unsigned char r = rgb[3 * pixel + 0];
    unsigned char g = rgb[3 * pixel + 1];
    unsigned char b = rgb[3 * pixel + 2];
    gray[pixel] = (unsigned char)((77 * r + 150 * g + 29 * b) >> 8);
}
```

Each output pixel depends only on its own input pixel, so no thread needs anything from any other. Problems like this are called embarrassingly parallel and are the easiest to port.

The weights 77, 150 and 29 are 0.299, 0.587 and 0.114 scaled by 256, so the arithmetic stays in integers and the result matches the CPU exactly.

## Verifying 2D code

The example deliberately uses a height that is not a multiple of the block size. Test sizes that divide evenly hide missing bounds checks. Always test with awkward sizes: a prime width, a height of 1, a size smaller than one block.

## 3D

The same pattern extends to volumes: add `.z`, a third bounds check, and flatten with `(z * height + y) * width + x`.

## Exercises

1. Write a kernel that flips an image horizontally. Verify it by flipping twice.
2. Write a kernel that inverts a grayscale image: `out = 255 - in`.
3. Write a 3 × 3 box blur. Each output pixel is the average of its neighbours. Decide what to do at the image edges and make the CPU reference do the same.
4. Change the block to 32 × 8 and then 8 × 32. Confirm the result is identical, and compare timings after lecture 05.
5. Run with `width = 17`. How many threads are launched, and how many do real work?

## Check yourself

- For a 100 × 60 image with 16 × 16 blocks, what is the grid size, and how many threads return early?
- Why is `y * width + x` right and `x * height + y` wrong for row-major data?
