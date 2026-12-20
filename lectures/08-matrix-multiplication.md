# Lecture 08: Matrix multiplication

**Goal:** put the pieces together on the operation that underlies most scientific computing and all of deep learning.

**Example:** [`src/08_matmul.cu`](../src/08_matmul.cu)

## The operation

For `n × n` matrices, each element of `C = A · B` is a dot product:

```
C[row][col] = Σₖ A[row][k] · B[k][col]
```

There are `n²` outputs and each needs `n` multiply-adds, so the total work is `n³`. Doubling `n` makes it eight times more expensive. This is a much better fit for a GPU than SAXPY: a great deal of arithmetic for each byte transferred.

## The parallel design

Every output element can be computed independently, so use one thread per output element, arranged as a 2D grid (lecture 04):

```cpp
__global__ void matmul(const float *a, const float *b, float *c, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int k = 0; k < n; ++k) {
        sum += a[row * n + k] * b[k * n + col];
    }
    c[row * n + col] = sum;
}
```

This kernel has a loop inside it. A thread may do as much sequential work as it likes. The parallelism comes from running `n²` such threads.

The local variable `sum` is private to each thread. Only the final write goes to global memory, and each thread writes a different element, so there is no race.

## Everything from earlier lectures is here

| Element | Lecture |
| --- | --- |
| `__global__`, launch configuration | 02 |
| `cudaMalloc`, `cudaMemcpy`, error checks | 03 |
| 2D indices, two-sided bounds check, row-major flattening | 04 |
| Warm-up launch, event timing | 05 |
| Private accumulator, one writer per output | 07 |

## Comparing floating-point results

```cpp
float diff = fabsf(h_c[i] - h_ref[i]);
float scale = fabsf(h_ref[i]) > 1.0f ? fabsf(h_ref[i]) : 1.0f;
if (diff / scale > 1e-4f) ++errors;
```

Never compare floats from a CPU and a GPU with `==`. The two may round intermediate results differently, for example by fusing a multiply and an add into one operation. Small differences in the last digits are normal. Use a relative tolerance, and treat a large difference as a real bug.

## Why this version is naive

Look at the two reads in the inner loop:

- `a[row * n + k]` walks along a row: consecutive memory locations as `k` increases.
- `b[k * n + col]` walks down a column: it jumps `n` elements each step.

Also, every element of `A` and `B` is read from global memory `n` times in total, by different threads.

The standard improvement is **tiling**: each block loads a small square tile of `A` and of `B` into shared memory, with a `__syncthreads()` barrier as in lecture 06, computes partial products from it, and moves on to the next tile. Each global element is then read once per block instead of once per thread.

Tiled multiplication is the usual next exercise after this course and is worked through in *Programming Massively Parallel Processors* by Hwu, Kirk and El Hajj.

## Do not ship your own matrix multiply

Use cuBLAS, NVIDIA's linear algebra library. Its routines are tuned for each GPU generation by people who do nothing else, and they will be far faster than anything written in a first course. The same applies to FFTs (cuFFT), sparse algebra (cuSPARSE) and neural-network layers (cuDNN).

Writing the kernel yourself is how you learn what those libraries are doing. Lecture 10 lists them.

## Reading your timings

The example prints a single-threaded CPU time and the GPU kernel time. When you run it:

- Try `n` = 64, 256, 512, 1024 and 2048. The CPU time grows roughly eightfold per doubling.
- The CPU baseline is a plain triple loop on one core. An optimised CPU library would be many times faster. Lecture 05's warning about baselines applies.
- For small `n` the GPU has nothing to gain.

## Exercises

1. Generalise the kernel to rectangular matrices: `A` is `m × k`, `B` is `k × p`.
2. Write a kernel for matrix-vector multiplication, `y = A x`, with one thread per row.
3. Write a transpose kernel and check that transposing twice gives back the input.
4. Time the kernel for `n` = 256, 512, 1024, 2048. Does the time grow as `n³`?
5. Change the block to 8 × 8 and to 32 × 32 and compare timings.
6. Implement the tiled version with 16 × 16 tiles in shared memory. Verify it against this naive kernel, then compare speed.
7. Call `cublasSgemm` for the same multiplication and compare its time with yours. Note that cuBLAS stores matrices column by column.

## Check yourself

- Why is matrix multiplication a better GPU workload than SAXPY?
- Why is there no race on `sum` or on `c[]`?
- What two inefficiencies does tiling address?
