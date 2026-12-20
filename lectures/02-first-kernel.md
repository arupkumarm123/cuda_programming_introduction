# Lecture 02: Kernels, threads, blocks and grids

**Goal:** write and launch a kernel, and compute each thread's index correctly.

**Examples:** [`src/01_hello.cu`](../src/01_hello.cu), [`src/02_vector_add.cu`](../src/02_vector_add.cu)

## A kernel

```cpp
__global__ void hello() {
    printf("hello from block %u, thread %u\n", blockIdx.x, threadIdx.x);
}
```

- `__global__` marks a function that runs on the GPU and is called from the CPU.
- A kernel must return `void`. Results come back through memory, not return values.
- Every thread runs the same code. The only thing that differs between threads is their index.

| Qualifier | Runs on | Called from |
| --- | --- | --- |
| `__global__` | GPU | CPU (a kernel launch) |
| `__device__` | GPU | GPU code only |
| `__host__` | CPU | CPU (the default for ordinary functions) |

## Launching

```cpp
dim3 grid(2);    // 2 blocks
dim3 block(4);   // 4 threads in each block
hello<<<grid, block>>>();
```

The `<<<grid, block>>>` part is the launch configuration. It says how many threads to create and how they are grouped. This launch creates 2 × 4 = 8 threads.

## The hierarchy

```
grid
├── block 0:  thread 0, thread 1, thread 2, thread 3
└── block 1:  thread 0, thread 1, thread 2, thread 3
```

- A **thread** runs one copy of the kernel.
- A **block** is a group of threads that can cooperate: they share fast memory and can synchronise (lecture 06).
- A **grid** is all the blocks of one launch.

A block may contain up to 1,024 threads. Grids and blocks can be one-, two- or three-dimensional (lecture 04).

Why two levels? Blocks are the unit the GPU schedules. Threads within a block run together on one part of the GPU and can communicate cheaply. Different blocks are independent and may run in any order, which lets the same program scale across GPUs of different sizes.

## Built-in variables

| Variable | Meaning |
| --- | --- |
| `threadIdx.x` | This thread's index within its block |
| `blockIdx.x` | This block's index within the grid |
| `blockDim.x` | Threads per block |
| `gridDim.x` | Blocks in the grid |

Each has `.x`, `.y` and `.z` components.

## The global index

To give each thread its own array element, combine the two indices:

```cpp
int i = blockIdx.x * blockDim.x + threadIdx.x;
```

With 4 threads per block: block 0 covers elements 0 to 3, block 1 covers 4 to 7, and so on. This line appears in almost every 1D kernel.

## The bounds check

You can only launch whole blocks. For `n = 1000` elements and 256 threads per block you need 4 blocks, which is 1,024 threads. The last 24 have no element to work on.

```cpp
__global__ void vector_add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        c[i] = a[i] + b[i];
    }
}
```

Without `if (i < n)` those threads write past the end of the array. That is memory corruption, and it may not crash straight away.

Rounding up the block count uses integer arithmetic:

```cpp
unsigned int blocks = (n + block_size - 1) / block_size;
```

`common.h` wraps this as `blocks_for(n, block_size)`.

## Launches are asynchronous

A launch returns to the CPU immediately while the GPU works. In `01_hello.cu`:

```cpp
hello<<<grid, block>>>();
CUDA_CHECK(cudaDeviceSynchronize());   // wait for the GPU to finish
```

Without the wait, `main` can return before the kernel prints anything. Lecture 03 explains when you need an explicit wait and when a copy does it for you.

## Order is not guaranteed

The eight `hello` lines can appear in any order, and the order can change between runs. Threads run concurrently. Never write a kernel that depends on one thread running before another unless you synchronise explicitly.

## Choosing a block size

Start with 256 for 1D work. Powers of two between 128 and 512 are common starting points. The best value depends on the kernel and the GPU, so treat it as something to measure (lecture 05), not something to guess.

## Exercises

1. Change `01_hello.cu` to launch 3 blocks of 5 threads and print each thread's global index.
2. In `02_vector_add.cu`, print `grid.x * block.x - n`, the number of idle threads, for `n` = 1000, 1024 and 1025.
3. Write a kernel `scale(float *x, float s, int n)` that multiplies every element by `s`, and verify it on the CPU.
4. Write a kernel that fills an array with `x[i] = i * i`. Why does it need no input array?
5. Remove the bounds check, run with `n = 1000`, and run under `compute-sanitizer` (lecture 09) to see the report.

## Check yourself

- How many threads does `kernel<<<10, 128>>>()` create?
- Why is `blockIdx.x * blockDim.x + threadIdx.x` unique for every thread?
- What goes wrong without `if (i < n)`?
