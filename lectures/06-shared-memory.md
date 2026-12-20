# Lecture 06: Shared memory and synchronisation

**Goal:** make the threads of a block cooperate through shared memory, safely.

**Example:** [`src/06_stencil_shared.cu`](../src/06_stencil_shared.cu)

## Kinds of memory a kernel can use

| Memory | Declared as | Visible to | Lifetime | Speed |
| --- | --- | --- | --- | --- |
| Local variables | `int sum = 0;` | One thread | The thread | Fastest |
| Shared | `__shared__ int temp[N];` | All threads of one block | The block | Fast, small |
| Global | Pointers from `cudaMalloc` | Every thread in every block | Until `cudaFree` | Large, slowest |

Shared memory is limited to tens of kilobytes per block. Its use is to hold data that several threads of a block need, so that each value is fetched from global memory only once.

## The problem: a stencil

A stencil computes each output from a neighbourhood of inputs:

```
out[i] = in[i-3] + in[i-2] + in[i-1] + in[i] + in[i+1] + in[i+2] + in[i+3]
```

Each input element is needed by seven different threads. Done naively, it is read from global memory seven times.

## The plan

1. Each block copies the inputs it needs into a shared array: its own 256 elements plus a **halo** of 3 on each side.
2. Wait until the whole array is filled.
3. Every thread computes its sum from shared memory.

```
shared temp[]:   [ halo 3 ][      256 block elements      ][ halo 3 ]
index:             0..2      3 .............. 258            259..261
```

## The kernel

```cpp
#define RADIUS 3
#define BLOCK_SIZE 256

__global__ void stencil_1d(const int *in, int *out, int n) {
    __shared__ int temp[BLOCK_SIZE + 2 * RADIUS];

    int g = blockIdx.x * blockDim.x + threadIdx.x;   // global index
    int l = threadIdx.x + RADIUS;                    // index into temp

    temp[l] = (g < n) ? in[g] : 0;                   // own element
    if (threadIdx.x < RADIUS) {                      // first 3 threads also load the halos
        int left = g - RADIUS;
        int right = g + BLOCK_SIZE;
        temp[l - RADIUS]     = (left >= 0) ? in[left]  : 0;
        temp[l + BLOCK_SIZE] = (right < n) ? in[right] : 0;
    }

    __syncthreads();

    if (g >= n) return;

    int sum = 0;
    for (int offset = -RADIUS; offset <= RADIUS; ++offset) sum += temp[l + offset];
    out[g] = sum;
}
```

## `__syncthreads()`

Threads in a block run concurrently. Without coordination, thread 5 could start summing `temp[5..11]` before thread 8 has written `temp[11]`. It would read whatever was there before.

`__syncthreads()` is a **barrier**. A thread that reaches it waits until every thread in the block has reached it. After the barrier, all writes made before it are visible to all threads of the block.

The kernel therefore has two phases, with the barrier between them:

| Phase | Each thread | Reads | Writes |
| --- | --- | --- | --- |
| 1. Load | Copies its element, and maybe a halo element | Global `in` | Shared `temp` |
| Barrier | Waits for the whole block | | |
| 2. Compute | Sums 7 neighbours | Shared `temp` | Global `out` |

## Rules for `__syncthreads()`

1. **It synchronises one block only.** Threads in different blocks cannot be synchronised this way. Blocks must be independent.
2. **Every thread in the block must reach it.** If some threads skip the barrier, the behaviour is undefined. Notice the kernel's bounds check: `if (g >= n) return;` comes **after** the barrier, not before. Out-of-range threads still take part in phase 1, loading a zero.
3. **Inside a conditional or loop, every thread must make the same decision.** Lecture 07 has a barrier inside a loop that every thread runs the same number of times.

## Edge handling

The array has no elements before index 0 or after `n − 1`. The kernel substitutes zero. The CPU reference in `main` does the same, which is why the two agree, including at `out[0]` and `out[n-1]`. Whatever edge rule you choose, both implementations must share it.

## A fixed block size

The shared array's size is a compile-time constant, so this kernel only works when launched with `BLOCK_SIZE` threads per block. `main` uses the same constant for the launch. A kernel that depends on its launch configuration should say so in a comment, as this one does.

## Does shared memory always help?

No. It helps when threads of a block reuse the same data many times. For a small stencil the gain may be modest. For an operation where each thread reads its own element once, such as vector addition, it adds work for nothing. Measure with and without (exercise 4).

## Exercises

1. Remove `__syncthreads()` and run several times on a GPU with a large `n`. Do you see errors every time? Why not always?
2. Move `if (g >= n) return;` to the top of the kernel. Explain why that breaks rule 2, even if the output happens to look right.
3. Change `RADIUS` to 8. Which two parts of the code depend on it?
4. Write a version with no shared memory that reads `in[]` directly, with the same edge rule. Time both with the method of lecture 05.
5. Change the edge rule from "zero outside" to "repeat the edge value" in both the kernel and the CPU reference.

## Check yourself

- What exactly does a thread wait for at `__syncthreads()`?
- Why must the bounds check come after the barrier in this kernel?
- Why can one block not read another block's shared memory?
