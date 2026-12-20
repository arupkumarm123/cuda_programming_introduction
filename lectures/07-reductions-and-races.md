# Lecture 07: Race conditions, atomics and reductions

**Goal:** recognise a data race, and combine many values into one correctly.

**Example:** [`src/07_reduction.cu`](../src/07_reduction.cu)

## A different kind of problem

In every kernel so far, each thread wrote to its own output element. A **reduction** combines all the inputs into a single value: a sum, a maximum, a count. Now many threads want to update the same place.

## The race

```cpp
__global__ void sum_racy(const int *in, int *total, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        *total += in[i];     // WRONG
    }
}
```

`*total += x` is three steps: read `*total`, add `x`, write the result back. Two threads can interleave:

| Step | Thread A | Thread B | `*total` |
| --- | --- | --- | --- |
| 1 | reads 10 | | 10 |
| 2 | | reads 10 | 10 |
| 3 | writes 10 + 5 | | 15 |
| 4 | | writes 10 + 7 | 17 |

The correct answer is 22. Thread A's update is lost. With millions of threads, almost all updates are lost, and the result changes from run to run.

On a GPU the example prints a racy total far below the expected one. A race is the worst kind of bug: the program compiles, runs without any error message, and gives a wrong answer that can look plausible.

**The rule:** if two threads can touch the same memory location and at least one of them writes, you need synchronisation.

## Fix 1: atomic operations

```cpp
atomicAdd(total, in[i]);
```

`atomicAdd` performs the read, add and write as one indivisible step. No update can be lost.

Related functions include `atomicSub`, `atomicMin`, `atomicMax`, `atomicExch` and `atomicCAS` (compare and swap).

Atomics are correct and simple. Their weakness is contention: when every thread updates the same address, they effectively queue. Atomics work well when updates are spread across many addresses, as in a histogram with many bins.

## Fix 2: a tree reduction

The standard pattern splits the work so that no two threads ever write the same location at the same time.

Within one block, load the elements into shared memory, then repeatedly add the right half onto the left half:

```
round 1 (stride 4):  [a0+a4] [a1+a5] [a2+a6] [a3+a7]  .  .  .  .
round 2 (stride 2):  [..+..] [..+..]    .       .
round 3 (stride 1):  [total]    .
```

Eight values take three rounds. 256 values take eight. In general, `log₂(block size)` rounds.

```cpp
__global__ void sum_blocks(const int *in, int *block_sums, int n) {
    __shared__ int partial[BLOCK_SIZE];

    unsigned int t = threadIdx.x;
    int i = blockIdx.x * blockDim.x + t;
    partial[t] = (i < n) ? in[i] : 0;
    __syncthreads();

    for (unsigned int stride = blockDim.x / 2; stride > 0; stride /= 2) {
        if (t < stride) {
            partial[t] += partial[t + stride];
        }
        __syncthreads();
    }

    if (t == 0) {
        block_sums[blockIdx.x] = partial[0];
    }
}
```

Why it is race-free: in a round with stride `s`, thread `t < s` writes `partial[t]` and reads `partial[t + s]`. The written indices are `0..s−1` and the read-only indices are `s..2s−1`. The two ranges never overlap, and no two threads write the same element.

Why the barrier is inside the loop: each round reads what the previous round wrote. Every thread runs the loop the same number of times and reaches every barrier, including threads that are no longer adding. That satisfies the rules from lecture 06.

Why out-of-range threads load zero: zero is the identity for addition. For a maximum, they would load the smallest possible value.

## Combining the blocks

The kernel leaves one partial sum per block. The example copies them to the host and adds them in a short loop. For 4 million elements and 256 threads per block that is about 16,000 numbers, a trivial amount.

To stay entirely on the GPU, run the same kernel again on `block_sums`, and repeat until one value remains.

## The requirement on the operation

A tree reduction regroups the operations: `((a + b) + c) + d` becomes `(a + b) + (c + d)`. That is valid only if the operation is **associative**. Sum, product, minimum, maximum, and bitwise AND, OR and XOR all qualify.

Floating-point addition is only approximately associative. A parallel sum of floats can differ from the sequential sum in its last digits. Both are valid approximations; they are just not bit-identical. That is why the example uses integers for an exact check, and why lecture 08 compares floats with a tolerance.

## In practice

Reductions are so common that libraries provide them. `thrust::reduce` from the Thrust library, which ships with the CUDA Toolkit, does this in one line (lecture 10). Write your own to learn the pattern; use the library in real code.

## Exercises

1. Run on a GPU several times and record the racy result. How far off is it, and does it repeat?
2. Change the tree reduction to compute the maximum. What identity value do out-of-range threads need?
3. Write a histogram kernel: count how many inputs fall in each of 10 bins with `atomicAdd` on a 10-element array.
4. Make the reduction fully on-device by applying `sum_blocks` repeatedly until one value is left.
5. Change the data to `float` values of very different sizes, such as alternating `1e8` and `1.0`. Compare the GPU sum with a sequential CPU sum and explain the difference.
6. The kernel assumes the block size is a power of two. What goes wrong with 100 threads per block?

## Check yourself

- Why is `*total += in[i]` not safe when many threads run it?
- In the tree reduction, why do no two threads ever write the same element in a round?
- Why does a parallel floating-point sum differ slightly from a sequential one?
