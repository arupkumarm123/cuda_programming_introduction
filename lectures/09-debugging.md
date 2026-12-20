# Lecture 09: Debugging and common mistakes

**Goal:** find bugs in GPU code methodically, and recognise the usual ones on sight.

## Why GPU bugs are harder

- Thousands of threads run at once, in no fixed order.
- Errors inside a kernel are reported later, by a different call (lecture 03).
- A wrong answer often comes with no error message at all.
- Many bugs depend on timing and vanish when you look for them.

## A method

1. **Have a CPU reference.** Every example in this course computes the answer on the CPU and compares. Without one you cannot tell right from wrong.
2. **Shrink the problem.** Use `n = 8` and one small block. Print the whole output.
3. **Check every call.** `CUDA_CHECK` on all runtime calls, `CUDA_CHECK_LAUNCH()` after every launch.
4. **Make errors synchronous.** Add `cudaDeviceSynchronize()` after the suspect launch, or set the environment variable `CUDA_LAUNCH_BLOCKING=1` so every launch waits. This is for debugging only; it slows the program.
5. **Run a memory checker.** `compute-sanitizer` finds out-of-bounds accesses and reports the kernel and thread.
6. **Change one thing at a time**, and rerun the verification after each change.

## Tools

| Tool | Command | Finds |
| --- | --- | --- |
| Compute Sanitizer | `compute-sanitizer ./build/02_vector_add` | Out-of-bounds and misaligned memory access in kernels |
| Race detection | `compute-sanitizer --tool racecheck ./build/07_reduction` | Data races on shared memory |
| Uninitialised memory | `compute-sanitizer --tool initcheck ./prog` | Reads of device memory that was never written |
| cuda-gdb | `cuda-gdb ./build/02_vector_add` | Step through kernel code, switch between threads |
| `printf` in a kernel | | Quick inspection; limit it to a few threads |
| `nvidia-smi` | | Leaked device memory, stuck processes |

Build with `-g -G` to get debug information for device code:

```sh
make NVCCFLAGS="-g -G -O0 -std=c++17 -Iinclude" 02_vector_add
```

Printing from a kernel is useful but floods the terminal. Restrict it:

```cpp
if (blockIdx.x == 0 && threadIdx.x < 4) printf("i=%d value=%f\n", i, x[i]);
```

## The usual mistakes

### Indexing

| Mistake | Symptom | Fix |
| --- | --- | --- |
| No bounds check | Corruption, or errors only for some sizes | `if (i < n)` |
| Grid rounded down, `n / block` | The last elements are never computed | `(n + block − 1) / block` |
| `x` and `y` swapped when flattening | Transposed or sheared output | `y * width + x` |
| Forgetting `blockIdx` in the index | Every block works on the first block's elements | `blockIdx.x * blockDim.x + threadIdx.x` |
| Index computed in `int` for huge arrays | Wrong results past 2³¹ elements | Use `size_t` or `long long` |

### Memory

| Mistake | Symptom | Fix |
| --- | --- | --- |
| Host pointer passed to a kernel | Kernel fails; reported later | Pass `d_` pointers only |
| Device pointer dereferenced on the host | Segmentation fault | Copy back first |
| Element count where bytes are needed | Partly correct output | `n * sizeof(T)` |
| `cudaMemcpy` arguments swapped | Input destroyed | Destination first |
| Reading results before the kernel has finished | Stale or partial data | Synchronise, or copy with `cudaMemcpy` |

### Concurrency

| Mistake | Symptom | Fix |
| --- | --- | --- |
| Many threads write one location | Wrong, changing results | Atomics or a reduction (lecture 07) |
| Missing `__syncthreads()` | Occasional wrong values | Barrier between write and read phases |
| Early `return` before a barrier | Undefined behaviour, possible hang | Bounds check after the barrier (lecture 06) |
| Assuming blocks run in order | Works on one GPU, fails on another | Make blocks independent |

### Launch and build

| Mistake | Symptom | Fix |
| --- | --- | --- |
| More than 1,024 threads in a block | Launch error | Smaller block |
| Kernel written for one block size, launched with another | Wrong results | Use the same constant for both |
| Timing without synchronising | Impossibly fast kernel | Lecture 05 |
| Unchecked launch | Silent failure, output unchanged | `CUDA_CHECK_LAUNCH()` |

## Reading an asynchronous error

Suppose a `cudaMemcpy` after a launch reports an error. The copy itself is probably fine. The kernel before it failed, and this was the first call to notice. Add a checked `cudaDeviceSynchronize()` right after the launch, or run with `CUDA_LAUNCH_BLOCKING=1`, and the error moves to where it belongs.

After a serious kernel error the CUDA context may be unusable, and every later call fails too. Fix the first error reported and ignore the rest until it is gone.

## When the answer is wrong and there is no error

Work through these in order:

1. Is the CPU reference itself right? Check it by hand for `n = 4`.
2. Is the difference only in the last digits of floats? That is expected (lecture 08).
3. Are the wrong elements at the end of the array? Suspect grid rounding or the bounds check.
4. Are they at block boundaries, every 256th element? Suspect halo or shared-memory indexing.
5. Do the results change between runs? Suspect a race or a missing barrier.
6. Is the output all zeros or unchanged? Suspect a failed launch or a missing copy back.

## Exercises

1. Remove the bounds check from `02_vector_add.cu`, run with `n = 1000` under `compute-sanitizer`, and read the report.
2. Run `compute-sanitizer --tool racecheck` on `06_stencil_shared` with the `__syncthreads()` removed.
3. In `04_grayscale_2d.cu`, change the flattening to `x * height + y` and describe what the verification reports.
4. Introduce each of these bugs into `02_vector_add.cu`, one at a time, and record the symptom: grid rounded down; `threadIdx.x` alone as the index; `n` instead of `bytes` in `cudaMemcpy`.
5. Step through `vector_add` in `cuda-gdb`. Set a breakpoint in the kernel and print `threadIdx` and `blockIdx`.

## Check yourself

- Why might an error be reported by `cudaMemcpy` when the fault is in a kernel?
- What does `CUDA_LAUNCH_BLOCKING=1` change, and why should it not be left on?
- Wrong values appear at every 256th element. What do you suspect?
