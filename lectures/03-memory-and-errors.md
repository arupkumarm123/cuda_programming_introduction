# Lecture 03: Device memory, transfers and error checking

**Goal:** manage memory on both sides of the CPU-GPU boundary and never ignore an error.

**Examples:** [`src/02_vector_add.cu`](../src/02_vector_add.cu), [`src/03_unified_memory.cu`](../src/03_unified_memory.cu), [`include/common.h`](../include/common.h)

## Two separate memories

The CPU and the GPU each have their own memory. A pointer to host memory means nothing on the device, and a device pointer cannot be dereferenced on the host. Mixing them up is the most common beginner error.

A naming convention prevents most of it: prefix host pointers with `h_` and device pointers with `d_`.

## The seven steps

Every explicit-memory CUDA program has the same shape:

```cpp
float *h_a = (float *)malloc(bytes);                                // 1. host memory
float *d_a = nullptr;
CUDA_CHECK(cudaMalloc((void **)&d_a, bytes));                       // 2. device memory
CUDA_CHECK(cudaMemcpy(d_a, h_a, bytes, cudaMemcpyHostToDevice));    // 3. copy in
vector_add<<<grid, block>>>(d_a, d_b, d_c, n);                      // 4. compute
CUDA_CHECK(cudaMemcpy(h_c, d_c, bytes, cudaMemcpyDeviceToHost));    // 5. copy out
/* 6. use the result on the host */
CUDA_CHECK(cudaFree(d_a));  free(h_a);                              // 7. free both
```

| Function | Purpose |
| --- | --- |
| `cudaMalloc(&ptr, bytes)` | Allocate device memory |
| `cudaMemcpy(dst, src, bytes, kind)` | Copy between host and device |
| `cudaMemset(ptr, value, bytes)` | Fill device memory |
| `cudaFree(ptr)` | Free device memory |

The `kind` argument gives the direction: `cudaMemcpyHostToDevice`, `cudaMemcpyDeviceToHost` or `cudaMemcpyDeviceToDevice`. The argument order is destination first, like `memcpy`.

Sizes are in **bytes**. Passing `n` where `n * sizeof(float)` is needed copies a quarter of the data.

## When does the host wait?

A kernel launch is asynchronous. `cudaMemcpy` is synchronous: it waits for earlier work on the device to finish before it copies. That is why `02_vector_add.cu` needs no explicit wait between the launch and the copy back.

When there is no such copy, wait yourself with `cudaDeviceSynchronize()`.

## Error checking

CUDA runtime functions return a `cudaError_t`. Nothing forces you to look at it. An ignored failure lets the program run on with invalid pointers and produce garbage much later.

`common.h` defines a macro for it:

```cpp
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            fprintf(stderr, "CUDA error at %s:%d: %s\n  in: %s\n", __FILE__,    \
                    __LINE__, cudaGetErrorString(err_), #call);                 \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)
```

Wrap every runtime call in it.

**Kernel launches are different.** A launch has no return value. Call `cudaGetLastError()` straight after it, which `CUDA_CHECK_LAUNCH()` does. That catches launch failures such as a block size above the limit.

**Errors inside a running kernel are asynchronous.** An out-of-bounds access happens after the launch call has already returned. The error is reported by a later runtime call, often an unrelated one. To pin it to the kernel that caused it, call `cudaDeviceSynchronize()` right after the launch and check its result.

| Function | Behaviour |
| --- | --- |
| `cudaGetLastError()` | Returns the last error and resets it to `cudaSuccess` |
| `cudaPeekAtLastError()` | Returns the last error without resetting it |
| `cudaGetErrorString(err)` | Human-readable message |

## Unified memory

`cudaMallocManaged` gives one pointer that works on both sides. The runtime moves the data when it is touched.

```cpp
float *a = nullptr;
CUDA_CHECK(cudaMallocManaged((void **)&a, bytes));
for (int i = 0; i < n; ++i) a[i] = (float)i;     // touched on the CPU
vector_add<<<grid, block>>>(a, b, c, n);          // touched on the GPU
CUDA_CHECK(cudaDeviceSynchronize());              // REQUIRED before reading c on the CPU
```

There is no `cudaMemcpy`, so nothing waits for the kernel. Forgetting `cudaDeviceSynchronize()` here means the CPU reads results that are not written yet.

| | Explicit (`cudaMalloc` + `cudaMemcpy`) | Unified (`cudaMallocManaged`) |
| --- | --- | --- |
| Code | More, and repetitive | Less |
| Control over when data moves | Full | The runtime decides |
| Transfer cost | Visible in the code | Hidden; shows up as slower first access |
| Good for | Performance-sensitive code | Learning, prototypes, complex data structures |

Start with whichever is clearer for the task. Move to explicit copies when measurements show transfers are a problem.

## Common memory mistakes

| Mistake | Symptom |
| --- | --- |
| Dereferencing a device pointer on the host | Crash (segmentation fault) |
| Passing a host pointer to a kernel | Kernel error, reported later |
| Size in elements, not bytes | Partly correct output |
| Arguments of `cudaMemcpy` swapped | Input overwritten with garbage |
| `free` on device memory, or `cudaFree` on host memory | Crash or error |
| Missing `cudaFree` | Device memory leak, visible in `nvidia-smi` |

## Exercises

1. Request an impossible allocation, such as 1 TB, with `cudaMalloc` inside `CUDA_CHECK` and read the message.
2. Launch a kernel with `block(2048)` and see what `CUDA_CHECK_LAUNCH()` reports.
3. In `03_unified_memory.cu`, remove `cudaDeviceSynchronize()` and run several times with a large `n`. Does the error count change?
4. Swap the first two arguments of a `cudaMemcpy` in `02_vector_add.cu`. What does the verification step report?
5. Wrap device allocation in a small C++ class whose destructor calls `cudaFree`, so memory cannot leak.

## Check yourself

- Why does `02_vector_add.cu` need no `cudaDeviceSynchronize()`, while `03_unified_memory.cu` does?
- Why can an out-of-bounds write in a kernel be reported by a completely different function call?
