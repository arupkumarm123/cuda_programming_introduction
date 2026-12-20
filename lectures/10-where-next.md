# Lecture 10: Libraries, other languages and where to go next

**Goal:** know what exists above and beyond hand-written kernels, so you write your own only when you should.

This lecture has no example program. It was written in December 2026; check current documentation for versions and details.

## Use a library first

Before writing a kernel, check whether NVIDIA or the community already ships a tuned one.

| Library | Domain |
| --- | --- |
| cuBLAS | Dense linear algebra: matrix and vector operations |
| cuSOLVER | Factorisations and linear solvers |
| cuSPARSE | Sparse matrices |
| cuFFT | Fast Fourier transforms |
| cuRAND | Random number generation |
| cuDNN | Neural-network building blocks |
| Thrust | C++ parallel algorithms: sort, reduce, transform, scan |
| NPP | Image and signal processing |

The first seven are part of, or distributed alongside, the CUDA Toolkit.

### Thrust in one example

Thrust looks like the C++ standard library and runs on the GPU. The reduction of lecture 07 becomes:

```cpp
#include <thrust/device_vector.h>
#include <thrust/reduce.h>

thrust::device_vector<int> d(h_in, h_in + n);            // copies to the GPU
long long total = thrust::reduce(d.begin(), d.end(), 0LL);
```

No kernel, no launch configuration, no manual memory management. For sorting, reductions and element-wise transforms, start here.

## Three levels of GPU programming

| Level | You write | Control | Effort |
| --- | --- | --- | --- |
| Libraries | Calls to cuBLAS, Thrust, a deep-learning framework | Least | Least |
| Directives and standard parallelism | Annotated loops (OpenACC), C++ parallel algorithms | Medium | Low |
| CUDA kernels | Everything, as in this course | Full | Most |

Use the highest level that meets your needs. Drop down only for the part that measurement shows is the bottleneck.

## CUDA from other languages

| Language | Option | Style |
| --- | --- | --- |
| Python | CuPy | NumPy-compatible arrays on the GPU |
| Python | Numba | Write kernels in Python with `@cuda.jit` |
| Python | PyTorch, JAX, TensorFlow | Tensors with automatic differentiation |
| Julia | CUDA.jl | Arrays and kernels in Julia |
| Rust | Bindings to CUDA libraries, and tensor crates such as Candle and Burn with CUDA back ends | Mostly library-level |

The concepts from this course transfer directly. A Numba kernel computes `cuda.grid(1)` where you computed `blockIdx.x * blockDim.x + threadIdx.x`, and it has the same bounds check.

## Alternatives to CUDA

CUDA works only on NVIDIA hardware. Portable options exist:

| Technology | Runs on |
| --- | --- |
| OpenCL | Many vendors' GPUs and CPUs |
| SYCL | Several vendors, C++ based |
| HIP | AMD GPUs, with an API close to CUDA |
| Metal | Apple devices |
| Vulkan and WebGPU compute shaders | Many devices, including browsers |
| Kokkos, RAJA | C++ abstraction layers over several back ends |

The ideas are the same everywhere: kernels, a thread hierarchy, separate device memory, barriers. The spelling changes.

## Topics this course did not cover

Roughly in the order you are likely to need them:

| Topic | What it is for |
| --- | --- |
| Tiled algorithms with shared memory | The step from naive to competitive kernels |
| Memory access patterns and coalescing | Usually the largest single performance factor |
| Warps and divergence | How threads are actually executed, and what branches cost |
| Pinned (page-locked) host memory | Faster transfers |
| Streams and asynchronous copies | Overlapping transfers with computation |
| Occupancy and launch configuration tuning | Using the hardware fully |
| Profiling with Nsight | Finding the real bottleneck |
| Multiple GPUs | Scaling beyond one device |
| Cooperative groups | More flexible synchronisation |
| Mixed precision and tensor cores | Deep-learning performance |

## A learning path

1. **Finish the exercises**, especially the tiled matrix multiply in lecture 08.
2. **Port something of your own.** Pick a loop from your work that passes the test of lecture 01. Verify against the CPU. Measure end to end.
3. **Profile it** with Nsight Systems and fix the largest cost. It is usually transfers or memory access.
4. **Replace your kernel with a library call** where one exists, and compare.
5. **Study the hardware**: how a GPU executes threads, and why memory layout matters so much.

## Resources

- [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide): the reference for everything in this course.
- CUDA C++ Best Practices Guide, on the same documentation site: performance methodology.
- [CUDA samples](https://github.com/NVIDIA/cuda-samples): official example programs.
- *Programming Massively Parallel Processors* by Hwu, Kirk and El Hajj: the standard textbook.
- NVIDIA Deep Learning Institute: hands-on courses with cloud GPUs.
- [Thrust documentation](https://nvidia.github.io/cccl/thrust/).

## Project ideas

1. **Image filters:** blur, sharpen and edge detection on real images, with a simple file format such as PPM.
2. **Mandelbrot set:** one thread per pixel; a natural 2D kernel with uneven work per thread.
3. **N-body simulation:** every particle attracts every other; `n²` work per step.
4. **Heat diffusion on a 2D grid:** a 2D stencil applied repeatedly, with data staying on the GPU between steps.
5. **Histogram and prefix sum:** building blocks for sorting and compaction.
6. **K-means clustering:** assignment is embarrassingly parallel; the update step is a reduction.
7. **A neural-network layer:** forward pass of a fully connected layer with your matrix multiply, then with cuBLAS.

## Check yourself

- For each of these, would you write a kernel or call a library: sorting 100 million integers, a matrix product, a custom per-pixel effect?
- Which ideas from this course would carry over unchanged to OpenCL or to a Numba kernel?
