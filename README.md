# Introduction to CUDA programming

A ten-lecture first course in GPU programming with NVIDIA CUDA and C++. It goes from "what is a GPU good for" to writing, verifying, timing and debugging your own kernels. Each lecture has notes with exercises, and most have a complete example program that checks its own result against the CPU.

## Status of the code: read this first

**The examples have not been compiled with `nvcc` or run on a GPU.** They were written in an environment with no NVIDIA hardware.

What was checked: the logic of all eight examples, using `g++` and a small CPU stand-in for the CUDA constructs the course uses (`make cpu-check`). Every example's output matched its CPU reference there, including the two that rely on `__syncthreads()`.

What that does not prove: that every line compiles under `nvcc`, or anything about performance. If an example fails to build or run on your GPU, treat it as a bug in this repository. [tools/README.md](tools/README.md) describes the check and its limits.

## Prerequisites

- C or C++ at the level of pointers, arrays, `malloc` and functions.
- Comfort with a terminal and `make`.
- No parallel programming experience is assumed.

## Setup

You need an NVIDIA GPU, its driver, the CUDA Toolkit and a C++ compiler. [Lecture 01](lectures/01-why-gpus-and-setup.md) has the details and the options if you have no NVIDIA GPU.

```sh
nvidia-smi        # is the GPU visible?
nvcc --version    # is the toolkit installed?

make              # build every example into build/
./build/02_vector_add
make run          # build and run all of them
make cpu-check    # logic check with g++, no GPU needed
```

Most examples take an optional problem size: `./build/02_vector_add 5000000`.

## Syllabus

| # | Lecture | Example | Main ideas |
| --- | --- | --- | --- |
| 01 | [Why GPUs, and getting set up](lectures/01-why-gpus-and-setup.md) | none | CPU and GPU, host and device, Amdahl's law, toolchain |
| 02 | [Kernels, threads, blocks and grids](lectures/02-first-kernel.md) | `01_hello`, `02_vector_add` | `__global__`, launch syntax, the global index, bounds checks |
| 03 | [Device memory, transfers and error checking](lectures/03-memory-and-errors.md) | `02_vector_add`, `03_unified_memory` | `cudaMalloc`, `cudaMemcpy`, checking every call, unified memory |
| 04 | [Two-dimensional grids](lectures/04-2d-grids.md) | `04_grayscale_2d` | `dim3`, 2D indices, row-major flattening |
| 05 | [Measuring performance](lectures/05-measuring-performance.md) | `05_timing_saxpy` | Synchronise, warm up, events, the cost of transfers |
| 06 | [Shared memory and synchronisation](lectures/06-shared-memory.md) | `06_stencil_shared` | `__shared__`, `__syncthreads()`, halos |
| 07 | [Race conditions, atomics and reductions](lectures/07-reductions-and-races.md) | `07_reduction` | Data races, `atomicAdd`, tree reduction |
| 08 | [Matrix multiplication](lectures/08-matrix-multiplication.md) | `08_matmul` | Putting it together; float comparison; why tiling |
| 09 | [Debugging and common mistakes](lectures/09-debugging.md) | none | A method, the tools, tables of typical bugs |
| 10 | [Libraries, other languages and where next](lectures/10-where-next.md) | none | cuBLAS, Thrust, Python, portable alternatives, projects |

## Suggested pace

| Week | Lectures | Focus |
| --- | --- | --- |
| 1 | 01 to 03 | Get the toolchain working; write and verify 1D kernels |
| 2 | 04 to 05 | 2D kernels; measure honestly |
| 3 | 06 to 07 | Cooperation inside a block; races |
| 4 | 08 to 10 | Matrix multiply, debugging practice, a small project |

## Conventions in the code

- Host pointers start with `h_`, device pointers with `d_`.
- Every CUDA runtime call is wrapped in `CUDA_CHECK`. Every launch is followed by `CUDA_CHECK_LAUNCH()`.
- Every example computes a CPU reference, compares, prints an error count, and exits non-zero on a mismatch.
- Each kernel launch is on one line with named `grid` and `block` variables.

## Repository layout

```
Makefile
include/common.h           error-checking macros and small helpers
src/*.cu                   one example program per topic
lectures/*.md              lecture notes with exercises
tools/cpu_check.sh         logic check without a GPU
tools/cuda_cpu_shim.h      CPU stand-in used by the check
```

## Sources

The API descriptions follow NVIDIA's [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide). The 1D stencil in lecture 06 follows the well-known example from NVIDIA's introductory CUDA training material.
