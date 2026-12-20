# Lecture 01: Why GPUs, and getting set up

**Goal:** understand what kind of work a GPU is good at, and get a working toolchain.

## CPU and GPU are built for different jobs

| | CPU | GPU |
| --- | --- | --- |
| Cores | A few to a few dozen, each powerful | Thousands of simple ones |
| Designed for | Low latency on one task at a time | High throughput on many identical tasks |
| Good at | Branching logic, irregular data, operating systems | The same arithmetic applied to millions of elements |
| Memory | Large, shared with the whole system | Smaller, its own, very high bandwidth |

A CPU is a few experts. A GPU is a very large team that can each follow one simple instruction. If your problem is "do this same thing to every element", the team wins. If it is "follow this long chain of decisions", the experts win.

## What makes a problem suit a GPU

- **Data parallelism:** the same operation on many elements, with each result independent of the others.
- **Enough work:** millions of elements, or heavy arithmetic per element. Small problems finish faster on the CPU than the time it takes to send them to the GPU.
- **Regular memory access:** arrays and grids, not pointer-chasing structures.

Typical fits: linear algebra, image and video processing, physical simulation, neural networks. Typical misfits: parsers, databases with complex transactions, anything dominated by I/O.

## The programming model in one paragraph

Your program still starts on the CPU, called the **host**. The GPU, called the **device**, is a co-processor with its own memory. The host allocates device memory, copies data to it, launches a function called a **kernel** that runs on thousands of GPU threads at once, and copies the results back. CUDA is NVIDIA's platform for doing this from C++.

## Amdahl's law

If a fraction `p` of a program's run time can be parallelised and that part is made `s` times faster, the whole program speeds up by

```
speedup = 1 / ((1 − p) + p / s)
```

If 90% of the time is in the parallel part, the best possible speedup is 10 times, however fast the GPU is. Profile before you port: find where the time actually goes.

## What you need

| Requirement | Check |
| --- | --- |
| An NVIDIA GPU | `nvidia-smi` lists it |
| The NVIDIA driver | `nvidia-smi` prints a driver version |
| The CUDA Toolkit | `nvcc --version` prints a version |
| A C++ compiler | `g++ --version` on Linux; Visual Studio on Windows |

Install the toolkit from NVIDIA's [CUDA downloads page](https://developer.nvidia.com/cuda-downloads) and follow the [installation guide](https://docs.nvidia.com/cuda/) for your operating system. The driver and toolkit versions must be compatible; the guide has the table.

CUDA runs only on NVIDIA GPUs. Apple Silicon Macs and machines with only AMD or Intel graphics cannot run these examples natively.

## No NVIDIA GPU?

1. **A cloud notebook with a GPU runtime**, such as Google Colab. Check that `!nvidia-smi` and `!nvcc --version` work, upload the files, and build with `!make`.
2. **A cloud GPU instance** from any major provider, rented by the hour.
3. **The CPU logic check in this repository:** `make cpu-check`. It runs each example's logic on the CPU with a small shim. It is for understanding and checking correctness only. See [tools/README.md](../tools/README.md).

## Build and run

```sh
make                 # builds every example into build/
./build/01_hello
make run             # builds and runs all of them
```

Under the hood each example is compiled with a command like:

```sh
nvcc -O2 -std=c++17 -Iinclude -o build/02_vector_add src/02_vector_add.cu
```

`nvcc` is a driver. It splits a `.cu` file into host code, which it hands to your normal C++ compiler, and device code, which it compiles for the GPU.

## Useful commands

| Command | Shows |
| --- | --- |
| `nvidia-smi` | GPUs, memory in use, running processes, temperature |
| `nvidia-smi -l 1` | The same, refreshed every second |
| `nvcc --version` | Toolkit version |

## Exercises

1. Run `nvidia-smi` and note your GPU model, its memory and the driver version.
2. A program spends 70% of its time in a loop that a GPU makes 50 times faster. What is the overall speedup? What if the loop were 95% of the time?
3. List three tasks from your own work. For each, say whether it is data-parallel and why.

## Check yourself

- Why can a small problem run slower on a GPU than on a CPU?
- What do "host" and "device" mean?
