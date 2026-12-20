# Lecture 05: Measuring performance

**Goal:** time GPU code correctly and understand where the time goes.

**Example:** [`src/05_timing_saxpy.cu`](../src/05_timing_saxpy.cu)

This lecture gives no speedup figures. They depend entirely on your GPU, your CPU and the problem size. Run the example and read your own numbers.

## The classic timing mistake

```cpp
auto t0 = now();
saxpy<<<grid, block>>>(a, d_x, d_y, n);
auto t1 = now();     // WRONG: measures only the time to SUBMIT the kernel
```

A launch returns immediately. This measures microseconds whatever the kernel does. Always make the host wait before stopping the clock.

## Three rules

1. **Synchronise before reading the clock**, with `cudaDeviceSynchronize()` or CUDA events.
2. **Warm up first.** The first kernel launch in a process pays one-off start-up costs. Run the kernel once, untimed, then measure.
3. **Repeat.** Take several measurements and report the median or the minimum. Other processes and the operating system add noise.

## CUDA events

Events are timestamps recorded on the GPU's own timeline:

```cpp
cudaEvent_t start, stop;
CUDA_CHECK(cudaEventCreate(&start));
CUDA_CHECK(cudaEventCreate(&stop));

CUDA_CHECK(cudaEventRecord(start));
saxpy<<<grid, block>>>(a, d_x, d_y, n);
CUDA_CHECK(cudaEventRecord(stop));
CUDA_CHECK(cudaEventSynchronize(stop));                  // wait until `stop` has happened

float ms = 0.0f;
CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));      // milliseconds
```

Use events for kernel time. Use a host clock such as `std::chrono::steady_clock` around a whole section, including copies, for end-to-end time.

## What to measure

The example prints three numbers:

| Measurement | Includes |
| --- | --- |
| CPU, one thread | The plain loop on the host |
| GPU kernel only | Just the computation on the device |
| GPU including transfers | Copy in, compute, copy out |

Only the third is a fair comparison with the CPU for a one-off computation, because the data has to get to the GPU and back.

## Transfers often dominate

SAXPY does one multiply and one add per element. That is very little work compared with moving the element across the bus to the GPU and back. Expect the example to report that transfers take most of the end-to-end time, and expect the end-to-end GPU time to be unimpressive next to the CPU.

This is the most important practical lesson in the course:

- **Keep data on the GPU.** If you run ten kernels in a row, copy in once and copy out once.
- **Do enough work per byte transferred.** Matrix multiplication (lecture 08) does far more arithmetic per element than SAXPY, so the transfer matters much less.
- **Small problems do not pay.** Try `./build/05_timing_saxpy 1000`.

## A fair CPU baseline

The example's baseline is a single-threaded loop. A real comparison should use an optimised CPU version: compiler optimisation on, several threads, and a tuned library where one exists. Comparing a GPU with a deliberately weak CPU baseline produces impressive and meaningless numbers.

## First things that affect kernel speed

These are starting points, not rules. Measure each change.

| Factor | What to know |
| --- | --- |
| Memory access pattern | Neighbouring threads reading neighbouring elements is the fast case. Scattered access is much slower. |
| Data layout | A separate array per field (`x[]`, `y[]`, `z[]`) usually suits GPUs better than an array of structs. |
| Block size | Try 128, 256, 512 and 1,024. The difference is often small, and sometimes not. |
| Branches | Threads that take different branches cannot all proceed together. Heavy divergence costs time. |
| `float` or `double` | Double precision is slower on many GPUs and uses twice the memory. Use it when you need it. |
| Problem size | Throughput per element usually improves as the problem grows, until memory runs out. |

## Tools

| Tool | Use |
| --- | --- |
| `nvidia-smi` | Is the GPU busy? How much memory is in use? |
| Nsight Systems | Timeline of CPU and GPU activity; finds idle gaps and transfer cost |
| Nsight Compute | Detailed per-kernel analysis |

For the next steps in optimisation, read the Performance Guidelines chapter of the [CUDA C++ Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide) and the CUDA C++ Best Practices Guide.

## Exercises

1. Run the example with `n` = 10³, 10⁵, 10⁷ and 10⁸. Tabulate the three times. At what size does the kernel beat the CPU? At what size, if any, does the end-to-end time beat it?
2. Remove the warm-up launch and compare the first measurement.
3. Wrap the timed section in a loop of 20 runs and print the minimum, median and maximum.
4. Time the wrong way, without synchronising, and compare with the event-based number.
5. Try block sizes 64, 128, 256, 512 and 1,024 and record kernel time.
6. Change the kernel to apply SAXPY 100 times in a loop per element, with one transfer each way. How does the transfer share change?

## Check yourself

- Why does timing a bare kernel launch with a host clock give a meaningless number?
- Why is "GPU kernel only" the wrong number to compare with the CPU for a one-off computation?
