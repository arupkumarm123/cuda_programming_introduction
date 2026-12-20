# CPU logic check

`cpu_check.sh` lets you check the logic of every example on a machine that has no NVIDIA GPU. It needs only `g++` with C++20 support.

```sh
make cpu-check
```

## What it does

1. Rewrites each launch line `kernel<<<grid, block>>>(args);` into `cpu_launch(grid, block, [&]{ kernel(args); });`, because the `<<< >>>` syntax is not valid C++.
2. Compiles the result with `g++` against `cuda_cpu_shim.h`.
3. Runs each example with a small problem size. Each example compares its output with a CPU reference and exits non-zero on a mismatch.

Inside the shim, the threads of one block run as real CPU threads, one block at a time. `__syncthreads()` is a `std::barrier`, and `__shared__` becomes `static`.

## What it is good for

- Catching indexing mistakes, off-by-one errors and missing bounds checks.
- Checking that barrier-based algorithms (the stencil and the tree reduction) are logically correct.
- Reading and stepping through kernel code with an ordinary debugger.

## What it cannot tell you

- **Whether the code compiles with `nvcc`.** The shim accepts a subset of the API with simplified signatures.
- **Anything about performance.** The timings it prints are meaningless: creating a CPU thread per GPU thread is extremely slow.
- **GPU-only failures:** invalid device pointers, out-of-memory, launch configuration limits, asynchronous errors.
- **Real race behaviour.** Blocks run one after another here, so races between blocks never show. The racy sum in example 07 usually prints the right answer on the shim and the wrong one on a GPU.
- **Device properties.** The values printed by example 01 are placeholders.

## Rules the examples follow so the rewrite works

- Each kernel launch is on one line.
- The grid and block sizes are passed as variables named in the launch, not as expressions containing `>`.

Run on a real GPU before trusting any result.
