#!/usr/bin/env bash
# Checks the logic of every example on a machine WITHOUT an NVIDIA GPU.
#
# It rewrites the CUDA launch syntax into a plain function call, compiles each
# example with g++ against tools/cuda_cpu_shim.h, and runs it with small sizes.
# Every example verifies its own result and exits non-zero on a mismatch.
#
# This is not a substitute for running on a GPU. See tools/README.md.
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
out="$root/build/cpu_check"
mkdir -p "$out"

# name:arguments  (small sizes, because every GPU thread becomes a CPU thread)
runs=(
  "01_hello:"
  "02_vector_add:5000"
  "03_unified_memory:5000"
  "04_grayscale_2d:64"
  "05_timing_saxpy:5000"
  "06_stencil_shared:5000"
  "07_reduction:5000"
  "08_matmul:40"
)

failed=0
for entry in "${runs[@]}"; do
  name="${entry%%:*}"
  args="${entry#*:}"
  src="$root/src/$name.cu"
  gen="$out/$name.cpp"
  # kernel<<<grid, block>>>(args);  ->  cpu_launch(grid, block, [&]{ kernel(args); });
  sed -E 's/([A-Za-z_][A-Za-z0-9_]*)<<<([^>]*)>>>\((.*)\);/cpu_launch(\2, [\&]{ \1(\3); });/' "$src" > "$gen"
  if grep -q '<<<' "$gen"; then
    echo "FAIL $name: a launch line was not rewritten (keep each launch on one line)"; failed=1; continue
  fi
  if ! g++ -std=c++20 -O1 -Wall -Wextra -pthread -DCUDA_CPU_SHIM -I"$root/include" -I"$root/src" -o "$out/$name" "$gen"; then
    echo "FAIL $name: did not compile"; failed=1; continue
  fi
  echo "=== $name $args"
  # shellcheck disable=SC2086
  if ! "$out/$name" $args; then
    echo "FAIL $name: wrong result"; failed=1
  fi
done

if [ "$failed" -ne 0 ]; then
  echo "cpu_check: FAILED"; exit 1
fi
echo "cpu_check: all examples passed on the CPU shim"
