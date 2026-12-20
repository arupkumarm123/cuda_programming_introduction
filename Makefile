# Build the examples with the NVIDIA CUDA compiler.
#   make              build everything into build/
#   make 02_vector_add
#   make run          build and run every example
#   make cpu-check    check the logic with g++ on a machine without a GPU
#   make clean

NVCC      ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17 -Iinclude
BUILD     := build

SOURCES  := $(sort $(wildcard src/*.cu))
EXAMPLES := $(patsubst src/%.cu,%,$(SOURCES))
BINARIES := $(addprefix $(BUILD)/,$(EXAMPLES))

.PHONY: all run cpu-check clean $(EXAMPLES)

all: $(BINARIES)

$(EXAMPLES): %: $(BUILD)/%

$(BUILD)/%: src/%.cu include/common.h
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) -o $@ $<

run: all
	@for b in $(BINARIES); do echo "=== $$b"; $$b || exit 1; done

cpu-check:
	bash tools/cpu_check.sh

clean:
	rm -rf $(BUILD)
