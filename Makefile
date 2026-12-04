UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

ifeq ($(UNAME_S),Darwin)
  CC ?= clang
else
  CC ?= gcc
endif

CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
LDFLAGS ?= -lm -lpthread
BUILD := build

ifeq ($(UNAME_M),x86_64)
  ARCH_DIR := src/x86_64
  OPT_FLAGS := -O3 -std=c11 -mavx2 -mfma -ffast-math
  ASM_FLAGS :=
else ifeq ($(UNAME_M),arm64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=native
  ASM_FLAGS := -march=armv8.2-a+dotprod
else ifeq ($(UNAME_M),aarch64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=native
  ASM_FLAGS := -march=armv8.2-a+dotprod
else
  $(error Unsupported architecture: $(UNAME_M))
endif

METAL_OBJ :=
ifeq ($(UNAME_S),Darwin)
  CFLAGS += -DAI_HAS_METAL=1
  LDFLAGS += -framework Metal -framework Foundation
  METAL_OBJ := $(BUILD)/metal_backend.o
endif

ASM_SRC := $(wildcard $(ARCH_DIR)/*.S)
REF_OPT_SRC := $(wildcard src/ref/opt_*.c)
REF_PLAIN_SRC := $(filter-out src/ref/opt_%,$(wildcard src/ref/*.c))

ASM_OBJ := $(patsubst $(ARCH_DIR)/%.S,$(BUILD)/asm_%.o,$(ASM_SRC))
REF_OPT_OBJ := $(patsubst src/ref/opt_%.c,$(BUILD)/ref_opt_%.o,$(REF_OPT_SRC))
REF_PLAIN_OBJ := $(patsubst src/ref/%.c,$(BUILD)/ref_%.o,$(REF_PLAIN_SRC))
OBJ := $(ASM_OBJ) $(REF_PLAIN_OBJ) $(REF_OPT_OBJ) $(METAL_OBJ)

.PHONY: all test bench bench-0.8b clean

all: $(BUILD)/test_dot $(BUILD)/test_kernels $(BUILD)/bench_dot $(BUILD)/bench_0_8b

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/asm_%.o: $(ARCH_DIR)/%.S src/asm_macros.h | $(BUILD)
	$(CC) $(ASM_FLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_opt_%.o: src/ref/opt_%.c src/kernels.h | $(BUILD)
	$(CC) $(OPT_FLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_%.o: src/ref/%.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -fno-tree-vectorize -c $< -o $@

$(BUILD)/metal_backend.o: src/metal/metal_backend.m src/kernels.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/test_dot: tests/test_dot.c $(OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_kernels: tests/test_kernels.c $(OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/bench_dot: bench/bench_dot.c $(OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/bench_0_8b: bench/bench_0_8b.c $(OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

test: $(BUILD)/test_dot $(BUILD)/test_kernels
	$(BUILD)/test_dot
	$(BUILD)/test_kernels

bench: $(BUILD)/bench_dot
	$(BUILD)/bench_dot

bench-0.8b: $(BUILD)/bench_0_8b
	$(BUILD)/bench_0_8b

clean:
	rm -rf $(BUILD)
