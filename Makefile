CC = gcc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
BUILD := build

ASM_SRC := $(wildcard src/x86_64/*.S)
REF_SRC := $(wildcard src/ref/*.c)
OBJ := $(patsubst src/x86_64/%.S,$(BUILD)/%.o,$(ASM_SRC)) $(patsubst src/ref/%.c,$(BUILD)/ref_%.o,$(filter-out src/ref/opt_%,$(REF_SRC))) $(patsubst src/ref/opt_%.c,$(BUILD)/ref_opt_%.o,$(filter src/ref/opt_%,$(REF_SRC)))

.PHONY: all test bench clean

all: $(BUILD)/test_dot $(BUILD)/bench_dot

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/x86_64/%.S | $(BUILD)
	$(CC) -c $< -o $@

$(BUILD)/ref_opt_%.o: src/ref/opt_%.c src/kernels.h | $(BUILD)
	$(CC) -O3 -std=c11 -mavx2 -mfma -ffast-math -Isrc -c $< -o $@

$(BUILD)/ref_%.o: src/ref/%.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -fno-tree-vectorize -c $< -o $@

$(BUILD)/test_dot: tests/test_dot.c $(OBJ)
	$(CC) $(CFLAGS) $^ -lm -o $@

$(BUILD)/bench_dot: bench/bench_dot.c $(OBJ)
	$(CC) $(CFLAGS) $^ -o $@

test: $(BUILD)/test_dot
	$(BUILD)/test_dot

bench: $(BUILD)/bench_dot
	$(BUILD)/bench_dot

clean:
	rm -rf $(BUILD)
