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
PORTABLE ?= 0

# CPU=apple-m1 builds for every Apple chip, for the other Mac
CPU ?= native
ifeq ($(PORTABLE),1)
  ARCH_DIR :=
  OPT_FLAGS := -O3 -std=c11 -ffast-math
  ASM_FLAGS :=
  CFLAGS += -DAI_PORTABLE=1
else ifeq ($(UNAME_M),x86_64)
  ARCH_DIR := src/x86_64
  OPT_FLAGS := -O3 -std=c11 -mavx2 -mfma -mf16c -ffast-math
  ASM_FLAGS :=
else ifeq ($(UNAME_M),arm64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=$(CPU)
  ASM_FLAGS := -march=armv8.2-a+dotprod+fp16
else ifeq ($(UNAME_M),aarch64)
  ARCH_DIR := src/aarch64
  OPT_FLAGS := -O3 -std=c11 -ffast-math -mcpu=$(CPU)
  ASM_FLAGS := -march=armv8.2-a+dotprod+fp16
else
  ARCH_DIR :=
  OPT_FLAGS := -O3 -std=c11 -ffast-math
  ASM_FLAGS :=
  CFLAGS += -DAI_PORTABLE=1
endif

METAL_OBJ :=
METAL_MODEL_OBJ :=
ifeq ($(UNAME_S),Darwin)
  CFLAGS += -DAI_HAS_METAL=1
  LDFLAGS += -framework Metal -framework Foundation
  METAL_OBJ := $(BUILD)/metal_backend.o
  METAL_MODEL_OBJ := $(BUILD)/metal_model.o $(BUILD)/qwen4_metal.o $(BUILD)/server.o
endif

ifneq ($(ARCH_DIR),)
  ASM_SRC := $(wildcard $(ARCH_DIR)/*.S)
  ASM_OBJ := $(patsubst $(ARCH_DIR)/%.S,$(BUILD)/asm_%.o,$(ASM_SRC))
else
  ASM_SRC :=
  ASM_OBJ :=
endif
REF_OPT_SRC := $(wildcard src/ref/opt_*.c)
REF_PLAIN_SRC := $(filter-out src/ref/opt_%,$(wildcard src/ref/*.c))

REF_OPT_OBJ := $(patsubst src/ref/opt_%.c,$(BUILD)/ref_opt_%.o,$(REF_OPT_SRC))
REF_PLAIN_OBJ := $(patsubst src/ref/%.c,$(BUILD)/ref_%.o,$(REF_PLAIN_SRC))
KERNEL_OBJ := $(ASM_OBJ) $(BUILD)/cpu_dispatch.o $(REF_PLAIN_OBJ) $(REF_OPT_OBJ) $(METAL_OBJ)
MODEL_OBJ := $(BUILD)/gguf.o $(BUILD)/tokenizer.o $(BUILD)/model.o $(METAL_MODEL_OBJ)

.PHONY: all test bench bench-0.8b clean mac-bench mac-mdns mac-tls mac-sandbox mac-chain mac-split-chain test-split-chain mac-app mac-app-zip mac-signed mac-screens mac-smoke mac-rehearsal

all: $(BUILD)/mlx-asm $(BUILD)/test_dot $(BUILD)/test_kernels $(BUILD)/bench_dot $(BUILD)/bench_0_8b

$(BUILD):
	mkdir -p $(BUILD)

ifneq ($(ARCH_DIR),)
$(BUILD)/asm_%.o: $(ARCH_DIR)/%.S src/asm_macros.h | $(BUILD)
	$(CC) $(ASM_FLAGS) -Isrc -c $< -o $@
endif

$(BUILD)/cpu_dispatch.o: src/cpu_dispatch.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_opt_%.o: src/ref/opt_%.c src/kernels.h | $(BUILD)
	$(CC) $(OPT_FLAGS) -Isrc -c $< -o $@

$(BUILD)/ref_%.o: src/ref/%.c src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -fno-tree-vectorize -c $< -o $@

$(BUILD)/metal_backend.o: src/metal/metal_backend.m src/kernels.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/metal_model.o: src/metal/metal_model.m src/model.h src/kernels.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/qwen4_metal.o: src/metal/qwen4_metal.m src/metal/expert_cache.h src/metal/split.h src/qwen4.h src/gguf.h src/kernels.h src/tokenizer.h | $(BUILD)
	$(CC) -O2 -fobjc-arc -DAI_HAS_METAL=1 -Isrc -c $< -o $@

$(BUILD)/server.o: src/server.c src/qwen4.h src/web_ui.h | $(BUILD)
	$(CC) $(CFLAGS) -Wno-overlength-strings -Isrc -c $< -o $@

$(BUILD)/gguf.o: src/gguf.c src/gguf.h src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/tokenizer.o: src/tokenizer.c src/tokenizer.h src/gguf.h src/unicode_tables.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/model.o: src/model.c src/model.h src/gguf.h src/kernels.h | $(BUILD)
	$(CC) $(CFLAGS) -Isrc -c $< -o $@

$(BUILD)/mlx-asm: src/main.c $(KERNEL_OBJ) $(MODEL_OBJ)
	$(CC) $(CFLAGS) -Isrc $^ $(LDFLAGS) -o $@

$(BUILD)/test_dot: tests/test_dot.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/test_kernels: tests/test_kernels.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/bench_dot: bench/bench_dot.c $(KERNEL_OBJ)
	$(CC) $(CFLAGS) $^ $(LDFLAGS) -o $@

$(BUILD)/bench_0_8b: bench/bench_0_8b.c $(KERNEL_OBJ)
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

$(BUILD)/test_expert_cache: tests/test_expert_cache.m src/metal/expert_cache.h | $(BUILD)
	$(CC) -O2 -Wall -Wextra -fobjc-arc tests/test_expert_cache.m -framework Metal -framework Foundation -o $@

test-experts: $(BUILD)/test_expert_cache
	$(BUILD)/test_expert_cache

# The chain of Macs in split.h, with a stand-in for the model: one process for each Mac (MLXASM-6).
$(BUILD)/test_split_chain: tests/test_split_chain.m src/metal/split.h | $(BUILD)
	$(CC) -O2 -Wall -Wextra -fobjc-arc tests/test_split_chain.m -framework Metal -framework Foundation -o $@

test-split-chain: $(BUILD)/test_split_chain
	$(BUILD)/test_split_chain

# The manager on a real Mac (MLXASM-3), on test ports 18211-18213 and not those of the live service.
# Each writes what macOS printed to mac-*.txt in this folder. None loads the model.
GO ?= PATH="$$PATH:/opt/homebrew/bin:/usr/local/go/bin:/usr/local/bin" go
MACNET = cd qwensplit && QWEN_MAC_NET=1 $(GO) test -count=1 -v

mac-bench:
	@set -o pipefail; cd qwensplit && $(GO) test -run '^$$' -bench RoundTrip -benchtime 3000x -count 3 . 2>&1 | tee ../mac-bench.txt

mac-mdns:
	@set -o pipefail; $(MACNET) -run '^TestBonjour' . 2>&1 | tee ../mac-mdns.txt

mac-tls:
	@set -o pipefail; $(MACNET) -run '^TestCurlChecksThePin$$' . 2>&1 | tee ../mac-tls-test.txt

mac-sandbox:
	@set -o pipefail; $(MACNET) -run '^TestSandboxAllowsWhatTheWorkerNeeds$$' . 2>&1 | tee ../mac-sandbox-test.txt

# The engine builds, and the chain of split.h passes with the stand-in on ports 18241-18259. No model.
mac-chain:
	@set -o pipefail; ( $(MAKE) $(BUILD)/mlx-asm && $(MAKE) test-split-chain ) 2>&1 | tee mac-chain.txt

# The menu bar app (MLXASM-4, docs/app.md). mac-app builds it with the engine and checks the bundle.
# mac-screens draws the menu from fixed states into screen-*.png. mac-smoke runs a controller with a
# stand-in engine on the test ports. None loads the model.
MACPATH = PATH="$$PATH:/opt/homebrew/bin:/usr/local/go/bin:/usr/local/bin"

mac-app:
	@set -o pipefail; ( $(MACPATH) OUT=build/app app/build.sh && \
	  codesign --verify --deep --strict --verbose=2 build/app/QwenSplit.app && \
	  file build/app/QwenSplit.app/Contents/MacOS/QwenSplit build/app/QwenSplit.app/Contents/Resources/qwensplit \
	    build/app/QwenSplit.app/Contents/Resources/mlx-asm/build/mlx-asm && \
	  find build/app/QwenSplit.app -type f | sort ) 2>&1 | tee mac-app.txt

# mac-app, then a zip of the app for the owner's own Macs: make mac-app-zip ZIP=<folder>. The folder
# holds only QwenSplit.zip afterwards. The app is not for publication (docs/app.md).
mac-app-zip: mac-app
	@test -n "$(ZIP)" || { echo "give ZIP=<folder>"; exit 1; }
	@set -o pipefail; ( mkdir -p "$(ZIP)" && find "$(ZIP)" -mindepth 1 -delete && \
	  ditto -c -k --keepParent build/app/QwenSplit.app "$(ZIP)/QwenSplit.zip" && \
	  ls -l "$(ZIP)" && git rev-parse HEAD ) 2>&1 | tee mac-app-zip.txt

# What macOS says about an app that app/sign.sh signed: make mac-signed SIGNED=<zip>. The quarantine flag
# makes it a download, as on another Mac. KEEP=<folder> puts the zip there when all the checks pass.
mac-signed:
	@test -f "$(SIGNED)" || { echo "give SIGNED=<zip of app/sign.sh>"; exit 1; }
	@set -o pipefail; ( set -e; rm -rf build/signed; mkdir -p build/signed; ditto -x -k "$(SIGNED)" build/signed; \
	  xattr -w com.apple.quarantine "0081;00000000;Safari;" build/signed/QwenSplit.app; \
	  codesign --verify --deep --strict --verbose=2 build/signed/QwenSplit.app; \
	  xcrun stapler validate build/signed/QwenSplit.app; \
	  spctl -a -vv build/signed/QwenSplit.app 2>&1 | tee build/signed/spctl.txt; \
	  grep -q "source=Notarized Developer ID" build/signed/spctl.txt; \
	  build/signed/QwenSplit.app/Contents/Resources/qwensplit -data build/signed/data -share build/signed/share status >/dev/null; \
	  if [ -n "$(KEEP)" ]; then mkdir -p "$(KEEP)"; cp "$(SIGNED)" "$(KEEP)/QwenSplit.zip"; ls -l "$(KEEP)"; fi; \
	  echo "macOS accepts the app" ) 2>&1 | tee mac-signed.txt

mac-screens:
	@set -o pipefail; ( $(MACPATH) OUT=build/snap NO_ENGINE=1 app/build.sh && \
	  rm -f screen-*.png && build/snap/QwenSplit.app/Contents/MacOS/QwenSplit --snapshot . ) 2>&1 | tee mac-screens.txt

mac-smoke:
	@set -o pipefail; $(MACPATH) qwensplit/smoke.sh 2>&1 | tee mac-smoke.txt

# rehearsal.sh with the real model, in its own data folder: make mac-rehearsal MODELS=<folder with the
# model files> [LAN=<address>] [APP=<QwenSplit.app>, to run the programs of that app]. It needs
# ports 18111-18113 free, so a live service must pause first.
mac-rehearsal:
	@set -o pipefail; $(MACPATH) MODELS="$(MODELS)" LAN="$(LAN)" APP="$(APP)" zsh qwensplit/mac-rehearsal.sh 2>&1 | tee mac-rehearsal.txt

# Three engines on this Mac with the real model (MLXASM-6): the model alone, then layers 0-12, 13-26 and
# 27-39 in three processes. The two checksums must be the same. make mac-split-chain MODELS=<folder with
# the model files>; nothing is written there. It loads the model, and needs the ports 18111 and 18114 free.
mac-split-chain:
	@set -o pipefail; ( $(MAKE) $(BUILD)/mlx-asm && MODELS="$(MODELS)" zsh tests/mac-split-chain.sh ) 2>&1 | tee mac-split-chain.txt

# The logs of the last rehearsal, for when it failed.
mac-rehearsal-logs:
	@cp /Volumes/Projects/tmp/mlx-asm-rehearsal/mini.log mac-rehearsal-mini.txt; cp /Volumes/Projects/tmp/mlx-asm-rehearsal/far.log mac-rehearsal-far.txt
