# Experts on disk, and a second Mac

This fork adds two things to the Metal engine for Qwen4-35B-A3B.

## Experts on disk

The routed experts stay in the model file. The engine reads an expert when a token needs it, and keeps the
recently used ones in memory. The rest of the model is in memory as before.

| Variable | Meaning |
|---|---|
| `MLXASM_EXPERT_CACHE_MIB` | Memory for experts, in MiB. Turns the feature on. |
| `MLXASM_TARGET_Q4=1` | Use the 4-bit experts. |
| `MLXASM_Q4_CACHE` | The file with the 4-bit experts. |
| `MLXASM_NO_ADAPT_SKIP=1` | Draft the same number of tokens every time, so that an answer can be repeated. |

## A second Mac

The layers run one after the other, so the model is cut between two layers. The near Mac runs the first layers,
the draft model and the sampling. The far Mac runs the last layers and the output head. Each verify step costs one
round trip on the network.

| Variable | Mac | Meaning |
|---|---|---|
| `MLXASM_SPLIT_LISTEN=<address:port>` | near | Wait for the far Mac here. |
| `MLXASM_SPLIT_LAYER=<k>` | near | The far Mac runs layers k to 39. From 2 to 39. |
| `MLXASM_SPLIT_CONNECT=<address:port>` | far | Where the near Mac waits. |
| `MLXASM_SPLIT_FIRST=<k>` | far | Load only layers k to 39. |
| `MLXASM_SPLIT_PLAN=1` | any | Print the file ranges that the far Mac needs, and stop. |

`make BUILD=build-m1 CPU=apple-m1` builds a program that runs on every Apple chip.

**The traffic between the two Macs is not encrypted, and the far Mac is not asked to prove who it is.** Use it only on
a network that you trust.

## Tests

`make test-experts` checks the cache. `tests/split_test.sh` runs both halves on one Mac and prints a checksum of
the answer. The split gives the same text as the whole model, in 4-bit and in 8-bit. Two Macs with different chips can
give a different text than one Mac does, because their GPUs round differently.

Measured with 4-bit experts on an M4 Pro (24 GB) and an M1 Pro (32 GB) over 1 Gb/s Ethernet: 23 to 31 tokens per second.

## The manager

`qwensplit/` starts the engine and finds the split by itself. One Mac serves the model, and a second Mac
can lend its spare memory.

- The serving Mac runs the model alone, with the experts that do not fit in memory on disk.
- A second Mac that runs the launcher offers its spare memory. The serving Mac keeps as many layers as fit in
  its own budget, and the other Mac takes the rest.
- The other Mac downloads only its own layers, and resumes a download that stopped. It gets the current
  programs from the serving Mac at every start.
- A budget leaves 30% of the memory free. Below 13% free, or when the Mac swaps, that Mac stops its part and
  offers less the next time. The serving Mac goes on alone when the other Mac is silent for 20 seconds.
- The answer that is being written when the split changes is lost.

### Use

On the serving Mac, put the model in one folder (the default is `~/QwenSplit`):

| Path | What |
|---|---|
| `models/` | `Qwen4-35B-A3B-Q8_0-0000?-of-00003.gguf` and `dflash.gguf` |
| `q4a.bin` | the 4-bit experts |
| `dist/` | the programs for the other Mac: `qwensplit/build.sh` puts them here |
| `state/` | the key and the plans, made at the first start |

Then:

    make build/mlx-asm
    DIST=~/QwenSplit/dist qwensplit/build.sh
    ~/QwenSplit/dist/qwensplit -engine . -lan <address of this Mac>

`-data`, `-engine`, `-dist`, `-models`, `-q4` and `-state` change the paths. `-bits 8` uses the 8-bit experts,
and `-max-mib` limits the memory. The model answers on `http://127.0.0.1:18113` (chat page and OpenAI API).

On the other Mac (Apple chip, macOS 15 or newer):

    curl -fsS "http://<serving Mac>:18112/launcher?key=<key>" -o qwen-share.sh
    sh qwen-share.sh

The key is in `state/key`. Ctrl-C stops it. Everything is in `~/QwenShare`.

### The sandbox

The launcher is the only part outside the sandbox, so it stays short enough to read. Everything it downloads
runs inside: its own folder, the GPU, and TCP to ports 18111 and 18112. macOS filters by port and not by
address, so those two ports are open to any host.

### Tests

- `cd qwensplit && go test .`: the negotiation, the download, the key, the memory guard.
- `LAN=<address> QWEN_DATA=<folder> qwensplit/rehearsal.sh`: both sides on one Mac. The answers must have the
  same checksum alone, shared, and alone again.
- `qwensplit` builds for macOS only (`mac.go` uses `syscall.Sysctl`). On Linux, check it with
  `GOOS=darwin GOARCH=arm64 go vet ./...` (MLXASM-2).
- The rehearsal uses ports 18112 and 18113, like the live service that donald runs on the mini. Ask donald
  to pause the service first (MLXASM-2).
