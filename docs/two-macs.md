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
