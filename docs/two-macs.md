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
| `MLXASM_SPLIT_LISTEN=<address:port>` | near, middle | Wait for the next Mac here. |
| `MLXASM_SPLIT_LAYER=<k>` | near, middle | The next Mac starts at layer k. From 2 to 39. |
| `MLXASM_SPLIT_CONNECT=<address:port>` | far, middle | Where the Mac before this one waits. |
| `MLXASM_SPLIT_FIRST=<k>` | far, middle | Load only layers k to 39, or to the layer before `MLXASM_SPLIT_LAYER`. |
| `MLXASM_SPLIT_PLAN=1` | any | Print the file ranges that the far Mac needs, and stop. |

### More than two Macs (MLXASM-6)

The Macs form a chain. A Mac in the middle has both settings: it is the far side for the Mac before it and the
near side for the Mac after it. It runs its layers, sends the same step on, and waits. The answer comes back
along the chain. The middle Mac adds the draft features of its own layers to the answer, and passes it on.

The answer goes back along the chain, and not directly from the last Mac to the controller:

- Each link is the link of two Macs, byte for byte. There is one protocol, and two Macs work exactly as before.
- The features of the middle layers must reach the controller too. Along the chain they are part of the one
  answer. A direct answer would need a second answer from the middle Mac, and the controller would have to
  join the two.
- The controller keeps one engine link, and each helper links only to its two neighbours.

The cost is one more transfer of the answer for each Mac in the middle. A step of 4 tokens sends 128 KiB on,
and gets up to 164 KiB back (the features of 4 tokens and the results of the head). At 1 Gb/s that is about
1.3 ms more for each middle Mac on each step, beside about 1 ms to send the step on. The TLS of the relays adds
about 0.1 ms for each link (`make mac-bench`). The engine prints the time of each round trip (`[SPLIT] answer:`),
so a run on three Macs shows the real number.

`make BUILD=build-m1 CPU=apple-m1` builds a program that runs on every Apple chip.

The engine itself does not encrypt and does not check the other Mac. The manager below does both for it.
Without the manager, use the engine split only on a network that you trust.

## Tests

`make test-experts` checks the cache. `tests/split_test.sh` runs both halves on one Mac and prints a checksum of
the answer. With `MID=<k>` it runs three processes: the near side, a middle and a far side. The split gives the same text as the whole model, in 4-bit and in 8-bit. Two Macs with different chips can
give a different text than one Mac does, because their GPUs round differently.

Measured with 4-bit experts on an M4 Pro (24 GB) and an M1 Pro (32 GB) over 1 Gb/s Ethernet: 23 to 31 tokens per second.

## The manager

`qwensplit/` starts the engine and finds the split by itself. One Mac serves the model, and other Macs
can lend their spare memory.

- The serving Mac runs the model alone, with the experts that do not fit in memory on disk.
- A Mac that runs the launcher offers its spare memory. The serving Mac keeps as many layers as fit in
  its own budget, and the helping Macs take the rest, the largest offer first. Only as many helpers take part
  as the model needs, because each Mac in the chain costs time on each step. If all of them together have too
  little, each gets a part in proportion to its offer, and the disk covers the rest. With one helper the split
  is the same as before MLXASM-6.
- The other Mac downloads only its own layers, and resumes a download that stopped. It gets the current
  programs from the serving Mac at every start.
- A budget leaves 30% of the memory free. Below 13% free, or when the Mac swaps, that Mac stops its part and
  offers less the next time. The serving Mac goes on alone when a helper with a part is silent for 20 seconds.
- More helpers (MLXASM-6): each join makes a new plan for all helpers that were heard from in the last 20
  seconds. Each helper downloads its part and says that it is ready. The chain starts when all of them are
  ready; until then a helper asks again every 3 seconds. A helper whose part changed is told to join again.
  A helper that the running chain does not need gets no part, and the chain goes on.
- When one Mac of a chain stops or goes silent, the whole chain ends, and the serving Mac goes on alone, as with
  two Macs. The helpers that are left join again, and get a new plan without the lost Mac.
- The answer that is being written when the split changes is lost.

### Use

The menu bar app in `app/` does the steps below from a menu: the role, the memory limit, the pairing and
the models on the disk. See [app.md](app.md) (MLXASM-4).

On the serving Mac, put the model in one folder (the default is `~/QwenSplit`):

| Path | What |
|---|---|
| `models/` | `Qwen4-35B-A3B-Q8_0-0000?-of-00003.gguf` and `dflash.gguf` |
| `q4a.bin` | the 4-bit experts |
| `dist/` | the programs for the other Mac: `qwensplit/build.sh` puts them here |
| `state/` | the key of this Mac, the paired Macs and the plans, made at the first start |

Then:

    make build/mlx-asm
    DIST=~/QwenSplit/dist qwensplit/build.sh
    ~/QwenSplit/dist/qwensplit -engine . -lan <address of this Mac>

`-data`, `-engine`, `-dist`, `-models`, `-q4` and `-state` change the paths. `-bits 8` uses the 8-bit experts,
and `-max-mib` limits the memory. The model answers on `http://127.0.0.1:18113` (chat page and OpenAI API).

At the start, the serving Mac prints the command for the other Mac (Apple chip, macOS 15 or newer):

    curl -fsSk --pinnedpubkey 'sha256//<pin>' https://<serving Mac>:18112/launcher -o qwen-share.sh && sh qwen-share.sh

The first time, both Macs show the same pairing code of six digits. If the codes are the same, approve on the
serving Mac:

    qwensplit -state <state folder> approve <code>

Ctrl-C stops the other Mac. Everything is in `~/QwenShare`.

### Pairing and encryption (MLXASM-3)

- Each Mac makes an ECDSA P-256 key at the first start, in `state/identity.pem`. The pin of a Mac is the SHA-256
  of its public key. ECDSA P-256 and not Ed25519, because the curl of macOS must check the key.
- All traffic between the Macs is TLS 1.3: the manager (join, reports, programs, model download) and the engine
  link. There is no CA. Each side checks the key of the other side.
- The helping Mac knows the serving Mac by its pin. The pin is in the curl command, and the launcher carries it to
  the program. curl checks the pin before it runs anything.
- The serving Mac knows the helping Mac only after the owner approves it. The paired pins are in `state/peers`, one
  on each line. Delete a line to forget a Mac. A Mac that is not paired gets only the launcher and the program,
  which hold no secret, and the serving Mac logs each refusal.
- The code works like Bluetooth numeric comparison. It comes from both pins and a random number of each Mac. The
  serving Mac sends the hash of its number first, and shows it only after the other number came. So a Mac in the
  middle cannot choose its keys to get the same code on both sides. Each try makes a code that the owner sees, at
  most three wait at one time, and a code is good for ten minutes.
- The engine still speaks plain TCP, and stays unchanged. The manager on each Mac carries it through TLS:
  the far engine connects to `127.0.0.1:18111` on its own Mac, that manager connects with TLS to port 18111 of the
  serving Mac, and that manager connects to its engine on a loopback port. Only the paired Mac that runs the
  next layers gets through. TLS inside the engine would need a TLS library in C, for the same result.
- In a chain, a helper in the middle also listens on port 18111 of its own address, with TLS. The serving Mac
  tells it the pin of the next helper, and tells the next helper its address and pin. Only that Mac gets
  through to the engine of the middle Mac.
- Bonjour: the serving Mac advertises `_qwensplit._tcp` with the macOS command `dns-sd`. Its name comes from its
  pin, for example `qwensplit-0a1b2c3d4e5f`, so it stays when the address changes. The helping Mac looks up that
  name before each round, and uses the address from the launcher when Bonjour does not answer.
- The shared key is gone. The pairing replaces it.

The cost: `make mac-bench` sends one engine step (128 KiB out, 4 KiB back) through both relays and TLS, and the
same step over plain loopback TCP. Both ends run on one Mac, so the number is the cost of both Macs together.

| Where | Plain | Through TLS | Added to each round trip |
|---|---|---|---|
| M4 Pro (the Mac mini) | 0.045 ms | 0.15 ms | about 0.1 ms, 2% of the 5 ms network part |
| Linux pod, 4 AMD EPYC cores | 0.1 ms | 0.45 ms | about 0.35 ms |

### The sandbox

The launcher is the only part outside the sandbox, so it stays short enough to read. Everything it downloads
runs inside: its own folder, the GPU, TCP to ports 18111 and 18112, `dns-sd` and the socket of mDNSResponder
for Bonjour, and a listener on `localhost:18111` for the engine link. macOS filters by port and not by address, so those two ports are open to any
host. TLS with the pin makes sure that only the serving Mac answers there. A helper in the middle of a chain
uses that: it listens on port 18111 of its own address for the next Mac, with no change to the sandbox
(`make mac-sandbox` checks it).

### Tests

- `cd qwensplit && go test .`: the negotiation (two Macs as before, and chains), the plan and the start of a
  chain with three helpers, the links of a chain on loopback addresses, the download, the memory guard, the pairing, the pins, the engine
  link and Bonjour (with a fake). It runs on Linux too: only `mac_darwin.go` needs macOS.
- On a Mac, with test ports 18211-18213 that the live service does not use. None loads the model. Each writes
  what macOS printed to `mac-*.txt`.
  - `make mac-bench`: the cost of TLS above.
  - `make mac-mdns`: advertise and look up with `dns-sd`. The test fixture for `dns-sd -L` is a capture of it.
  - `make mac-tls`: the curl of macOS gets the launcher and the program with the pin over TLS 1.3, and refuses
    another key.
  - `make mac-sandbox`: the launcher's sandbox, with the test ports. Inside it, Bonjour finds a Mac, its name
    resolves, the engine link can listen on localhost and on the address of the Mac, and a port that is not
    allowed stays closed. This test
    found that `dns-sd` needs the socket `/private/var/run/mDNSResponder`, and not a mach name.
  - `make mac-chain`: the engine builds, and `tests/test_split_chain.m` runs the chain of `split.h` with a
    stand-in for the model, one process for each Mac, on ports 18241-18259. Chains of 2, 3 and 4 give the
    same features, top-k, argmax and logits as one process. When the first helper of three dies, the
    controller's engine and the last helper end with code 75.
- `make mac-split-chain MODELS=<folder>` loads the model: alone, then in three processes on one Mac. The
  checksums must be the same. It links to the model files and writes only in its own folder. It needs the ports 18111 and 18114, so a live service must pause first.
- A chain on three Macs needs three real Macs with the app: one controller and two helpers, each with too
  little memory for the model alone. Check that the answer stays the same (on Macs with the same chip), that
  both helpers show in the controller's menu, and that the controller goes on alone when one helper sleeps.
- `LAN=<address> QWEN_DATA=<folder> qwensplit/rehearsal.sh`: both sides on one Mac. The answers must have the
  same checksum alone, shared, and alone again.
- `qwensplit` runs on macOS only (`mac_darwin.go` uses `syscall.Sysctl`). On Linux, also check the macOS build with
  `GOOS=darwin GOARCH=arm64 go vet ./...` (MLXASM-2).
- The rehearsal uses ports 18112 and 18113, like the live service that donald runs on the mini. Ask donald
  to pause the service first (MLXASM-2).
