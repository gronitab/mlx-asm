# The menu bar app

`app/` is a small menu bar app for macOS 15 or newer (MLXASM-4). It is a thin UI over `qwensplit`: it runs the
`qwensplit` and the engine that are inside the app, and it reads `qwensplit status`. All the logic stays in Go,
where the tests run on Linux too.

## What it does

- **Role**: Controller, Helper or Off. One Mac is the controller: it has the model, the chat page and the API.
  The other Macs are helpers: they lend memory. Off stops the model on this Mac. The app remembers the role and
  starts it again when the app starts.
- **Memory limit**: one limit for each Mac, in GB. Automatic means what `qwensplit` computes from the free
  memory (it keeps 30% free). A change starts the role again with the new limit. The controller gets
  `-max-mib`, a helper gets `QWEN_MAX_MIB`.
- **Controller**: Open chat (`http://127.0.0.1:18113`). Copy helper command copies the `curl` line for a helper.
  A code that waits shows with Approve. The paired Macs show with Forget. Each helper of the chain that runs
  shows with its chip, its memory and its layers, in the order of the chain (MLXASM-6).
- **Helper**: paste the command from the controller once, and click Connect. `qwensplit connect` checks the key
  of the controller, as `curl` does, and keeps the launcher in `~/QwenShare/qwen-share.sh`. The app starts that
  launcher, so the helper still runs in the sandbox, with the programs of the controller. While the helper waits
  for approval, its menu shows the pairing code. The two codes must be the same.
- **Models on this Mac**: each model with the disk space it takes, and Remove with a confirmation. A model in
  use shows In use and has no Remove. A model is in use while an engine has it loaded, and while the role that
  owns it runs: the controller serves its files to helpers, and a helper downloads into its part. The list has the 8-bit model with the draft model,
  the 4-bit experts (`q4a.bin`), and the part of the model that a helper downloaded. A helper's part is sparse,
  so the app shows the blocks on the disk and not the file sizes.
- **Show log**: the output of `qwensplit` is in `~/Library/Logs/QwenSplit.log`.

To remove the 4-bit experts from a Mac, set the role to Off, open the menu, and click Remove next to
"4-bit experts". Without the app:

    qwensplit remove q4

## How the app talks to qwensplit

One mechanism: the app runs `qwensplit` commands and reads their output. There is no new port.

| Command | What |
|---|---|
| `qwensplit status` | JSON: this Mac, the live state of the controller and of the helper, the pending codes, the paired Macs, the models |
| `qwensplit approve <code>` | pair the Mac that shows this code |
| `qwensplit forget <pin>` | unpair a Mac |
| `qwensplit remove base\|q4\|helper` | delete a model that is not in use |
| `qwensplit connect '<command>'` | keep the launcher of the controller in the `-share` folder |

`-data` (default `~/QwenSplit`) and `-share` (default `~/QwenShare`) name the two folders.

- A running `qwensplit` holds an exclusive `flock` on `<state>/run.lock`, and writes what it does to
  `<state>/live.json`. `status` uses `live.json` only while the lock is held, so a crash never shows as running.
  The lock also stops a second `qwensplit` on the same folder.
- The engine inherits a shared `flock` on each model file that it reads: the 8-bit files always, and `q4a.bin`
  in a 4-bit run. The lock lives as long as the engine, also when `qwensplit` dies first. `remove` takes an
  exclusive lock on each file, and holds it while it deletes, so it cannot delete a file that an engine reads.
  `remove` also refuses while the run lock of the role that owns the model is held.
- `qwensplit` ends its engine on SIGTERM, SIGINT and SIGHUP before it exits. The app stops a role with SIGTERM.
- Without `-lan`, the controller takes the first private IPv4 address of this Mac. Without `-bits`, it uses
  the 4-bit experts when `q4a.bin` is there, and the 8-bit experts when it is not.

## Build

    app/build.sh

On a Mac this builds the app, `qwensplit` and the engine (for any Apple chip) into `build/app/QwenSplit.app`, and
signs it ad hoc. Signing for other Macs: see Sign and notarise below. `swift build` in `app/` checks the Swift code alone.

In a Linux pod, `. /opt/ios-linux/env.sh` first. The script then compiles the Swift code with `swiftc` against
the Darwin SDK, and `qwensplit` with `GOOS=darwin`. The engine needs a Mac: give one with
`ENGINE=<mlx-asm built for apple-m1>`, or `NO_ENGINE=1` to check that the rest compiles.

Do not publish a built app: the licence question is open (see below).

## CI, signing and the release gate

MLXASM-5. `.github/workflows/ci.yml` runs on a push to `master` and on a manual dispatch. The repository is
public, so the workflow has no pull request trigger, reads no secret and has `contents: read` only. Code from a
stranger never runs on our self-hosted runners. It uploads no artifact and makes no release.

| Part | Where it runs now |
|---|---|
| `go vet` (Linux and macOS), `go test`, the macOS build of `qwensplit` | CI, on the org's `light` Linux runners, once they serve this repository (below) |
| The Swift app | a pod (`. /opt/ios-linux/env.sh`) or the Mac (`make mac-app`). The CI runners have no Darwin SDK |
| The engine | the Mac only (`make mac-app`). It needs Metal, and no Mac runner serves this repository |
| Developer ID signature and notarisation | a pod (`app/sign.sh`). See below |

The org's runners do not take jobs from this repository yet. On 2026-12-18 a run waited 11 minutes while the
`light` runner was idle. Most likely their runner group does not allow public repositories. An org admin must
allow this repository in the group, and that also lets its `master` code reach the cluster network.

### Sign and notarise

Signing stays out of GitHub. The repository is public, and the certificate also signs other apps of the fleet.
The fleet gives the keys to a pod of this project through its `desktop` rail, so neither a Mac runner nor a
secret in GitHub is needed.

1. Push the commit. On the Mac, `make mac-app-zip ZIP=build/zip` builds the app and the zip. Bring the zip to
   the pod.
2. In the pod, `app/sign.sh <that zip> <signed zip>`. It refuses an app of another commit than HEAD, or of a
   tree with changes. It signs the five programs with the hardened runtime, checks each signature, waits for
   Apple, and staples the ticket to the app.
3. On the Mac, `make mac-signed SIGNED=<signed zip> KEEP=<folder>`. It marks the app as a download and asks
   macOS: `spctl` must answer `source=Notarized Developer ID`. It then runs the signed engine on a model file
   with no tensors, outside and inside the helper's sandbox: the engine must build all the GPU pipelines of
   `qwen4.metal`. It loads no model and opens no port.
4. `make mac-rehearsal MODELS=<folder> APP=<the signed app>` runs the real model with the signed programs. It
   needs the ports of the live service, and it reads tens of GB from the disk with the model.

The engine compiles its shaders with Metal at run time and has no JIT of its own, so the app has no entitlements.

The release gate: no public release, no public artifact and no signed download until the author of mlx-asm
answers https://github.com/lintware/mlx-asm/issues/7 or Mikael decides. If the author adds a licence, follow its
terms, and look at the Mac App Store next (its sandbox is stricter).

## Tests

`cd qwensplit && go test .` covers the new commands too: a loaded model stays, the 4-bit experts of an 8-bit
run go, a running role keeps its models, the disk space of a sparse copy, the old `live.json` after a crash, the pairing code in both menus and
the approval, `connect` with a wrong key, and the stop of the engines.

On a Mac (none loads the model, none uses the ports 18111-18113):

- `make mac-app` builds the whole app, then checks it with `codesign --verify` and `file`. It writes `mac-app.txt`.
- `make mac-screens` draws the menu into `screen-*.png`, light and dark: controller, helper, a new helper, off,
  and the Remove confirmation. `QwenSplit --snapshot <folder>` draws the real menu view from fixed states, with
  no menu bar and no `qwensplit`. Look at the pictures after each change to the menu.
- `make mac-smoke` runs `qwensplit/smoke.sh`: a controller with a stand-in engine on the test ports 18211-18213.
  It reads `qwensplit status` while the controller runs, stops it with SIGTERM, and checks that the lock, the
  engine and `dns-sd` are gone.

The ports move with `QWEN_TEST_ENGINE_PORT`, `QWEN_TEST_WEB_PORT` and `QWEN_TEST_CHAT_PORT`. That is for tests only:
the launcher's sandbox allows only 18111 and 18112.
