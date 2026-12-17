#!/bin/sh
# Builds the engine for this Mac and for any Apple chip with macOS 15 or newer, and both programs.
# SRC is the mlx-asm folder (default: the one this file is in). DIST receives the programs for the other Mac.
set -eu
SRC=${SRC:-$(cd "$(dirname "$0")/.." && pwd)}
DIST=${DIST:-$HOME/QwenSplit/dist}
mkdir -p "$DIST" "$SRC/build-m1"
make -C "$SRC" build/mlx-asm
MACOSX_DEPLOYMENT_TARGET=15.0 make -C "$SRC" BUILD=build-m1 CPU=apple-m1 build-m1/mlx-asm
cp "$SRC/build-m1/mlx-asm" "$DIST/mlx-asm.new" && mv "$DIST/mlx-asm.new" "$DIST/mlx-asm"
cd "$(dirname "$0")"
CGO_ENABLED=0 go build -o "$DIST/qwensplit.new" . && mv "$DIST/qwensplit.new" "$DIST/qwensplit"
